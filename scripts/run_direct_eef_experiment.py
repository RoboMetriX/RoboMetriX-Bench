"""Evaluate Direct EEF on every registered task across the selected GPUs."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import ExitStack, suppress
from itertools import count
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robometricx.cli.eef_experiment import ExperimentResults, config_snapshot
from robometricx.cli.eef_workers import Batch, Worker, attempt_directory, launch
from robometricx.cli.evaluation_set import EvaluationSet, project_revision
from robometricx.cli.gpus import select_gpus, stop_workers
from robometricx.cli.policy_evaluation import (
    add_evaluation_arguments,
    evaluation_policy,
)
from robometricx.cli.simulation import (
    add_profile_arguments,
    nonnegative_int,
    positive_int,
)
from robometricx.config.models.policy import DirectEefConfig
from robometricx.runtime.result_files import write_json
from robometricx.tasks.common.task import EvaluationMode
from robometricx.tasks.registry import TASKS

SEED_RETRY_DELAY_S = 15


def run_workers(
    args: argparse.Namespace, results: ExperimentResults, jobs: list[tuple[str, range]],
    policy: DirectEefConfig, lock_fd: int, gpus: list[dict[str, str]],
) -> int:
    queue = deque((0.0, Batch(task, seeds, args.seed_retries)) for task, seeds in jobs)
    active: dict[str, Worker] = {}
    errors: list[str] = []
    configuration_error = ""
    interrupted = False

    def interrupt(signum: int, frame: object) -> None:
        nonlocal interrupted
        interrupted = True

    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    status = "error"
    try:
        results.save("running", errors)
        cpu_threads = max(1, len(os.sched_getaffinity(0)) // len(gpus)) if gpus else 1
        idle_timeout = max(args.worker_idle_timeout, policy.timeout_s + 30)
        next_refresh = time.monotonic()
        while (active or queue) and not (interrupted or configuration_error):
            now = time.monotonic()
            refresh = now >= next_refresh
            if refresh:
                next_refresh = now + 10
            completed = results.completed
            previous_errors = len(errors)
            for index, worker in tuple(active.items()):
                batch = worker.batch
                code = worker.process.poll()
                if refresh or code is not None:
                    results.refresh_task(batch.task)
                    report = worker.directory / "results.json"
                    if report.is_file():
                        configuration_error = json.loads(report.read_bytes()).get("configuration_error", "")
                        if configuration_error:
                            message = f"{batch.task} on GPU {index}: {configuration_error}; {worker.directory}/worker.log"
                            errors.append(message)
                            print(message, file=sys.stderr, flush=True)
                            break
                if code is None:
                    if refresh and not worker.timed_out:
                        worker.refresh(now)
                        if now - worker.last_progress_at >= idle_timeout:
                            worker.timed_out = True
                            with suppress(ProcessLookupError):
                                os.killpg(worker.process.pid, signal.SIGKILL)
                    continue
                missing = [seed for seed in batch.seeds if seed not in results.rows[batch.task]]
                if code != 0 or missing:
                    reason = f"no progress for {idle_timeout:g}s" if worker.timed_out else f"exit={code}"
                    message = f"{batch.task} on GPU {index}: {reason}, missing={missing}; {worker.directory}/worker.log"
                    errors.append(message)
                    print(message, file=sys.stderr, flush=True)
                if batch.retries_left:
                    for seed in missing:
                        retry = Batch(batch.task, range(seed, seed + 1), batch.retries_left - 1)
                        queue.append((now + SEED_RETRY_DELAY_S, retry))
                del active[index]
            for gpu in gpus:
                if interrupted or configuration_error or not queue or queue[0][0] > now:
                    break
                index = gpu["index"]
                if index not in active:
                    _, batch = queue.popleft()
                    directory = attempt_directory(results, batch, f"gpu{index}")
                    active[index] = launch(
                        PROJECT_ROOT, results, batch, directory, gpu, policy, cpu_threads, (lock_fd,),
                    )
            if results.completed != completed or len(errors) != previous_errors:
                results.save("running", errors)
                print(f"Completed {results.completed}/{results.requested} episodes", flush=True)
            if (active or queue) and not (interrupted or configuration_error):
                time.sleep(0.5)
        if interrupted:
            status = "interrupted"
        elif not configuration_error and results.completed == results.requested:
            status = "completed"
    finally:
        try:
            stop_workers([w.process for w in active.values()])
            for worker in active.values():
                results.refresh_task(worker.batch.task)
            results.save(status, errors)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    print(f"{status}: {results.root / 'summary.json'}", flush=True)
    return 130 if interrupted else int(status != "completed")


def experiment(args: argparse.Namespace) -> int:
    dataset = None
    if args.evaluation_set is not None:
        dataset = EvaluationSet.load(args.evaluation_set)
        if args.base_seed not in (None, dataset.base_seed) or args.episodes not in (None, dataset.episodes_per_task):
            raise ValueError("--base-seed and --episodes must match the supplied evaluation set")
        seeds = range(dataset.base_seed, dataset.base_seed + dataset.episodes_per_task)
    else:
        base_seed = 100 if args.base_seed is None else args.base_seed
        seeds = range(base_seed, base_seed + (args.episodes or 1))
    policy = evaluation_policy(args)
    tasks = sorted(TASKS if dataset is None else dataset.tasks)
    files = config_snapshot(args, PROJECT_ROOT, tasks, dataset)
    policy_exclude = {"api_key", "api_protocol"} if policy.api_protocol == "responses" else {"api_key"}
    files["policy.json"] = policy.model_dump(mode="json", exclude=policy_exclude)
    record = args.record or args.record_camera_observations
    settings = {
        "model": policy.model, "reasoning_effort": policy.reasoning_effort,
        "robot": files["robot.json"]["name"], "tasks": tasks,
        "base_seed": seeds.start, "episodes_per_task": len(seeds), "max_steps": args.max_steps,
        "record": record, "record_camera_observations": args.record_camera_observations,
        "configs": files,
    }
    if dataset is not None:
        settings["evaluation_set"] = dataset.model_dump(include={"revision", "reference_robot"})
    batch_size = 1 if record else args.batch_size
    label = "-".join((policy.model, policy.reasoning_effort or "default", settings["robot"], str(args.evaluation_mode or "default")))
    label = re.sub(r"[^\w.-]+", "-", label)[:160]
    group = PROJECT_ROOT / "outputs/direct-eef-experiments" / f"{label}-seeds-{seeds.start}-{seeds[-1]}"

    def matches(root: Path) -> bool:
        path = root / "experiment.json"
        if not path.is_file():
            return False
        saved = json.loads(path.read_text())
        saved.pop("revision", None)
        saved_configs = saved.get("configs")
        if isinstance(saved_configs, dict) and isinstance(saved_policy := saved_configs.get("policy.json"), dict):
            saved_policy["timeout_s"] = policy.timeout_s
        return saved == settings

    def directory() -> Path:
        if args.output_dir is not None:
            return args.output_dir.resolve()
        for number in count(1):
            root = group / f"run-{number:03d}"
            if not root.exists() or matches(root):
                return root

    def check_directory(root: Path) -> None:
        if (root / ".campaign.json").exists():
            raise ValueError(f"experiment is managed by run_direct_eef_campaign.py: {root}")
        occupied = root.exists() and any(
            p.name != ".lock" and not (p.name.startswith("experiment.json.") and p.suffix == ".tmp")
            for p in root.iterdir()
        )
        if occupied and not matches(root):
            raise ValueError(f"output directory contains different experiment settings or data: {root}")

    print(f"{len(tasks)} tasks × {len(seeds)} seeds ({seeds.start}–{seeds[-1]}), GPUs: {args.gpus}", flush=True)
    if args.dry_run:
        root = directory()
        check_directory(root)
        print(root)
        jobs = ExperimentResults(root, settings).batches(batch_size)
        for task in tasks:
            pending = sum(len(batch) for name, batch in jobs if name == task)
            print(f"{task:24s}  {pending}/{len(seeds)} pending")
        print(f"{len(jobs)} batches")
        return 0

    with ExitStack() as run:
        with ExitStack() as setup:
            if args.output_dir is None:
                group.mkdir(parents=True, exist_ok=True)
                selection = setup.enter_context((group / ".lock").open("a"))
                fcntl.flock(selection, fcntl.LOCK_EX)
            root = directory()
            root.mkdir(parents=True, exist_ok=True)
            lock = run.enter_context((root / ".lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"experiment already running in {root}") from None
            check_directory(root)
            manifest_path = root / "experiment.json"
            if not manifest_path.is_file():
                write_json(manifest_path, {"revision": project_revision(PROJECT_ROOT), **settings})
            for name, data in files.items():
                path = root / "configs" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, data)
        print(root, flush=True)
        results = ExperimentResults(root, settings)
        jobs = results.batches(batch_size)
        gpus = select_gpus(args.gpus)[:len(jobs)] if jobs else []
        return run_workers(args, results, jobs, policy, lock.fileno(), gpus)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_evaluation_arguments(parser, PROJECT_ROOT)
    add_profile_arguments(parser, PROJECT_ROOT)
    parser.set_defaults(episodes=None, base_seed=None, scene_config=None, camera_config=None)
    parser.add_argument("--evaluation-set", type=Path, help="Evaluate every stored case in an exported JSON set.")
    parser.add_argument("--evaluation-mode", type=EvaluationMode, choices=list(EvaluationMode))
    parser.add_argument("--gpus", default="all", help="All GPUs, or comma-separated nvidia-smi indices.")
    parser.add_argument("--batch-size", type=positive_int, default=5, help="Seeds per simulator launch for one task.")
    parser.add_argument("--seed-retries", type=nonnegative_int, default=2, help="Extra attempts per unfinished seed after a worker exits.")
    parser.add_argument("--worker-idle-timeout", type=positive_int, default=600, help="Seconds without worker progress before restarting (at least the request timeout plus 30 seconds).")
    parser.add_argument("--output-dir", type=Path, help="Experiment directory. Reuse it to resume.")
    parser.add_argument("--dry-run", action="store_true", help="Show outstanding work without starting workers.")
    try:
        return experiment(parser.parse_args())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
