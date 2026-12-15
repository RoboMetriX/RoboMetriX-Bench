"""Shared experiment planning and independent per-node campaign workers."""

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from pydantic import Field, model_validator

from robometricx.cli.campaign_claims import (
    Claim,
    Owner,
    local_processes,
    recover_local_claims,
)
from robometricx.cli.eef_experiment import ExperimentResults, config_snapshot
from robometricx.cli.eef_workers import Batch, Worker, attempt_directory, launch
from robometricx.cli.evaluation_set import EvaluationSet, project_revision
from robometricx.cli.gpus import select_gpus, stop_workers
from robometricx.cli.simulation import SIMULATION_PROFILES
from robometricx.config.base import (
    FrozenModel,
    Name,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)
from robometricx.config.loader import load_config
from robometricx.config.models.policy import DirectEefConfig
from robometricx.runtime.result_files import write_json
from robometricx.tasks.common.task import EvaluationMode

MODES = (EvaluationMode.QA, EvaluationMode.ORIGINAL)


def identifier(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def state_records(directory: Path) -> dict[str, dict]:
    records = {}
    for path in directory.glob("*.json"):
        try:
            records[path.stem] = json.loads(path.read_text())
        except FileNotFoundError:
            continue
    return records


class ModelAllocation(FrozenModel):
    policy_config: Path
    initial_episode_seconds: dict[EvaluationMode, PositiveFloat]
    max_workers: PositiveInt | dict[EvaluationMode, PositiveInt]

    @model_validator(mode="after")
    def validate_modes(self):
        if self.initial_episode_seconds.keys() != set(MODES):
            raise ValueError("initial_episode_seconds requires qa and original")
        if isinstance(self.max_workers, dict) and self.max_workers.keys() != set(MODES):
            raise ValueError("per-mode max_workers requires qa and original")
        return self


class CampaignConfig(FrozenModel):
    output_dir: Path
    evaluation_set: Path
    robot_config: Path
    nodes: tuple[Name, ...] = Field(min_length=1)
    models: tuple[ModelAllocation, ...] = Field(min_length=1)
    workers_per_gpu: PositiveInt = 3
    min_free_gpu_mib: PositiveInt = 11264
    cpu_threads: PositiveInt = 4
    seed_retries: NonNegativeInt = 2
    worker_idle_timeout: PositiveFloat = 900
    refresh_seconds: PositiveFloat = 10

    @model_validator(mode="after")
    def validate_nodes(self):
        if len(set(self.nodes)) != len(self.nodes) or any(Path(n).name != n for n in self.nodes):
            raise ValueError("nodes must be unique names without path separators")
        return self


@dataclass(frozen=True)
class Profile:
    policy: DirectEefConfig
    allocation: ModelAllocation
    key: str


@dataclass(frozen=True)
class WorkerPool:
    key: str
    capacity: int


@dataclass
class CampaignExperiment:
    profile: Profile
    mode: EvaluationMode
    results: ExperimentResults

    @property
    def pool(self) -> WorkerPool:
        limits = self.profile.allocation.max_workers
        if isinstance(limits, dict):
            return WorkerPool(f"{self.profile.key}-{self.mode.value}", limits[self.mode])
        return WorkerPool(self.profile.key, limits)


@dataclass(frozen=True)
class PendingEpisode:
    experiment: CampaignExperiment
    task: str
    seed: int
    estimated_seconds: float


@dataclass
class Running:
    experiment: CampaignExperiment
    worker: Worker
    gpu: str
    gpu_claim: Claim
    job_claim: Claim
    model_claim: Claim

    def release(self, completed_jobs: Path) -> None:
        results = self.experiment.results
        batch = self.worker.batch
        row = results.rows[batch.task].get(batch.seeds.start)
        try:
            if row is not None:
                checkpoint = (results.root / row.replay).with_name("result.json")
                self.job_claim.record_completion(completed_jobs, checkpoint)
        finally:
            self.job_claim.release()
            self.gpu_claim.release()
            self.model_claim.release()


def matching_settings(saved: dict, expected: dict) -> bool:
    saved = json.loads(json.dumps(saved))
    saved.pop("revision", None)
    saved["configs"]["policy.json"]["timeout_s"] = expected["configs"]["policy.json"]["timeout_s"]
    return saved == expected


class Campaign:
    def __init__(self, config: CampaignConfig, project: Path):
        self.config = config
        self.project = project
        self.root = (project / config.output_dir).resolve()
        self.state = self.root / ".campaign"
        self.claims = self.state / "claims"
        self.completed_jobs = self.state / "completed"
        self.dataset = EvaluationSet.load(project / config.evaluation_set)
        self.profiles = []
        self.experiments = []
        self.failures: dict[str, dict] = {}
        self._saved: dict[Path, tuple] = {}
        self._work = Counter()
        self._model_workers = Counter()
        self._external_model_workers = Counter()
        for allocation in config.models:
            policy = load_config(project / allocation.policy_config, DirectEefConfig)
            profile = Profile(policy, allocation, identifier(policy.model))
            if any(p.policy.model == policy.model for p in self.profiles):
                raise ValueError(f"duplicate model: {policy.model}")
            self.profiles.append(profile)
            for mode in MODES:
                self.experiments.extend(self._plan(profile, mode))

    def _plan(self, profile: Profile, mode: EvaluationMode) -> list[CampaignExperiment]:
        tasks = sorted(self.dataset.tasks)
        args = argparse.Namespace(**{
            f"{name}_config": self.project / "configs" / default
            for name, default in SIMULATION_PROFILES.items()
        })
        args.robot_config = self.project / self.config.robot_config
        args.scene_config = args.camera_config = None
        args.evaluation_mode = mode
        files = config_snapshot(args, self.project, tasks, self.dataset)
        exclude = {"api_key", "api_protocol"} if profile.policy.api_protocol == "responses" else {"api_key"}
        files["policy.json"] = profile.policy.model_dump(mode="json", exclude=exclude)
        template = {
            "model": profile.policy.model, "reasoning_effort": profile.policy.reasoning_effort,
            "robot": files["robot.json"]["name"], "tasks": tasks,
            "base_seed": self.dataset.base_seed, "episodes_per_task": self.dataset.episodes_per_task,
            "max_steps": None, "record": False, "record_camera_observations": False,
            "configs": files,
            "evaluation_set": self.dataset.model_dump(include={"revision", "reference_robot"}),
        }

        def settings(selected: list[str]) -> dict:
            return {**template, "tasks": selected, "configs": {
                key: value for key, value in files.items()
                if "/" not in key or key.split("/")[0] in selected
            }}

        covered = set()
        experiments = []
        for path in sorted(self.root.glob("*/experiment.json")):
            manifest = json.loads(path.read_text())
            if manifest["model"] != profile.policy.model:
                continue
            selected = manifest["tasks"]
            saved_mode = manifest["configs"][f"{selected[0]}/default.json"]["evaluation"]["mode"]
            if saved_mode != mode:
                continue
            if not set(selected) <= set(tasks) or not matching_settings(manifest, settings(selected)):
                raise ValueError(f"campaign conditions differ from {path}")
            overlap = covered.intersection(selected)
            if overlap:
                raise ValueError(f"overlapping experiment tasks {sorted(overlap)}: {path}")
            covered.update(selected)
            experiments.append(CampaignExperiment(profile, mode, ExperimentResults(path.parent, manifest)))
        missing = sorted(set(tasks) - covered)
        if missing:
            label = "-".join((profile.policy.model.replace("/", "-"),
                              profile.policy.reasoning_effort or "default", template["robot"], mode.value))
            first = self.dataset.base_seed
            last = first + self.dataset.episodes_per_task - 1
            root = self.root / f"{label}-seeds-{first}-{last}"
            manifest = {"revision": project_revision(self.project), **settings(missing)}
            experiments.append(CampaignExperiment(profile, mode, ExperimentResults(root, manifest)))
        return experiments

    def initialize(self, owner: Owner) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        for experiment in self.experiments:
            results = experiment.results
            lock = self.claims / "setup" / f"{identifier(str(results.root))}.json"
            with Claim.hold(lock, owner):
                results.root.mkdir(parents=True, exist_ok=True)
                manifest = results.root / "experiment.json"
                if not manifest.exists():
                    for name, data in results.manifest["configs"].items():
                        path = results.root / "configs" / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        write_json(path, data)
                    write_json(manifest, results.manifest)
                expected = {k: v for k, v in results.manifest.items() if k != "revision"}
                if not matching_settings(json.loads(manifest.read_text()), expected):
                    raise ValueError(f"experiment changed during setup: {manifest}")
                write_json(results.root / ".campaign.json", {"state_dir": str(self.state)})

    def job_key(self, experiment: CampaignExperiment, task: str, seed: int) -> str:
        return identifier(f"{experiment.results.root}:{task}:{seed}")

    def failure_path(self, key: str) -> Path:
        return self.state / "failures" / f"{key}.json"

    def blocked_path(self, profile: Profile) -> Path:
        return self.state / "blocked" / f"{profile.key}.json"

    def retry(self, profile: Profile) -> int:
        roots = {str(e.results.root) for e in self.experiments if e.profile.key == profile.key}
        active = {key for key, claim in state_records(self.claims / "jobs").items() if "completed" not in claim}
        reset = 0
        for key, record in state_records(self.state / "failures").items():
            if record["experiment"] in roots and key not in active:
                self.failure_path(key).unlink(missing_ok=True)
                reset += 1
        self.blocked_path(profile).unlink(missing_ok=True)
        return reset

    def status(self) -> dict:
        return {
            "requested": sum(e.results.requested for e in self.experiments),
            "completed": sum(e.results.completed for e in self.experiments),
            "models": [{"model": e.profile.policy.model, "mode": e.mode.value,
                        "directory": str(e.results.root), "completed": e.results.completed,
                        "requested": e.results.requested, "invalid": len(e.results.invalid),
                        "missing_seeds": {task: [s for s in e.results.seeds if s not in rows]
                                          for task, rows in e.results.rows.items()
                                          if len(rows) < len(e.results.seeds)}} for e in self.experiments],
            "blocked": list(state_records(self.state / "blocked").values()),
        }

    def _join(self, owner: Owner) -> Claim:
        recover_local_claims(self.claims, owner.node)
        self.initialize(owner)
        with Claim.hold(self.claims / "membership.json", owner):
            self.completed_jobs.mkdir(exist_ok=True)
            jobs = self.claims / "jobs"
            for key, record in state_records(jobs).items():
                if "completed" in record:
                    (jobs / f"{key}.json").replace(self.completed_jobs / f"{key}.json")
            node_claim = Claim.acquire(self.claims / "nodes" / f"{owner.node}.json", owner, {})
            if node_claim is None:
                raise ValueError(f"campaign node already running: {owner.node}")
            return node_claim

    def _leave(self, owner: Owner, node_claim: Claim, status: str) -> None:
        with Claim.hold(self.claims / "membership.json", owner):
            node_claim.release()
            if any(node_claim.path.parent.glob("*.json")):
                return
            self.failures = state_records(self.state / "failures")
            external = {root for record in self._nodes().values() for root in record["external_roots"]}
            for experiment in self.experiments:
                if str(experiment.results.root) not in external:
                    self._save_experiment(experiment, owner, status)

    def run(self, node: str, gpu_selection: str) -> int:
        if node not in self.config.nodes:
            raise ValueError(f"node must be one of {self.config.nodes}")
        owner = Owner.current(node)
        node_claim = self._join(owner)
        active: list[Running] = []
        interrupted = False
        last_progress: tuple[int, int, bool] | None = None

        def interrupt(signum: int, frame: object) -> None:
            nonlocal interrupted
            interrupted = True

        handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            gpus = select_gpus(gpu_selection)
            ready = False
            while not interrupted:
                inventory = self._inventory(node, active, gpus)
                nodes = self._nodes()
                ready = ready or all(n in nodes and time.time() - nodes[n]["updated_at"] < 60
                                     for n in self.config.nodes)
                external = {root for record in nodes.values() for root in record["external_roots"]}
                external.intersection_update(str(e.results.root) for e in self.experiments)
                self._model_workers = Counter()
                self._external_model_workers = Counter()
                for record in nodes.values():
                    self._model_workers.update(record["model_workers"])
                    self._external_model_workers.update(record["external_model_workers"])
                for running in tuple(active):
                    self._observe(running, active)
                self.failures = state_records(self.state / "failures")
                for experiment in self.experiments:
                    experiment.results.refresh()
                    if str(experiment.results.root) not in external:
                        self._save_experiment(experiment, owner, "running")
                status = self.status()
                write_json(self.state / "nodes" / f"{node}-progress.json", {
                    "updated_at": time.time(), "active": len(active), **status,
                })
                if status["completed"] == status["requested"] and not active:
                    print(f"{node}: completed {status['completed']}/{status['requested']} valid episodes", flush=True)
                    return 0
                if ready:
                    candidates = self._candidates(external)
                    for gpu in gpus:
                        load = inventory[gpu["uuid"]]
                        ours = [r for r in active if r.gpu == gpu["uuid"]]
                        pending = (sum(not r.worker.simulation_ready for r in ours)
                                   + load["reserved_pending"])
                        used = load["external_slots"] + len(ours)
                        for slot in range(self.config.workers_per_gpu):
                            if (used >= self.config.workers_per_gpu
                                    or load["free_mib"] < (pending + 1) * self.config.min_free_gpu_mib):
                                break
                            gpu_claim = Claim.acquire(
                                self.claims / "gpus" / f"{gpu['uuid']}-{slot}.json", owner, {},
                            )
                            if gpu_claim is None:
                                continue
                            try:
                                running = self._dispatch(owner, gpu, slot, gpu_claim, candidates)
                            except BaseException:
                                gpu_claim.release()
                                raise
                            if running is None:
                                gpu_claim.release()
                                break
                            active.append(running)
                            used += 1
                            pending += 1
                progress = (status["completed"], len(active), ready)
                if progress != last_progress:
                    print(f"{node}: {status['completed']}/{status['requested']} valid, "
                          f"{len(active)} workers, waiting_for_nodes={not ready}", flush=True)
                    last_progress = progress
                if ready and not active and not external:
                    self._candidates(external)
                    if not self._work:
                        print(f"{node}: stopped with {status['requested'] - status['completed']} missing "
                              "episodes; inspect status and retry after fixing the errors", flush=True)
                        return 1
                deadline = time.monotonic() + self.config.refresh_seconds
                while not interrupted and time.monotonic() < deadline:
                    time.sleep(0.2)
            return 130
        finally:
            try:
                stop_workers([r.worker.process for r in active])
                for running in active:
                    running.experiment.results.refresh_task(running.worker.batch.task)
                    running.release(self.completed_jobs)
            finally:
                try:
                    self._leave(owner, node_claim, "interrupted" if interrupted else "error")
                finally:
                    for sig, handler in handlers.items():
                        signal.signal(sig, handler)

    def _nodes(self) -> dict[str, dict]:
        return {key: value for key, value in state_records(self.state / "nodes").items()
                if not key.endswith("-progress")}

    def _inventory(self, node: str, active: list[Running], gpus: list[dict[str, str]]) -> dict:
        inventory = {}
        indices = []
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits",
        ], text=True)
        for index, uuid, free in csv.reader(raw.splitlines()):
            indices.append(index.strip())
            inventory[uuid.strip()] = {"free_mib": int(free), "pids": set()}
        own = {r.worker.directory for r in active}
        external = [p for p in local_processes() if p.directory not in own]
        roots = {p.directory if p.role == "launcher" else p.directory.parents[2] for p in external}
        reservations = Counter()
        external_models = Counter()
        by_root = {str(e.results.root): e.pool.key for e in self.experiments}
        reserved_by_root = Counter()
        for root in {p.directory for p in external if p.role == "launcher"}:
            process = next(p for p in external if p.role == "launcher" and p.directory == root)
            assigned = indices if process.gpus == ("all",) else process.gpus
            reservations.update(assigned)
            reserved_by_root[str(root)] = len(assigned)
        for root in roots:
            key = by_root.get(str(root))
            if key is not None:
                observed = sum(p.role == "worker" and p.directory.parents[2] == root for p in external)
                external_models[key] += max(reserved_by_root[str(root)], observed)
        path = self.state / "nodes" / f"{node}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"updated_at": time.time(), "external_roots": sorted(map(str, roots)),
                          "external_model_workers": dict(external_models),
                          "model_workers": dict(external_models + Counter(r.experiment.pool.key for r in active))})
        raw = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
        ], text=True)
        for uuid, pid in csv.reader(raw.splitlines()):
            inventory[uuid.strip()]["pids"].add(int(pid))
        external_workers = {p.pid for p in external if p.role == "worker"}
        ready_external = {p.pid for p in external if p.role == "worker"
                          and any((p.directory / "agent").glob("*/events.jsonl"))}
        our_pids = {r.worker.process.pid for r in active}
        for gpu in gpus:
            load = inventory[gpu["uuid"]]
            observed = len(load["pids"] & external_workers)
            reserved = max(reservations[gpu["index"]], observed)
            unknown = len(load["pids"] - external_workers - our_pids)
            load["external_slots"] = reserved + unknown
            load["reserved_pending"] = reserved - len(load["pids"] & ready_external)
        return inventory

    def _save_experiment(self, experiment: CampaignExperiment, owner: Owner, status: str) -> None:
        results = experiment.results
        errors = [record["error"] for record in self.failures.values()
                  if record["experiment"] == str(results.root)]
        signature = (results.revision, tuple(errors))
        if status == "running" and self._saved.get(results.root) == signature:
            return
        claim = Claim.acquire(self.claims / "summaries" / f"{identifier(str(results.root))}.json", owner, {})
        if claim is None:
            return
        try:
            results.refresh()
            results.save("completed" if results.completed == results.requested else status, errors)
            self._saved[results.root] = (results.revision, tuple(errors))
        finally:
            claim.release()

    def _candidates(self, external: set[str]) -> list[PendingEpisode]:
        timings = defaultdict(list)
        mode_timings = defaultdict(list)
        for experiment in self.experiments:
            for task, rows in experiment.results.rows.items():
                for row in rows.values():
                    timings[experiment.profile.key, experiment.mode, task].append(row.wall_time_s)
                    mode_timings[experiment.profile.key, experiment.mode].append(row.wall_time_s)
        self._work = Counter()
        claimed = {path.stem for path in (self.claims / "jobs").glob("*.json")}
        jobs = []
        for experiment in self.experiments:
            if str(experiment.results.root) in external or self.blocked_path(experiment.profile).exists():
                continue
            pool = experiment.pool
            available = self._model_workers[pool.key] < pool.capacity
            for task, rows in experiment.results.rows.items():
                samples = timings[experiment.profile.key, experiment.mode, task]
                mode_samples = mode_timings[experiment.profile.key, experiment.mode]
                estimate = (fmean(samples) if samples else fmean(mode_samples) if mode_samples
                            else experiment.profile.allocation.initial_episode_seconds[experiment.mode])
                for seed in experiment.results.seeds:
                    if seed in rows:
                        continue
                    key = self.job_key(experiment, task, seed)
                    if key in self.failures:
                        record = self.failures[key]
                        if record["count"] > self.config.seed_retries:
                            continue
                    self._work[pool.key] += estimate
                    if key in self.failures and self.failures[key]["ready_at"] > time.time():
                        continue
                    if key not in claimed and available:
                        jobs.append(PendingEpisode(experiment, task, seed, estimate))
        return jobs

    def _dispatch(
        self, owner: Owner, gpu: dict[str, str], slot: int, gpu_claim: Claim,
        candidates: list[PendingEpisode],
    ) -> Running | None:
        candidates.sort(key=lambda item: (
            -self._work[item.experiment.pool.key] / (self._model_workers[item.experiment.pool.key] + 1),
            -item.estimated_seconds, str(item.experiment.results.root), item.task, item.seed,
        ))
        full_pools = set()
        for candidate in tuple(candidates):
            experiment, task, seed = candidate.experiment, candidate.task, candidate.seed
            profile = experiment.profile
            pool = experiment.pool
            if pool.key in full_pools:
                continue
            batch = Batch(task, range(seed, seed + 1), 0)
            directory = attempt_directory(experiment.results, batch, f"{owner.node}-gpu{gpu['index']}-slot{slot}")
            key = self.job_key(experiment, task, seed)
            with ExitStack() as reservations:
                model_claim = None
                capacity = max(0, pool.capacity - self._external_model_workers[pool.key])
                model_slots = self.claims / "models"
                occupied = {path.name for path in model_slots.glob(f"{pool.key}-*.json")}
                for model_slot in range(capacity):
                    name = f"{pool.key}-{model_slot}.json"
                    if name in occupied:
                        continue
                    model_claim = Claim.acquire(model_slots / name, owner, {})
                    if model_claim is not None:
                        reservations.callback(model_claim.release)
                        break
                if model_claim is None:
                    full_pools.add(pool.key)
                    continue
                job_claim = Claim.acquire(self.claims / "jobs" / f"{key}.json", owner, {
                    "attempt": str(directory), "experiment": str(experiment.results.root),
                    "task": task, "seed": seed,
                })
                if job_claim is None:
                    candidates.remove(candidate)
                    continue
                reservations.callback(job_claim.release)
                experiment.results.refresh_task(task)
                if seed in experiment.results.rows[task]:
                    candidates.remove(candidate)
                    continue
                policy = load_config(self.project / profile.allocation.policy_config, DirectEefConfig)
                if policy.model_dump(exclude={"api_key"}) != profile.policy.model_dump(exclude={"api_key"}):
                    raise ValueError(f"policy conditions changed while running: {profile.allocation.policy_config}")
                worker = launch(self.project, experiment.results, batch, directory, gpu,
                                policy, self.config.cpu_threads, ())
                reservations.pop_all()
            candidates.remove(candidate)
            self._model_workers[pool.key] += 1
            return Running(experiment, worker, gpu["uuid"], gpu_claim, job_claim, model_claim)
        return None

    def _observe(self, running: Running, active: list[Running]) -> None:
        worker = running.worker
        results = running.experiment.results
        report = worker.directory / "results.json"
        configuration_error = ""
        if report.exists():
            configuration_error = json.loads(report.read_text()).get("configuration_error", "")
            if configuration_error:
                path = self.blocked_path(running.experiment.profile)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, {"model": running.experiment.profile.policy.model,
                                  "error": configuration_error, "attempt": str(worker.directory)})
        now = time.monotonic()
        code = worker.process.poll()
        if code is None:
            worker.refresh(now)
            timeout = max(self.config.worker_idle_timeout, running.experiment.profile.policy.timeout_s + 30)
            if now - worker.last_progress_at >= timeout and not worker.timed_out:
                worker.timed_out = True
                with suppress(ProcessLookupError):
                    os.killpg(worker.process.pid, signal.SIGKILL)
            return
        seed = worker.batch.seeds.start
        results.refresh_task(worker.batch.task)
        if seed not in results.rows[worker.batch.task]:
            key = self.job_key(running.experiment, worker.batch.task, seed)
            path = self.failure_path(key)
            count = json.loads(path.read_text())["count"] + 1 if path.exists() else 1
            error = configuration_error or (
                f"{worker.batch.task} seed {seed}: exit={code}, timeout={worker.timed_out}; {worker.directory}/worker.log"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"experiment": str(results.root), "count": count,
                              "ready_at": time.time() + 15, "error": error})
        running.release(self.completed_jobs)
        active.remove(running)
        self._model_workers[running.experiment.pool.key] -= 1
