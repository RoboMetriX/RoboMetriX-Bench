"""Launch and observe one simulator process from an experiment snapshot."""

import os
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from robometricx.policies.direct_eef import API_KEY_ENV
from robometricx.cli.eef_experiment import ExperimentResults
from robometricx.cli.simulation import SIMULATION_PROFILES
from robometricx.config.models.policy import DirectEefConfig


@dataclass(frozen=True)
class Batch:
    task: str
    seeds: range
    retries_left: int


@dataclass
class Worker:
    batch: Batch
    directory: Path
    process: subprocess.Popen
    last_progress_at: float
    progress: dict[Path, tuple[int, int]] = field(default_factory=dict)
    timed_out: bool = False

    @property
    def simulation_ready(self) -> bool:
        return any((self.directory / "agent").glob("*/events.jsonl"))

    def refresh(self, now: float) -> None:
        paths = [self.directory / "results.json",
                 *(self.directory / "agent").glob("*/events.jsonl"),
                 *(self.directory / "agent").glob("*/video.part.mp4")]
        progress = {}
        for path in paths:
            with suppress(FileNotFoundError):
                stat = path.stat()
                progress[path] = (stat.st_mtime_ns, stat.st_size)
        if progress != self.progress:
            self.last_progress_at = now
            self.progress = progress


def attempt_directory(results: ExperimentResults, batch: Batch, label: str) -> Path:
    return results.root / "runs" / batch.task / (
        f"{batch.seeds.start}-{batch.seeds[-1]}-{label}-{uuid4().hex[:12]}"
    )


def launch(
    project: Path, results: ExperimentResults, batch: Batch, directory: Path,
    gpu: dict[str, str], policy: DirectEefConfig, cpu_threads: int, lock_fds: tuple[int, ...],
) -> Worker:
    directory.mkdir(parents=True)
    cache = Path(os.environ.get("ROBOMETRICX_SIM_CACHE_DIR", Path(tempfile.gettempdir()) / "robometricx" / "DerivedDataCache")).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    configs = results.root / "configs"
    command = [
        sys.executable, "-u", str(project / "scripts/run_policy_evaluation.py"),
        "--policy-config", str(configs / "policy.json"),
        "--timeout-s", str(policy.timeout_s),
        "--task", batch.task, "--task-config", str(configs / batch.task / "default.json"),
        "--episodes", str(len(batch.seeds)), "--base-seed", str(batch.seeds.start),
        "--output-dir", str(directory), "--device", "cuda:0", "--viz", "kit", "--log-level", "INFO",
        (f"--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu={gpu['index']} "
         f"--/plugins/carb.tasking.plugin/threadCount={cpu_threads} "
         f"--/UJITSO/datastore/localCachePath={cache}"),
    ]
    for name in SIMULATION_PROFILES:
        command.extend([f"--{name}-config", str(configs / f"{name}.json")])
    if "evaluation_set" in results.manifest:
        command.extend(["--layouts", str(configs / batch.task / "layouts.json")])
    if results.manifest["max_steps"] is not None:
        command.extend(["--max-steps", str(results.manifest["max_steps"])])
    if results.manifest["record_camera_observations"]:
        command.append("--record-camera-observations")
    elif results.record:
        command.append("--record")
    environment = {
        **os.environ, "HEADLESS": "1", "CUDA_VISIBLE_DEVICES": gpu["uuid"],
        "PXR_WORK_THREAD_LIMIT": str(cpu_threads), "OMP_NUM_THREADS": str(cpu_threads),
        "OPENBLAS_NUM_THREADS": str(cpu_threads), API_KEY_ENV: policy.api_key.get_secret_value(),
    }
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env=environment, start_new_session=True, pass_fds=lock_fds,
        )
    print(f"GPU {gpu['index']} {batch.task} seeds {batch.seeds.start}–{batch.seeds[-1]} "
          f"{directory}/worker.log", flush=True)
    return Worker(batch, directory, process, time.monotonic())
