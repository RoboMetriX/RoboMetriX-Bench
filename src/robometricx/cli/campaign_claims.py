"""Atomic shared-filesystem claims with process identity and local crash recovery."""

import json
import os
import signal
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self
from uuid import uuid4

from robometricx.runtime.result_files import write_json


def process_start(pid: int) -> str:
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return "" if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return ""


@dataclass(frozen=True)
class Owner:
    node: str
    pid: int
    started: str

    @classmethod
    def current(cls, node: str) -> Self:
        return cls(node, os.getpid(), process_start(os.getpid()))


@dataclass(frozen=True)
class Claim:
    path: Path
    record: dict

    @classmethod
    def acquire(cls, path: Path, owner: Owner, data: dict) -> Self | None:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"node": owner.node, "pid": owner.pid, "started": owner.started,
                  "token": uuid4().hex, **data}
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as stream:
            json.dump(record, stream)
            temporary = Path(stream.name)
        try:
            os.link(temporary, path)
        except FileExistsError:
            return None
        finally:
            temporary.unlink()
        return cls(path, record)

    def release(self) -> None:
        if self.path.exists():
            current = json.loads(self.path.read_text())
            if current["token"] == self.record["token"]:
                self.path.unlink()

    @classmethod
    @contextmanager
    def hold(cls, path: Path, owner: Owner) -> Iterator[None]:
        while (claim := cls.acquire(path, owner, {})) is None:
            time.sleep(0.2)
        try:
            yield
        finally:
            claim.release()

    def record_completion(self, directory: Path, result: Path) -> None:
        write_json(directory / self.path.name, {**self.record, "completed": str(result)})


@dataclass(frozen=True)
class LocalProcess:
    pid: int
    started: str
    role: str
    directory: Path
    gpus: tuple[str, ...]


def local_processes() -> list[LocalProcess]:
    processes = []
    scripts = {"run_direct_eef_experiment.py": "launcher", "run_policy_evaluation.py": "worker"}
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        try:
            args = (directory / "cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
            roles = [scripts[Path(arg).name] for arg in args[:3] if Path(arg).name in scripts]
            if roles and "--output-dir" in args:
                output = Path(args[args.index("--output-dir") + 1])
                if not output.is_absolute():
                    output = (directory / "cwd").resolve() / output
                gpus = tuple(args[args.index("--gpus") + 1].split(",")) if "--gpus" in args else ()
                pid = int(directory.name)
                processes.append(LocalProcess(pid, process_start(pid), roles[0], output.resolve(), gpus))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return processes


def recover_local_claims(root: Path, node: str) -> None:
    stale = []
    for path in root.glob("**/*.json"):
        try:
            record = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        if ("completed" not in record and record["node"] == node
                and process_start(record["pid"]) != record["started"]):
            stale.append(Claim(path, record))
    attempts = {Path(claim.record["attempt"]) for claim in stale if "attempt" in claim.record}
    workers = [process for process in local_processes()
               if process.role == "worker" and process.directory in attempts]
    for process in workers:
        try:
            if os.getpgid(process.pid) != process.pid:
                raise RuntimeError(f"cannot recover worker outside its own process group: {process.pid}")
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    deadline = time.monotonic() + 15
    while any(process_start(p.pid) == p.started for p in workers) and time.monotonic() < deadline:
        time.sleep(0.2)
    for process in workers:
        if process_start(process.pid) == process.started:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 15
    while any(process_start(p.pid) == p.started for p in workers):
        if time.monotonic() >= deadline:
            raise RuntimeError("orphan workers are still alive; their claims were retained")
        time.sleep(0.1)
    for claim in stale:
        claim.release()
