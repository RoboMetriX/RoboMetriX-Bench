"""Select physical GPUs and stop isolated simulator processes."""

import csv
import os
import signal
import subprocess
import time
from contextlib import suppress


def select_gpus(selection: str) -> list[dict[str, str]]:
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True,
    )
    available = {
        index.strip(): {"index": index.strip(), "uuid": uuid.strip(), "name": name.strip()}
        for index, uuid, name in csv.reader(inventory.splitlines())
    }
    indices = list(available) if selection == "all" else selection.split(",")
    if not indices or len(set(indices)) != len(indices) or any(i not in available for i in indices):
        raise ValueError(f"--gpus must be 'all' or distinct nvidia-smi indices from {list(available)}")
    return [available[i] for i in indices]


def stop_workers(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGINT)
    deadline = time.monotonic() + 15
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
