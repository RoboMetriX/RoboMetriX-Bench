"""Publish reports as complete files for concurrent readers and restart."""

import json
from pathlib import Path
from uuid import uuid4


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
