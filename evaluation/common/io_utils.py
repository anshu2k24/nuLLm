"""Reading and writing observation rows (JSONL) and small JSON/hash helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, List, Union

from ..schema import Observation

PathLike = Union[str, Path]


def append_observations(path: PathLike, rows: Iterable[Observation]) -> int:
    """Validate and append rows to a JSONL file. Returns number written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            r.validate()
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_observations(path: PathLike) -> List[Observation]:
    path = Path(path)
    if not path.exists():
        return []
    out: List[Observation] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(Observation.from_dict(json.loads(line)))
            except Exception as e:
                raise ValueError(f"{path}:{line_no}: bad observation row: {e}")
    return out


def read_json(path: PathLike):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: PathLike, obj, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=str)


def sha256_file(path: PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()