"""Safe shared results files: several processes may work on one method at once
(disjoint molecule ids). Each write locks, re-reads, updates one key, and replaces
the file atomically, so neither another writer nor a reader (build_db) sees a
half-written or stale-overwritten file.

Values are stored compactly: coordinates (keys ending in _pos) at 1e-3 Å and other
floats at 4 decimals (energies in kcal/mol, heights in Å, timings in s)."""

import fcntl
import json
import os
from pathlib import Path


def compact(x, key=""):
    if isinstance(x, float):
        return round(x, 3 if key.endswith("_pos") else 4)
    if isinstance(x, list):
        return [compact(y, key) for y in x]
    if isinstance(x, dict):
        return {k: compact(v, k) for k, v in x.items()}
    return x


def update(path, key, value):
    path = Path(path)
    with open(f"{path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else {}
        data[key] = compact(value)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, separators=(",", ":")))
        tmp.replace(path)
