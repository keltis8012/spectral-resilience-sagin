# -*- coding: utf-8 -*-
"""utils.py -- shared helpers: IO, hashing, environment record, parallelism."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------- console
def log(msg: str = "") -> None:
    """Flush-print so that piped logs stay live."""
    print(msg, flush=True)


def banner(title: str) -> None:
    log("=" * 78)
    log(title)
    log("=" * 78)


# ----------------------------------------------------------------------- IO
def ensure_dirs(*paths) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def json_dump(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline=chr(10)) as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, cls=NpEncoder)
        fh.write(chr(10))


def json_load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path, header, rows) -> None:
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(header))
        for r in rows:
            w.writerow(list(r))


def read_csv(path):
    import csv
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ numeric
def r6(x) -> float:
    """Round to 6 decimals (the storage format used in every CSV)."""
    return float(f"{float(x):.6f}")


def r4(x) -> float:
    return float(f"{float(x):.4f}")


# -------------------------------------------------------------- environment
def env_info() -> dict:
    import matplotlib
    import networkx
    import scipy
    import sgp4

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "networkx": networkx.__version__,
        "sgp4": getattr(sgp4, "__version__", "unknown"),
        "matplotlib": matplotlib.__version__,
        "cpu_logical": os.cpu_count(),
        "nproc_used": None,
    }
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        info["git_commit"] = None
    return info


class Timer:
    """Wall-clock timer usable as a context manager."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        return False

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.t0


# ------------------------------------------------------------- parallelism
def run_parallel(func, items, nproc=None, chunksize: int = 1):
    """Map a module-level callable over items with a process pool.

    Falls back to a serial loop when nproc <= 1 or the pool cannot start.
    """
    from concurrent.futures import ProcessPoolExecutor

    import config
    nproc = config.NPROC if nproc is None else nproc
    items = list(items)
    if nproc <= 1 or len(items) <= 1:
        return [func(x) for x in items]
    nproc = min(nproc, len(items))
    try:
        with ProcessPoolExecutor(max_workers=nproc) as ex:
            return list(ex.map(func, items, chunksize=chunksize))
    except Exception as exc:                              # pragma: no cover
        log(f"[warn] process pool failed ({exc}); running serially")
        return [func(x) for x in items]
