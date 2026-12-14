"""Lightweight local experiment tracking (no server, no extra dependency).

Each run writes one JSON file under ``experiments/runs/`` recording what is
needed to reproduce it: git commit, configuration + hash, dataset version
(file hashes), random seed, hardware, wall time, results and limitations.

    with track("fusion", config=cfg, datasets=[path], seed=0) as run:
        run["results"] = {...}
        run["limitations"] = ["no human labels"]
"""
import hashlib
import json
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import device
import paths

RUNS = paths.EXPERIMENTS / "runs"


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True,
                             timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=paths.ROOT, capture_output=True,
                                    text=True, timeout=10).stdout.strip())
        return {"commit": sha or None, "dirty": dirty}
    except Exception:  # noqa: BLE001 - not a git checkout (e.g. copied to scratch)
        return {"commit": None, "dirty": None}


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:12]


def dataset_version(paths_):
    out = {}
    for p in paths_ or []:
        p = Path(p)
        if p.exists() and p.is_file():
            out[p.name] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
        else:
            out[p.name] = {"missing": True}
    return out


@contextmanager
def track(name, config=None, datasets=None, seed=None, model=None, split=None, runs_dir=None):
    started = datetime.now(timezone.utc)
    run = {"experiment": name, "run_id": f"{name}-{started.strftime('%Y%m%dT%H%M%SZ')}",
           "started_at": started.isoformat(timespec="seconds"), "git": git_commit(),
           "config": config or {}, "config_hash": config_hash(config or {}), "seed": seed, "model": model,
           "evaluation_split": split, "datasets": dataset_version(datasets),
           "hardware": device.hardware_summary(), "results": {}, "limitations": [], "status": "running"}
    t0 = time.perf_counter()
    try:
        yield run
        run["status"] = "completed"
    except BaseException as exc:
        run["status"] = "failed"
        run["error"] = repr(exc)[:300]
        raise
    finally:
        run["wall_seconds"] = round(time.perf_counter() - t0, 3)
        paths.atomic_write_json(Path(runs_dir or RUNS) / f"{run['run_id']}.json", run)


def list_runs(runs_dir=None):
    d = Path(runs_dir or RUNS)
    out = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            out.append(json.loads(p.read_text()))
        except ValueError:
            continue
    return out
