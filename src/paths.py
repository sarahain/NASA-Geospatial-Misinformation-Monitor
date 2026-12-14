"""Configurable project directories and safe file writes.

Every location can be redirected with an environment variable, so the same code
runs on a laptop, a Linux VM and an HPC cluster with project/scratch storage:

    MONITOR_DATA_DIR      data root                      (default <repo>/data)
    MONITOR_OUTPUT_DIR    experiment + benchmark outputs (default <repo>)
    MONITOR_SCRATCH_DIR   temporary per-job files        (default $SLURM_TMPDIR, $TMPDIR, /tmp)
    MONITOR_CACHE_DIR     API + model caches             (default <data>/cache)

Storage classes are kept apart: raw, processed, annotations (human labels),
evidence, manifests, exports (dashboard/public), scratch.
"""
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _dir(env, default):
    value = os.environ.get(env, "").strip()
    return Path(value).expanduser() if value else Path(default)


DATA = _dir("MONITOR_DATA_DIR", ROOT / "data")
OUTPUT = _dir("MONITOR_OUTPUT_DIR", ROOT)
CACHE = _dir("MONITOR_CACHE_DIR", DATA / "cache")
SCRATCH = _dir("MONITOR_SCRATCH_DIR", os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR")
               or tempfile.gettempdir())

RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ANNOTATIONS = DATA / "annotations"
EVALUATION = DATA / "evaluation"
EVIDENCE = DATA / "evidence"
MANIFESTS = DATA / "manifests"
EXPORTS = DATA / "exports"
EXPERIMENTS = OUTPUT / "experiments"
BENCHMARKS = OUTPUT / "benchmarks" / "results"
CONFIGS = ROOT / "configs"


def dumps_line(obj):
    """One JSON record on one physical line (escapes Unicode line separators)."""
    return (json.dumps(obj, ensure_ascii=False, default=str)
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085"))


def atomic_write_text(path, text):
    """Write via a temp file in the same directory + rename, so readers and
    concurrent jobs never see a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def atomic_write_json(path, obj, indent=2):
    return atomic_write_text(path, json.dumps(obj, indent=indent, default=str) + "\n")


def atomic_write_jsonl(path, rows):
    return atomic_write_text(path, "".join(dumps_line(r) + "\n" for r in rows))


def read_jsonl(path):
    """Read JSONL, ignoring blank lines and a truncated final line (a job
    killed mid-write)."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows
