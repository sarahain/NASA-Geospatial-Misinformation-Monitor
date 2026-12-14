"""Partitioned, restartable batch execution for CPU workloads.

Records are split into deterministic partitions (by a stable hash of a key such
as event id, region or date, so related records stay together). Every partition
writes only its own ``part-NNNN.jsonl``, so local worker processes and Slurm
array tasks never write the same file.

Guarantees:
    * resume      - records already present in a partition file are skipped
    * recovery    - a truncated final line (job killed mid-write) is dropped
    * failures    - a record that raises is logged to ``part-NNNN.failed.jsonl``
                    and retried on the next run; it never stops the partition
    * aggregation - partitions are merged with duplicate ids removed and the
                    result is written atomically

    run_parallel(fn, records, out_dir, id_key="claim_id", workers=4, n_partitions=8)
    aggregate(out_dir, "merged.jsonl", id_key="claim_id")

``fn`` must be a module-level function (it is pickled for worker processes).
"""
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import paths


def stable_hash(value):
    return int(hashlib.sha1(str(value).encode()).hexdigest()[:12], 16)


def partition(records, n_partitions, key="claim_id"):
    """Deterministic partitions: the same record always lands in the same
    partition regardless of input order or machine."""
    parts = [[] for _ in range(max(1, n_partitions))]
    for rec in records:
        k = key(rec) if callable(key) else rec.get(key)
        parts[stable_hash(k) % len(parts)].append(rec)
    return parts


def part_path(out_dir, index):
    return Path(out_dir) / f"part-{index:04d}.jsonl"


def _repair(path):
    """Drop a truncated trailing line left by an interrupted write."""
    path = Path(path)
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        with open(path, "wb") as fh:
            fh.write(data[:cut])


def done_ids(path, id_key):
    return {str(r[id_key]) for r in paths.read_jsonl(path) if id_key in r}


def run_partition(fn, records, out_path, id_key="claim_id", batch_size=64, fn_kwargs=None):
    """Process one partition. Returns counts; safe to call again after a crash."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _repair(out_path)
    done = done_ids(out_path, id_key)
    todo = [r for r in records if str(r.get(id_key)) not in done]
    failed_path = out_path.with_suffix(".failed.jsonl")
    failures, written, t0 = [], 0, time.perf_counter()
    with open(out_path, "a", encoding="utf-8") as out:
        for i, rec in enumerate(todo, 1):
            try:
                result = fn(rec, **(fn_kwargs or {}))
            except Exception as exc:  # noqa: BLE001 - one bad record must not stop the partition
                failures.append({id_key: rec.get(id_key), "error": repr(exc)[:300]})
                continue
            if result is None:
                continue
            result.setdefault(id_key, rec.get(id_key))
            out.write(paths.dumps_line(result) + "\n")
            written += 1
            if i % batch_size == 0:
                out.flush()
                os.fsync(out.fileno())
        out.flush()
        os.fsync(out.fileno())
    if failures:
        paths.atomic_write_jsonl(failed_path, failures)
    elif failed_path.exists():
        failed_path.unlink()
    return {"partition": out_path.name, "records": len(records), "skipped_done": len(records) - len(todo),
            "written": written, "failed": len(failures), "seconds": round(time.perf_counter() - t0, 3)}


def _worker(args):
    fn, records, out_path, id_key, batch_size, fn_kwargs = args
    return run_partition(fn, records, out_path, id_key, batch_size, fn_kwargs)


def run_parallel(fn, records, out_dir, id_key="claim_id", workers=1, n_partitions=None, partition_key=None,
                 batch_size=64, only_partition=None, fn_kwargs=None):
    """Run ``fn`` over ``records``. ``only_partition`` processes a single
    partition index (one Slurm array task); otherwise ``workers`` local
    processes share the partitions."""
    n_partitions = n_partitions or max(1, workers)
    parts = partition(records, n_partitions, partition_key or id_key)
    indices = [only_partition] if only_partition is not None else range(n_partitions)
    jobs = [(fn, parts[i], part_path(out_dir, i), id_key, batch_size, fn_kwargs) for i in indices]
    t0 = time.perf_counter()
    if workers <= 1 or len(jobs) == 1:
        stats = [_worker(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            stats = pool.map(_worker, jobs)
    return {"partitions": stats, "workers": workers, "n_partitions": n_partitions,
            "written": sum(s["written"] for s in stats), "failed": sum(s["failed"] for s in stats),
            "skipped_done": sum(s["skipped_done"] for s in stats),
            "seconds": round(time.perf_counter() - t0, 3)}


def aggregate(out_dir, final_path, id_key="claim_id"):
    """Merge partition files into one JSONL (first occurrence of an id wins).
    Streams line by line, so memory stays flat however large the output is."""
    import tempfile
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    seen, duplicates = set(), 0
    fd, tmp = tempfile.mkstemp(dir=final_path.parent, prefix=f".{final_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            for p in sorted(Path(out_dir).glob("part-*.jsonl")):
                if p.name.endswith(".failed.jsonl"):
                    continue
                with open(p, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            rid = str(json.loads(line).get(id_key))
                        except ValueError:
                            continue
                        if rid in seen:
                            duplicates += 1
                            continue
                        seen.add(rid)
                        out.write(line if line.endswith("\n") else line + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, final_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    failed = sum(len(paths.read_jsonl(p)) for p in Path(out_dir).glob("part-*.failed.jsonl"))
    return {"records": len(seen), "duplicates_dropped": duplicates, "failed_pending": failed,
            "output": str(final_path)}


def load_json_config(path):
    return json.loads(Path(path).read_text())
