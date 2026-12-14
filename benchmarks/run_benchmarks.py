"""Performance benchmarks: CPU scaling, accelerator throughput, storage.

    python benchmarks/run_benchmarks.py                 # full suite from configs/benchmark.yaml
    python benchmarks/run_benchmarks.py --quick         # small sizes (smoke test)
    python benchmarks/run_benchmarks.py --only fusion   # fusion | distance | embedding | spacy | storage

Every number in the output was measured on the machine that ran this script;
devices that are not present (e.g. CUDA on a laptop) are recorded as
"not available", never estimated.

Workloads
    fusion     evidence fusion over synthetic benchmark claims, 1..N worker
               processes through ``parallel_runner``. Speedup is computed on the
               parallel compute stage; the serial merge is timed separately.
    distance   geodesic (WGS-84) vs vectorized haversine distance computation
    embedding  MiniLM sentence embeddings on real posts: cpu / mps / cuda
    spacy      spaCy NER on real posts, 1 vs several processes
    storage    CSV vs Parquet size and read time; size of each data directory

Outputs: benchmarks/results/benchmark_<label>.json, latest.json, *.csv, *.png
"""
import argparse
import json
import platform
import resource
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import device as dev  # noqa: E402
import evidence_adapters as ea  # noqa: E402
import parallel_runner  # noqa: E402
import paths  # noqa: E402
import synthetic_fixtures  # noqa: E402


def _rss_mb():
    """Peak resident memory of this process and its finished children (MB)."""
    scale = 1e6 if sys.platform == "darwin" else 1e3    # ru_maxrss: bytes on macOS, KB on Linux
    return round((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                  + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / scale, 1)


def bench_fusion(sizes, workers_list):
    import psutil
    rows = []
    for n in sizes:
        items = synthetic_fixtures.items(n)
        base = None
        for workers in workers_list:
            if workers > (dev.worker_count() or 1):
                rows.append({"records": n, "workers": workers, "status": "skipped: more workers than cores"})
                continue
            out_dir = Path(tempfile.mkdtemp(prefix="bench_fusion_", dir=paths.SCRATCH))
            psutil.cpu_percent(interval=None)
            t0 = time.perf_counter()
            stats = parallel_runner.run_parallel(synthetic_fixtures.fuse_synthetic, items, out_dir, workers=workers, n_partitions=workers)
            run_seconds = time.perf_counter() - t0
            agg = parallel_runner.aggregate(out_dir, out_dir / "merged.jsonl")
            seconds = time.perf_counter() - t0
            cpu = psutil.cpu_percent(interval=None)
            size_mb = (out_dir / "merged.jsonl").stat().st_size / 1e6
            shutil.rmtree(out_dir, ignore_errors=True)
            base = base or run_seconds
            rows.append({"records": n, "workers": workers, "status": "ok", "seconds": round(seconds, 3),
                         "compute_seconds": round(run_seconds, 3),
                         "aggregate_seconds": round(seconds - run_seconds, 3),
                         "records_per_second": round(n / seconds, 1),
                         "speedup_vs_1_worker": round(base / run_seconds, 2),
                         "parallel_efficiency": round(base / run_seconds / workers, 2),
                         "system_cpu_percent": cpu, "peak_rss_mb": _rss_mb(), "output_mb": round(size_mb, 2),
                         "written": agg["records"], "failed": stats["failed"],
                         "data": "SYNTHETIC_BENCHMARK fixtures"})
    return rows


def bench_distance(pairs, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    lat1, lat2 = rng.uniform(25, 48, pairs), rng.uniform(25, 48, pairs)
    lon1, lon2 = rng.uniform(-123, -70, pairs), rng.uniform(-123, -70, pairs)
    sample = min(pairs, 5000)
    t0 = time.perf_counter()
    for i in range(sample):
        ea.geodesic_km(lat1[i], lon1[i], lat2[i], lon2[i])
    geodesic_rate = sample / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    hav = 2 * 6371.0088 * np.arcsin(np.sqrt(a))
    haversine_rate = pairs / (time.perf_counter() - t0)
    geo = np.array([ea.geodesic_km(lat1[i], lon1[i], lat2[i], lon2[i]) for i in range(200)])
    return {"pairs": pairs, "geodesic_pairs_per_second": round(geodesic_rate),
            "vectorized_haversine_pairs_per_second": round(haversine_rate),
            "max_relative_difference": round(float(np.max(np.abs(hav[:200] - geo) / geo)), 5),
            "note": "geodesic timed on a 5,000-pair sample; haversine on all pairs"}


def _real_texts(n):
    import nlp_batch
    if not nlp_batch.DEFAULT_INPUT.exists():
        return None
    return [t for _, t in nlp_batch.read_posts(limit=n)]


def bench_embedding(n, batch_sizes):
    import nlp_batch
    texts = _real_texts(n)
    if texts is None:
        return [{"status": "skipped: no local post data"}]
    avail, rows, base = dev.available_devices(), [], None
    for device in ("cpu", "mps", "cuda"):
        if not avail.get(device):
            rows.append({"device": device, "status": "not available on this machine"})
            continue
        for bs in batch_sizes:
            try:
                runner = nlp_batch.Runner("minilm", device=device, batch_size=bs)
                runner.embed(texts[:bs])                              # warm-up (kernel compilation, caches)
                t0 = time.perf_counter()
                vectors = runner.embed(texts)
                seconds = time.perf_counter() - t0
            except Exception as exc:  # noqa: BLE001 - e.g. weights not cached and no internet
                rows.append({"device": device, "batch_size": bs, "status": f"failed: {exc!r}"[:160]})
                continue
            rate = len(texts) / seconds
            if device == "cpu" and base is None:
                base = rate
            rows.append({"device": device, "batch_size": bs, "status": "ok", "records": len(texts),
                         "model": nlp_batch.MODELS["minilm"]["name"], "dimensions": int(vectors.shape[1]),
                         "model_load_seconds": runner.load_seconds, "seconds": round(seconds, 3),
                         "records_per_second": round(rate, 1),
                         "speedup_vs_cpu": round(rate / base, 2) if base else None,
                         "accelerator_memory_mb": dev.gpu_memory_mb(device), "peak_rss_mb": _rss_mb(),
                         "data": "real posts (text not stored)"})
            del runner
    return rows


def bench_spacy(n, processes):
    import nlp_batch
    texts = _real_texts(n)
    if texts is None:
        return [{"status": "skipped: no local post data"}]
    rows, base = [], None
    for n_process in processes:
        runner = nlp_batch.Runner("spacy_sm", n_process=n_process, batch_size=64)
        t0 = time.perf_counter()
        runner.locations(texts)
        seconds = time.perf_counter() - t0
        base = base or seconds
        rows.append({"processes": n_process, "records": len(texts), "seconds": round(seconds, 3),
                     "records_per_second": round(len(texts) / seconds, 1),
                     "speedup_vs_1_process": round(base / seconds, 2), "model_load_seconds": runner.load_seconds,
                     "peak_rss_mb": _rss_mb()})
    return rows


def bench_storage():
    import pandas as pd
    out = {"directories_mb": {}}
    for name in ("raw", "processed", "evidence", "evaluation", "annotations", "cache"):
        d = paths.DATA / name
        if d.exists():
            out["directories_mb"][name] = round(sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e6, 1)
    src = paths.PROCESSED / "x_llm_annotated.csv"
    if src.exists():
        tmp = Path(tempfile.mkdtemp(prefix="bench_storage_", dir=paths.SCRATCH))
        t0 = time.perf_counter()
        df = pd.read_csv(src, dtype=str)
        csv_read = time.perf_counter() - t0
        pq = tmp / "annotated.parquet"
        df.to_parquet(pq, compression="zstd")
        t0 = time.perf_counter()
        pd.read_parquet(pq)
        out["csv_vs_parquet"] = {"table": "x_llm_annotated", "rows": len(df),
                                 "csv_mb": round(src.stat().st_size / 1e6, 2),
                                 "parquet_zstd_mb": round(pq.stat().st_size / 1e6, 2),
                                 "csv_read_seconds": round(csv_read, 3),
                                 "parquet_read_seconds": round(time.perf_counter() - t0, 3)}
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def write_figures(result, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    fusion = [r for r in result.get("fusion", []) if r.get("status") == "ok"]
    if fusion:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
        for n in sorted({r["records"] for r in fusion}):
            rows = sorted((r for r in fusion if r["records"] == n), key=lambda r: r["workers"])
            a1.plot([r["workers"] for r in rows], [r["records_per_second"] for r in rows], marker="o", label=f"{n:,}")
            a2.plot([r["workers"] for r in rows], [r["speedup_vs_1_worker"] for r in rows], marker="o", label=f"{n:,}")
        top = max(r["workers"] for r in fusion)
        a2.plot([1, top], [1, top], linestyle="--", color="grey", label="ideal")
        a1.set(xlabel="worker processes", ylabel="claims per second", title="Evidence fusion throughput")
        a2.set(xlabel="worker processes", ylabel="speedup vs 1 worker", title="Parallel scaling")
        a1.legend(title="claims", fontsize=7)
        a2.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "fusion_scaling.png", dpi=150)
        plt.close(fig)
        made.append("fusion_scaling.png")
    emb = [r for r in result.get("embedding", []) if r.get("status") == "ok"]
    if emb:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        labels = [f"{r['device']}\nbatch {r['batch_size']}" for r in emb]
        ax.bar(labels, [r["records_per_second"] for r in emb], color="#546e7a")
        ax.set(ylabel="posts per second", title="MiniLM embedding throughput (measured)")
        fig.tight_layout()
        fig.savefig(out_dir / "embedding_throughput.png", dpi=150)
        plt.close(fig)
        made.append("embedding_throughput.png")
    return made


def _csv(rows, path):
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    paths.atomic_write_text(path, "\n".join([",".join(fields)] + [
        ",".join(str(r.get(f, "")) for f in fields) for r in rows]) + "\n")


def main(argv=None):
    cfg = yaml.safe_load((paths.CONFIGS / "benchmark.yaml").read_text())
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["fusion", "distance", "embedding", "spacy", "storage"])
    ap.add_argument("--sizes", type=int, nargs="+", default=cfg["fusion_sizes"])
    ap.add_argument("--workers", type=int, nargs="+", default=cfg["fusion_workers"])
    ap.add_argument("--nlp-records", type=int, default=cfg["nlp_records"])
    ap.add_argument("--label", default=f"{platform.system().lower()}-{platform.machine()}")
    ap.add_argument("--out-dir", default=str(paths.BENCHMARKS))
    a = ap.parse_args(argv)
    if a.quick:
        a.sizes, a.workers, a.nlp_records = [500], [1, 2], 64
    want = lambda name: a.only in (None, name)  # noqa: E731
    result = {"label": a.label, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "hardware": dev.hardware_summary(), "quick": a.quick,
              "note": "All values measured on this machine. Unavailable devices are listed, not estimated."}
    t0 = time.perf_counter()
    if want("fusion"):
        result["fusion"] = bench_fusion(a.sizes, a.workers)
    if want("distance"):
        result["distance"] = bench_distance(1000 if a.quick else cfg["distance_pairs"], cfg["seed"])
    if want("embedding"):
        result["embedding"] = bench_embedding(a.nlp_records, [32] if a.quick else cfg["embedding_batch_sizes"])
    if want("spacy"):
        result["spacy"] = bench_spacy(a.nlp_records, [1] if a.quick else cfg["spacy_processes"])
    if want("storage"):
        result["storage"] = bench_storage()
    result["total_seconds"] = round(time.perf_counter() - t0, 1)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result["figures"] = write_figures(result, out_dir)
    paths.atomic_write_json(out_dir / f"benchmark_{a.label}.json", result)
    if not a.only and not a.quick:
        paths.atomic_write_json(out_dir / "latest.json", result)
    for key in ("fusion", "embedding", "spacy"):
        if key in result:
            _csv(result[key], out_dir / f"{key}_{a.label}.csv")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
