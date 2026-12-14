"""Offline end-to-end smoke test: no network, no API keys, no research data.

Runs every stage on synthetic fixtures in a temporary directory:

    environment -> duplicate detection -> parallel evidence fusion (with an
    interrupted-run resume) -> aggregation -> event clustering + evidence
    graph -> evaluation metrics -> public export -> experiment record

    python src/smoke_test.py [--records 200] [--workers 2] [--device auto]

Exit code 0 means every stage produced the expected output. Use it as the
first job on a new machine or cluster.
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dedup  # noqa: E402
import device as dev  # noqa: E402
import evidence_fusion as ef  # noqa: E402
import evidence_graph  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import parallel_runner  # noqa: E402
import paths  # noqa: E402
import privacy  # noqa: E402
import scientific_eval  # noqa: E402
import synthetic_fixtures as fx  # noqa: E402


def run(records=200, workers=2, device=None, keep=False):
    work = Path(tempfile.mkdtemp(prefix="monitor_smoke_", dir=paths.SCRATCH))
    stages, t0 = [], time.perf_counter()

    def stage(name, ok, detail):
        stages.append({"stage": name, "ok": bool(ok), "detail": detail})

    try:
        stage("device", True, {"selected": dev.resolve_device(device), **dev.available_devices()})

        items = fx.items(records)
        texts = [fx.synthetic_claim(i["seed"])[0]["original_claim"] for i in items] + ["SYNTHETIC: duplicate"] * 3
        stats, _ = dedup.analyze([str(i) for i in range(len(texts))], texts)
        stage("dedup", stats["exact"]["redundant_posts"] >= 2, stats["exact"])

        parts = work / "parts"
        first = parallel_runner.run_parallel(fx.fuse_synthetic, items[: records // 2], parts, workers=1,
                                             n_partitions=workers)
        second = parallel_runner.run_parallel(fx.fuse_synthetic, items, parts, workers=workers, n_partitions=workers)
        resumed = second["skipped_done"] == first["written"] and second["failed"] == 0
        stage("parallel_fusion_with_resume", resumed, {"first_pass": first["written"], "skipped_on_resume":
                                                        second["skipped_done"], "second_pass": second["written"]})

        merged = work / "fusion.jsonl"
        agg = parallel_runner.aggregate(parts, merged)
        rows = paths.read_jsonl(merged)
        stage("aggregate", agg["records"] == records and agg["duplicates_dropped"] == 0, agg)
        stage("verdicts", {r["verdict"] for r in rows} <= set(ef.VERDICTS),
              ef.summarize(rows, ef.load_config())["verdicts"])

        graph = evidence_graph.build(rows)
        summary = evidence_graph.summarize(graph)
        traced = evidence_graph.trace(graph, rows[0]["claim_id"])
        stage("evidence_graph", summary["events"] > 0 and traced is not None,
              {"nodes": summary["nodes"], "events": summary["events"]})

        gold = {r["claim_id"]: r["verdict"] for r in rows[::2]}
        metrics = scientific_eval.evaluate(gold, {r["claim_id"]: r["verdict"] for r in rows})
        stage("evaluation_metrics", metrics["accuracy"] == 1.0, {"n": metrics["n"], "accuracy": metrics["accuracy"]})

        events = evidence_graph.cluster_events(rows)
        split = scientific_eval.event_holdout(sorted(events), events)
        leak = scientific_eval.leakage(split, events)
        stage("event_holdout_no_leakage", leak["shared_events"] == 0 and leak["overlapping_ids"] == 0, leak)

        geo = privacy.public_events_geojson(graph)
        text = json.dumps(geo)
        stage("public_export", "bench-" not in text and "claim_id" not in text, {"features": len(geo["features"])})

        with tracking.track("smoke_test", config={"records": records, "workers": workers}, seed=0,
                            runs_dir=work / "runs") as rec:
            rec["results"] = {"stages": len(stages)}
        stage("experiment_tracking", len(tracking.list_runs(work / "runs")) == 1, {"run_id": rec["run_id"]})
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
    return {"ok": all(s["ok"] for s in stages), "seconds": round(time.perf_counter() - t0, 2),
            "data": fx.ORIGIN, "stages": stages}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None, choices=dev.CHOICES)
    a = ap.parse_args(argv)
    result = run(a.records, a.workers, a.device)
    for s in result["stages"]:
        print(f"[{'PASS' if s['ok'] else 'FAIL'}] {s['stage']}: {json.dumps(s['detail'], default=str)[:200]}")
    print(f"SMOKE TEST {'PASSED' if result['ok'] else 'FAILED'} in {result['seconds']} s")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
