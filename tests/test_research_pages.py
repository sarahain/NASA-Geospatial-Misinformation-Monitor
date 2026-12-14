"""Research dashboard pages render from pipeline output files (synthetic fixtures, no network)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import evidence_fusion as ef  # noqa: E402
import evidence_graph  # noqa: E402
import paths  # noqa: E402
import privacy  # noqa: E402
import scientific_eval as se  # noqa: E402
import synthetic_fixtures as fx  # noqa: E402


@pytest.fixture
def research_app(tmp_path, monkeypatch):
    processed, evald = tmp_path / "data" / "processed", tmp_path / "data" / "evaluation"
    processed.mkdir(parents=True)
    evald.mkdir(parents=True)
    cfg = ef.load_config()
    claims, live = [], {}
    for i in range(40):
        rec, records = fx.synthetic_claim(i)
        claims.append(rec)
        live[rec["claim_id"]] = {"records": [r.to_dict() for r in records]}
    rows = [ef.fuse(c, [ef.ea.record_from_dict(d) for d in live[c["claim_id"]]["records"]], cfg) for c in claims]
    paths.atomic_write_jsonl(processed / "fusion_verdicts.jsonl", rows)
    (evald / "fusion_summary.json").write_text(json.dumps(ef.summarize(rows, cfg)))
    g = evidence_graph.build(rows)
    evidence_graph.save(g, processed / "evidence_graph.json")
    (evald / "evidence_graph_summary.json").write_text(json.dumps(evidence_graph.summarize(g)))
    (tmp_path / "data" / "exports").mkdir()
    (tmp_path / "data" / "exports" / "events_public.geojson").write_text(json.dumps(privacy.public_events_geojson(g)))
    stores = {"det_store": {}, "floodnet": {}, "units": {}, "live": live}
    posts = {c["claim_id"]: {"llm_stance": "asserts_event", "llm_misinfo_risk": "low"} for c in claims}
    preds, scores = se.run_experiments(claims, stores, cfg, posts)
    (evald / "experiment_results.json").write_text(json.dumps({
        "human_labels": se.agreement([]), "experiments": se.experiment_report(preds, scores, {}),
        "supported_threshold_sensitivity": se.threshold_sensitivity(claims, stores, cfg)}))
    (evald / "control_results.json").write_text(json.dumps({
        "design": "fixture", "by_category": {"flood": {"true": 30, "wrong_place": 4, "wrong_time": 2, "n": 50}}}))
    (evald / "splits.json").write_text(json.dumps({
        "seed": 0, "event_holdout": {"train": ["a"], "test": ["b"], "leakage": {"overlapping_ids": 0}}}))
    (evald / "ner_model_comparison.csv").write_text("model,exact_pct\nspacy_sm,52.0\n")
    (evald / "dataset_quality.json").write_text(json.dumps({"annotated_posts": {
        "n": 40, "reposts": 0, "empty_text": 0, "duplicate_ids": 0, "exact": {"redundant_posts": 3},
        "near": {"redundant_posts": 5}, "hazard_types": {"wildfire": 20, "flood": 20}}}))
    (evald / "api_status.json").write_text(json.dumps({
        "checked_at": "fixture", "evidence_sources": [{"source": "s", "state": "connected"}],
        "other_services": [{"service": "x", "state": "blocked"}]}))
    pd.DataFrame([{"post_id": c["claim_id"], "text": c["original_claim"]} for c in claims]).to_csv(
        processed / "x_llm_annotated.csv", index=False)

    import dashboard.data as dd
    monkeypatch.setattr(dd, "DATA", tmp_path / "data")
    monkeypatch.setattr(dd, "PROCESSED", processed)
    monkeypatch.setattr(dd, "EVAL", evald)
    monkeypatch.setenv("FIRMS_MAP_KEY", "")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    return at, rows


def _open(at, page):
    at.switch_page(page).run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def test_fusion_page_shows_counts_from_the_output_file(research_app):
    at, rows = research_app
    _open(at, "views/fusion.py")
    labels = {m.label: m.value for m in at.metric}
    for verdict in ("SUPPORTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"):
        assert labels[verdict.replace("_", " ").title()] == str(sum(r["verdict"] == verdict for r in rows))
    assert "Heuristic evidence score" in labels                    # a claim detail is rendered
    assert any("not probabilities" in c.value for c in at.caption)
    assert any("SYNTHETIC" in m.value for m in at.markdown)        # post text joined locally, not stored in output


def test_graph_page_renders_event_network_and_trace(research_app):
    at, rows = research_app
    _open(at, "views/graph.py")
    labels = {m.label: m.value for m in at.metric}
    assert labels["Claims"] == "40" and int(labels["Events"]) >= 1
    assert at.selectbox(key="graph_event").value.startswith("event:")
    assert at.json                                                 # claim trace


def test_evaluation_page_states_that_accuracy_is_not_reported(research_app):
    at, _ = research_app
    _open(at, "views/research_eval.py")
    assert any("No accuracy, precision or recall is reported" in w.value for w in at.warning)
    labels = {m.label: m.value for m in at.metric}
    assert labels["Exact duplicates"] == "3" and labels["Semantic duplicates"] == "not run"


def test_hpc_page_loads_benchmark_files(research_app):
    at, _ = research_app
    _open(at, "views/hpc.py")
    assert at.title[0].value == "HPC benchmarks and experiment runs"
