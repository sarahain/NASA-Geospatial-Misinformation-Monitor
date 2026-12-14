"""Dataset audit (Weeks 9-10): verified record counts by provenance.

Every number is counted from the files on disk at run time. Records are kept
in separate provenance classes and never added together across classes:

    LIVE_API          posts returned by the official X API v2 (this project's collection)
    PUBLIC_DATASET    HumAID crisis tweets (Alam, Ofli & Imran, 2021)
    SYNTHETIC         claims written by the project for tests and early prototypes
    ID_ONLY           references that hold an id but no text
    HUMAN_ANNOTATED   records carrying a label assigned by a person

    python src/dataset_audit.py     # data/evaluation/dataset_audit.json + .csv + charts

A file that is missing (for example on a clean checkout without the private
data) is reported as missing; its counts are not guessed.
"""
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dedup  # noqa: E402
import evidence_fusion as ef  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import paths  # noqa: E402

AUDIT_JSON = paths.EVALUATION / "dataset_audit.json"
AUDIT_CSV = paths.EVALUATION / "dataset_audit.csv"
FIGURES = paths.OUTPUT / "results" / "week9_10"
RAW_FILES = ("x_raw_candidates.csv", "x_raw_candidates_gap.csv", "x_raw_candidates_intl.csv",
             "x_raw_candidates_recent.csv")


def _rows(path):
    path = Path(path)
    if not path.exists():
        return None
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))


def _has(v):
    return v is not None and str(v).strip().lower() not in ("", "nan", "none", "null")


def _text_stats(rows, id_col, text_col):
    ids = [str(r.get(id_col) or "") for r in rows]
    hashes = Counter(dedup.text_hash(r.get(text_col)) for r in rows if _has(r.get(text_col)))
    with_text = sum(_has(r.get(text_col)) for r in rows)
    return {"records": len(rows), "unique_ids": len(set(ids)), "duplicate_ids": len(ids) - len(set(ids)),
            "with_text": with_text, "unique_texts": len(hashes),
            "exact_duplicate_texts": with_text - len(hashes)}


def audit(processed=None, data=None):
    processed, data = Path(processed or paths.PROCESSED), Path(data or paths.DATA)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": tracking.git_commit(),
           "missing_files": [], "corpora": {}}

    def need(path):
        rows = _rows(path)
        if rows is None:
            out["missing_files"].append(str(Path(path).relative_to(data)) if str(path).startswith(str(data))
                                        else str(path))
        return rows

    # ---- X API collection (LIVE_API)
    raw, per_file = [], {}
    for f in RAW_FILES:
        rows = need(processed / f)
        if rows is not None:
            per_file[f] = len(rows)
            raw += rows
    if raw:
        s = _text_stats(raw, "post_id", "text")
        dates = sorted(str(r.get("created_at"))[:10] for r in raw if _has(r.get("created_at")))
        out["corpora"]["x_raw_candidates"] = {
            "provenance": "LIVE_API", "source": "X API v2 search (4 collection passes)", **s, "per_file": per_file,
            "origin_field": dict(Counter(r.get("data_origin") for r in raw)),
            "date_range": [dates[0], dates[-1]] if dates else None,
            "relevance_labels": dict(Counter(r.get("relevance_label") for r in raw))}

    ann = need(processed / "x_llm_annotated.csv")
    if ann is not None:
        s = _text_stats(ann, "post_id", "text")
        hazard = [r for r in ann if str(r.get("llm_is_hazard_claim")).strip().lower() in ("true", "1", "yes")]
        out["corpora"]["x_annotated"] = {
            "provenance": "LIVE_API", "source": "relevance-filtered X posts with machine (local LLM) annotation", **s,
            "label_method": "machine (local LLM); not human-reviewed",
            "llm_hazard_claims": len(hazard),
            "hazard_types": dict(Counter(r.get("llm_hazard_type") or "none" for r in ann).most_common()),
            "with_location_text": sum(_has(r.get("llm_location")) for r in ann),
            "missing_location_text": sum(not _has(r.get("llm_location")) for r in ann),
            "with_timestamp": sum(_has(r.get("created_at")) for r in ann),
            "with_api_coordinates": sum(_has(r.get("geo_coordinates")) for r in ann)}

    ids = need(data / "x_collected_post_ids.csv")
    if ids is not None:
        out["corpora"]["x_post_ids_tracked_in_git"] = {
            "provenance": "ID_ONLY", "source": "post ids of the annotated X corpus (shareable; no text)",
            "records": len(ids), "unique_ids": len({r.get("post_id") for r in ids})}

    # ---- public research dataset
    hum = need(processed / "humaid_claims.csv")
    if hum is not None:
        s = _text_stats(hum, "claim_id", "original_text")
        out["corpora"]["humaid"] = {
            "provenance": "PUBLIC_DATASET", "source": "HumAID (Alam, Ofli & Imran, 2021), events_set1", **s,
            "label_method": "dataset annotations (event and humanitarian category); no veracity labels",
            "events": dict(Counter(r.get("event") for r in hum).most_common()),
            "restriction": "tweet text may not be redistributed; ids only"}

    w3 = need(data / "week3_location_test.csv")
    if w3 is not None:
        out["corpora"]["week3_location_test"] = {
            "provenance": "PUBLIC_DATASET + HUMAN_ANNOTATED",
            "source": "100 HumAID tweets with place labels written by the project annotator",
            "records": len(w3), "tracked_form": "ID_ONLY (tweet ids + labels; text rehydrated locally)",
            "with_expected_location": sum(_has(r.get("expected_location")) for r in w3),
            "categories": dict(Counter(r.get("category") for r in w3)),
            "label_method": "human (single project annotator; not double-annotated)"}

    refs = need(processed / "wildfire_tweet_refs.csv")
    if refs is not None:
        out["corpora"]["wildfire_tweet_refs"] = {
            "provenance": "ID_ONLY", "source": "curated wildfire tweet references (spreadsheet import)",
            "records": len(refs),
            "needs_api_hydration": sum(str(r.get("needs_api_hydration")).lower() == "true" for r in refs),
            "label_reliability": dict(Counter(r.get("label_reliability") for r in refs))}

    # ---- synthetic
    synthetic = {}
    for name, path, col in (("wildfire_claims.csv (Week 2 prototype)", data / "wildfire_claims.csv", "text"),
                            ("week3_location_test_synthetic.csv", data / "week3_location_test_synthetic.csv", None),
                            ("tests/fixtures/synthetic_posts.csv", paths.ROOT / "tests" / "fixtures" /
                             "synthetic_posts.csv", "text")):
        rows = need(path)
        if rows is not None:
            synthetic[name] = len(rows)
    out["corpora"]["synthetic"] = {"provenance": "SYNTHETIC", "files": synthetic, "records": sum(synthetic.values()),
                                   "note": "authored by the project; never counted as real posts or used as evidence"}

    # ---- verification funnel on the X claims
    claims = ef.load_claims(processed) if (processed / "claim_verification.jsonl").exists() else None
    if claims is None:
        out["missing_files"].append("processed/claim_verification.jsonl")
    else:
        fused = {str(r["claim_id"]): r for r in paths.read_jsonl(processed / "fusion_verdicts.jsonl")}
        checkable = [r for r in claims if r.get("claim_relevance") == "verifiable_claim"]
        located = [r for r in checkable if _has(r.get("latitude"))]
        dated = [r for r in checkable if _has(r.get("event_date"))]
        both = [r for r in located if _has(r.get("event_date"))]
        fire = [r for r in checkable if r.get("category") == "wildfire"]
        fire_ok = [r for r in fire if "ok" in ((r.get("evidence") or {}).get("viirs_status"),
                                                (r.get("evidence") or {}).get("modis_status"))]
        fire_match = [r for r in fire_ok if ((r.get("evidence") or {}).get("viirs_detections_matched") or 0)
                      or ((r.get("evidence") or {}).get("modis_detections_matched") or 0)]
        with_obs = [r for r in both if (fused.get(str(r["claim_id"]), {}).get("n_records") or 0) > 0]
        texts = Counter(dedup.text_hash(r.get("original_claim")) for r in with_obs)
        out["verification_funnel"] = {
            "claims_processed": len(claims),
            "checkable_claims": len(checkable),
            "not_checkable": len(claims) - len(checkable),
            "categories_checkable": dict(Counter(r.get("category") or "none" for r in checkable).most_common()),
            "geocoded": len(located), "geocoded_ambiguous": sum(r.get("ambiguity_status") == "ambiguous" for r in located),
            "missing_coordinates": len(checkable) - len(located),
            "with_valid_event_date": len(dated),
            "date_from_text": sum(r.get("date_method") != "publication_date" for r in dated),
            "date_from_posting_time": sum(r.get("date_method") == "publication_date" for r in dated),
            "with_place_and_date": len(both),
            "wildfire_claims": len(fire),
            "wildfire_with_firms_data_returned": len(fire_ok),
            "wildfire_with_matching_detection_25km_48h": len(fire_match),
            "with_any_observation": len(with_obs),
            "suitable_for_evaluation": {
                "definition": "checkable claim with resolved place and date, at least one observation retrieved, "
                              "counted once per distinct text",
                "claims": len(with_obs), "distinct_texts": len(texts)},
            "outcomes": dict(Counter(r.get("outcome") for r in fused.values() if r.get("outcome"))),
        }

    # ---- human annotation status
    queue = need(paths.ANNOTATIONS / "week7_review_queue.csv")
    labels = {"review_queue_claims": len(queue) if queue is not None else None}
    if queue is not None:
        for col in ("reviewer1_verdict", "reviewer2_verdict", "adjudicated_verdict"):
            labels[col] = sum(_has(r.get(col)) for r in queue)
        gold = sum(_has(r.get("adjudicated_verdict")) or (_has(r.get("reviewer1_verdict"))
                   and r.get("reviewer1_verdict") == r.get("reviewer2_verdict")) for r in queue)
        labels.update(gold_labels=gold, awaiting_review=len(queue) - gold)
    manual = paths.ANNOTATIONS / "manual_labels.csv"
    labels["manual_labels_file_present"] = manual.exists()
    labels["veracity_labels_human_verified"] = labels.get("gold_labels") or 0
    labels["place_labels_human"] = out["corpora"].get("week3_location_test", {}).get("with_expected_location")
    out["human_annotation"] = labels

    out["totals_by_provenance"] = {
        "LIVE_API_posts_collected": out["corpora"].get("x_raw_candidates", {}).get("unique_ids"),
        "LIVE_API_posts_in_analysis_corpus": out["corpora"].get("x_annotated", {}).get("unique_ids"),
        "PUBLIC_DATASET_posts": out["corpora"].get("humaid", {}).get("records"),
        "SYNTHETIC_records": out["corpora"]["synthetic"]["records"],
        "ID_ONLY_references": out["corpora"].get("wildfire_tweet_refs", {}).get("records"),
        "HUMAN_place_labels": labels["place_labels_human"],
        "HUMAN_veracity_labels": labels["veracity_labels_human_verified"],
    }
    return out


def flat(a):
    rows = []

    def walk(prefix, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif not isinstance(value, list):
            rows.append((prefix, value))
    for section in ("totals_by_provenance", "corpora", "verification_funnel", "human_annotation"):
        walk(section, a.get(section, {}))
    return rows


def charts(a, out_dir=FIGURES):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    t = a["totals_by_provenance"]
    items = [("X API posts collected", t.get("LIVE_API_posts_collected"), "#1f77b4"),
             ("X API posts in analysis corpus", t.get("LIVE_API_posts_in_analysis_corpus"), "#1f77b4"),
             ("HumAID public dataset posts", t.get("PUBLIC_DATASET_posts"), "#2ca02c"),
             ("Synthetic records", t.get("SYNTHETIC_records"), "#7f7f7f"),
             ("ID-only references", t.get("ID_ONLY_references"), "#9467bd"),
             ("Human place labels", t.get("HUMAN_place_labels"), "#d62728"),
             ("Human veracity labels", t.get("HUMAN_veracity_labels"), "#d62728")]
    items = [(n, v, c) for n, v, c in items if v is not None]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh([n for n, _, _ in items], [max(v, 0.8) for _, v, _ in items], color=[c for _, _, c in items])
    ax.set_xscale("log")
    for bar, (_, v, _) in zip(bars, items):
        ax.text(bar.get_width() * 1.1, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("records (log scale)")
    ax.set_title("Records by provenance (classes are not additive)")
    ax.set_xlim(0.5, max(v for _, v, _ in items) * 6)
    fig.tight_layout()
    fig.savefig(out_dir / "dataset_provenance.png", dpi=150)
    plt.close(fig)
    made.append(out_dir / "dataset_provenance.png")

    hz = a["corpora"].get("x_annotated", {}).get("hazard_types")
    if hz:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.bar(list(hz), list(hz.values()), color="#1f77b4")
        ax.set_ylabel("posts")
        ax.set_title("Annotated X posts by machine-assigned hazard type")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(out_dir / "dataset_hazard_types.png", dpi=150)
        plt.close(fig)
        made.append(out_dir / "dataset_hazard_types.png")

    f = a.get("verification_funnel")
    raw = a["corpora"].get("x_raw_candidates", {}).get("unique_ids")
    ann = a["corpora"].get("x_annotated", {}).get("unique_ids")
    if f and raw and ann:
        steps = [("collected (X API)", raw), ("relevant + annotated", ann), ("processed as hazard claims", f["claims_processed"]),
                 ("checkable assertion", f["checkable_claims"]), ("place resolved", f["geocoded"]),
                 ("place + date", f["with_place_and_date"]), ("observation retrieved", f["with_any_observation"]),
                 ("supported", f["outcomes"].get("SUPPORTED", 0))]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        bars = ax.barh([s for s, _ in steps], [v for _, v in steps], color="#4c72b0")
        for bar, (_, v) in zip(bars, steps):
            ax.text(bar.get_width() + raw * 0.01, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, raw * 1.12)
        ax.set_xlabel("posts")
        ax.set_title("From collected posts to evidence-supported claims")
        fig.tight_layout()
        fig.savefig(out_dir / "dataset_funnel.png", dpi=150)
        plt.close(fig)
        made.append(out_dir / "dataset_funnel.png")
    return made


def main(argv=None):
    a = audit()
    paths.atomic_write_json(AUDIT_JSON, a)
    lines = ["metric,value"] + [f"{k},{json.dumps(v) if isinstance(v, str) and ',' in v else v}" for k, v in flat(a)]
    paths.atomic_write_text(AUDIT_CSV, "\n".join(lines) + "\n")
    made = charts(a)
    print(json.dumps({"totals_by_provenance": a["totals_by_provenance"], "verification_funnel":
                      {k: v for k, v in (a.get("verification_funnel") or {}).items() if not isinstance(v, dict)},
                      "human_annotation": a["human_annotation"], "missing_files": a["missing_files"],
                      "charts": [str(p.relative_to(paths.OUTPUT)) for p in made]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
