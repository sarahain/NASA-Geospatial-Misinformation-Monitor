"""Week 7 stage 1 -- honest starting-point inventory.

Builds the raw-post -> evidence funnel across *every* data source in the
repository, tracking ``data_origin`` (LIVE_API / REAL_DATASET / SYNTHETIC /
SCRAPED_IMPORT) and ``label_method`` (human / llm / rule / none) **separately**:
a real tweet can carry a machine-generated label, so the two axes are never
merged into one column.

Outputs (all derived from files on disk; no network):
    data/evaluation/week7_inventory.json   per-source counts + axes
    data/evaluation/week7_funnel.csv       funnel stages, denominator kept at
                                           every row
    data/evaluation/week7_funnel.md        same funnel rendered for reading

Nothing here fabricates data: sources that are absent on disk are reported as
``missing`` with the expected path, never estimated.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROC = DATA / "processed"
EVAL = DATA / "evaluation"
EVAL.mkdir(parents=True, exist_ok=True)

VERIFIABLE_CATEGORIES = {"wildfire", "flood", "hydrology", "drought"}

SOURCES = {
    # path -> (origin, label_method, has_text_col)
    "x_raw_candidates.csv": ("LIVE_API", "none", "text"),
    "x_raw_candidates_gap.csv": ("LIVE_API", "none", "text"),
    "x_raw_candidates_intl.csv": ("LIVE_API", "none", "text"),
    "x_raw_candidates_recent.csv": ("LIVE_API", "none", "text"),
    "x_relevant_posts.csv": ("LIVE_API", "rule", "text"),
    "x_relevant_posts_gap.csv": ("LIVE_API", "rule", "text"),
    "x_relevant_posts_intl.csv": ("LIVE_API", "rule", "text"),
    "x_relevant_posts_recent.csv": ("LIVE_API", "rule", "text"),
    "x_llm_annotated.csv": ("LIVE_API", "llm", "text"),
    "claim_verification.jsonl": ("LIVE_API", "pipeline", "original_claim"),
    "satellite_verification.csv": ("LIVE_API", "llm+rule", "text"),
    "humaid_claims.csv": ("REAL_DATASET", "dataset_label", "original_text"),
    "wildfire_tweet_refs.csv": ("REAL_DATASET", "unreliable_llm_output", None),
    "../wildfire_claims.csv": ("SYNTHETIC", "manual_label", "text"),
}


def _read(path):
    """Return (rows, error). JSONL files are read line-wise."""
    path = Path(path)
    if not path.exists():
        return None, "missing"
    try:
        if path.suffix == ".jsonl":
            return [json.loads(l) for l in path.read_text().splitlines() if l.strip()], None
        return pd.read_csv(path, dtype=str).to_dict("records"), None
    except Exception as exc:  # one corrupt file must not kill the audit
        return None, f"read_error: {exc}"


def _present(v):
    return v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip() not in ("", "nan", "None")


def _n(rows, key=None):
    if rows is None:
        return None
    return len(rows) if key is None else sum(1 for r in rows if _present(r.get(key)))


def _uniq(rows, key):
    if rows is None:
        return None
    return len({str(r[key]) for r in rows if _present(r.get(key))})


def _row_count(rows, pred):
    return None if rows is None else sum(1 for r in rows if pred(r))


def _truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def inventory():
    per_source, funnel = {}, []

    def stage(name, n, note=""):
        funnel.append({"stage": name, "posts": "" if n is None else n, "note": note})

    # --- raw X collection passes (pre-dedup candidates)
    raw_files = [f for f in SOURCES if f.startswith("x_raw_candidates")]
    raw_total = raw_uniq = raw_with_text = 0
    raw_parts = []
    for f in raw_files:
        rows, err = _read(PROC / f)
        if err:
            raw_parts.append({"file": f, "status": err})
            continue
        ids = [r.get("post_id") for r in rows]
        raw_parts.append({"file": f, "rows": len(rows), "unique_post_ids": len(set(ids)),
                          "with_text": _n(rows, "text")})
        raw_total += len(rows)
        raw_uniq += len(set(ids))
        raw_with_text += _n(rows, "text") or 0
    stage("X API raw candidates (all passes, pre-dedup)", raw_total, "; ".join(
        f"{p['file'].replace('x_raw_candidates', 'raw')}: {p.get('rows', p.get('status'))}" for p in raw_parts))
    stage("... unique post_id across passes", raw_uniq, "dedup by post_id")
    stage("... with accessible text", raw_with_text, "text column non-empty")

    # --- relevant / annotated corpus (the analysis corpus)
    ann, err = _read(PROC / "x_llm_annotated.csv")
    stage("Relevant + annotated X posts (analysis corpus)", _n(ann), "x_llm_annotated.csv; "
          f"{'missing' if err else 'unique post_id=' + str(_uniq(ann, 'post_id'))}")
    if ann:
        hazard = _row_count(ann, lambda r: _truthy(r.get("llm_is_hazard_claim")))
        stage("... LLM-flagged hazard claims", hazard, "llm_is_hazard_claim == True")
        stage("... non-hazard / filtered-out posts", _n(ann) - hazard, "kept for provenance, not verified")
        loc = _row_count(ann, lambda r: _present(r.get("llm_location")))
        stage("... with an extracted location string", loc, "llm_location non-empty")
        geo = _row_count(ann, lambda r: _present(r.get("geo_coordinates")))
        stage("... with API-provided geo coordinates", geo, "place metadata only, not assumed GPS")

    # --- verification outputs
    ver, _ = _read(PROC / "claim_verification.jsonl")
    if ver:
        verdicts = Counter(r.get("verdict") for r in ver)
        stage("Pipeline-verified claims", _n(ver), "claim_verification.jsonl records")
        stage("... verdict: Supported", verdicts.get("Supported", 0))
        stage("... verdict: Inconclusive", verdicts.get("Inconclusive", 0))
        stage("... verdict: Insufficient evidence", verdicts.get("Insufficient evidence", 0))
        stage("... verdict: Contradicted", verdicts.get("Contradicted", 0),
              "expected 0 today: absence of evidence is never disproof")
        stage("... verdict: Not verifiable", verdicts.get("Not verifiable using integrated sources", 0))
        cats = Counter(r.get("category") for r in ver)
        stage("... wildfire-typed", cats.get("wildfire", 0))
        stage("... flood/hydrology/drought-typed",
              sum(cats.get(c, 0) for c in VERIFIABLE_CATEGORIES - {"wildfire"}),
              "routed to USGS Water Data")
        geo_ok = _row_count(ver, lambda r: _present(r.get("latitude")))
        stage("... geocoded to coordinates", geo_ok)
        both = _row_count(ver, lambda r: _present(r.get("latitude")) and _present(r.get("event_date")))
        stage("... location AND event date", both, "eligible for evidence matching")
        matched = _row_count(ver, lambda r: r.get("verdict") == "Supported")
        stage("... evidence-backed (Supported)", matched,
              "FIRMS detection within 25 km/48 h, or USGS station assessment")

    sat, _ = _read(PROC / "satellite_verification.csv")
    if sat:
        stage("Week-6 FIRMS verification rows (wildfire subset)", _n(sat),
              "superseded by claim_verification.jsonl; kept for the dashboard's satellite pages")

    # --- other corpora
    hum, _ = _read(PROC / "humaid_claims.csv")
    if hum:
        stage("HumAID research posts (REAL_DATASET)", _n(hum, "original_text"),
              "IDs + labels committed; text rehydrated locally; not part of the X funnel")
        ev = Counter(r.get("event") for r in hum)
        per_source["humaid_events"] = ev.most_common(10)
    refs, _ = _read(PROC / "wildfire_tweet_refs.csv")
    stage("Curated wildfire tweet references", _n(refs), "text hydrated via official API only when keyed")
    syn, _ = _read(DATA / "wildfire_claims.csv")
    stage("Synthetic wildfire claims", _n(syn, "text"), "data_origin=SYNTHETIC, never counted as real posts")

    # --- per-source table (origin x label axes kept separate)
    for f, (origin, label, tcol) in SOURCES.items():
        p = (PROC / f) if not f.startswith("..") else (DATA / f[3:])
        rows, err = _read(p)
        entry = {"origin": origin, "label_method": label, "status": "ok" if rows is not None else err,
                 "rows": _n(rows), "unique_ids": _uniq(rows, "post_id") or _uniq(rows, "claim_id"),
                 "with_text": _n(rows, tcol) if tcol else None}
        if f == "x_llm_annotated.csv" and rows:
            entry["hazard_claims"] = _row_count(rows, lambda r: _truthy(r.get("llm_is_hazard_claim")))
            entry["llm_hazard_types"] = dict(Counter(r.get("llm_hazard_type") for r in rows).most_common())
        if f == "claim_verification.jsonl" and rows:
            entry["verdicts"] = dict(Counter(r.get("verdict") for r in rows))
        if f == "humaid_claims.csv" and rows:
            entry["events"] = dict(Counter(r.get("event") for r in rows).most_common(10))
        per_source[f] = entry

    # missing-but-expected inputs
    expected_missing = []
    for f in ("crisismmd_claims.csv", "x_rehydrated_posts.csv"):
        if not (PROC / f).exists():
            expected_missing.append({"expected": str(PROC / f),
                                     "how_to_build": "python src/crisismmd_loader.py / src/x_ingestion.py --mode rehydrate"})
    per_source["_missing_expected"] = expected_missing
    return {"sources": per_source, "funnel": funnel}


def _funnel_md(funnel):
    lines = ["| Stage | Posts | Note |", "|---|---:|---|"]
    for s in funnel:
        lines.append(f"| {s['stage']} | {s['posts']} | {s['note']} |")
    return "\n".join(lines)


def main():
    inv = inventory()
    (EVAL / "week7_inventory.json").write_text(json.dumps(inv["sources"], indent=2, default=str))
    with open(EVAL / "week7_funnel.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "posts", "note"])
        w.writeheader()
        w.writerows(inv["funnel"])
    (EVAL / "week7_funnel.md").write_text("# Week 7 raw-post -> evidence funnel\n\n" + _funnel_md(inv["funnel"]))
    for s in inv["funnel"]:
        print(f"{s['posts']:>8}  {s['stage']}  -- {s['note'][:80]}")
    return inv


if __name__ == "__main__":
    main()
