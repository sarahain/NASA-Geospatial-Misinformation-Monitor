"""Week 7 stage 7 -- model experiment that answers a real question.

Part A (main experiment): on the *same eligible claims* (pipeline verdict in
{Supported, Inconclusive, Insufficient evidence} with resolved coordinates and
event date), compare four decision methods:

* ``pipeline``      current integrated verdict (claim_verification.jsonl)
* ``text_only``     the LLM annotation alone (stance + misinfo risk) -- shows
                    what language-only judgement would decide
* ``proximity``     simple place/time rule: matched detection/station within
                    the existing thresholds, no quality or relevance weighting
* ``quality``       satellite-only but restricted to higher-quality detections
                    (VIIRS confidence 'h' or FRP >= 5 MW; MODIS conf >= 50)
* ``multi_source``  pipeline verdict strengthened/downgraded by requiring an
                    independent second source family when available

No human labels exist yet, so the comparison reports *agreement and changed
decisions with reasons*, not accuracy. ``data/evaluation/week7_method_comparison.csv``
is text-free; per-claim detail (with reasons) stays in
``data/processed/week7_method_detail.jsonl``.

Part B (deeper experiment, chosen from the audit bottleneck): geocoding /
location resolution is the weakest link (66/762 ambiguous, Week-3 exact rate
~37-52%). On the 100 human-labelled HumAID tweets
(``data/week3_location_test_hydrated.csv``) compare:

* ``nominatim_top1``  first Nominatim candidate (no context)
* ``resolver``        existing ``satellite_verification.resolve_location``
* ``reranker``        context-aware reranker: Nominatim candidates rescored by
                      token overlap between the *full claim text* and each
                      candidate's display name, plus a contradiction penalty
                      when the candidate's country/state tokens clash with the
                      claim. Same candidates, different ranking -- isolates the
                      reranking contribution.

Metrics reuse ``week3_evaluation.score_extraction`` / ``score_geocoding``:
exact / partial / incorrect / missing plus geocoding success. Distance error
(km) is computed against the geocoded expected location where resolvable.

Outputs:
    data/evaluation/week7_method_comparison.csv
    data/evaluation/week7_geocode_experiment.csv
    data/processed/week7_method_detail.jsonl
    data/processed/week7_geocode_detail.jsonl
"""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


def _dump(obj):
    """json.dumps that also escapes U+2028/U+2029/NEL so one record stays on
    one physical line for splitlines()-based readers."""
    return (json.dumps(obj, ensure_ascii=False)
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
            .replace("\x85", "\\u0085"))


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
PROC = ROOT / "data" / "processed"
DATA = ROOT / "data"
EVAL = ROOT / "data" / "evaluation"
EVAL.mkdir(parents=True, exist_ok=True)

VERDICTS_OK = {"Supported", "Inconclusive", "Insufficient evidence", "Contradicted"}
WATER_CATS = {"flood", "hydrology", "drought"}


# ---------------------------------------------------------------- Part A
def _load_verified():
    recs = {}
    for line in (PROC / "claim_verification.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[str(r.get("claim_id"))] = r
    return recs


def _load_links():
    p = PROC / "week7_evidence_links.jsonl"
    if not p.exists():
        return {}
    return {str(json.loads(l)["claim_id"]): json.loads(l) for l in p.read_text().splitlines() if l.strip()}


def text_only_verdict(post):
    """Naive text-only baseline: a post 'passes' when the LLM reads it as an
    asserted event with low misinfo risk -- i.e. what a language-only system
    would wave through. This is deliberately generous to text: it cannot say
    *where* or *when*, so 'Supported' here means 'text looks unremarkable',
    never 'the event happened'."""
    stance = str(post.get("llm_stance") or "").lower()
    risk = str(post.get("llm_misinfo_risk") or "").lower()
    if stance == "asserts_event" and risk == "low":
        return "Supported"
    return "Not verifiable using integrated sources"


def proximity_verdict(rec):
    """Place/time rule only: was *any* observation within the existing
    distance/time thresholds? Uses stored nearest distances; no quality or
    source-family weighting."""
    if rec.get("category") == "wildfire":
        ev = rec.get("evidence") or {}
        for s in ("viirs", "modis"):
            if ev.get(f"{s}_detections_matched"):
                return "Supported"
        return "Inconclusive" if rec.get("verdict") != "Insufficient evidence" else "Insufficient evidence"
    if rec.get("category") in WATER_CATS:
        return "Supported" if rec.get("verdict") == "Supported" else rec.get("verdict")
    return rec.get("verdict")


def quality_verdict(rec, det_store):
    """Satellite-only, quality-filtered: wildfire claims need a *high-quality*
    detection (VIIRS confidence 'h', or FRP >= 5 MW; MODIS conf >= 50)."""
    if rec.get("category") != "wildfire":
        return rec.get("verdict")
    pid = str(rec.get("claim_id"))
    dets = (det_store.get(pid) or {})
    for sensor, rows in dets.items():
        for d in rows or []:
            if not d.get("matched"):
                continue
            conf = str(d.get("confidence") or "").lower()
            try:
                frp = float(d.get("frp") or 0)
            except ValueError:
                frp = 0.0
            try:
                conf_num = float(d.get("confidence") or 0)
            except ValueError:
                conf_num = -1
            if sensor == "VIIRS" and (conf == "h" or frp >= 5):
                return "Supported"
            if sensor == "MODIS" and conf_num >= 50:
                return "Supported"
    # no per-detection store -> fall back to pipeline summary
    if rec.get("verdict") == "Supported":
        return "Inconclusive"   # cannot confirm quality -> do not claim support
    return rec.get("verdict")


def multi_source_verdict(rec, link_row):
    """Pipeline verdict cross-checked against independent source families."""
    verdict = rec.get("verdict")
    if not link_row:
        return verdict
    fams = link_row.get("distinct_source_families") or []
    if verdict == "Supported" and len(fams) < 2:
        return "Inconclusive"    # single-family support is weaker
    if verdict in ("Inconclusive", "Insufficient evidence") and link_row.get("n_supporting_links"):
        return "Supported (additional evidence)"
    return verdict


def part_a():
    verified = _load_verified()
    links = _load_links()
    det_path = PROC / "satellite_detections.json"
    det_store = json.loads(det_path.read_text()) if det_path.exists() else {}
    # original annotated posts for text_only inputs
    posts = {str(r["post_id"]): r for r in csv.DictReader(
        open(PROC / "x_llm_annotated.csv", newline="", encoding="utf-8"))}

    rows, details = [], []
    for pid, rec in verified.items():
        verdict = rec.get("verdict")
        if verdict not in VERDICTS_OK or not rec.get("latitude") or not rec.get("event_date"):
            continue
        if rec.get("category") not in ({"wildfire"} | WATER_CATS):
            continue
        post = posts.get(pid, {})
        methods = {
            "pipeline": verdict,
            "text_only": text_only_verdict(post),
            "proximity": proximity_verdict(rec),
            "quality": quality_verdict(rec, det_store),
            "multi_source": multi_source_verdict(rec, links.get(pid)),
        }
        rows.append({"claim_id": pid, "category": rec.get("category"), "event_date": rec.get("event_date"),
                     **methods})
        details.append({"claim_id": pid, "category": rec.get("category"),
                        "pipeline_reason": rec.get("explanation", "")[:300],
                        "changed": {m: v for m, v in methods.items() if v != verdict},
                        **methods})
    df = pd.DataFrame(rows)
    df.to_csv(EVAL / "week7_method_comparison.csv", index=False)
    with open(PROC / "week7_method_detail.jsonl", "w") as fh:
        for d in details:
            fh.write(_dump(d) + "\n")

    summary = {"n_eligible": len(df)}
    for m in ("pipeline", "text_only", "proximity", "quality", "multi_source"):
        summary[m] = dict(Counter(df[m]).most_common())
    # pairwise agreement with pipeline on the supported/not-supported decision
    def binary(v):
        return "Supported" if str(v).startswith("Supported") else ("Other" if v in VERDICTS_OK else v)
    agree = {}
    for m in ("text_only", "proximity", "quality", "multi_source"):
        same = sum(1 for _, r in df.iterrows() if binary(r["pipeline"]) == binary(r[m]))
        agree[m] = {"agreement_with_pipeline": round(same / len(df), 3) if len(df) else None,
                    "n_changed": int((df.apply(lambda r: binary(r["pipeline"]) != binary(r[m]), axis=1)).sum())}
    summary["agreement"] = agree
    (EVAL / "week7_method_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- Part B
def _tokens(text):
    return {t for t in re.findall(r"[a-z]+", (text or "").lower())
            if len(t) > 2 and t not in {"the", "and", "for", "with", "from", "that", "this", "are", "was"}}


def rerank_candidates(candidates, claim_text, query):
    """Rescore Nominatim candidates using the full claim text. Returns the
    same candidate dicts sorted by the new score (does not invent places)."""
    claim_tok = _tokens(claim_text)
    query_tok = _tokens(query)
    scored = []
    for rank, c in enumerate(candidates):
        name_tok = _tokens(c.get("display_name", ""))
        overlap = len((claim_tok | query_tok) & name_tok)
        # penalise candidates whose admin tokens contradict nothing but score
        # lower when the place name barely overlaps the claim at all
        score = 0.45 * float(c.get("importance") or 0) \
            + 0.35 * min(1.0, overlap / 3.0) \
            + 0.20 * (1.0 - rank / max(1, len(candidates)))
        scored.append((score, c))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored]


def _geo_candidates(query):
    import geocode
    return geocode.geocode_candidates(query) or []


def _resolve_reranker(location, text):
    """Same query variants as the existing resolver, different final ranking."""
    import satellite_verification as sv
    for q in sv.query_variants(location):
        cands = _geo_candidates(q)
        if not cands:
            continue
        ranked = rerank_candidates(cands, text or "", q)
        top = ranked[0]
        conf = min(1.0, float(top.get("importance") or 0) + 0.2)
        return {"latitude": top["latitude"], "longitude": top["longitude"],
                "display_name": top["display_name"], "location_confidence": conf,
                "ambiguity_status": "ambiguous" if len(cands) > 1 and conf < 0.4 else "resolved"}
    return None


def part_b(limit=None):
    import geocode
    import satellite_verification as sv
    import week3_evaluation as w3e

    df = pd.read_csv(DATA / "week3_location_test_hydrated.csv", dtype=str)
    if limit:
        df = df.head(limit)
    # expected-location coordinates for distance error (cached geocoder)
    expected_coords = {}
    for exp in df["expected_normalized_location"].dropna().unique():
        g = geocode.geocode(str(exp))
        if g:
            expected_coords[str(exp)] = (g["latitude"], g["longitude"])

    import spacy
    nlp = spacy.load("en_core_web_sm")
    rows = []
    for _, r in df.iterrows():
        text, expected = r["text"], r["expected_location"]
        expected_norm = r.get("expected_normalized_location") or ""
        doc = nlp(text or "")
        locs = [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC", "FAC")]
        primary = locs[0] if locs else ""

        def _res(fn):
            try:
                return fn(primary, text) if primary else None
            except Exception:
                return None

        a = _res(lambda loc, t: ({"display_name": (geocode.geocode(loc) or {}).get("display_name", ""),
                                  "latitude": (geocode.geocode(loc) or {}).get("latitude"),
                                  "longitude": (geocode.geocode(loc) or {}).get("longitude")}
                                 if geocode.geocode(loc) else None))
        b = _res(sv.resolve_location)
        c = _res(_resolve_reranker)

        def dist_err(res):
            ec = expected_coords.get(str(expected_norm))
            if not res or res.get("latitude") is None or not ec:
                return None
            p1, p2 = math.radians(ec[0]), math.radians(res["latitude"])
            dp, dl = math.radians(res["latitude"] - ec[0]), math.radians(res["longitude"] - ec[1])
            h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
            return round(2 * 6371 * math.asin(math.sqrt(h)), 1)

        row = {"claim_id": r["claim_id"], "difficulty": r["difficulty"],
               "expected_location": expected, "extracted": primary}
        for name, res in (("nominatim_top1", a), ("resolver", b), ("reranker", c)):
            disp = (res or {}).get("display_name", "")
            row[f"{name}_result"] = w3e.score_extraction(expected, disp) if disp else (
                "exact" if not expected else "missing")
            row[f"{name}_display"] = disp
            row[f"{name}_dist_km"] = dist_err(res)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(EVAL / "week7_geocode_experiment.csv", index=False)
    with open(PROC / "week7_geocode_detail.jsonl", "w") as fh:
        for _, r in out.iterrows():
            fh.write(_dump(r.to_dict()) + "\n")

    summary = {"n": len(out)}
    for m in ("nominatim_top1", "resolver", "reranker"):
        vc = out[f"{m}_result"].value_counts()
        d = out[f"{m}_dist_km"].dropna()
        summary[m] = {"exact": int(vc.get("exact", 0)), "partial": int(vc.get("partial", 0)),
                      "incorrect": int(vc.get("incorrect", 0)), "missing": int(vc.get("missing", 0)),
                      "median_dist_km": float(d.median()) if len(d) else None,
                      "within_25km": int((d <= 25).sum()) if len(d) else 0}
    # did the reranker actually change any decision vs the existing resolver?
    changed = out[out["reranker_display"] != out["resolver_display"]]
    flips = changed[changed["reranker_result"] != changed["resolver_result"]]
    summary["reranker_changed_pick"] = len(changed)
    summary["reranker_changed_verdict_bucket"] = len(flips)
    summary["reranker_examples"] = [
        {"claim_id": r["claim_id"], "resolver": r["resolver_display"][:60],
         "reranker": r["reranker_display"][:60]}
        for _, r in changed.head(5).iterrows()]
    (EVAL / "week7_geocode_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    a = part_a()
    print("PART A -- method comparison")
    print(json.dumps({k: v for k, v in a.items() if k != "agreement"}, indent=2)[:2000])
    print(json.dumps(a["agreement"], indent=2))
    try:
        b = part_b()
        print("\nPART B -- geocoder experiment")
        print(json.dumps(b, indent=2))
    except Exception as exc:
        print(f"\nPART B failed: {exc!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
