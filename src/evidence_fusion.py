"""Evidence fusion: combine every observation attached to a claim into one
transparent, reproducible verdict.

Verdicts: SUPPORTED | CONTRADICTED | PARTIALLY_SUPPORTED | INSUFFICIENT_EVIDENCE | UNVERIFIABLE

Rules that hold regardless of configuration:
    * Missing observations never contradict a claim.
    * Only a source's own positive assessment (``relation == "contradicts"``)
      can produce CONTRADICTED.
    * Products in one independence group are not counted as independent
      confirmations (``within_group_credit``).
    * Context evidence (e.g. heavy rain for a flood claim) cannot produce
      SUPPORTED by itself.
    * A vague or ambiguous place, a forecast/warning, or a retrospective
      reference caps the verdict at PARTIALLY_SUPPORTED.
    * Scores are heuristic evidence scores, not probabilities of truth.

Inputs (never modified): ``claim_verification.jsonl`` (+ the severe-weather
rerun ``claim_verification_v2.jsonl``), stored detections, FloodNet matches,
claim units and ``data/evidence/live_evidence.jsonl`` from ``evidence_enrich.py``.
This stage needs no network, so it can run on compute nodes.

    python src/evidence_fusion.py --workers 4
    python src/evidence_fusion.py --partitions 8 --partition-index 3   # one Slurm array task
    python src/evidence_fusion.py --aggregate-only
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence_adapters as ea  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import parallel_runner  # noqa: E402
import paths  # noqa: E402

VERDICTS = ("SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE", "UNVERIFIABLE")
SCORE_TYPE = "heuristic evidence score (uncalibrated; not a probability of truth)"
CONFIG_PATH = paths.CONFIGS / "fusion.yaml"
LIVE_EVIDENCE = paths.EVIDENCE / "live_evidence.jsonl"
PARTS_DIR = paths.PROCESSED / "fusion_parts"
OUTPUT = paths.PROCESSED / "fusion_verdicts.jsonl"
SUMMARY = paths.EVALUATION / "fusion_summary.json"
TRANSITIONS = paths.EVALUATION / "fusion_transitions.csv"
NON_ASSERTING = {"forecast_or_warning", "question"}


def load_config(path=CONFIG_PATH):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["config_hash"] = tracking.config_hash({k: v for k, v in cfg.items() if k != "config_hash"})
    return cfg


def load_claims(processed=None):
    """Pipeline records, with severe-weather claims replaced by their rerun
    (``claim_verification_v2.jsonl``) when one exists. Source files are read-only."""
    processed = Path(processed or paths.PROCESSED)
    rerun = {str(r["claim_id"]): r for r in paths.read_jsonl(processed / "claim_verification_v2.jsonl")}
    out = []
    for rec in paths.read_jsonl(processed / "claim_verification.jsonl"):
        newer = rerun.get(str(rec.get("claim_id")))
        out.append(newer if newer and rec.get("category") == "severe_weather" else rec)
    return out


def load_stores(processed=None, live_path=None):
    processed = Path(processed or paths.PROCESSED)
    det = processed / "satellite_detections.json"
    units = defaultdict(set)
    for u in paths.read_jsonl(processed / "week7_claim_units.jsonl"):
        units[str(u.get("post_id"))].add(u.get("temporal_status"))
    live = {str(r["claim_id"]): r for r in paths.read_jsonl(live_path or LIVE_EVIDENCE)}
    return {"det_store": json.loads(det.read_text()) if det.exists() else {},
            "floodnet": {str(r["claim_id"]): r for r in paths.read_jsonl(processed / "week7_floodnet.jsonl")},
            "units": dict(units), "live": live}


# ------------------------------------------------------------ claim context
def location_granularity(rec):
    """How precisely the claim's place is known, from the geocoder result.
    Returns provided | local | county | region | unknown."""
    if rec.get("latitude") in (None, ""):
        return "unknown"
    if rec.get("ambiguity_status") == "provided":
        return "provided"
    name = str(rec.get("display_name") or "")
    parts = [p.strip() for p in name.split(",") if p.strip()]
    if not parts:
        return "unknown"
    if len(parts) <= 2:
        return "region"
    if parts[0].lower().endswith((" county", " parish", " district", " province", " region")):
        return "county"
    return "local"


def claim_context(rec, units=None, cfg=None):
    cfg = cfg or load_config()
    gran = location_granularity(rec)
    statuses = (units or {}).get(str(rec.get("claim_id"))) or set()
    caps = []
    if rec.get("ambiguity_status") == "ambiguous":
        caps.append("the place name is ambiguous (several candidate locations)")
    if cfg["granularity_km"][gran] > cfg["region_cap_km"]:
        caps.append("the place is a state/country-sized region, so a match near its centroid is not specific")
    if statuses and statuses <= NON_ASSERTING:
        caps.append("the post is a forecast, warning or question rather than a report that the event occurred")
    if rec.get("date_method") == "publication_date" and "retrospective" in statuses \
            and "current_observation" not in statuses:
        caps.append("the post refers to an earlier event but no event date could be resolved; "
                    "evidence was matched to the posting date")
    return {"granularity": gran, "geographic_uncertainty_km": cfg["granularity_km"][gran],
            "geo_factor": cfg["granularity_factor"][gran], "temporal_statuses": sorted(s for s in statuses if s),
            "caps": caps}


# ------------------------------------------------------------------ scoring
def record_score(r, cfg):
    """Strength of one observation in [0, 1]."""
    g = cfg["groups"].get(r.independence_group)
    if g is None:
        return 0.0
    rs = cfg["record_score"]

    def component(value, limit):
        if value is None:
            return rs["unknown_component"]
        return max(0.0, 1.0 - min(1.0, abs(value) / limit))

    geom = rs["base"] + rs["proximity_w"] * component(r.distance_km, g["radius_km"]) \
        + rs["temporal_w"] * component(r.time_offset_hours, g["hours"])
    return g["reliability"] * max(0.0, min(1.0, r.quality)) * geom


def _noisy_or(values):
    p = 1.0
    for v in values:
        p *= 1.0 - v
    return 1.0 - p


def combine(records, cfg, relation, naive=False):
    """Combined score for one relation. Returns (score, {group: score})."""
    weight = cfg["context_weight"] if relation == "context" else 1.0
    scored = [(r, record_score(r, cfg) * weight) for r in records if r.relation == relation]
    if naive:
        return _noisy_or(s for _, s in scored), {}
    families = defaultdict(lambda: defaultdict(float))
    for r, s in scored:
        fam = families[r.independence_group]
        fam[r.family] = max(fam[r.family], s)
    group_scores = {}
    for group, fam in families.items():
        ranked = sorted(fam.values(), reverse=True)
        group_scores[group] = 1.0 - (1.0 - ranked[0]) * (
            1.0 - _noisy_or(cfg["within_group_credit"] * s for s in ranked[1:]))
    return _noisy_or(group_scores.values()), {g: round(s, 3) for g, s in group_scores.items()}


def _summarize(r, score):
    return {"observation_id": r.observation_id, "source": r.source_name, "product": r.product_id,
            "reference": r.source_reference,
            "independence_group": r.independence_group, "relation": r.relation,
            "observation_time": r.observation_time, "distance_km": r.distance_km,
            "time_offset_hours": r.time_offset_hours, "measurement": r.measurement, "value": r.value,
            "units": r.units, "available_when_posted": r.available_when_posted, "record_score": round(score, 3)}


def _decide(checkable, located, support, context, contra, caps, cfg):
    t = cfg["thresholds"]
    if not checkable:
        return "UNVERIFIABLE"
    if not located:
        return "INSUFFICIENT_EVIDENCE"
    if contra >= t["contradicted"] and contra > support:
        return "CONTRADICTED"
    if support >= t["supported"]:
        return "PARTIALLY_SUPPORTED" if caps else "SUPPORTED"
    if _noisy_or([support, context]) >= t["partial"]:
        return "PARTIALLY_SUPPORTED"
    return "INSUFFICIENT_EVIDENCE"


def fuse(rec, records, cfg=None, context=None, groups=None, naive=False):
    """Fuse ``records`` (EvidenceRecord list) for one pipeline record.

    ``groups`` restricts the independence groups used (ablations);
    ``naive`` treats every observation as independent and ignores caps."""
    cfg = cfg or load_config()
    ctx = context or claim_context(rec, cfg=cfg)
    if groups is not None:
        records = [r for r in records if r.independence_group in groups]
    category = rec.get("category")
    checkable = rec.get("claim_relevance") == "verifiable_claim" and category in cfg["checkable_categories"]
    located = rec.get("latitude") not in (None, "") and bool(rec.get("event_date"))
    caps = [] if naive else list(ctx["caps"])
    geo = 1.0 if naive else ctx["geo_factor"]

    support_raw, support_groups = combine(records, cfg, "supports", naive)
    context_raw, context_groups = combine(records, cfg, "context", naive)
    contra, contra_groups = combine(records, cfg, "contradicts", naive)
    support, ctx_score = support_raw * geo, context_raw * geo
    verdict = _decide(checkable, located, support, ctx_score, contra, caps, cfg)
    posted = [r for r in records if r.available_when_posted]
    verdict_posted = _decide(checkable, located, combine(posted, cfg, "supports", naive)[0] * geo,
                             combine(posted, cfg, "context", naive)[0] * geo,
                             combine(posted, cfg, "contradicts", naive)[0], caps, cfg)

    ranked = sorted(((r, record_score(r, cfg)) for r in records if r.relation != "neutral"),
                    key=lambda x: -x[1])
    limitations = sorted({lim for r, _ in ranked[:20] for lim in r.limitations})
    if not records and checkable and located:
        limitations.append("No observation was retrieved from any integrated source; "
                           "this is absence of data, not evidence that the event did not occur.")
    applied_caps = caps if support >= cfg["thresholds"]["supported"] else []
    return {
        "claim_id": str(rec.get("claim_id")), "category": category, "verdict": verdict,
        "verdict_as_posted": verdict_posted, "pipeline_verdict": rec.get("verdict"),
        "heuristic_evidence_score": round(support, 3), "score_type": SCORE_TYPE,
        "context_score": round(ctx_score, 3), "contradiction_score": round(contra, 3),
        "group_scores": {"supports": support_groups, "context": context_groups, "contradicts": contra_groups},
        "independent_groups_supporting": sorted(support_groups),
        "n_records": len(records), "n_supporting": sum(r.relation == "supports" for r in records),
        "n_context": sum(r.relation == "context" for r in records),
        "n_contradicting": sum(r.relation == "contradicts" for r in records),
        "evidence": [_summarize(r, s) for r, s in ranked[:8]],
        "caps_applied": applied_caps, "limitations": limitations,
        "location_granularity": ctx["granularity"], "geographic_uncertainty_km": ctx["geographic_uncertainty_km"],
        "temporal_statuses": ctx["temporal_statuses"],
        "event_date": rec.get("event_date"), "published_at": rec.get("published_at"),
        "latitude": rec.get("latitude"), "longitude": rec.get("longitude"),
        "location_text": rec.get("location_text"), "display_name": rec.get("display_name"),
        "explanation": explain(verdict, checkable, located, support, ctx_score, contra, support_groups,
                               context_groups, applied_caps, ranked, rec, cfg),
        "config_hash": cfg["config_hash"], "model_version": cfg["version"],
    }


def explain(verdict, checkable, located, support, context, contra, sgroups, cgroups, caps, ranked, rec, cfg):
    t = cfg["thresholds"]
    if not checkable:
        why = (f"claim relevance is '{rec.get('claim_relevance')}'" if rec.get("claim_relevance") != "verifiable_claim"
               else f"no integrated source addresses category '{rec.get('category')}'")
        return f"UNVERIFIABLE: {why}."
    if not located:
        return "INSUFFICIENT_EVIDENCE: the place or the event date could not be resolved, so nothing can be matched."
    parts = [f"{verdict}: support score {support:.2f} (threshold {t['supported']:.2f})"]
    if sgroups:
        parts.append("supporting groups: " + ", ".join(f"{g} {s:.2f}" for g, s in sorted(sgroups.items())))
    if cgroups:
        parts.append(f"context score {context:.2f} from " + ", ".join(sorted(cgroups)))
    if contra:
        parts.append(f"contradiction score {contra:.2f}")
    best = next(((r, s) for r, s in ranked if r.relation == "supports"), None)
    if best:
        r = best[0]
        where = f"{r.distance_km:.1f} km away" if r.distance_km is not None else "distance not recorded"
        parts.append(f"strongest observation: {r.source_name} ({r.measurement or r.product_id}), {where}")
    if caps:
        parts.append("capped at PARTIALLY_SUPPORTED because " + "; ".join(caps))
    if verdict == "INSUFFICIENT_EVIDENCE":
        parts.append("no observation is strong enough to decide; missing observations are not disproof")
    return ". ".join(parts) + "."


# -------------------------------------------------------------------- batch
_STATE = {}


def _state():
    if not _STATE:
        _STATE.update(load_stores(), cfg=load_config())
    return _STATE


def gather(rec, stores):
    """Stored + live evidence records for one pipeline record."""
    records = ea.stored_records(rec, det_store=stores["det_store"], floodnet=stores["floodnet"])
    live = stores["live"].get(str(rec.get("claim_id")))
    if live:
        records += [ea.record_from_dict(d) for d in live.get("records") or []]
    return records


def fuse_claim(rec):
    """Worker entry point (module-level so it can be pickled)."""
    import verification_outcomes as vo
    s = _state()
    fused = fuse(rec, gather(rec, s), s["cfg"], claim_context(rec, s["units"], s["cfg"]))
    return {**fused, **vo.decide(rec, fused, s["cfg"])}


def summarize(rows, cfg):
    by_cat = defaultdict(Counter)
    transitions = Counter()
    for r in rows:
        by_cat[r["category"] or "none"][r["verdict"]] += 1
        transitions[(r["pipeline_verdict"], r["verdict"])] += 1
    supported = [r for r in rows if r["verdict"] == "SUPPORTED"]
    return {
        "claims": len(rows), "config_hash": cfg["config_hash"], "model_version": cfg["version"],
        "score_type": SCORE_TYPE,
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "verdicts_as_posted": dict(Counter(r["verdict_as_posted"] for r in rows)),
        "outcomes": dict(Counter(r["outcome"] for r in rows if r.get("outcome"))),
        "by_category": {c: dict(v) for c, v in sorted(by_cat.items())},
        "with_any_evidence": sum(r["n_records"] > 0 for r in rows),
        "supported_by_two_or_more_groups": sum(len(r["independent_groups_supporting"]) >= 2 for r in supported),
        "supporting_group_counts": dict(Counter(g for r in rows if r["verdict"] in ("SUPPORTED", "PARTIALLY_SUPPORTED")
                                                for g in r["independent_groups_supporting"])),
        "capped_claims": sum(bool(r["caps_applied"]) for r in rows),
        "cap_reasons": dict(Counter(c for r in rows for c in r["caps_applied"])),
        "transitions": [{"pipeline_verdict": p, "fusion_verdict": f, "claims": n}
                        for (p, f), n in sorted(transitions.items(), key=lambda kv: -kv[1])],
    }


def run(workers=1, n_partitions=None, partition_index=None, aggregate_only=False, out_dir=PARTS_DIR,
        output=OUTPUT):
    cfg = load_config()
    stats = None
    if not aggregate_only:
        stats = parallel_runner.run_parallel(fuse_claim, load_claims(), out_dir, id_key="claim_id", workers=workers,
                                             n_partitions=n_partitions or workers, only_partition=partition_index)
        if partition_index is not None:
            return {"run": stats}
    agg = parallel_runner.aggregate(out_dir, output)
    rows = paths.read_jsonl(output)
    summary = summarize(rows, cfg)
    paths.atomic_write_json(SUMMARY, summary)
    lines = ["pipeline_verdict,fusion_verdict,claims"] + [
        f"{t['pipeline_verdict']},{t['fusion_verdict']},{t['claims']}" for t in summary["transitions"]]
    paths.atomic_write_text(TRANSITIONS, "\n".join(lines) + "\n")
    return {"run": stats, "aggregate": agg, "summary": summary}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--partitions", type=int)
    ap.add_argument("--partition-index", type=int, help="process one partition only (Slurm array task)")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="discard existing partition files first")
    a = ap.parse_args(argv)
    if a.fresh and PARTS_DIR.exists():
        for p in PARTS_DIR.glob("part-*.jsonl"):
            p.unlink()
    cfg = load_config()
    datasets = [paths.PROCESSED / "claim_verification.jsonl", paths.PROCESSED / "claim_verification_v2.jsonl",
                LIVE_EVIDENCE]
    with tracking.track("evidence_fusion", config=cfg, datasets=datasets, model=cfg["version"]) as run_rec:
        result = run(a.workers, a.partitions, a.partition_index, a.aggregate_only)
        run_rec["results"] = result.get("summary") or result["run"]
        run_rec["limitations"] = ["heuristic scores; no human labels, so no accuracy is reported"]
    print(json.dumps({k: v for k, v in (result.get("summary") or result["run"]).items() if k != "transitions"},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
