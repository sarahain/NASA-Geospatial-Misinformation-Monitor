"""Verification outcomes (Weeks 9-10): one of six evidence-based outcomes per
checkable claim, with the reason stated in words.

    SUPPORTED               Supported by available evidence
    CONTRADICTED            Contradicted by available evidence
    INSUFFICIENT_EVIDENCE   Insufficient evidence
    LOCATION_AMBIGUOUS      Location ambiguous
    DATE_AMBIGUOUS          Date ambiguous
    SOURCE_UNAVAILABLE      Source unavailable

Posts that are not checkable assertions (questions, forecasts, figurative use,
no environmental content) are OUT_OF_SCOPE and are reported separately; they
are not verification outcomes.

The outcome is derived from the evidence-fusion result (``evidence_fusion.fuse``)
and the pipeline record, so every rule of the fusion engine still holds:

    * CONTRADICTED needs a source's own positive assessment against the claim.
      An empty result from a satellite or gauge never contradicts anything.
    * When nothing supports a claim, the outcome names the first thing that
      prevented a decision: the place, then the date, then the sources, and
      only then "insufficient evidence".
    * The evidence score is a heuristic, not a probability of truth.

``apply_thresholds`` re-labels satellite records for a different matching
radius / time window, which is how the 5/10/25/50 km experiments and the
dashboard what-if demonstration are computed from the same stored detections.
"""
from dataclasses import replace

import evidence_fusion as ef

OUTCOMES = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE", "LOCATION_AMBIGUOUS", "DATE_AMBIGUOUS",
            "SOURCE_UNAVAILABLE")
OUT_OF_SCOPE = "OUT_OF_SCOPE"
LABELS = {
    "SUPPORTED": "Supported by available evidence",
    "CONTRADICTED": "Contradicted by available evidence",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
    "LOCATION_AMBIGUOUS": "Location ambiguous",
    "DATE_AMBIGUOUS": "Date ambiguous",
    "SOURCE_UNAVAILABLE": "Source unavailable",
    OUT_OF_SCOPE: "Not a checkable claim",
}
ABSTAIN = ("INSUFFICIENT_EVIDENCE", "LOCATION_AMBIGUOUS", "DATE_AMBIGUOUS", "SOURCE_UNAVAILABLE")
RADII_KM = (5, 10, 25, 50)
DATE_UNCERTAIN_DAYS = 3
SOURCE_FAILURES = {"no_key", "api_error", "invalid_response", "no_coverage", "rate_limited", "network_error",
                   "http_error", "not_retrieved"}
SATELLITE_GROUP = "satellite_active_fire"
WATER = ("flood", "hydrology", "drought")
_RETRO_CAP = "refers to an earlier event but no event date"


def _has(value):
    return value not in (None, "")


def source_status(rec, n_records):
    """(available, reason) for the sources that address this claim's category.
    ``available`` is False only when no source returned anything usable."""
    ev = rec.get("evidence") or {}
    cat = rec.get("category")
    if cat == "wildfire":
        statuses = {s: ev.get(f"{s}_status") for s in ("viirs", "modis")}
        if any(v == "ok" for v in statuses.values()):
            return True, "NASA FIRMS returned data for the area and dates"
        failed = {s: v for s, v in statuses.items() if v in SOURCE_FAILURES}
        if n_records:
            return True, "FIRMS was not available, but another source returned observations"
        if failed and set(failed.values()) == {"not_retrieved"}:
            return False, "no satellite observations have been retrieved for this place and date"
        if failed:
            detail = ", ".join(f"{s.upper()} {v}" for s, v in sorted(failed.items()))
            return False, f"NASA FIRMS could not provide data for this place and date ({detail})"
        return False, "NASA FIRMS was not queried for this claim"
    if cat in WATER:
        status = ev.get("source_status")
        if status == "ok" or n_records:
            return True, "a water or weather source returned observations"
        if status == "outside_coverage":
            return False, "USGS stream gauges cover the United States only and no other source returned observations"
        return False, f"no water observation source could be queried ({status or 'not queried'})"
    if n_records:
        return True, "at least one source returned observations"
    return False, "no integrated source returned observations for this place and date"


def decide(rec, fused, cfg=None):
    """Outcome for one claim -> {outcome, outcome_label, outcome_reason, outcome_explanation}."""
    cfg = cfg or ef.load_config()
    verdict = fused.get("verdict")
    n_records = fused.get("n_records") or 0
    caps = fused.get("caps_applied") or []

    def out(outcome, reason):
        return {"outcome": outcome, "outcome_label": LABELS[outcome], "outcome_reason": reason,
                "outcome_explanation": explain(outcome, reason, rec, fused)}

    if rec.get("claim_relevance") != "verifiable_claim":
        return out(OUT_OF_SCOPE, f"the post is not an asserted, checkable environmental claim "
                                 f"({rec.get('claim_relevance') or 'unclassified'})")
    if rec.get("category") not in cfg["checkable_categories"]:
        return out("SOURCE_UNAVAILABLE", f"no integrated evidence source addresses the category "
                                         f"'{rec.get('category')}'")
    if verdict == "CONTRADICTED":
        return out("CONTRADICTED", "a source reported observations that conflict with the specific assertion")
    if verdict == "SUPPORTED":
        groups = ", ".join(fused.get("independent_groups_supporting") or []) or "one source"
        return out("SUPPORTED", f"observations from {groups} match the claimed place and time")

    if not _has(rec.get("latitude")):
        why = "no place name was found in the post" if not rec.get("location_text") \
            else f"the place '{rec.get('location_text')}' could not be resolved to coordinates"
        return out("LOCATION_AMBIGUOUS", why)
    if rec.get("ambiguity_status") == "ambiguous":
        return out("LOCATION_AMBIGUOUS", f"'{rec.get('location_text')}' matches several places; the one used "
                                         f"({rec.get('display_name')}) may not be the place meant")
    if fused.get("location_granularity") == "region":
        return out("LOCATION_AMBIGUOUS", f"'{rec.get('location_text')}' is a state- or country-sized area, too "
                                         "coarse to match against point observations")

    if not rec.get("event_date"):
        return out("DATE_AMBIGUOUS", "no event date could be resolved")
    if any(_RETRO_CAP in c for c in caps) or any(_RETRO_CAP in c for c in _context_caps(rec, fused)):
        return out("DATE_AMBIGUOUS", "the post refers to an earlier event without a resolvable date, so evidence "
                                     "could only be matched to the posting date")
    if int(rec.get("date_uncertainty_days") or 0) >= DATE_UNCERTAIN_DAYS:
        return out("DATE_AMBIGUOUS", f"the date expression '{rec.get('date_expression')}' is vague "
                                     f"(+/- {rec.get('date_uncertainty_days')} days)")

    available, why = source_status(rec, n_records)
    if not available:
        return out("SOURCE_UNAVAILABLE", why)
    if verdict == "PARTIALLY_SUPPORTED":
        reason = ("some observations are consistent with the claim but "
                  + ("the post is a forecast, warning or question rather than a report" if caps
                     else "they are indirect or too weak to decide"))
        return out("INSUFFICIENT_EVIDENCE", reason)
    return out("INSUFFICIENT_EVIDENCE", "sources returned data but no observation matches the claimed place and "
                                        "time; missing observations are not evidence that the event did not occur")


def _context_caps(rec, fused):
    statuses = set(fused.get("temporal_statuses") or [])
    if rec.get("date_method") == "publication_date" and "retrospective" in statuses \
            and "current_observation" not in statuses:
        return ["the post refers to an earlier event but no event date could be resolved"]
    return []


def explain(outcome, reason, rec, fused):
    parts = [f"{LABELS[outcome]}: {reason}."]
    if outcome == OUT_OF_SCOPE:
        return parts[0]
    place = rec.get("display_name") or rec.get("location_text")
    if place and _has(rec.get("latitude")):
        parts.append(f"Place used: {place}.")
    if rec.get("event_date"):
        how = {"publication_date": "taken from the posting date"}.get(rec.get("date_method"),
                                                                     f"from '{rec.get('date_expression')}'")
        parts.append(f"Event date used: {rec.get('event_date')} ({how}).")
    n = fused.get("n_records") or 0
    if n:
        parts.append(f"{n} observation(s) examined: {fused.get('n_supporting', 0)} supporting, "
                     f"{fused.get('n_context', 0)} context, {fused.get('n_contradicting', 0)} contradicting.")
        best = next((e for e in fused.get("evidence") or [] if e.get("relation") == "supports"), None)
        if best:
            dist = f"{best['distance_km']:.1f} km" if best.get("distance_km") is not None else "distance not recorded"
            parts.append(f"Strongest: {best.get('source')} ({best.get('product')}), {dist} from the claimed place, "
                         f"observed {best.get('observation_time')}.")
    else:
        parts.append("No observation is attached to this claim.")
    if fused.get("heuristic_evidence_score") is not None:
        parts.append(f"Heuristic evidence score {fused['heuristic_evidence_score']:.2f} "
                     "(uncalibrated; not a probability).")
    return " ".join(parts)


def apply_thresholds(records, radius_km, hours, groups=(SATELLITE_GROUP,)):
    """Records with the supports/neutral relation recomputed for another
    radius and time window. Only point observations with a recorded distance
    in ``groups`` are changed; nothing is added or removed."""
    out = []
    for r in records:
        if r.independence_group in groups and r.distance_km is not None and r.relation in ("supports", "neutral"):
            match = r.distance_km <= radius_km and r.time_offset_hours is not None \
                and abs(r.time_offset_hours) <= hours
            r = replace(r, relation="supports" if match else "neutral")
        out.append(r)
    return out


def config_for(cfg, radius_km=None, hours=None, groups=(SATELLITE_GROUP,)):
    """Fusion config whose matching window for ``groups`` is the requested one."""
    if radius_km is None and hours is None:
        return cfg
    new_groups = dict(cfg["groups"])
    for g in groups:
        new_groups[g] = dict(new_groups[g], **({"radius_km": float(radius_km)} if radius_km is not None else {}),
                             **({"hours": float(hours)} if hours is not None else {}))
    return dict(cfg, groups=new_groups)


def assess(rec, records, cfg=None, context=None, radius_km=None, hours=None, groups=None):
    """Fuse and decide in one call. Returns the fusion result with the outcome fields added."""
    cfg = cfg or ef.load_config()
    if radius_km is not None or hours is not None:
        base = cfg["groups"][SATELLITE_GROUP]
        radius_km = float(radius_km if radius_km is not None else base["radius_km"])
        hours = float(hours if hours is not None else base["hours"])
        records = apply_thresholds(records, radius_km, hours)
        cfg = config_for(cfg, radius_km, hours)
    fused = ef.fuse(rec, records, cfg, context, groups=groups)
    return {**fused, **decide(rec, fused, cfg)}
