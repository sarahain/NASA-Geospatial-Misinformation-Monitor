"""End-to-end scientific verification pipeline (Weeks 5-6).

    post -> environmental classification -> claim extraction -> location
    extraction -> date extraction -> scientific source selection ->
    geospatial/temporal evidence matching -> evidence assessment -> record

Source routing (only scientifically appropriate comparisons are made):
    wildfire                      -> NASA FIRMS VIIRS + MODIS (satellite_verification)
    flood / hydrology / drought   -> USGS Water Data continuous + daily (water_verification)
    severe_weather, air_quality,
    land_change                   -> no integrated source yet -> "Not verifiable using integrated sources"

Verdicts: Supported | Contradicted | Inconclusive | Insufficient evidence |
Not verifiable using integrated sources. Missing observations never yield
"Contradicted". Original posts/annotations are read-only; output goes to
``data/processed/claim_verification.jsonl`` (git-ignored, contains post text)
and is resumable: already-processed claim IDs are skipped.

Batch use (CPU-only, restartable; suitable for Slurm array jobs):
    python src/claim_pipeline.py --limit 200 [--shard 0 --num-shards 4]
"""
import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import date_extraction
import http_utils
import env_terms
import satellite_verification as sv
import water_verification as wv
import weather_verification as wth

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
DEFAULT_INPUT = PROCESSED / "x_llm_annotated.csv"
DEFAULT_OUTPUT = PROCESSED / "claim_verification.jsonl"
PIPELINE_VERSION = "claim_pipeline-1.0"
log = logging.getLogger("claim_pipeline")

FIRMS_TO_VERDICT = {
    "SUPPORTED": "Supported",
    "NO_NEARBY_DETECTION": "Inconclusive",          # absence of detections is not disproof
    "NO_SATELLITE_COVERAGE": "Insufficient evidence",
    "API_ERROR": "Insufficient evidence",
    "LOCATION_UNRESOLVED": "Insufficient evidence",
    "NOT_APPLICABLE_NON_FIRE": "Not verifiable using integrated sources",
}
WATER_CATEGORIES = {"flood", "hydrology", "drought"}
UNINTEGRATED = {
    "air_quality": "Air-quality observations (EPA AirNow / NASA TEMPO) are not yet integrated.",
    "land_change": "Land-cover change data (GLOBE Land Cover / Landsat) are not yet integrated.",
}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def detect_language(text):
    """Best-effort language code (langdetect) for provenance; None if undetectable."""
    if not text or not str(text).strip():
        return None
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        code = detect(str(text)[:2000])
        return code if len(code) <= 3 else None
    except Exception:  # noqa: BLE001 - detection failure must not break verification
        return None


def _base(post, cls, dt):
    return {
        "claim_id": str(post.get("post_id") or post.get("claim_id") or ""),
        "original_claim": post.get("text", ""),
        "platform": post.get("platform") or "X",
        "published_at": post.get("created_at"),
        "llm_claim": post.get("llm_claim"),
        "category": cls["final_category"],
        "rule_categories": cls["categories"],
        "llm_category": cls["llm_category"],
        "rule_llm_agree": cls["rule_llm_agree"],
        "claim_relevance": cls["final_relevance"],
        "classification_reason": cls["reason"],
        "water_direction": cls["water_direction"],
        "event_date": dt["event_date"] if dt else None,
        "date_expression": dt.get("expression") if dt else None,
        "date_method": dt.get("method") if dt else None,
        "date_uncertainty_days": dt.get("uncertainty_days") if dt else None,
        "location_text": post.get("llm_location") or (cls["regional_places"][0] if cls["regional_places"] else None),
        "latitude": None, "longitude": None, "location_confidence": None, "ambiguity_status": None,
        "scientific_sources": None, "observation_ids": [], "distance_km": None, "temporal_difference_hours": None,
        "language": detect_language(post.get("text", "")),
        "measurements": [], "limitations": [], "uncertainty": None, "verdict": None, "explanation": "",
        "evidence": {}, "model_version": f"{PIPELINE_VERSION}+{env_terms.VERSION}+{wv.VERSION}",
        "processed_at": _now(),
        # manual review never overwrites the automated verdict
        "review_status": "pending", "reviewer_verdict": None, "reviewer_note": None,
    }


def verify_post(post, geocode_fn=None, usgs_client=None, firms_fetch=None, firms_enabled=None, today=None):
    cls = env_terms.combine_with_existing(post.get("text", ""), post.get("llm_hazard_type"), post.get("llm_stance"))
    try:
        dt = date_extraction.extract_event_date(post.get("text", ""), post.get("created_at")) \
            if post.get("created_at") else None
    except ValueError:
        dt = None
    rec = _base(post, cls, dt)
    cat = rec["category"]

    if cls["final_relevance"] != "verifiable_claim":
        rec.update(verdict="Not verifiable using integrated sources",
                   explanation=f"Not an asserted, checkable environmental claim ({cls['final_relevance']}: {cls['reason']}).")
        return rec
    if cat in UNINTEGRATED or cat is None:
        rec.update(verdict="Not verifiable using integrated sources",
                   explanation=UNINTEGRATED.get(cat, "No environmental category could be assigned."))
        return rec
    if rec["language"] and rec["language"] != "en":
        rec["limitations"].append(f"Post detected as '{rec['language']}'; English-tuned claim "
                                  "extraction may have missed claims.")

    geocode_fn = geocode_fn or sv.resolve_location
    if post.get("latitude") not in (None, "") and post.get("longitude") not in (None, ""):
        coords = {"latitude": float(post["latitude"]), "longitude": float(post["longitude"]),
                  "location_confidence": post.get("location_confidence") or 1.0, "ambiguity_status": "provided"}
    else:
        coords = geocode_fn(rec["location_text"], post.get("text", "")) if rec["location_text"] else None
    if coords:
        rec.update({k: coords.get(k) for k in ("latitude", "longitude", "location_confidence", "ambiguity_status")})
        rec["display_name"] = coords.get("display_name")

    if cat == "severe_weather":
        w = wth.verify_weather_claim({"claim_id": rec["claim_id"], "text": post.get("text", ""),
                                      "latitude": coords["latitude"] if coords else None,
                                      "longitude": coords["longitude"] if coords else None,
                                      "event_date": rec["event_date"],
                                      "uncertainty_days": rec["date_uncertainty_days"]})
        for k in ("scientific_sources", "verdict", "explanation", "measurements",
                  "limitations", "uncertainty"):
            rec[k] = w.get(k)
        rec["evidence"] = w.get("evidence", {})
        return rec

    if cat == "wildfire":
        row = dict(post, llm_hazard_type=post.get("llm_hazard_type") or "wildfire",
                   llm_location=rec["location_text"] or "provided coordinates")
        if str(row["llm_hazard_type"]).lower() not in sv.FIRE_TYPES:
            row["llm_hazard_type"] = "wildfire"
        if firms_enabled is None:
            import firms
            firms_enabled = bool(firms.get_map_key())
        fr, _ = sv.verify_row(row, geocode_fn=lambda *_: coords, fetch_fn=firms_fetch, firms_enabled=firms_enabled)
        rec.update({"scientific_sources": fr.get("evidence_source"), "verdict": FIRMS_TO_VERDICT.get(fr["verdict"], "Inconclusive"),
                    "explanation": fr.get("explanation", ""), "distance_km": fr.get("nearest_detection_km") or None,
                    "temporal_difference_hours": fr.get("nearest_detection_hours") or None,
                    "uncertainty": "moderate" if fr["verdict"] == "SUPPORTED" else "high",
                    "evidence": {k: v for k, v in fr.items() if k.startswith(("viirs_", "modis_")) or k in (
                        "verdict", "evidence_score", "matched_sensors")}})
        if not firms_enabled:
            rec["limitations"].append("FIRMS_MAP_KEY not set; satellite evidence not queried.")
        rec["limitations"].append("FIRMS misses small/short or cloud-obscured fires; no detection is not disproof.")
        return rec

    if not coords or not rec["event_date"]:
        rec.update(verdict="Insufficient evidence", scientific_sources="USGS Water Data OGC API v1",
                   explanation="Location or date could not be resolved, so no gauge could be matched.")
        return rec
    w = wv.verify_water_claim({"claim_id": rec["claim_id"], "text": post.get("text", ""),
                               "latitude": coords["latitude"], "longitude": coords["longitude"],
                               "event_date": rec["event_date"], "category": cat,
                               "water_direction": cls["water_direction"],
                               "uncertainty_days": rec["date_uncertainty_days"]}, client=usgs_client, today=today)
    for k in ("scientific_sources", "observation_ids", "distance_km", "temporal_difference_hours", "measurements",
              "limitations", "uncertainty", "verdict", "explanation"):
        rec[k] = w.get(k)
    rec["evidence"] = {k: w.get(k) for k in ("station_id", "station_name", "station_url", "hydrologic_relevance",
                                              "parameter_code", "parameter", "unit", "series_kind", "trend",
                                              "historical_context", "peak_value", "peak_time", "approval_status",
                                              "source_url", "retrieved_at", "source_status") if k in w}
    # Non-US / no-gauge fallback: Open-Meteo precipitation gives honest context
    # (never upgrades to Supported on its own).
    if rec["verdict"] == "Insufficient evidence" and rec["event_date"]:
        pc = wth.precip_context(coords["latitude"], coords["longitude"], rec["event_date"],
                                rec["date_uncertainty_days"])
        if pc:
            heavy = pc["max_daily_mm"] >= wth.HEAVY_RAIN_MM
            rec["evidence"]["precipitation_context"] = pc
            rec["scientific_sources"] = (rec["scientific_sources"] or "") + "; Open-Meteo archive (ERA5)"
            rec["verdict"] = "Inconclusive"
            rec["uncertainty"] = "high"
            rec["explanation"] = (
                f"No usable gauge coverage. Open-Meteo shows up to {pc['max_daily_mm']:.1f} mm "
                f"precipitation on {pc['date']} - "
                + ("consistent with flood-producing rain, but grid data cannot confirm flooding at the claimed place."
                   if heavy else
                   "below heavy-rain thresholds; weak evidence either way."))
            rec["limitations"].append("Precipitation context only; no stream gauge or flood observation.")
    return rec


# ------------------------------------------------------------------ batch
def load_done(path):
    done = set()
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                done.add(json.loads(line)["claim_id"])
            except (ValueError, KeyError):
                continue
    return done


def run(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT, limit=None, shard=0, num_shards=1,
        only_hazard=True, wait_on_quota=True, max_quota_wait=3700, sleep=time.sleep, **kwargs):
    """``wait_on_quota``: when a source's quota is exhausted (HTTP 429 with a
    long Retry-After) sleep until it resets and retry the same post, instead of
    writing a bogus "Insufficient evidence"; otherwise stop the batch (resumable)."""
    with open(input_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if only_hazard:
        rows = [r for r in rows if str(r.get("llm_is_hazard_claim", "true")).lower() in ("true", "1", "yes")]
    rows = [r for i, r in enumerate(rows) if i % num_shards == shard]
    done = load_done(output_path)
    todo = [r for r in rows if str(r.get("post_id")) not in done][:limit]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    counts, t0 = {}, time.time()
    log.info(json.dumps({"event": "start", "rows": len(rows), "already_done": len(done), "todo": len(todo)}))
    with open(output_path, "a", encoding="utf-8") as out:
        for i, row in enumerate(todo, 1):
            while True:
                try:
                    rec = verify_post(row, **kwargs)
                    break
                except http_utils.QuotaExhausted as exc:
                    log.warning(json.dumps({"event": "quota_exhausted", "url": exc.url, "retry_after_s": exc.retry_after,
                                            "post_id": row.get("post_id"), "waiting": wait_on_quota}))
                    if not wait_on_quota:
                        rec = None
                        break
                    sleep(min(exc.retry_after, max_quota_wait) + 5)
                except Exception as exc:
                    rec = exc
                    break
            if rec is None:
                counts["paused_on_quota"] = 1
                break
            if isinstance(rec, Exception):
                exc = rec   # one bad row must not kill a long batch
                log.error(json.dumps({"event": "row_error", "post_id": row.get("post_id"), "error": repr(exc)[:300]}))
                continue
            out.write(json.dumps(rec, default=str) + "\n")
            out.flush()                 # checkpoint after every record
            counts[rec["verdict"]] = counts.get(rec["verdict"], 0) + 1
            if i % 25 == 0:
                log.info(json.dumps({"event": "progress", "done": i, "of": len(todo), "elapsed_s": round(time.time() - t0, 1)}))
    paused = bool(counts.pop("paused_on_quota", 0))
    summary = {"event": "paused_on_quota" if paused else "finish", "processed": sum(counts.values()), "verdicts": counts,
               "elapsed_s": round(time.time() - t0, 1), "output": str(output_path)}
    log.info(json.dumps(summary))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--all-posts", action="store_true", help="include posts the LLM marked as non-hazard")
    ap.add_argument("--no-wait-on-quota", action="store_true",
                    help="stop (resumable) instead of sleeping when an API quota is exhausted")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    if not Path(a.input).exists():
        log.error(json.dumps({"event": "missing_input", "path": a.input}))
        return 2
    run(a.input, a.output, a.limit, a.shard, a.num_shards, only_hazard=not a.all_posts,
        wait_on_quota=not a.no_wait_on_quota)
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    sys.exit(main())
