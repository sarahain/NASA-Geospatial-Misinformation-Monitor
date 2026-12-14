"""Unified claim-verification pipeline (Weeks 9-10).

Connects the modules built in Weeks 2-8 into one resumable run. Every stage
writes its own JSONL file, so each can be inspected and evaluated on its own:

    01_ingest      read posts, validate ids / text / timestamps, record provenance
    02_preprocess  normalise text, language, exact-duplicate grouping
    03_ner         named entities (spaCy on CPU, or a transformer on MPS/CUDA)
    04_event       environmental event classification (rules + existing annotation)
    05_location    choose the place expression to resolve
    06_date        event date and its uncertainty
    07_geocode     coordinates, confidence, ambiguity (cached; network only if --online)
    08_evidence    satellite and environmental observations for the claim's own dates
    09_verify      spatial/temporal matching, evidence fusion, six-way outcome
    report         stage counts, timings, memory, outcome table (no post text)

    python src/pipeline.py --profile demo
    python src/pipeline.py --profile research --workers 4
    python src/pipeline.py --profile demo --online          # may geocode / query sources
    python src/pipeline.py --profile demo --fresh           # discard checkpoints

Interrupted runs resume: records already written by a stage are skipped, a
truncated last line is repaired, and records that failed are retried.

Evidence is never fetched for "now": stage 08 reuses observations that were
retrieved for the claim's own place and event date (``claim_verification.jsonl``,
stored FIRMS detections, ``data/evidence/live_evidence.jsonl``). If the place
or date resolved in this run differs from the one the stored evidence was
retrieved for, the stored evidence is not used; offline the claim then ends as
SOURCE_UNAVAILABLE rather than being matched against the wrong observations.
"""
import argparse
import csv
import json
import logging
import os
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import date_extraction  # noqa: E402
import dedup  # noqa: E402
import device as dev  # noqa: E402
import env_terms  # noqa: E402
import evidence_adapters as ea  # noqa: E402
import evidence_fusion as ef  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import parallel_runner  # noqa: E402
import paths  # noqa: E402
import verification_outcomes as vo  # noqa: E402

log = logging.getLogger("pipeline")
CONFIG_PATH = paths.CONFIGS / "pipeline.yaml"
RUNS_DIR = paths.PROCESSED / "pipeline"
STAGES = ("01_ingest", "02_preprocess", "03_ner", "04_event", "05_location", "06_date", "07_geocode",
          "08_evidence", "09_verify")
ID = "post_id"
COORD_TOLERANCE_DEG = 1e-3


class Interrupted(Exception):
    """Raised by the test hook to simulate a job killed mid-stage."""


def load_config(path=CONFIG_PATH, profile="demo", overrides=None):
    cfg = yaml.safe_load(Path(path).read_text())
    if profile not in cfg["profiles"]:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(cfg['profiles'])}")
    run = {"profile": profile, **cfg["profiles"][profile], "input": cfg["input"],
           "fallback_input": cfg["fallback_input"], **cfg["compute"], **cfg["network"], **cfg["matching"],
           "version": cfg["version"]}
    for k, v in (overrides or {}).items():
        if v is not None:
            run[k] = v
    run["workers"] = dev.worker_count(None if run["workers"] in (None, "auto") else run["workers"])
    run["device"], run["device_note"] = dev.select_device(run["device"])
    return run


def rss_mb():
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1)
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------- input
def read_input(cfg):
    """(rows, origin). Falls back to the synthetic fixture when the private corpus is absent."""
    path = Path(cfg["input"])
    path = path if path.is_absolute() else paths.ROOT / path
    origin = "LIVE_API (X API v2)"
    if not path.exists():
        path = paths.ROOT / cfg["fallback_input"]
        origin = "SYNTHETIC (test fixture)"
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if cfg.get("limit") and len(rows) > cfg["limit"]:
        rng = random.Random(cfg.get("seed", 0))
        rows = sorted(rng.sample(rows, cfg["limit"]), key=lambda r: str(r.get(ID)))
    return rows, origin, path


# ------------------------------------------------------------------ stages
def ingest(row, origin=None):
    pid, text = str(row.get(ID) or "").strip(), str(row.get("text") or "").strip()
    reason = None
    if not pid:
        reason = "missing post id"
    elif not text:
        reason = "empty text"
    else:
        try:
            date_extraction._as_datetime(row.get("created_at"))
        except (ValueError, TypeError):
            reason = "missing or unparseable timestamp"
    origin = row.get("data_origin") or ("SYNTHETIC (test fixture)" if text.startswith("SYNTHETIC") else origin)
    return {ID: pid or f"invalid-{abs(hash(text)) % 10 ** 8}", "text": text, "created_at": row.get("created_at"),
            "data_origin": origin, "valid": reason is None, "invalid_reason": reason,
            "llm_hazard_type": row.get("llm_hazard_type"), "llm_location": row.get("llm_location"),
            "llm_stance": row.get("llm_stance"), "llm_is_hazard_claim": row.get("llm_is_hazard_claim"),
            "provided_latitude": row.get("latitude"), "provided_longitude": row.get("longitude")}


def preprocess(rec, first_by_hash=None):
    import claim_pipeline
    h = dedup.text_hash(rec["text"])
    first = (first_by_hash or {}).get(h, rec[ID])
    return {ID: rec[ID], "normalized_text": dedup.normalize(rec["text"]), "text_hash": h,
            "language": claim_pipeline.detect_language(rec["text"]), "is_repost": dedup.is_repost(rec["text"]),
            "duplicate_of": first if first != rec[ID] else None}


def classify(rec):
    cls = env_terms.combine_with_existing(rec["text"], rec.get("llm_hazard_type"), rec.get("llm_stance"))
    return {ID: rec[ID], "category": cls["final_category"], "rule_categories": cls["categories"],
            "llm_category": cls["llm_category"], "rule_llm_agree": cls["rule_llm_agree"],
            "claim_relevance": cls["final_relevance"], "classification_reason": cls["reason"],
            "water_direction": cls["water_direction"], "regional_places": cls["regional_places"]}


def choose_location(rec):
    """Same precedence as the Weeks 5-6 pipeline, with NER as a further fallback."""
    for source, value in (("existing_annotation", rec.get("llm_location")),
                          ("regional_alias", (rec.get("regional_places") or [None])[0]),
                          ("ner", (rec.get("locations") or [None])[0])):
        if value and str(value).strip() and str(value).strip().lower() not in ("none", "nan", "unknown"):
            return {ID: rec[ID], "location_text": str(value).strip(), "location_source": source}
    return {ID: rec[ID], "location_text": None, "location_source": None}


def extract_date(rec):
    try:
        dt = date_extraction.extract_event_date(rec["text"], rec["created_at"])
    except (ValueError, TypeError):
        return {ID: rec[ID], "event_date": None, "date_method": None, "date_expression": None,
                "date_uncertainty_days": None, "date_status": "unparseable timestamp"}
    return {ID: rec[ID], "event_date": dt["event_date"], "date_method": dt["method"],
            "date_expression": dt["expression"], "date_uncertainty_days": dt["uncertainty_days"],
            "date_status": "ok"}


class NotCached(Exception):
    pass


def _cached_candidates(query):
    import geocode
    if query in geocode._candidate_cache:
        return geocode._candidate_cache[query]
    raise NotCached(query)


def geocode_stage(rec, online=False):
    import geocode
    import satellite_verification as sv
    out = {ID: rec[ID], "latitude": None, "longitude": None, "display_name": None, "location_confidence": None,
           "ambiguity_status": None, "geocode_status": None, "retryable": False}
    if rec.get("provided_latitude") not in (None, "") and rec.get("provided_longitude") not in (None, ""):
        try:
            lat, lon = float(rec["provided_latitude"]), float(rec["provided_longitude"])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError
            return {**out, "latitude": lat, "longitude": lon, "location_confidence": 1.0,
                    "ambiguity_status": "provided", "geocode_status": "provided_coordinates"}
        except ValueError:
            out["geocode_status"] = "invalid provided coordinates ignored"
    if not rec.get("location_text"):
        return {**out, "geocode_status": "no_location_text"}
    try:
        coords = sv.resolve_location(rec["location_text"], rec.get("text", ""),
                                     candidates_fn=geocode.geocode_candidates if online else _cached_candidates)
    except NotCached:
        return {**out, "geocode_status": "not_cached_offline", "retryable": True}
    if not coords:
        return {**out, "geocode_status": "unresolved"}
    return {**out, **{k: coords.get(k) for k in ("latitude", "longitude", "display_name", "location_confidence",
                                                 "ambiguity_status")}, "geocode_status": "resolved"}


def _same_place_and_date(rec, stored):
    if stored.get("latitude") in (None, "") or rec.get("latitude") in (None, ""):
        return stored.get("latitude") in (None, "") and rec.get("latitude") in (None, "")
    return (abs(float(stored["latitude"]) - float(rec["latitude"])) <= COORD_TOLERANCE_DEG
            and abs(float(stored["longitude"]) - float(rec["longitude"])) <= COORD_TOLERANCE_DEG
            and str(stored.get("event_date")) == str(rec.get("event_date")))


def _pipeline_record(rec):
    """The record shape the fusion engine expects, from this run's stages."""
    return {"claim_id": rec[ID], "original_claim": rec.get("text"), "published_at": rec.get("created_at"),
            "category": rec.get("category"), "claim_relevance": rec.get("claim_relevance"),
            "event_date": rec.get("event_date"), "date_method": rec.get("date_method"),
            "date_expression": rec.get("date_expression"), "date_uncertainty_days": rec.get("date_uncertainty_days"),
            "location_text": rec.get("location_text"), "latitude": rec.get("latitude"),
            "longitude": rec.get("longitude"), "display_name": rec.get("display_name"),
            "location_confidence": rec.get("location_confidence"), "ambiguity_status": rec.get("ambiguity_status"),
            "water_direction": rec.get("water_direction"), "evidence": {}, "measurements": [], "verdict": None}


def _observation(r, status):
    d = r.to_dict()
    return {**d, "retrieval_status": status, "source": d["source_name"]}


_STORES = {}


def stores():
    if not _STORES:
        _STORES.update(ef.load_stores(), claims={str(c["claim_id"]): c for c in ef.load_claims()})
    return _STORES


def evidence_stage(rec, online=False, store=None):
    """Observations for one claim, each with source, observation time,
    coordinates, measurement and how it was retrieved."""
    store = store or stores()
    out = {ID: rec[ID], "retrieval": None, "sources_status": {}, "observations": [], "pipeline_record": None,
           "retryable": False}
    if rec.get("claim_relevance") != "verifiable_claim":
        return {**out, "retrieval": "not_applicable", "pipeline_record": _pipeline_record(rec)}
    stored = store["claims"].get(rec[ID])
    if stored and stored.get("category") == rec.get("category") and _same_place_and_date(rec, stored):
        records = ef.gather(stored, store)
        ev = stored.get("evidence") or {}
        status = {k: ev.get(k) for k in ("viirs_status", "modis_status", "source_status") if ev.get(k) is not None}
        live = store["live"].get(rec[ID])
        if live:
            status["live_sources_queried"] = live.get("sources_queried")
        return {**out, "retrieval": "cached_historical", "sources_status": status,
                "observations": [_observation(r, "cached_historical") for r in records], "pipeline_record": stored}
    prec = _pipeline_record(rec)
    if not online:
        why = "no stored evidence for this claim" if not stored else \
            "place, date or category resolved in this run differs from the one stored evidence was retrieved for"
        prec["evidence"] = {"viirs_status": "not_retrieved", "modis_status": "not_retrieved",
                            "source_status": "not_retrieved"}
        return {**out, "retrieval": "not_retrieved_offline", "sources_status": {"note": why},
                "pipeline_record": prec, "retryable": True}
    import claim_pipeline
    import http_utils
    post = {"post_id": rec[ID], "text": rec["text"], "created_at": rec["created_at"],
            "llm_hazard_type": rec.get("llm_hazard_type"), "llm_stance": rec.get("llm_stance"),
            "llm_location": rec.get("location_text"), "latitude": rec.get("latitude"),
            "longitude": rec.get("longitude")}
    try:
        fresh = claim_pipeline.verify_post(post)
    except (http_utils.SourceError, OSError) as exc:
        prec["evidence"] = {"viirs_status": "api_error", "modis_status": "api_error", "source_status": "api_error"}
        return {**out, "retrieval": "failed", "sources_status": {"error": f"{type(exc).__name__}: {exc}"[:200]},
                "pipeline_record": prec, "retryable": True}
    records = ea.stored_records(fresh, det_store={}, floodnet={})
    ev = fresh.get("evidence") or {}
    return {**out, "retrieval": "retrieved_now_for_event_date",
            "sources_status": {k: ev.get(k) for k in ("viirs_status", "modis_status", "source_status") if k in ev},
            "observations": [_observation(r, "retrieved_now_for_event_date") for r in records],
            "pipeline_record": fresh}


def verify_stage(rec, cfg=None, radius_km=None, hours=None, units=None):
    cfg = cfg or ef.load_config()
    prec = rec["pipeline_record"]
    records = [ea.record_from_dict(o) for o in rec.get("observations") or []]
    ctx = ef.claim_context(prec, units if units is not None else stores()["units"], cfg)
    res = vo.assess(prec, records, cfg, ctx, radius_km=radius_km, hours=hours)
    res[ID] = rec[ID]
    res["evidence_retrieval"] = rec.get("retrieval")
    return res


# ----------------------------------------------------------------- running
def _fail_hook(fn, fail_after):
    """Test hook: raise Interrupted after ``fail_after`` successful records."""
    if fail_after is None:
        return fn
    state = {"n": 0}

    def wrapped(rec, **kw):
        if state["n"] >= fail_after:
            raise Interrupted(f"simulated interruption after {fail_after} records")
        state["n"] += 1
        return fn(rec, **kw)
    return wrapped


def run_stage(name, fn, records, out_dir, batch_size=64, retry=False, fail_after=None, **kwargs):
    """Run one stage with checkpointing. Returns stage statistics."""
    out_path = Path(out_dir) / f"{name}.jsonl"
    if retry and out_path.exists():
        kept = [r for r in paths.read_jsonl(out_path) if not r.get("retryable")]
        paths.atomic_write_jsonl(out_path, kept)
    t0, mem0 = time.perf_counter(), rss_mb()
    stats = _run_partition(_fail_hook(fn, fail_after), records, out_path, batch_size, kwargs)
    stats.update(stage=name, seconds=round(time.perf_counter() - t0, 3), rss_mb_before=mem0, rss_mb_after=rss_mb())
    return stats


def _run_partition(fn, records, out_path, batch_size, kwargs):
    """parallel_runner.run_partition, but an Interrupted/KeyboardInterrupt
    stops the stage after flushing what was written."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parallel_runner._repair(out_path)
    done = parallel_runner.done_ids(out_path, ID)
    todo = [r for r in records if str(r.get(ID)) not in done]
    failures, written, interrupted = [], 0, None
    with open(out_path, "a", encoding="utf-8") as out:
        try:
            for i, rec in enumerate(todo, 1):
                try:
                    result = fn(rec, **kwargs)
                except (Interrupted, KeyboardInterrupt) as exc:
                    interrupted = repr(exc)
                    break
                except Exception as exc:  # noqa: BLE001 - one bad record must not stop the stage
                    failures.append({ID: rec.get(ID), "error": repr(exc)[:300]})
                    continue
                out.write(paths.dumps_line(result) + "\n")
                written += 1
                if i % batch_size == 0:
                    out.flush()
                    os.fsync(out.fileno())
        finally:
            out.flush()
            os.fsync(out.fileno())
    failed_path = out_path.with_suffix(".failed.jsonl")
    if failures:
        paths.atomic_write_jsonl(failed_path, failures)
    elif failed_path.exists():
        failed_path.unlink()
    return {"records": len(records), "skipped_done": len(records) - len(todo), "written": written,
            "failed": len(failures), "interrupted": interrupted}


def ner_stage(records, out_dir, cfg):
    """Batched NER. spaCy runs on CPU (optionally several processes); the
    transformer models use the selected device."""
    import nlp_batch
    out_path = Path(out_dir) / "03_ner.jsonl"
    parallel_runner._repair(out_path)
    done = parallel_runner.done_ids(out_path, ID)
    todo = [r for r in records if r[ID] not in done]
    t0, mem0 = time.perf_counter(), rss_mb()
    model, used_device, note = cfg["ner_model"], "cpu", ""
    written = 0
    if todo:
        kind = nlp_batch.MODELS[model]["kind"]
        try:
            runner = nlp_batch.Runner(model, device=cfg["device"] if kind != "spacy" else None,
                                      batch_size=cfg["transformer_batch_size"] if kind != "spacy" else cfg["batch_size"],
                                      n_process=cfg["workers"] if len(todo) >= cfg["parallel_min_records"] else 1)
        except Exception as exc:  # noqa: BLE001 - model weights missing / offline: fall back to spaCy on CPU
            note = f"{model} unavailable ({type(exc).__name__}); used spacy_sm on cpu"
            model = "spacy_sm"
            runner = nlp_batch.Runner(model, batch_size=cfg["batch_size"])
        used_device = runner.device
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as out:
            for start in range(0, len(todo), 512):
                chunk = todo[start:start + 512]
                for rec, locs in zip(chunk, runner.locations([r["text"] for r in chunk])):
                    out.write(paths.dumps_line({ID: rec[ID], "locations": locs, "ner_model": model,
                                                "ner_device": used_device}) + "\n")
                    written += 1
                out.flush()
                os.fsync(out.fileno())
    return {"stage": "03_ner", "records": len(records), "skipped_done": len(records) - len(todo), "written": written,
            "failed": 0, "interrupted": None, "seconds": round(time.perf_counter() - t0, 3), "model": model,
            "device": used_device, "note": note, "rss_mb_before": mem0, "rss_mb_after": rss_mb()}


def _merge(state, out_dir, name):
    for r in paths.read_jsonl(Path(out_dir) / f"{name}.jsonl"):
        if r.get(ID) in state:
            state[r[ID]].update(r)


def run(profile="demo", overrides=None, fresh=False, config_path=CONFIG_PATH, out_dir=None, rows=None,
        fail_after=None, store=None, report_dir=None):
    """Run every stage. ``fail_after`` = {stage: n} simulates an interruption (tests)."""
    cfg = load_config(config_path, profile, overrides)
    out_dir = Path(out_dir or RUNS_DIR / profile)
    if fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fail_after = fail_after or {}
    fusion_cfg = ef.load_config()
    started, t_all = datetime.now(timezone.utc), time.perf_counter()
    if rows is None:
        rows, origin, input_path = read_input(cfg)
    else:
        origin, input_path = "provided rows", None
    stats = []

    def stage(name, fn, records, **kw):
        if cfg.get("max_memory_gb") and (rss_mb() or 0) / 1000 > cfg["max_memory_gb"]:
            raise MemoryError(f"resident memory above max_memory_gb={cfg['max_memory_gb']} before stage {name}")
        s = run_stage(name, fn, records, out_dir, cfg["batch_size"], fail_after=fail_after.get(name), **kw)
        stats.append(s)
        log.info(json.dumps({"event": "stage", **s}))
        if s["interrupted"]:
            raise Interrupted(f"{name}: {s['interrupted']}")
        return s

    # 01 ingest: de-duplicate ids, keep invalid rows in the file but out of later stages
    seen, unique_rows, duplicate_ids = set(), [], 0
    for r in rows:
        key = str(r.get(ID) or "").strip()
        if key and key in seen:
            duplicate_ids += 1
            continue
        seen.add(key)
        unique_rows.append(r)
    ingested = [ingest(r, origin) for r in unique_rows]
    stage("01_ingest", lambda rec: rec, ingested)
    state = {r[ID]: dict(r) for r in ingested if r["valid"]}
    valid = list(state.values())

    first_by_hash = {}
    for r in valid:
        first_by_hash.setdefault(dedup.text_hash(r["text"]), r[ID])
    stage("02_preprocess", preprocess, valid, first_by_hash=first_by_hash)
    _merge(state, out_dir, "02_preprocess")

    s = ner_stage(valid, out_dir, cfg)
    stats.append(s)
    log.info(json.dumps({"event": "stage", **s}))
    _merge(state, out_dir, "03_ner")

    for name, fn in (("04_event", classify), ("05_location", choose_location), ("06_date", extract_date)):
        stage(name, fn, list(state.values()))
        _merge(state, out_dir, name)

    geo_path = out_dir / "07_geocode.jsonl"
    if cfg["online"] and geo_path.exists():
        paths.atomic_write_jsonl(geo_path, [r for r in paths.read_jsonl(geo_path) if not r.get("retryable")])
    stage("07_geocode", geocode_stage, list(state.values()), online=cfg["online"])
    _merge(state, out_dir, "07_geocode")

    ev_path = out_dir / "08_evidence.jsonl"
    if cfg["online"] and ev_path.exists():
        paths.atomic_write_jsonl(ev_path, [r for r in paths.read_jsonl(ev_path) if not r.get("retryable")])
    store = store or stores()
    stage("08_evidence", evidence_stage, list(state.values()), online=cfg["online"], store=store)
    evidence = {r[ID]: r for r in paths.read_jsonl(ev_path)}

    stage("09_verify", verify_stage, [evidence[k] for k in state if k in evidence], cfg=fusion_cfg,
          radius_km=cfg.get("radius_km"), hours=cfg.get("hours"), units=store["units"])
    verdicts = {r[ID]: r for r in paths.read_jsonl(out_dir / "09_verify.jsonl")}

    summary = summarize(cfg, origin, input_path, rows, ingested, state, evidence, verdicts, stats, duplicate_ids)
    summary.update(started_at=started.isoformat(timespec="seconds"),
                   wall_seconds=round(time.perf_counter() - t_all, 2), hardware=dev.hardware_summary(),
                   git=tracking.git_commit(), stage_dir=str(out_dir))
    report_dir = Path(report_dir or paths.EVALUATION)
    paths.atomic_write_json(report_dir / f"pipeline_{profile}_summary.json", summary)
    write_outcomes_csv(report_dir / f"pipeline_{profile}_outcomes.csv", state, evidence, verdicts)
    paths.atomic_write_json(out_dir / "run_summary.json", summary)
    return summary


def summarize(cfg, origin, input_path, rows, ingested, state, evidence, verdicts, stats, duplicate_ids):
    recs = list(state.values())
    checkable = [r for r in recs if r.get("claim_relevance") == "verifiable_claim"]
    outcomes = Counter(v["outcome"] for v in verdicts.values())
    six = {o: outcomes.get(o, 0) for o in vo.OUTCOMES}
    n_six = sum(six.values())
    return {
        "profile": cfg["profile"], "pipeline_version": cfg["version"], "fusion_config_hash": ef.load_config()["config_hash"],
        "input": {"path": str(input_path) if input_path else None, "origin": origin, "rows_read": len(rows)},
        "config": {k: cfg[k] for k in ("limit", "seed", "workers", "batch_size", "device", "device_note", "ner_model",
                                       "online", "radius_km", "hours")},
        "counts": {
            "rows_read": len(rows), "duplicate_ids_dropped": duplicate_ids,
            "invalid_records": sum(not r["valid"] for r in ingested),
            "invalid_reasons": dict(Counter(r["invalid_reason"] for r in ingested if not r["valid"])),
            "valid_posts": len(recs),
            "exact_duplicate_texts": sum(bool(r.get("duplicate_of")) for r in recs),
            "posts_with_ner_location": sum(bool(r.get("locations")) for r in recs),
            "categories": dict(Counter(r.get("category") or "none" for r in recs)),
            "claim_relevance": dict(Counter(r.get("claim_relevance") for r in recs)),
            "checkable_claims": len(checkable),
            "with_location_text": sum(bool(r.get("location_text")) for r in recs),
            "location_source": dict(Counter(r.get("location_source") or "none" for r in recs)),
            "date_method": dict(Counter(r.get("date_method") or "none" for r in recs)),
            "geocode_status": dict(Counter(r.get("geocode_status") for r in recs)),
            "geocoded": sum(r.get("latitude") not in (None, "") for r in recs),
            "geocoded_ambiguous": sum(r.get("ambiguity_status") == "ambiguous" for r in recs),
            "evidence_retrieval": dict(Counter(e.get("retrieval") for e in evidence.values())),
            "claims_with_observations": sum(bool(e.get("observations")) for e in evidence.values()),
            "observations": sum(len(e.get("observations") or []) for e in evidence.values()),
            "observations_by_source": dict(Counter(o["source"] for e in evidence.values()
                                                   for o in e.get("observations") or [])),
        },
        "rates": {
            "geographic_resolution_rate_checkable": _rate(sum(r.get("latitude") not in (None, "") for r in checkable),
                                                          len(checkable)),
            "evidence_retrieval_rate_checkable": _rate(sum(bool(evidence.get(r[ID], {}).get("observations"))
                                                           for r in checkable), len(checkable)),
            "abstention_rate_six_outcomes": _rate(sum(six[o] for o in vo.ABSTAIN), n_six),
        },
        "outcomes": {**six, vo.OUT_OF_SCOPE: outcomes.get(vo.OUT_OF_SCOPE, 0)},
        "outcome_labels": vo.LABELS,
        "stages": stats,
        "peak_rss_mb": max([s.get("rss_mb_after") or 0 for s in stats] or [0]),
        "notes": ["Outcomes are automated assessments; none has been checked by a human reviewer.",
                  "Evidence scores are heuristic and uncalibrated; they are not probabilities of truth.",
                  "Offline runs use cached geocodes and stored historical evidence only."],
    }


def _rate(k, n):
    return round(k / n, 3) if n else None


def write_outcomes_csv(path, state, evidence, verdicts):
    """One row per post: ids, place, date and outcome. No post text."""
    cols = [ID, "data_origin", "category", "claim_relevance", "location_text", "display_name", "latitude",
            "longitude", "ambiguity_status", "event_date", "date_method", "evidence_retrieval", "n_observations",
            "outcome", "outcome_label", "heuristic_evidence_score", "outcome_reason"]
    lines = []
    for pid, r in sorted(state.items()):
        v, e = verdicts.get(pid, {}), evidence.get(pid, {})
        row = {**r, "evidence_retrieval": e.get("retrieval"), "n_observations": len(e.get("observations") or []),
               **{k: v.get(k) for k in ("outcome", "outcome_label", "heuristic_evidence_score", "outcome_reason")}}
        lines.append(row)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(lines)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profile", default="demo")
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--device", choices=dev.CHOICES)
    ap.add_argument("--ner-model", choices=["spacy_sm", "distilbert_ner", "bert_base_ner"])
    ap.add_argument("--radius-km", type=float)
    ap.add_argument("--hours", type=float)
    ap.add_argument("--online", action="store_true", default=None,
                    help="allow geocoding and evidence requests for records not in the caches")
    ap.add_argument("--fresh", action="store_true", help="discard this profile's checkpoints first")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    overrides = {"limit": a.limit, "workers": a.workers, "batch_size": a.batch_size, "device": a.device,
                 "ner_model": a.ner_model, "radius_km": a.radius_km, "hours": a.hours, "online": a.online}
    with tracking.track(f"pipeline_{a.profile}", config={"profile": a.profile, **{k: v for k, v in overrides.items()
                                                                              if v is not None}}, seed=0) as rec:
        summary = run(a.profile, overrides, a.fresh, a.config)
        rec["results"] = {"outcomes": summary["outcomes"], "rates": summary["rates"],
                          "wall_seconds": summary["wall_seconds"], "peak_rss_mb": summary["peak_rss_mb"]}
        rec["limitations"] = summary["notes"]
    print(json.dumps({k: summary[k] for k in ("profile", "input", "config", "counts", "rates", "outcomes",
                                              "wall_seconds", "peak_rss_mb")}, indent=2))
    for s in summary["stages"]:
        print(f"  {s['stage']:<14} written={s['written']:<6} resumed={s['skipped_done']:<6} failed={s['failed']:<4} "
              f"{s['seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(paths.ROOT / ".env")
    sys.exit(main())
