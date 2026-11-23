"""Verify water-related claims (rising rivers, high/low streamflow, flooding,
drought-like low flow) against USGS Water Data OGC API v1 observations.

Scientific guard-rails encoded here (see docs/SCIENTIFIC_VALIDATION.md):
* No station / no measurements  -> "Insufficient evidence", never "Contradicted".
* A station on a *different* river or watershed is weak evidence: verdicts that
  rely on proximity only are capped at "Inconclusive" unless the station name
  matches the waterbody named in the post.
* A river rise is evidence of rising water, not proof of flooding or damage.
* Low streamflow is not an official drought classification (that is the U.S.
  Drought Monitor's job); we report it as "low flow relative to station history".
* Magnitudes are interpreted against the station's own same-season history
  (percentiles, >= MIN_HISTORY_YEARS years) rather than fixed thresholds.
"""
import re
from datetime import date, datetime, timedelta, timezone

import usgs_water as uw

VERSION = "water_verification-1.0"
SEARCH_RADIUS_KM = 25.0
MAX_STATIONS = 3
CONTINUOUS_LOOKBACK_DAYS = 120      # older events use daily values (continuous archive is heavy)
RISE_THRESHOLD = 0.20                # +20 % change across the event window
FALL_THRESHOLD = -0.20
HIGH_PCT, LOW_PCT = 90.0, 10.0
WATER_PARAMS = ("00060", "00065")    # discharge, gage height

VERDICTS = ("Supported", "Contradicted", "Inconclusive", "Insufficient evidence",
            "Not verifiable using integrated sources")
WATERBODY_RE = re.compile(r"(?:(\b(?:in|at|near|from|of)\s+))?\b((?:[A-Z][a-z]+\s+){1,2})(River|Creek|Brook|Stream|Run|Bayou|Kill)\b")
TYPE_ABBREV = {"river": ("river", "r"), "creek": ("creek", "cr", "c"), "brook": ("brook", "bk", "br"),
               "stream": ("stream", "str"), "run": ("run",), "bayou": ("bayou",), "kill": ("kill",)}
_STATION_SPLIT = re.compile(r"\s+(?:at|near|nr|below|bl|blw|above|ab|abv|downstream|upstream)\s+", re.I)


def named_waterbodies(text):
    """Waterbodies named in the post ("Raritan River", "Assunpink Creek").
    A name right after a locating preposition ("in Bound Brook") is usually a
    town, so it is skipped."""
    out = []
    for prep, words, kind in WATERBODY_RE.findall(text or ""):
        core = [w for w in words.split() if w.lower() not in ("the", "a")]
        if core and not prep:
            out.append((" ".join(core).lower(), kind.lower()))
    return out


def hydrologic_relevance(station, waterbodies):
    """``named_waterbody_match`` when the gauge sits on the waterbody the post
    names (USGS names are "<Waterbody> at/near <place>")."""
    stream = _STATION_SPLIT.split(station.get("monitoring_location_name") or "", maxsplit=1)[0].lower()
    tokens = stream.replace(".", "").split()
    for core, kind in waterbodies:
        if stream.startswith(core + " ") and any(t in TYPE_ABBREV.get(kind, (kind,)) for t in tokens[len(core.split()):]):
            return "named_waterbody_match"
    return "proximity_only"


def _active_for(params, event_date):
    """Water parameter codes with a time series covering ``event_date``."""
    out = {}
    for ts in params:
        code = ts.get("parameter_code")
        if code not in WATER_PARAMS:
            continue
        if ts.get("statistic_id") not in ("00011", "00003"):   # skip peak-only / event series
            continue
        begin, end = (ts.get("begin") or "")[:10], (ts.get("end") or "")[:10]
        if begin and end and begin <= event_date <= end:
            out.setdefault(code, ts)
    return out


def _window(event_date, uncertainty_days=0):
    d = date.fromisoformat(event_date)
    return d - timedelta(days=2 + uncertainty_days), d + timedelta(days=1 + uncertainty_days)


def _series(client, station_id, code, event_date, uncertainty_days, today):
    start, end = _window(event_date, uncertainty_days)
    end = min(end, today)
    if (today - start).days <= CONTINUOUS_LOOKBACK_DAYS:
        obs, meta = client.continuous(station_id, code,
                                      time=f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z")
        if obs:
            return obs, meta, "continuous"
    obs, meta = client.daily(station_id, code, start=start.isoformat(), end=end.isoformat())
    return obs, meta, "daily"


def _ord(p):
    n = int(round(p))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _assess(category, direction, tr, ctx, relevance):
    """Return (verdict, reasoning) from trend + historical context."""
    rel = tr["relative_change"] if tr else None
    pct = ctx.get("percentile") if ctx else None
    rising = rel is not None and rel >= RISE_THRESHOLD
    falling = rel is not None and rel <= FALL_THRESHOLD
    high = pct is not None and pct >= HIGH_PCT
    low = pct is not None and pct <= LOW_PCT
    normal = pct is not None and 25 <= pct <= 75
    steady = rel is not None and abs(rel) < 0.05
    want = "low" if category == "drought" or direction == "falling" else "high"

    if want == "high":
        if rising or high:
            v, why = "Supported", ("water rose " + (f"{rel:+.0%}" if rel is not None else "") if rising else "") + \
                (" and " if rising and high else "") + (f"was at the {_ord(pct)} percentile for the season" if high else "")
        elif (steady or falling) and (normal or low) and rel is not None:   # needs station history
            v, why = "Contradicted", f"water level/flow {('fell ' + format(rel, '+.0%')) if falling else 'was steady'}" + \
                (f", {_ord(pct)} seasonal percentile" if pct is not None else "")
        else:
            v, why = "Inconclusive", "measurements show neither a clear rise nor clearly normal conditions"
    else:
        if low or (falling and pct is None):
            v, why = "Supported", (f"flow at the {_ord(pct)} seasonal percentile" if low else f"flow fell {rel:+.0%}")
        elif pct is not None and pct >= 50:
            v, why = "Contradicted", f"flow at the {_ord(pct)} seasonal percentile (at or above normal)"
        else:
            v, why = "Inconclusive", "flow is below median but not unusually low for the season"
    if v != "Inconclusive" and relevance != "named_waterbody_match":
        why += "; station chosen by distance only (may be a different stream/watershed), so capped at Inconclusive"
        v = "Inconclusive"
    return v, why


def verify_water_claim(claim, client=None, radius_km=SEARCH_RADIUS_KM, today=None, use_history=True):
    """``claim``: {claim_id, text, latitude, longitude, event_date (YYYY-MM-DD),
    category, water_direction, location_confidence, uncertainty_days}."""
    client = client or uw.USGSClient()
    today = today or datetime.now(timezone.utc).date()
    rec = {"claim_id": claim.get("claim_id"), "original_claim": claim.get("text"),
           "category": claim.get("category"), "scientific_sources": "USGS Water Data OGC API v1",
           "observation_ids": [], "station_id": None, "station_name": None, "distance_km": None,
           "temporal_difference_hours": None, "measurements": [], "limitations": [],
           "uncertainty": None, "verdict": None, "explanation": "", "model_version": VERSION,
           "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source_status": "ok"}
    lim = rec["limitations"]
    lim.append("USGS gauges measure streams/groundwater at points; they are not a complete weather or flood-extent dataset.")
    if claim.get("category") == "flood":
        lim.append("A river rise is consistent with flooding but does not by itself prove flooding or damage; "
                   "urban/pluvial flooding can occur without a gauged river rising.")
    if claim.get("category") == "drought":
        lim.append("Low streamflow is not an official drought classification (see U.S. Drought Monitor).")

    lat, lon, ev = claim.get("latitude"), claim.get("longitude"), claim.get("event_date")
    if lat in (None, "") or lon in (None, "") or not ev:
        rec.update(verdict="Insufficient evidence", explanation="No resolved coordinates or event date for the claim.")
        return rec
    lat, lon = float(lat), float(lon)
    if date.fromisoformat(ev) > today:
        rec.update(verdict="Insufficient evidence", explanation="Claim refers to a future date; nothing to measure yet.")
        return rec
    if not uw.in_usgs_coverage(lat, lon):
        rec.update(verdict="Insufficient evidence", source_status="outside_coverage",
                   explanation="Location is outside USGS monitoring coverage (US states and territories only); "
                               "no integrated water source covers it. Not evidence against the claim.")
        return rec
    try:
        series, _ = client.series_in_bbox(uw.bbox_around(lat, lon, radius_km), WATER_PARAMS)
    except uw.QuotaExhausted:
        raise
    except uw.SourceError as exc:
        rec.update(verdict="Insufficient evidence", source_status=exc.kind,
                   explanation=f"USGS API unavailable ({exc.kind}); re-run later. Not evidence against the claim.")
        return rec
    by_station = {}
    for ts in series:
        if ts.get("latitude") is None:
            continue
        d = uw.haversine_km(lat, lon, ts["latitude"], ts["longitude"])
        if d <= radius_km:
            by_station.setdefault(ts["monitoring_location_id"], {"distance_km": round(d, 2), "series": []})["series"].append(ts)
    active = {sid: v for sid, v in by_station.items() if _active_for(v["series"], ev)}
    if not active:
        why = (f"{len(by_station)} USGS gauge(s) within {radius_km:.0f} km, but none recorded discharge or gage height on {ev}"
               if by_station else f"No USGS discharge/gage-height station within {radius_km:.0f} km")
        rec.update(verdict="Insufficient evidence",
                   explanation=why + "; absence of a gauge or of data is not evidence the claim is false.")
        return rec
    try:
        meta_rows, _ = client.stations(ids=sorted(active), site_type_code=None, max_items=len(active))
    except uw.QuotaExhausted:
        raise
    except uw.SourceError:
        meta_rows = []
    names = {m["monitoring_location_id"]: m for m in meta_rows}
    stations = [{**names.get(sid, {"monitoring_location_id": sid}), "monitoring_location_id": sid,
                 "distance_km": v["distance_km"], "_series": v["series"]} for sid, v in active.items()]
    waterbodies = named_waterbodies(claim.get("text"))
    stations.sort(key=lambda s: (hydrologic_relevance(s, waterbodies) != "named_waterbody_match", s["distance_km"]))
    tried = []
    for st in stations[:MAX_STATIONS]:
        cover = _active_for(st["_series"], ev)
        code = "00060" if "00060" in cover else "00065"
        try:
            obs, meta, kind = _series(client, st["monitoring_location_id"], code, ev,
                                      int(claim.get("uncertainty_days") or 0), today)
        except uw.QuotaExhausted:
            raise
        except uw.SourceError as exc:
            tried.append(f"{st['monitoring_location_id']}: {exc.kind}")
            continue
        obs = [o for o in obs if o.get("value") is not None]
        if not obs:
            tried.append(f"{st['monitoring_location_id']}: no measurements in the event window")
            continue
        relevance = hydrologic_relevance(st, waterbodies)
        for o in obs:
            o["t"] = o.get("time") or o.get("date")
        obs.sort(key=lambda o: o["t"])
        tr = _peak_trend(obs)
        peak = max(obs, key=lambda o: o["value"])
        ctx = {}
        if use_history and code == "00060":
            try:
                hist, _ = client.history_for_context(st["monitoring_location_id"], code, ev)
                ref = min(obs, key=lambda o: o["value"]) if claim.get("category") == "drought" or \
                    claim.get("water_direction") == "falling" else peak
                ctx = uw.historical_context(ref["value"], [h for h in hist if h.get("statistic_id") == "00003"], ev)
                ctx["compared_value"] = ref["value"]
            except uw.QuotaExhausted:
                raise
            except uw.SourceError as exc:
                ctx = {"status": exc.kind}
        verdict, why = _assess(claim.get("category"), claim.get("water_direction"), tr, ctx, relevance)
        ev_dt = datetime.fromisoformat(ev).replace(tzinfo=timezone.utc) + timedelta(hours=12)
        peak_dt = datetime.fromisoformat(peak["time"]) if peak.get("time") else \
            datetime.fromisoformat(peak["date"]).replace(tzinfo=timezone.utc) + timedelta(hours=12)
        approval = sorted({o.get("approval_status") or "unknown" for o in obs})
        if "Provisional" in approval:
            lim.append("Some values are provisional and subject to revision by USGS.")
        if relevance != "named_waterbody_match":
            lim.append("Station selected by distance; it may be on a different stream or watershed than the claim.")
        if ctx.get("status") not in (None, "ok"):
            lim.append(f"Historical context unavailable ({ctx.get('status')}); magnitude not ranked against station history.")
        unit = obs[0].get("unit_of_measure")
        pname = uw.PARAMETERS.get(code, {}).get("name", code)
        rec.update({
            "station_id": st["monitoring_location_id"], "station_name": st.get("monitoring_location_name"),
            "station_url": st.get("source_url"), "distance_km": st["distance_km"],
            "hydrologic_relevance": relevance, "huc": st.get("hydrologic_unit_code"),
            "parameter_code": code, "parameter": pname, "unit": unit,
            "series_kind": kind, "n_observations": len(obs), "approval_status": ",".join(approval),
            "temporal_difference_hours": round((peak_dt - ev_dt).total_seconds() / 3600, 1),
            "observation_ids": [o.get("observation_id") for o in obs[:50]],
            "measurements": [{"time": o["t"], "value": o["value"], "unit": unit}
                             for o in (obs if len(obs) <= 200 else obs[:: max(1, len(obs) // 200)])],
            "trend": tr, "historical_context": ctx, "peak_value": peak["value"], "peak_time": peak["t"],
            "first_observation": obs[0]["t"], "last_observation": obs[-1]["t"],
            "source_url": meta.get("url"), "retrieved_at": meta.get("retrieved_at"),
            "verdict": verdict,
            "uncertainty": "high" if relevance != "named_waterbody_match" or not ctx.get("percentile") else "moderate",
        })
        rec["explanation"] = (
            f"{st.get('monitoring_location_name')} ({st['monitoring_location_id']}, {st['distance_km']} km away, {relevance.replace('_', ' ')}): "
            f"{len(obs)} {kind} {pname} values {obs[0]['t']} to {obs[-1]['t']}, "
            f"peak {peak['value']} {unit}. Assessment: {why}.")
        if tried:
            rec["explanation"] += " Skipped: " + "; ".join(tried)
        return rec
    rec.update(verdict="Insufficient evidence",
               explanation="Nearby USGS stations had no usable discharge/gage-height data for the claim window: "
                           + "; ".join(tried) + ". Missing data is not evidence against the claim.")
    return rec


def _peak_trend(obs):
    """Change from the first value in the window to the window peak (rise) and
    to the last value (net change). ``relative_change`` uses the larger of the
    two magnitudes so a rise-then-recession event still registers as a rise."""
    vals = [o["value"] for o in obs]
    if len(vals) < 2:
        return None
    first, last, peak, trough = vals[0], vals[-1], max(vals), min(vals)
    up = (peak - first) / abs(first) if first else None
    down = (trough - first) / abs(first) if first else None
    rel = None if up is None else (up if abs(up) >= abs(down) else down)
    return {"first": first, "last": last, "peak": peak, "trough": trough, "change": last - first,
            "rise_from_start": up, "fall_from_start": down, "relative_change": rel, "n": len(vals),
            "first_time": obs[0]["t"], "last_time": obs[-1]["t"]}
