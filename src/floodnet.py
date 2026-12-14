"""FloodNet street-flood sensor connector (NYC).

FloodNet is a NYC Department of Environmental Protection / academic sensor
network that measures street-level flood depth at ~500 intersections across
NYC (project page https://www.floodnet.nyc, CC-BY-NC-SA for derived summaries).
Two public NYC Open Data (Socrata) datasets are used:

* ``kb2e-tjy3`` -- FloodNet sensor deployment metadata: sensor name, sensor id,
  street name, borough, latitude/longitude (point geometry).
* ``aq7i-eu5q`` -- flood *events* measured by the sensors: per event, start /
  end time (GMT), maximum depth (inches), duration above depth thresholds and a
  1-minute depth time series. QC'd by the FloodNet team; an event is a run of
  readings above 10 mm.

Files are cached under ``data/raw/floodnet/`` (git-ignored). Fetch once with
``python src/floodnet.py --refresh``. No API key is required.

A FloodNet event is *street-level* evidence: a wet sensor supports flooding at
that intersection; a dry sensor a few streets away does NOT disprove flooding
claimed elsewhere, so verdicts are conservative (see ``verify_claim``).
"""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "floodnet"
SENSORS_JSON = RAW / "sensors.json"
EVENTS_CSV = RAW / "events.csv"

SOCRATA_SENSORS = "https://data.cityofnewyork.us/resource/kb2e-tjy3.json"
EVENTS_CSV_URL = ("https://data.cityofnewyork.us/api/v3/views/aq7i-eu5q/"
                  "export.csv?accessType=DOWNLOAD")

# NYC bounding box used to decide whether FloodNet can possibly apply.
NYC_BBOX = (40.49, -74.27, 40.92, -73.68)   # (south, west, north, east)
FLOOD_DEPTH_EVENT_MM = 10.0                  # FloodNet event definition (>10 mm)
MATCH_RADIUS_KM = 0.8                        # street-scale: sensor must be very close
NAMED_PLACE_RADIUS_KM = 1.5                  # looser radius when the post names the street

VERSION = "floodnet-1.0"

_BOROUGH_PREFIX = {"BK": "Brooklyn", "Q": "Queens", "SI": "Staten Island",
                   "BX": "Bronx", "MN": "Manhattan"}
_SUFFIX = {"st": "street", "ave": "avenue", "av": "avenue", "blvd": "boulevard",
           "rd": "road", "dr": "drive", "ln": "lane", "pl": "place", "pkwy": "parkway",
           "ct": "court", "ter": "terrace", "hts": "heights", "tpke": "turnpike"}
_STOP = {"the", "a", "an", "at", "on", "in", "of", "and", "near", "by", "to", "is", "was",
         "flood", "flooding", "flooded", "street", "st", "ave", "avenue", "road", "rd",
         "nyc", "new", "york", "city", "brooklyn", "queens", "bronx", "manhattan",
         "staten", "island", "water", "underwater"}


def in_nyc(lat, lon):
    s, w, n, e = NYC_BBOX
    return lat is not None and lon is not None and s <= lat <= n and w <= lon <= e


def refresh():
    """Download both public datasets into data/raw/floodnet/ (no key needed)."""
    RAW.mkdir(parents=True, exist_ok=True)
    sensors = []
    offset = 0
    while True:
        r = requests.get(SOCRATA_SENSORS, params={"$limit": 50000, "$offset": offset}, timeout=60)
        r.raise_for_status()
        batch = r.json()
        sensors.extend(batch)
        if len(batch) < 50000:
            break
        offset += 50000
    SENSORS_JSON.write_text(json.dumps(sensors))
    r = requests.get(EVENTS_CSV_URL, timeout=120)
    r.raise_for_status()
    EVENTS_CSV.write_bytes(r.content)
    return {"sensors": len(sensors), "events_csv_bytes": len(r.content)}


def _load_sensors():
    if not SENSORS_JSON.exists():
        return pd.DataFrame()
    df = pd.DataFrame(json.loads(SENSORS_JSON.read_text()))
    for c in ("latitude", "longitude"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["latitude", "longitude"])


def _load_events():
    if not EVENTS_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(EVENTS_CSV)
    df["start"] = pd.to_datetime(df["Flood Start Datetime (GMT)"],
                                 format="%m/%d/%Y %I:%M:%S %p", errors="coerce", utc=True)
    df["end"] = pd.to_datetime(df["Flood End Datetime (GMT)"],
                               format="%m/%d/%Y %I:%M:%S %p", errors="coerce", utc=True)
    for c in ("Maximum Flood Depth (inches)", "Total Duration (minutes)"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def sensors():
    return _load_sensors()


def events():
    return _load_events()


def _norm_place(text):
    """Normalize a place phrase for matching sensor street names."""
    t = (text or "").lower()
    t = re.sub(r"[^a-z0-9\s/]", " ", t)
    toks = []
    for tok in t.split():
        tok = _SUFFIX.get(tok, tok)
        if tok not in _STOP and len(tok) > 1:
            toks.append(tok)
    return toks


def place_tokens(text):
    return set(_norm_place(text))


def sensor_place_match(sensor_row, tokens):
    """True when the post's place tokens overlap the sensor's street name,
    borough or full sensor name (e.g. 'Beach 43rd St' or 'Bed-Stuy, Brooklyn')."""
    if not tokens:
        return False
    get = sensor_row.get if hasattr(sensor_row, "get") else lambda c: getattr(sensor_row, c, None)
    hay = " ".join(str(get(c) or "") for c in
                   ("sensor_name", "street_name", "borough")).lower()
    hay = re.sub(r"[^a-z0-9\s]", " ", hay)
    hay_toks = set(hay.split())
    # Match on content tokens; require at least one non-generic token.
    return bool(tokens & hay_toks)


def nearest_sensors(lat, lon, radius_km=MATCH_RADIUS_KM, df=None):
    df = sensors() if df is None else df
    if df.empty:
        return []
    from usgs_water import haversine_km
    d = df.apply(lambda r: haversine_km(lat, lon, r["latitude"], r["longitude"]), axis=1)
    near = df.assign(_dist_km=d).query("_dist_km <= @radius_km").sort_values("_dist_km")
    return near.to_dict("records")


def events_for_sensor(sensor_id, ev=None):
    ev = events() if ev is None else ev
    if ev.empty:
        return ev
    return ev[ev["Sensor ID"] == sensor_id].sort_values("start")


def events_in_window(sensor_ids, start, end, ev=None):
    """Flood events at any of ``sensor_ids`` overlapping [start-1d, end+1d]."""
    ev = events() if ev is None else ev
    if ev.empty or not sensor_ids:
        return ev.iloc[0:0]
    sub = ev[ev["Sensor ID"].isin(sensor_ids)]
    if sub.empty or not start:
        return sub
    s = pd.Timestamp(start)
    if s.tzinfo is None:
        s = s.tz_localize("UTC")
    e = pd.Timestamp(end) if end else s + pd.Timedelta(days=1)
    if e.tzinfo is None:
        e = e.tz_localize("UTC")
    return sub[(sub["end"].isna() | (sub["end"] >= s - pd.Timedelta(days=1))) &
               (sub["start"].isna() | (sub["start"] <= e + pd.Timedelta(days=1)))]


def verify_claim(claim, sensors_df=None, events_df=None, radius_km=MATCH_RADIUS_KM):
    """FloodNet check for one flood claim.

    ``claim``: {claim_id, text, latitude, longitude, event_date, location_text}.
    Returns a record with verdict in {Supported, Inconclusive, Insufficient
    evidence, Not applicable}. Absence of a FloodNet event never yields
    "Contradicted": sensors cover only their own intersections.
    """
    rec = {"claim_id": claim.get("claim_id"), "source": "FloodNet (NYC Open Data)",
           "model_version": VERSION,
           "sensors_checked": 0, "events_found": 0, "max_depth_in": None,
           "nearest_sensor_km": None, "named_place_match": False,
           "verdict": None, "explanation": "", "sensor_ids": [], "limitations": []}
    lat, lon = claim.get("latitude"), claim.get("longitude")
    if lat in (None, "") or lon in (None, ""):
        rec.update(verdict="Insufficient evidence", explanation="No resolved coordinates.")
        return rec
    lat, lon = float(lat), float(lon)
    if not in_nyc(lat, lon):
        rec.update(verdict="Not applicable",
                   explanation="Outside NYC; FloodNet only covers New York City street sensors.")
        return rec
    sdf = sensors() if sensors_df is None else sensors_df
    edf = events() if events_df is None else events_df
    if sdf.empty or edf.empty:
        rec.update(verdict="Insufficient evidence",
                   explanation="FloodNet data not downloaded; run `python src/floodnet.py --refresh`.")
        return rec

    tokens = place_tokens(" ".join(str(x) for x in (claim.get("location_text"), claim.get("text")) if x))
    named = any(sensor_place_match(s, tokens) for s in sdf.itertuples() if in_nyc(s.latitude, s.longitude))
    rec["named_place_match"] = named
    rad = NAMED_PLACE_RADIUS_KM if named else radius_km
    near = nearest_sensors(lat, lon, rad, sdf)
    rec["sensors_checked"] = len(near)
    if not near:
        rec.update(verdict="Insufficient evidence",
                   explanation=f"No FloodNet sensor within {rad} km of the resolved location.")
        return rec
    rec["nearest_sensor_km"] = round(near[0]["_dist_km"], 3)
    ids = [s["sensor_id"] for s in near]
    ev = events_in_window(ids, claim.get("event_date"), None, edf)
    rec["events_found"] = len(ev)
    rec["sensor_ids"] = sorted(set(ev["Sensor ID"])) if len(ev) else []
    if len(ev):
        best = ev.sort_values("Maximum Flood Depth (inches)", ascending=False).iloc[0]
        rec["max_depth_in"] = float(best["Maximum Flood Depth (inches)"])
        names = ", ".join(sorted(set(ev["Sensor Name"].astype(str)))[:5])
        rec["event_windows"] = [
            {"sensor_name": str(r["Sensor Name"]), "sensor_id": r["Sensor ID"],
             "start": r["start"].isoformat() if pd.notna(r.get("start")) else None,
             "end": r["end"].isoformat() if pd.notna(r.get("end")) else None,
             "max_depth_in": float(r["Maximum Flood Depth (inches)"]) if pd.notna(r.get("Maximum Flood Depth (inches)")) else None}
            for _, r in ev.sort_values("Maximum Flood Depth (inches)", ascending=False).head(10).iterrows()]
        rec.update(verdict="Supported",
                   explanation=(f"{len(ev)} FloodNet street-flood event(s) at sensor(s) within {rad} km "
                                f"of the claimed location overlapping the claim window; deepest "
                                f"{rec['max_depth_in']} in at {best['Sensor Name']} "
                                f"({best.get('Flood Start Datetime (GMT)', best.get('start'))}). "
                                "Street-level sensor evidence "
                                "supports local flooding; it does not verify every detail of the post."))
        rec["limitations"].append("FloodNet events are QC'd summaries at fixed intersections; "
                                  "a wet sensor supports flooding nearby, not at an exact address.")
    else:
        names = ", ".join(str(s.get("sensor_name")) for s in near[:3])
        rec.update(verdict="Inconclusive",
                   explanation=(f"{len(near)} FloodNet sensor(s) within {rad} km ({names}) recorded "
                                "no flood event in the claim window. A dry sensor does not disprove "
                                "flooding a few streets away; absence is not disproof."))
        rec["limitations"].append("Dry sensors only cover their own intersections.")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refresh", action="store_true", help="re-download sensors + events from NYC Open Data")
    args = ap.parse_args(argv)
    if args.refresh:
        print(json.dumps(refresh(), indent=2))
        return 0
    s, e = sensors(), events()
    print(f"FloodNet: {len(s)} sensors, {len(e)} flood events "
          f"({e['start'].min() if len(e) else '-'} -> {e['start'].max() if len(e) else '-'})")
    print("Run with --refresh to download; data lives in data/raw/floodnet/ (git-ignored).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
