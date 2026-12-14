"""Week 7 stage 2 -- event-by-source coverage matrix.

Clusters the verified claims (``data/processed/claim_verification.jsonl``)
into candidate *events* -- same hazard, nearby place, close in time -- then,
for each event, reports what physical evidence could plausibly check it:

* claims: count, share with coordinates + event date, verdict mix
* NASA FIRMS: whether the event dates fall inside a FIRMS product's archive
  range (``firms.data_availability``; cached on disk, fetched once)
* USGS Water Data: whether the centroid is inside USGS coverage and how many
  claims actually found a station
* FloodNet: whether the centroid is inside the NYC street-sensor footprint
* imagery: NASA GIBS true-colour is available for any date (noted, not fetched)

Events are ranked by ``checkable_claims`` (claims with coordinates AND an
event date). The matrix records *why* the top events were chosen so the
selection is reviewable, not cherry-picked.

Outputs:
    data/evaluation/week7_event_matrix.csv
    data/evaluation/week7_events.json   (includes the selection rationale)
"""
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
PROC = ROOT / "data" / "processed"
EVAL = ROOT / "data" / "evaluation"
EVENT_CSV = EVAL / "week7_event_matrix.csv"
EVENT_JSON = EVAL / "week7_events.json"

HAZARD_CATEGORIES = {"wildfire", "flood", "hydrology", "drought"}
CLUSTER_KM = 75.0           # two claims belong to one event if within this distance
CLUSTER_DAYS = 14           # ... and within this many days (connected components)
MAX_EVENT_SPAN_KM = 400.0   # components wider than this are re-clustered tighter
SPLIT_KM, SPLIT_DAYS = 30.0, 7
TOP_EVENTS = 12


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _parse_date(s):
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def load_claims(path=PROC / "claim_verification.jsonl"):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        if r.get("category") not in HAZARD_CATEGORIES:
            continue
        try:
            lat, lon = float(r["latitude"]), float(r["longitude"])
        except (TypeError, ValueError, KeyError):
            lat = lon = None
        out.append({"claim_id": str(r.get("claim_id")), "category": r.get("category"),
                    "verdict": r.get("verdict"), "latitude": lat, "longitude": lon,
                    "event_date": r.get("event_date"), "location_text": r.get("location_text"),
                    "published_at": r.get("published_at"),
                    "ambiguity_status": r.get("ambiguity_status"),
                    "station_id": (r.get("evidence") or {}).get("station_id"),
                    "text": (r.get("original_claim") or "")[:160]})
    return out


def cluster_events(claims, max_km=CLUSTER_KM, max_days=CLUSTER_DAYS):
    """Union-find over (category, distance, date) neighbours. Returns list of
    claim-index lists. Claims without coordinates still count toward totals but
    are attached to the nearest dated event of the same category if one exists
    (location unknown -> cannot be clustered geographically)."""
    parent = list(range(len(claims)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    geo = [i for i, c in enumerate(claims) if c["latitude"] is not None and c["event_date"]]
    # bucket by ~1 degree to avoid O(n^2) over ~1.4k claims
    buckets = defaultdict(list)
    for i in geo:
        c = claims[i]
        buckets[(round(c["latitude"]), round(c["longitude"]), c["category"])].append(i)
    for (la, lo, cat), idxs in buckets.items():
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                for j in buckets.get((la + dlat, lo + dlon, cat), []):
                    for i in idxs:
                        if j <= i:
                            continue
                        ci, cj = claims[i], claims[j]
                        dd = abs((_parse_date(ci["event_date"]) - _parse_date(cj["event_date"])).days)
                        if dd <= max_days and haversine_km(ci["latitude"], ci["longitude"],
                                                           cj["latitude"], cj["longitude"]) <= max_km:
                            union(i, j)
    groups = defaultdict(list)
    for i in geo:
        groups[find(i)].append(i)
    # Claims without usable coordinates cannot be placed on the map; instead of
    # attaching them to the nearest dated event (which mixes places), group
    # them by (category, normalized location text, month) as unlocated events.
    unlocated = defaultdict(list)
    for i, c in enumerate(claims):
        if c["latitude"] is not None:
            continue
        key = ((c.get("location_text") or "").strip().lower(), c["category"],
               (c["event_date"] or "")[:7])
        unlocated[key].append(i)
    groups = _split_wide(groups, claims)
    return list(groups.values()) + [v for v in unlocated.values() if len(v) >= 3]


def _span_km(members, claims):
    geo = [claims[i] for i in members if claims[i]["latitude"] is not None]
    if len(geo) < 2:
        return 0.0
    lats = [c["latitude"] for c in geo]
    lons = [c["longitude"] for c in geo]
    return haversine_km(min(lats), min(lons), max(lats), max(lons))


def _components(members, claims, max_km, max_days):
    """Connected components over members that have coordinates+date; members
    without them attach to the largest component."""
    geo = [i for i in members if claims[i]["latitude"] is not None and claims[i]["event_date"]]
    parent = {i: i for i in geo}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets = defaultdict(list)
    for i in geo:
        c = claims[i]
        buckets[(round(c["latitude"] * 2), round(c["longitude"] * 2), c["category"])].append(i)
    for (la, lo, cat), idxs in buckets.items():
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                for j in buckets.get((la + dlat, lo + dlon, cat), []):
                    for i in idxs:
                        if j <= i:
                            continue
                        ci, cj = claims[i], claims[j]
                        dd = abs((_parse_date(ci["event_date"]) - _parse_date(cj["event_date"])).days)
                        if dd <= max_days and haversine_km(ci["latitude"], ci["longitude"],
                                                           cj["latitude"], cj["longitude"]) <= max_km:
                            ri, rj = find(i), find(j)
                            if ri != rj:
                                parent[rj] = ri
    comps = defaultdict(list)
    for i in geo:
        comps[find(i)].append(i)
    nogeo = [i for i in members if i not in geo]
    if comps and nogeo:
        biggest = max(comps.values(), key=len)
        comps[find(biggest[0])].extend(nogeo)
    elif nogeo:
        comps[-1] = nogeo
    return list(comps.values())


def _split_wide(groups, claims):
    """Connected components can chain distant places through intermediate
    posts; re-cluster any component wider than MAX_EVENT_SPAN_KM with tighter
    distance/date thresholds until every event is geographically coherent."""
    out = []
    stack = [list(m) for m in groups.values()]
    while stack:
        cur = stack.pop()
        if _span_km(cur, claims) <= MAX_EVENT_SPAN_KM or len(cur) < 4:
            out.append(cur)
            continue
        subs = _components(cur, claims, SPLIT_KM, SPLIT_DAYS)
        stack.extend(subs if len(subs) > 1 else [cur])
    return {i: m for i, m in enumerate(out)}


def _event_summary(members, claims):
    cs = [claims[i] for i in members]
    cat = Counter(c["category"] for c in cs).most_common(1)[0][0]
    dates = sorted(d for d in (_parse_date(c["event_date"]) for c in cs) if d)
    geo = [c for c in cs if c["latitude"] is not None]
    lats = [c["latitude"] for c in geo]
    lons = [c["longitude"] for c in geo]
    centroid = (sum(lats) / len(lats), sum(lons) / len(lons)) if geo else (None, None)
    verdicts = Counter(c["verdict"] for c in cs)
    locs = Counter((c["location_text"] or "?") for c in cs).most_common(5)
    return {
        "category": cat, "n_claims": len(cs), "n_geocoded": len(geo),
        "n_with_date": sum(1 for c in cs if c["event_date"]),
        "checkable_claims": sum(1 for c in cs if c["latitude"] is not None and c["event_date"]),
        "date_min": dates[0].isoformat() if dates else None,
        "date_max": dates[-1].isoformat() if dates else None,
        "centroid_lat": round(centroid[0], 4) if centroid[0] is not None else None,
        "centroid_lon": round(centroid[1], 4) if centroid[1] is not None else None,
        "bbox": [round(min(lats), 3), round(min(lons), 3), round(max(lats), 3), round(max(lons), 3)] if geo else None,
        "verdicts": dict(verdicts), "top_locations": locs,
        "n_supported": verdicts.get("Supported", 0),
        "n_ambiguous_location": sum(1 for c in cs if c["ambiguity_status"] == "ambiguous"),
        "n_with_station": sum(1 for c in cs if c["station_id"]),
        "sample_claim_ids": [c["claim_id"] for c in cs[:8]],
        "sample_text": next((c["text"] for c in cs if c["text"]), ""),
        "claim_ids": [c["claim_id"] for c in cs],
    }


def firms_coverage(date_min, date_max, availability):
    """Which FIRMS products' [min_date, max_date] fully contain the event span."""
    if not availability or not date_min:
        return {"status": "unknown", "products": []}
    ok = []
    for src, (lo, hi) in availability.items():
        if lo and hi and lo <= date_min and date_max <= hi:
            ok.append(src)
    return {"status": "covered" if ok else "outside_archive", "products": sorted(ok)[:6]}


def usgs_coverage(lat, lon):
    try:
        import usgs_water as uw
        return uw.in_usgs_coverage(lat, lon)
    except Exception:
        return None


def floodnet_coverage(lat, lon):
    try:
        import floodnet
        return floodnet.in_nyc(lat, lon)
    except Exception:
        return False


def build(availability=None, fetch_availability=True):
    claims = load_claims()
    groups = cluster_events(claims)
    if availability is None and fetch_availability:
        try:
            import firms
            availability = firms.data_availability()
        except Exception:
            availability = None
    events = []
    for g in groups:
        e = _event_summary(g, claims)
        if e["n_claims"] < 3:
            continue
        e["event_id"] = f"{e['category']}_{e['date_min'] or 'undated'}_{len(events):03d}"
        e["firms"] = firms_coverage(e["date_min"], e["date_max"], availability) if e["category"] == "wildfire" else {"status": "n/a"}
        e["usgs_coverage"] = usgs_coverage(e["centroid_lat"], e["centroid_lon"]) \
            if e["centroid_lat"] is not None and e["category"] != "wildfire" else None
        e["floodnet_coverage"] = floodnet_coverage(e["centroid_lat"], e["centroid_lon"]) \
            if e["centroid_lat"] is not None else False
        e["gibs_imagery"] = "available_any_date"   # NASA GIBS true-colour serves the full archive
        events.append(e)
    events.sort(key=lambda e: (e["checkable_claims"], e["n_claims"]), reverse=True)
    for i, e in enumerate(events):
        e["rank"] = i + 1
        e.pop("claim_ids", None)
    return events, claims


def selection_rationale(events):
    """Pick the primary wildfire + flood case studies plus the NYC FloodNet
    local case, and record why each was chosen (reviewable, not cherry-picked)."""
    chosen = {}
    for cat in ("wildfire", "flood"):
        cands = [e for e in events if e["category"] == cat]
        # prefer events with the most checkable claims AND actual evidence overlap
        cands.sort(key=lambda e: (e["checkable_claims"], e["n_supported"], e["n_claims"]), reverse=True)
        if cands:
            chosen[cat] = cands[0]
    fn = [e for e in events if e.get("floodnet_coverage") and e["category"] != "wildfire"]
    if fn:
        chosen["nyc_flood_floodnet"] = max(fn, key=lambda e: e["checkable_claims"])
    # runner-up events per hazard for evaluation variety
    for cat in ("wildfire", "flood"):
        rest = [e for e in events if e["category"] == cat and e is not chosen.get(cat)]
        rest.sort(key=lambda e: (e["checkable_claims"], e["n_claims"]), reverse=True)
        chosen[f"{cat}_alternate"] = rest[0] if rest else None
    lines = []
    for key, e in chosen.items():
        if e is None:
            continue
        extra = ""
        if key == "nyc_flood_floodnet":
            extra = " -- local case study: FloodNet street sensors cover this footprint"
        elif e.get("firms", {}).get("status") == "covered":
            extra = " -- FIRMS archive covers the event dates"
        elif e.get("usgs_coverage"):
            extra = " -- inside USGS Water Data coverage"
        lines.append(f"{key}: {e['event_id']} -- {e['n_claims']} claims "
                     f"({e['checkable_claims']} with location+date), {e['n_supported']} already Supported; "
                     f"dates {e['date_min']}..{e['date_max']}; top locations {e['top_locations'][:3]}{extra}")
    return chosen, lines


def main():
    events, claims = build()
    EVAL.mkdir(parents=True, exist_ok=True)
    rows = [{k: v for k, v in e.items() if k not in ("claim_ids",)} for e in events]
    pd.DataFrame(rows).to_csv(EVENT_CSV, index=False)
    chosen, why = selection_rationale(events)
    summary = {"n_claims_total": len(claims), "n_events": len(events),
               "events": events, "selected": {k: (v["event_id"] if v else None) for k, v in chosen.items()},
               "selection_rationale": why}
    EVENT_JSON.write_text(json.dumps(summary, indent=2, default=str))
    print(f"{len(claims)} hazard claims -> {len(events)} events")
    for e in events[:8]:
        print(f"  #{e['rank']:2d} {e['event_id']:28s} {e['category']:8s} {e['date_min']}..{e['date_max']} "
              f"claims={e['n_claims']:4d} checkable={e['checkable_claims']:4d} supported={e['n_supported']:3d} "
              f"firms={e['firms'].get('status','-')} usgs={e.get('usgs_coverage')} floodnet={e['floodnet_coverage']}")
    print("\nSelection:")
    for line in why:
        print(" ", line)
    return events


if __name__ == "__main__":
    main()
