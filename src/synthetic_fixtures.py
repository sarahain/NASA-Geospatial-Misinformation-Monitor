"""Deterministic synthetic claims for benchmarks and offline smoke tests.

Every record carries ``data_origin = "SYNTHETIC_BENCHMARK"``. These fixtures
exist to exercise code paths and measure throughput; they are never written
into the research data directories and never counted in any result.
"""
import random

import evidence_adapters as ea
import evidence_fusion as ef

ORIGIN = "SYNTHETIC_BENCHMARK"
GROUPS = (("satellite_active_fire", "viirs", 25.0), ("satellite_active_fire", "modis", 25.0),
          ("storm_report", "lsr", 40.0), ("stream_gauge", "usgs:00060", 25.0), ("weather_reanalysis", "era5", 55.0))
PLACES = ((34.03, -118.69, "Malibu"), (30.78, -89.61, "Picayune"), (40.68, -73.94, "Brooklyn"),
          (37.27, -107.01, "Pagosa Springs"), (33.43, -117.61, "San Clemente"))
_CFG = {}


def synthetic_claim(seed):
    """(pipeline-style record, [EvidenceRecord]) with 0-12 observations."""
    rng = random.Random(seed)
    lat0, lon0, town = PLACES[seed % len(PLACES)]
    lat, lon = lat0 + rng.uniform(-0.2, 0.2), lon0 + rng.uniform(-0.2, 0.2)
    category = rng.choice(["wildfire", "flood", "severe_weather"])
    day = 1 + (seed % len(PLACES)) * 5 + rng.randint(0, 2)
    rec = {"claim_id": f"bench-{seed}", "data_origin": ORIGIN, "category": category,
           "claim_relevance": "verifiable_claim", "latitude": lat, "longitude": lon,
           "event_date": f"2025-06-{day:02d}", "published_at": f"2025-06-{day:02d}T18:00:00Z",
           "ambiguity_status": "resolved", "verdict": "Inconclusive",
           "original_claim": f"SYNTHETIC: {category.replace('_', ' ')} reported near {town} (fixture {seed})",
           "display_name": f"{town}, Benchmark County, State, 00000, United States"}
    records = []
    for i in range(rng.randint(0, 12)):
        group, family, radius = rng.choice(GROUPS)
        records.append(ea.EvidenceRecord(
            source_name="synthetic fixture", product_id="fixture", source_reference="fixture",
            independence_group=group, family=family, relation=rng.choice(["supports", "supports", "context", "neutral"]),
            assertion_addressed="fixture", observation_id=f"fx-{seed}-{i}", quality=rng.uniform(0.4, 1.0),
            distance_km=rng.uniform(0, radius * 1.2), time_offset_hours=rng.uniform(-60, 60)))
    return rec, records


def fuse_synthetic(item):
    """Worker entry point: build the fixture for ``item['seed']`` and fuse it."""
    if not _CFG:
        _CFG.update(ef.load_config())
    rec, records = synthetic_claim(item["seed"])
    return ef.fuse(rec, records, _CFG)


def items(n, start=0):
    return [{"claim_id": f"bench-{i}", "seed": i} for i in range(start, start + n)]
