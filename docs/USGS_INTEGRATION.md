# USGS Water Data integration

`src/usgs_water.py` is a client for the **USGS Water Data OGC API v1**
(`https://api.waterdata.usgs.gov/ogcapi/v1`, docs: <https://api.waterdata.usgs.gov/docs/ogcapi>).
Query names were taken from the live OpenAPI document (`/openapi?f=json`) and each
collection's `/queryables` on 2026-11-19 - not from the retired v0 "waterservices"
API (`sites=`, `parameterCd=` etc. are rejected by `validate_params`).

## Collections used

| Collection | Used for | Client method |
|---|---|---|
| `monitoring-locations` | station metadata, bbox search | `stations(bbox=, ids=, site_type_code="ST")` |
| `time-series-metadata` | which parameters a station records, begin/end coverage, bbox search of series | `station_parameters(id)`, `series_in_bbox(bbox, codes)` |
| `latest-continuous` | newest instantaneous value per series | `latest_continuous(bbox=/ids=, parameter_codes=)` |
| `continuous` | instantaneous values for a window (`time=P7D`, RFC 3339 interval) | `continuous(id, code, time=)` |
| `latest-daily` | newest daily summary per series | `latest_daily(...)` |
| `daily` | daily statistics for a date range | `daily(id, code, start, end, statistic_id="00003")`, `history_for_context()` |

Parameters: `00060` discharge (ft^3/s), `00065` gage height (ft), `00045` precipitation,
`00010` water temperature, `63680` turbidity, `72019` depth to groundwater.
Statistics: `00011` instantaneous, `00003` mean, `00001` max, `00002` min, `00008` median.

## Behaviour

- **Pagination**: follows the `rel=next` link (cursor) exactly as returned; stops at
  `max_items` or `max_pages` and reports `truncated=True` instead of silently cutting.
- **Retries**: `src/http_utils.get_json` retries 429/5xx with exponential backoff and
  honours `Retry-After`; 4xx errors fail immediately with a typed `SourceError`
  (`http_error`, `rate_limited`, `network_error`, `invalid_response`).
- **API key** (optional, higher rate limit): `USGS_API_KEY` -> `X-Api-Key` header.
- **Cache**: `data/cache/usgs/` keyed on URL+params, TTLs matched to publication cadence
  (latest-continuous 15 min, daily 6 h, stations 7 days).
- **Time semantics**: continuous `time` -> UTC instant (`time_kind=instant`); daily
  `time` -> station-local calendar date kept as a date (`time_kind=daily`, `time=None`).
  The two are never mixed in one series.
- **Dedupe**: USGS feature ID; fallback `(time_series_id, time/date)` keeping the
  newest `last_modified` (provisional values get revised).
- **Provenance**: every normalized record keeps `observation_id`, `time_series_id`,
  `monitoring_location_id`, units, approval status, qualifiers, `source_api`, `retrieved_at`.
- **Geometry**: observation queries use `skipGeometry=true`; coordinates come from
  station metadata (joined on `monitoring_location_id`).

## Ingestion (`src/ingest_jobs.py`)

```bash
python src/ingest_jobs.py usgs-stations   --region "New Jersey"   # weekly
python src/ingest_jobs.py usgs-continuous --region "New Jersey"   # every 15-60 min
python src/ingest_jobs.py usgs-daily      --region "New Jersey"   # daily, separate job
python src/ingest_jobs.py status
```

Writes `data/live/usgs_{stations.json,continuous.csv,daily.csv}` (append-only,
deduplicated) and `data/live/ingestion_status.json` with `last_success`,
`last_attempt`, `last_observation`, `records_new/total`, `consecutive_failures`.

Measured on 2026-11-19 (New Jersey bbox): 4,076 stream stations (`ST`, all
statuses); one `latest-continuous` call returned 679 values from 266 reporting
stations in <1 s; a second call added 0 duplicates; `latest-daily` returned 401.
161 latest values belong to non-stream sites (groundwater/precipitation) not in
the `ST` station list - they are stored but not mapped until those site types are
fetched too.

## CLI

```bash
python src/usgs_water.py stations   --bbox=-74.6,40.3,-74.0,40.8 --limit 5
python src/usgs_water.py parameters --site USGS-01407500
python src/usgs_water.py continuous --site USGS-01407500 --time PT6H
python src/usgs_water.py daily      --site USGS-01407500 --start 2026-10-01 --end 2026-10-07
python src/usgs_water.py latest     --bbox=-74.6,40.3,-74.0,40.8
```

## Tests and fixtures

`tests/fixtures/usgs/*.json` are real API responses captured 2026-11-19 (public
government data, no personal information). `tests/test_usgs_water.py` covers
station lookup, next-link pagination, truncation, parameter metadata, continuous
and daily parsing, UTC conversion, date preservation, dedupe, 400/429/network/
non-JSON errors, cache hits/expiry, API-key header, historical percentiles
(including year-end wrap) and trends.

## Limitations

- USGS gauges are point measurements on rivers/streams (plus some groundwater and
  rain gauges). They are **not** a weather dataset and do not map flood extent.
- Most recent values are provisional.
- Coverage is the US and territories only; the pipeline skips other locations
  without calling the API.
- The API allows 1,000 requests per hour (`x-ratelimit-limit`), counted per IP
  without a key and per key with `USGS_API_KEY`. A full-collection run without a
  key exhausted it (HTTP 429, `Retry-After` up to ~1,800 s). Get a free key at
  <https://api.waterdata.usgs.gov/signup/> and put it in `.env` (the batch CLIs
  load it). Short `Retry-After` values are waited out; longer ones raise
  `QuotaExhausted`, and `claim_pipeline.py` sleeps until the reset and retries
  the same post (or stops with `--no-wait-on-quota`) instead of recording a
  failed lookup.
