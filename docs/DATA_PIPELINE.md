# Data pipeline

```mermaid
flowchart LR
  X[X API v2 / HumAID / CrisisMMD] --> P[data/processed/*.csv - real text, git-ignored]
  P --> A[llm_annotate.py]
  A --> C[claim_pipeline.py]
  T[config/environmental_terms.yaml] --> C
  F[NASA FIRMS Area API] --> S[satellite_verification.py] --> C
  U[USGS OGC API v1] --> W[water_verification.py] --> C
  C --> R[data/processed/claim_verification.jsonl]
  U --> J[ingest_jobs.py] --> L[data/live/*.csv + ingestion_status.json]
  F --> J
  L --> D[(PostGIS via db_store.py)]
  R --> D
  L --> UI[Streamlit dashboard]
  R --> UI
```

## Stores

| Path | Content | Tracked in git |
|---|---|---|
| `data/processed/` | real post text, annotations, FIRMS verification, `claim_verification.jsonl`, `manual_reviews.csv` | **no** (licence: X / HumAID terms) |
| `data/live/` | USGS stations/observations, FIRMS detections, `ingestion_status.json` | no (regenerable) |
| `data/cache/` | HTTP response caches (USGS) | no |
| `data/evaluation/` | text-free aggregates | yes |
| `tests/fixtures/` | sanitized USGS responses, synthetic posts marked `SYNTHETIC:` | yes |

Raw source payloads are kept apart from normalized rows (`raw_payload` JSONB in
PostGIS; original CSV/JSON files are never modified by later stages).

## Restartability

- `claim_pipeline.py` appends one JSON line per claim and flushes; on restart it
  skips claim IDs already present. `--shard/--num-shards` splits work across
  Slurm array tasks, each writing its own file.
- `ingest_jobs.py` appends only unseen source IDs; status is written atomically.
- `db_store.py` upserts on source IDs; `migrate` records applied versions in
  `schema_migrations`.
- `x_ingestion.py` (existing) checkpoints by post ID.

## Logging

Batch entry points log one JSON object per event to stderr
(`{"event": "progress", "done": 25, ...}`), so Slurm `.out` files are greppable.
Secrets are never logged; `healthcheck.py` reports only whether they are set.

## Database (PostGIS)

`database/schema.sql` (001, original) + `database/migrations/002_weeks5_6_monitoring.sql`:
`posts, claim_categories, post_claims, nasa_observations, usgs_stations,
usgs_time_series, usgs_observations, verification_results, evidence_observations,
ingestion_jobs, manual_reviews` with primary keys on source IDs, GiST indexes on
every geography column, station/time indexes, a CHECK constraint on the five
verdicts and on `time_kind`, and history-preserving verification rows
(unique on claim + model version + processing time).

```bash
export DATABASE_URL=postgresql://postgres:devpass@localhost:55432/misinfo_monitor
python src/db_store.py migrate
python src/db_store.py load-live
python src/db_store.py load-verification
```

Verified on `postgis/postgis:16-3.4`: 4,076 stations and 1,080 observations loaded
in ~0.3 s; reloading inserted no duplicates.
