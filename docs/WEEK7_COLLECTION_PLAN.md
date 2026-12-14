# Week 7 targeted X collection plan (dry run)

Total target: **5000 posts** (~25 USD at the *estimated* $0.005/post -- verify pricing before enabling).

| # | Event | Query | Window (UTC) | Target posts | Est. relevant | Est. checkable | Est. cost |
|---|---|---|---|---:|---:|---:|---:|
| 1 | wildfire_2026-10-16_035 | `(wildfire OR fire OR brush fire OR evacuation OR containment) ("south Orange County" OR Qu` | 2026-10-13T00:00:00Z -> 2026-11-02T23:59:59Z | 888 | 350.8 | 115.8 | $4.44 |
| 2 | flood_2025-10-29_060 | `(flood OR flooding OR flash flood OR street flooding OR evacuation) ("Bed-Stuy, Brooklyn" ` | 2025-10-26T00:00:00Z -> 2025-11-03T23:59:59Z | 772 | 304.9 | 100.6 | $3.86 |
| 3 | wildfire_2025-09-26_045 | `(wildfire OR fire OR brush fire OR evacuation OR containment) (Peachland OR "Peachland, B.` | 2025-09-23T00:00:00Z -> 2025-10-04T23:59:59Z | 425 | 167.9 | 55.4 | $2.12 |
| 4 | wildfire_2026-10-16_036 | `(wildfire OR fire OR brush fire OR evacuation OR containment) (California OR "Fox Ranch in` | 2026-10-13T00:00:00Z -> 2026-11-04T23:59:59Z | 417 | 164.7 | 54.4 | $2.08 |
| 5 | wildfire_2025-09-29_064 | `(wildfire OR fire OR brush fire OR evacuation OR containment) ("Los Angeles" OR "Los Angel` | 2025-09-26T00:00:00Z -> 2025-11-03T23:59:59Z | 415 | 163.9 | 54.1 | $2.08 |
| 6 | flood_2026-10-31_032 | `(flood OR flooding OR flash flood OR street flooding OR evacuation) ("Pearl River County, ` | 2026-10-28T00:00:00Z -> 2026-11-04T23:59:59Z | 382 | 150.9 | 49.8 | $1.91 |
| 7 | wildfire_2025-09-28_038 | `(wildfire OR fire OR brush fire OR evacuation OR containment) ("Weed, Siskiyou County" OR ` | 2025-09-25T00:00:00Z -> 2025-10-02T23:59:59Z | 357 | 141.0 | 46.5 | $1.79 |
| 8 | wildfire_2026-10-23_017 | `(wildfire OR fire OR brush fire OR evacuation OR containment) ("Gulfport, Mississippi" OR ` | 2026-10-20T00:00:00Z -> 2026-10-26T23:59:59Z | 344 | 135.9 | 44.8 | $1.72 |
| 9 | comparison_broad | `(wildfire OR flood OR "flash flood" OR evacuation) (damage OR homes OR "road closed" OR "p` | recent ~7d ->  | 1000 | 395.0 | 130.3 | $5.0 |

## Why this ranking

Events are scored by evidence coverage (FIRMS archive / USGS / FloodNet) minus existing checkable-claim density. The NYC FloodNet event ranks first because street-level sensor evidence exists but only 15 posts mention it -- street- and neighborhood-level posts would exercise the new sensor matching directly.

## Guardrails

- Dry run unless `--pilot N --confirm-paid-run` is passed explicitly.
- Historical windows need the full-archive endpoint (pay-per-use); a 403 means archive access is not enabled on the account.
- Checkpointing + resume are handled by `src/x_ingestion.py`; API keys stay in `.env`.
- Native reposts are excluded (`-is:retweet`); quote chains are clustered post-hoc.
