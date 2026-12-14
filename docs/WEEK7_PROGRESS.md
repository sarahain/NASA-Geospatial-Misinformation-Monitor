# Week 7 progress - evidence trail, events, experiments, dashboard

Goal: a working system where a reviewer can click a real claim and follow its
evidence from source to decision, plus honest experiments and a dry-run
collection plan. All scripts are offline-safe (cached/API-guarded); outputs are
git-ignored where they contain post text.

## What was built

| Stage | Deliverable | Files / outputs |
|---|---|---|
| 1 Audit | Raw-post -> evidence funnel with denominators; origin (LIVE_API/REAL_DATASET/SYNTHETIC) and label method (human/llm/rule/none) tracked separately | `src/week7_inventory.py` -> `data/evaluation/week7_funnel.{csv,md}`, `week7_inventory.json` |
| 2 Events | Event-by-source coverage matrix: 1,364 hazard claims -> 78 events; per-event claims, checkable share, verdicts, FIRMS archive coverage, USGS coverage, FloodNet footprint, GIBS imagery note; selection rationale recorded | `src/week7_events.py` -> `data/evaluation/week7_event_matrix.csv`, `week7_events.json` |
| 2b NYC case | FloodNet connector (NYC Open Data `kb2e-tjy3` sensors + `aq7i-eu5q` events, no key): 496 sensors, 3,611 QC'd flood events; street-level verdicts for the 15 NYC flood claims - 5 Supported by real sensor events (up to 23.35 in), 10 Inconclusive | `src/floodnet.py` -> `data/processed/week7_floodnet.jsonl`, `data/raw/floodnet/` |
| 3 Claims | Post -> claim units: 3,329 posts -> 4,831 units; per-unit hazard categories, temporal status (current/retrospective/forecast/question/repost), event date, place hints | `src/week7_claims.py` -> `data/processed/week7_claim_units.jsonl` |
| 5 Trail | Evidence links per claim: provider, source family, product/station id, source URL, acquisition + retrieval times, distance/time offset, quality flags, assertion addressed; publication-time honesty (`available_when_posted` vs retrospective); `verdict_combined` merges independent families; single-source-dependence flag | `src/week7_evidence.py` -> `data/processed/week7_evidence_links.jsonl`, `data/evaluation/week7_provenance_summary.json` |
| 5b Weather | Severe-weather connector via Open-Meteo ERA5 archive (free, no key, worldwide): daily precip + 10 m wind max for event window; wind/rain subtypes can reach Supported, tornado/hail/lightning honestly return Insufficient; pipeline routes severe_weather claims here and uses precipitation context to upgrade non-US flood claims Insufficient -> Inconclusive | `src/weather_verification.py`; wired in `src/claim_pipeline.py` |
| 5c Language | langdetect language code recorded per verdict; non-English posts get an explicit limitation (corpus is ~96% English; tl/fr/es minorities flagged, not silently mis-extracted) | `claim_pipeline.detect_language` |
| 6 Plan | Targeted ~5,000-post X collection plan from the coverage matrix; ~20% comparison sample; dry-run default, `--pilot N --confirm-paid-run` executes via `x_ingestion` (full-archive endpoint) | `src/week7_collection_plan.py` -> `data/evaluation/week7_collection_plan.json`, `docs/WEEK7_COLLECTION_PLAN.md` |
| 7 Experiment | (A) 5 decision methods on the same 1,109 eligible claims; (B) geocoder reranker vs Nominatim top-1 vs existing resolver on 100 labelled HumAID tweets | `src/week7_experiment.py` -> `data/evaluation/week7_method_*`, `week7_geocode_*` |
| 8 Tests | wrong-place / wrong-time / missing-source ablations on 41 real claims (experimental copies excluded from totals); 200-claim stratified blind review queue + reviewer guide | `src/week7_perturbation.py`, `src/week7_review_queue.py` -> `data/processed/week7_perturbations.jsonl`, `data/annotations/week7_review_queue.csv`, `docs/WEEK7_REVIEW_GUIDE.md` |
| 9 Dashboard | New "Week 7 evidence trail" page: event overview (funnel + matrix + event map), claim investigation (assertions, evidence links, as-posted/retrospective toggle, ablation results, "what evidence would resolve this"), collection & evaluation | `views/week7.py` (registered in `app.py`) |
| 10/11 | Tests: 17 new offline tests (`tests/test_week7.py`); failure paths covered: tz-aware vs naive dates, same-name places stay ambiguous, dry sensor != disproof, missing source never yields Contradicted, SP-archive evidence excluded from as-posted view | `docs/WEEK7_HANDOFF.md` |

## Headline numbers

- Funnel: 8,429 raw X candidates -> 3,329 relevant+annotated -> 3,102 hazard
  claims -> 1,109 with location AND date -> 437 evidence-backed (Supported).
  Biggest loss: 1,929 posts are real hazard mentions but not verifiable with
  integrated sources (mostly severe weather - no NWS connector yet).
- As-posted vs retrospective: 167 of 437 Supported claims rest on evidence that
  cannot be shown to have been public at post time (SP archive products, USGS
  daily values, QC'd FloodNet summaries) - reported honestly, not hidden.
- Single-source dependence: 228 claims' support comes from exactly one source
  family.
- NYC flood case: pipeline said Inconclusive; FloodNet street sensors upgrade
  5 claims to Supported (additional evidence) - the first non-satellite,
  non-USGS evidence family in the system.
- Ablations (41 claims): wrong place changed 15 verdicts, wrong time changed
  10, removing the sole supporting source family changed 11 - the system does
  use geography, time and source independence.
- Method experiment: quality-filtered satellite drops Supported 437 -> 280;
  multi-source requirement drops to 214; text-only agrees with the pipeline on
  only 37% of eligible claims (it cannot verify location/time at all).
- Geocoder reranker: changed 4/100 picks, flipped 0 verdict buckets - a
  negative result; the bottleneck is upstream extraction, not ranking.

## Not done / blockers

- No human labels yet: 200-claim blind review queue prepared, awaiting two reviewers.
- Severe-weather verdicts in `claim_verification.jsonl` predate the Open-Meteo
  connector; regenerate with a filtered input + separate output to keep the
  original file intact (see WEEK7_HANDOFF). Sample of 60 real posts: previously
  all "Not verifiable", now 38 Inconclusive / 21 Insufficient / 1 Not verifiable.
- OPERA DSWx-S1 needs NASA Earthdata login - documented, not implemented.
- NWS storm reports / AirNow / Drought Monitor / GLOBE connectors not implemented;
  Open-Meteo covers weather context worldwide but is not a storm-report source.
- X collection NOT executed (dry run only) - needs budget approval +
  full-archive access (recent-search covers ~7 days only).
- TikTok adapter exists (`src/tiktok_research.py`) but access not approved.
- Local-timezone handling for event dates is UTC-only (documented limitation).
- `proximity` method in the experiment is a degenerate re-derivation of the
  pipeline rule - kept to show the pipeline IS a place/time matcher.

## Commands

```bash
python src/week7_inventory.py            # funnel
python src/week7_events.py               # event matrix (calls FIRMS availability once)
python src/floodnet.py --refresh         # one-time FloodNet download
python src/week7_claims.py               # claim units
python src/week7_evidence.py             # evidence links + as-posted view
python src/week7_experiment.py           # method + geocoder experiments
python src/week7_perturbation.py         # ablations (live APIs; ~40 claims)
python src/week7_review_queue.py         # blind review queue
python src/week7_collection_plan.py      # dry-run plan
python src/week7_collection_plan.py --pilot 50 --confirm-paid-run   # capped pilot only
streamlit run app.py                     # dashboard -> "Week 7 evidence trail"
python -m pytest tests -q                # offline suite
```
