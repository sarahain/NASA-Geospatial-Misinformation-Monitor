# Week 7 raw-post -> evidence funnel

| Stage | Posts | Note |
|---|---:|---|
| X API raw candidates (all passes, pre-dedup) | 8429 | raw.csv: 3687; raw_gap.csv: 1899; raw_intl.csv: 291; raw_recent.csv: 2552 |
| ... unique post_id across passes | 8429 | dedup by post_id |
| ... with accessible text | 8429 | text column non-empty |
| Relevant + annotated X posts (analysis corpus) | 3329 | x_llm_annotated.csv; unique post_id=3329 |
| ... LLM-flagged hazard claims | 3102 | llm_is_hazard_claim == True |
| ... non-hazard / filtered-out posts | 227 | kept for provenance, not verified |
| ... with an extracted location string | 3286 | llm_location non-empty |
| ... with API-provided geo coordinates | 1 | place metadata only, not assumed GPS |
| Pipeline-verified claims | 3102 | claim_verification.jsonl records |
| ... verdict: Supported | 437 |  |
| ... verdict: Inconclusive | 427 |  |
| ... verdict: Insufficient evidence | 309 |  |
| ... verdict: Contradicted | 0 | expected 0 today: absence of evidence is never disproof |
| ... verdict: Not verifiable | 1929 |  |
| ... wildfire-typed | 801 |  |
| ... flood/hydrology/drought-typed | 563 | routed to USGS Water Data |
| ... geocoded to coordinates | 1109 |  |
| ... location AND event date | 1109 | eligible for evidence matching |
| ... evidence-backed (Supported) | 437 | FIRMS detection within 25 km/48 h, or USGS station assessment |
| Week-6 FIRMS verification rows (wildfire subset) | 787 | superseded by claim_verification.jsonl; kept for the dashboard's satellite pages |
| HumAID research posts (REAL_DATASET) | 43409 | IDs + labels committed; text rehydrated locally; not part of the X funnel |
| Curated wildfire tweet references | 16 | text hydrated via official API only when keyed |
| Synthetic wildfire claims | 30 | data_origin=SYNTHETIC, never counted as real posts |