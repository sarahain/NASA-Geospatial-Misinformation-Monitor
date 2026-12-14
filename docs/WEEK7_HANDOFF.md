# Week 7 handoff - working evidence-trail system

Mentor demo target: **Dr. Navya Martin Kollapally**. Everything below runs on
this laptop today; nothing requires paid access unless explicitly enabled.

## Verified starting counts -> ending counts

| Stage | Count |
|---|---:|
| X API raw candidates (4 collection passes) | 8,429 |
| Relevant + LLM-annotated posts | 3,329 |
| LLM-flagged hazard claims | 3,102 |
| With resolved location AND event date | 1,109 |
| Evidence-backed (pipeline Supported) | 437 |
| + FloodNet street-sensor support (NYC flood) | +5 upgraded |
| Claim units (assertions) extracted | 4,831 |
| Claims with inspectable evidence links | 864 |
| Events in coverage matrix | 78 |

**Biggest loss in the funnel:** 1,929 real hazard posts land in "Not verifiable
using integrated sources" - mostly severe weather (1,454), which has no
connector yet. Second biggest: 309 posts have location/date but insufficient
physical evidence (outside USGS coverage, no nearby gauge, unresolvable place).

## Event coverage matrix & next paid query

`data/evaluation/week7_event_matrix.csv` + `week7_events.json` (selection
rationale inside). Chosen case studies:

- **Wildfire:** `wildfire_2026-10-15_031` - 279 claims (SoCal: San Clemente /
  Malibu), Oct 15-29 2026, FIRMS archive covers dates, 245 already Supported.
- **Flood:** `flood_2026-10-09_007` - Istanbul-area flood, 31 claims, no USGS
  coverage (outside US) -> evidence-poor event, good contrast case.
- **NYC local case:** `flood_2025-10-29_060` - 15 claims, Oct 29-31 2025,
  FloodNet footprint; Bed-Stuy Brooklyn / NYC. FloodNet sensors recorded real
  street flooding (up to 23.35 in) at sensors within ~1 km of 5 claims.
- **Flood alternate:** `flood_2026-10-31_032` - 30 claims, USGS-covered, 14
  already Supported.

**Next paid query that ranks first:** the NYC FloodNet event query
(`(flood OR "flash flood" OR flooding OR evacuation OR underwater OR rain)
("Bed-Stuy" OR Brooklyn OR "New York City") -is:retweet`, window
2025-10-26 -> 2025-11-03 UTC, ~772-post allocation). Reason: rare street-level
physical evidence exists but only 15 posts mention it; street/intersection-
level posts would exercise the new sensor matching directly. See
`docs/WEEK7_COLLECTION_PLAN.md` for the full dry-run table and cost estimates.

## Real walkthroughs

1. **Wildfire (FIRMS):** claim `1984408832257450222`-era SoCal claims - open
   *Week 7 evidence trail -> Claim investigation*, pick any
   `Supported` wildfire claim (e.g. search verdict=Supported, category=wildfire).
   You see: original post, resolved place + ambiguity flag, claim units,
   per-detection evidence links (sensor, product, acquisition time, distance,
   FRP/confidence), map with claim footprint + matched pixels, verdicts in
   both retrospective and as-posted views.
2. **Flood (USGS + FloodNet):** claim `1984386144101155273` ("flooding in
   Bed-Stuy, Brooklyn") - pipeline verdict Inconclusive (USGS gauge didn't
   settle it), but `verdict_combined` = **Supported (additional evidence:
   FloodNet / NYC Open Data)** with sensor events up to 16.61 in depth on
   2025-10-30/31. This is the before/after: one decision *changed* when an
   independent source family was added.
3. **Conflicting/insufficient case:** any `Insufficient evidence` flood claim
   outside USGS coverage (e.g. Istanbul cluster `flood_2026-10-09_007`) - the
   page shows exactly what evidence would resolve it.

## Before/after comparison (real outcomes)

| Change | Result |
|---|---|
| Add FloodNet family to NYC flood claims | 5 claims Inconclusive -> Supported (additional evidence) |
| As-posted view (only public-at-post-time evidence) | 167/437 Supported -> Inconclusive (SP archive, USGS daily, FloodNet QC summaries are retrospective-only) |
| Remove sole supporting source family (ablation) | 11/41 claims lose support -> Inconclusive |
| Move claim 0.3 deg / +/-5 days | 15/41 and 10/41 verdicts change - geography and time are load-bearing |
| Quality-filtered detections only | Supported drops 437 -> 280 |
| Require 2 independent source families | Supported drops to 214 |

## Commands

```bash
streamlit run app.py                     # dashboard; nav -> Monitoring -> Week 7 evidence trail
python src/week7_inventory.py            # rebuild funnel
python src/week7_events.py               # rebuild event matrix (one FIRMS availability call)
python src/floodnet.py --refresh         # re-download FloodNet (one-time)
python src/week7_claims.py               # claim units
python src/week7_evidence.py             # evidence links
python src/week7_experiment.py           # method + geocoder experiments
python src/week7_perturbation.py         # ablations (uses cached + live APIs)
python src/week7_review_queue.py         # blind review queue
python src/week7_collection_plan.py      # dry-run plan (no spend)
python src/week7_collection_plan.py --pilot 50 --confirm-paid-run   # capped pilot ONLY after budget approval

# regenerate verdicts with the new weather connector (separate output; original preserved)
.venv/bin/python - <<'EOF'
import csv
rows=[r for r in csv.DictReader(open('data/processed/x_llm_annotated.csv'))
      if str(r.get('llm_hazard_type','')).lower() in ('severe_weather','hurricane','typhoon','tornado')
      and str(r.get('llm_is_hazard_claim','')).lower()=='true']
w=csv.DictWriter(open('/tmp/severe.csv','w',newline=''),fieldnames=rows[0].keys())
w.writeheader(); w.writerows(rows)
EOF
.venv/bin/python src/claim_pipeline.py --input /tmp/severe.csv --output data/processed/claim_verification_v2.jsonl --no-wait-on-quota
python -m pytest tests -q                # 266 tests offline
```

## Three-minute demo sequence

1. Open `http://localhost:8501` -> **Week 7 evidence trail**.
2. **Event overview** tab: funnel table (8,429 -> 437), then event matrix -
   point at `flood_2025-10-29_060` (NYC, floodnet=True) and
   `wildfire_2026-10-15_031` (SoCal, 279 claims).
3. **Claim investigation** tab: pick the Bed-Stuy claim
   (`1984386144101155273`) - show post text, "Supported (additional evidence:
   FloodNet)", toggle *Available when posted* -> verdict drops to Inconclusive
   (honest publication-lag point). Expand *Assertions* and *Ablation results*.
4. Switch to a wildfire Supported claim - map shows claim footprint, 25 km
   radius, matched VIIRS/MODIS pixels; evidence table lists per-detection
   provenance.
5. **Collection & evaluation** tab: method comparison, ablation summary,
   collection plan table, review-queue download.

## Status table

| Item | Status |
|---|---|
| Funnel inventory | implemented, run on real data |
| Event coverage matrix | implemented, run on real data |
| FloodNet connector + NYC case | implemented, run on real data (public NYC Open Data) |
| Claim-unit decomposition | implemented, run (4,831 units) |
| Evidence links + as-posted/retrospective | implemented, run (864 claims) |
| Method comparison experiment | implemented, run (1,109 claims) |
| Geocoder reranker experiment | implemented, run (100 labelled tweets; negative result preserved) |
| Geography/time/missing-source ablations | implemented, run (41 claims) |
| Blind review queue (200) | prepared, awaiting 2 human reviewers |
| X collection plan (~5,000) | dry-run complete; NOT executed - awaiting budget + full-archive access |
| OPERA DSWx-S1 flood scenes | blocked: needs NASA Earthdata login |
| Severe-weather verification | implemented, sampled on real data (Open-Meteo ERA5, worldwide, no key); full 1,177-post rerun pending - regenerate with the command below |
| Language detection | implemented (langdetect); corpus ~96% English, non-English posts flagged not mis-extracted |
| NWS storm reports / AirNow / GLOBE connectors | proposed future work |
| TikTok | adapter exists, access not approved; outside critical path |
| API spend this week | **$0** (FIRMS/USGS/Nominatim/NYC Open Data free; X pilot not run) |

## Known limitations (say these out loud if asked)

- Verdicts are automated and unreviewed; no accuracy/precision/recall is
  claimed - the review queue exists to produce the first human labels.
- "Available when posted" uses stated publication-lag assumptions for NRT
  products; SP archive / daily / QC'd summaries are retrospective-only.
- Event dates are computed in UTC; local-timezone conversion is not yet done.
- FloodNet matching is intersection-level; a wet sensor supports flooding
  nearby, not at an exact address.
- `proximity` method in the experiment re-derives the pipeline rule (kept to
  show the pipeline is fundamentally a place/time matcher).
