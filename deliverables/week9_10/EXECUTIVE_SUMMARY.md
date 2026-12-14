# Executive summary

The project checks environmental hazard claims in social media posts against independent observations: NASA FIRMS active-fire detections (VIIRS, MODIS), USGS stream gauges, NWS storm reports, NASA POWER and ERA5 weather, and FloodNet street sensors. It is an evidence-retrieval and triage system. It does not decide whether a post is misinformation.

## What exists

- A nine-stage, checkpointed pipeline from raw post to verification outcome (`src/pipeline.py`).
- Six verification outcomes with a written explanation for each claim (`src/verification_outcomes.py`). A claim is only "contradicted" if a source positively reports against it; an empty satellite result never contradicts a claim.
- A Streamlit dashboard where a real claim can be selected and its place, date and matching radius changed to see how the outcome responds.
- Negative-control and threshold experiments against the real FIRMS archive.
- HPC scripts, tested locally only.

## Main findings (all from files in `data/evaluation/`)

1. Of 3,102 machine-flagged hazard claims, 270 are supported by an observation, none are contradicted, and 2,217 end in an abstention. The largest group (1,237) is "location ambiguous": the place named is too coarse or has several candidates.
2. Using text alone, 2,286 claims would be accepted as checkable assertions. Adding geography, satellite and environmental evidence reduces "supported" to 270. The system gets more conservative as evidence is required; without human labels we cannot say it gets more accurate.
3. A FIRMS match is specific to place but only weakly specific to time. At 25 km, 40.7% of true wildfire place-days match, against 9.5% when the place is shifted, but 31.0% when the date is moved back 30 days and 35.7% when it is moved back a year.
4. Hazard-type classification on HumAID drops from 0.970 accuracy on a random split to 0.753 when whole events are held out. Random splits overstate performance.

## What is missing

- No human-verified truth labels. 200 claims are queued for two reviewers and none are labelled, so there is no accuracy, precision, recall or F1 for verification.
- No run on the university HPC or on a CUDA GPU.

## Mentor presentation outline (about 10 minutes)

1. Research question and why "no detection" is not "false" (1 min)
2. Data: 8,429 X posts collected, 3,329 analysed, 43,409 HumAID tweets; what is machine-labelled and what is human-labelled (1 min)
3. Pipeline and the six outcomes (2 min) — diagram in RESEARCH_METHODOLOGY.md
4. Live demo: Claim investigation page, change radius 25 → 5 km, move the claim (2 min)
5. Results: outcome distribution, method ladder, negative controls, event hold-out (3 min) — charts in `results/week9_10/`
6. Limitations and next steps: annotation of the 200-claim queue, HPC run (1 min)
