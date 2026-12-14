# Research methodology

## Pipeline

Each stage writes its own JSONL file under `data/processed/pipeline/<profile>/`, so a stage can be inspected or re-run alone. An interrupted run resumes from the last written record.

```mermaid
flowchart LR
  A[01 ingest<br>X API posts] --> B[02 preprocess<br>normalise, dedup]
  B --> C[03 NER<br>spaCy / transformer]
  C --> D[04 event type]
  D --> E[05 location text]
  E --> F[06 event date]
  F --> G[07 geocode<br>cached Nominatim]
  G --> H[08 evidence<br>FIRMS, USGS, NWS LSR,<br>POWER, ERA5, FloodNet]
  H --> I[09 verify<br>fusion + outcome]
  I --> J[report / dashboard]
```

## System architecture

```mermaid
flowchart TB
  subgraph Data
    X[X API posts<br>data/processed, not in Git]
    HU[HumAID public dataset]
    CA[API response caches]
  end
  subgraph Core[src/]
    P[pipeline.py]
    EA[evidence_adapters.py]
    EF[evidence_fusion.py<br>configs/fusion.yaml]
    VO[verification_outcomes.py]
    WI[whatif.py]
    EX[final_experiments.py<br>firms_controls.py<br>dataset_audit.py]
  end
  subgraph Out
    EV[data/evaluation/*.json, csv]
    CH[results/week9_10/*.png]
    DB[Streamlit dashboard<br>app.py, views/, dashboard/]
  end
  X --> P --> EA --> EF --> VO --> EV
  CA --> EA
  HU --> EX --> EV --> CH
  VO --> WI --> DB
  EV --> DB
  HPC[hpc/ scripts] -.same entry points.-> P
```

## Verification workflow

```mermaid
flowchart TD
  S[Claim] --> Q1{Asserted, checkable<br>environmental claim?}
  Q1 -- no --> OOS[Out of scope]
  Q1 -- yes --> Q2{Evidence score<br>above threshold?}
  Q2 -- "source reports against claim" --> CON[Contradicted]
  Q2 -- yes --> SUP[Supported]
  Q2 -- no --> Q3{Place resolved<br>and specific?}
  Q3 -- no --> LA[Location ambiguous]
  Q3 -- yes --> Q4{Event date reliable?}
  Q4 -- no --> DA[Date ambiguous]
  Q4 -- yes --> Q5{Did any source<br>return data?}
  Q5 -- no --> SU[Source unavailable]
  Q5 -- yes --> IE[Insufficient evidence]
```

## Rules

- Evidence is retrieved for the claim's own event date. FIRMS archive products are used for historical dates; a date outside archive coverage gives "source unavailable".
- Absence of a detection is never a contradiction.
- Matching window for active fire: 25 km and 48 hours by default; 5, 10, 25 and 50 km are evaluated.
- The evidence score (`configs/fusion.yaml`) is a heuristic combining source reliability, distance and time offset. It is uncalibrated and is not a probability.
- Products that share a sensor type are treated as one independence group, so VIIRS and MODIS do not count as two independent confirmations.
- A place the size of a state or country cannot be "supported" from a match near its centroid.

## Evaluation design

- Method ladder: the same claims scored with text only, text + geography, + satellite, + other environmental sources.
- Negative controls: wrong place (shifted latitude), wrong time (30 days earlier), wrong year (365 days earlier), unrelated event type (flood claims queried for fire), and no satellite coverage (date before the archive starts).
- Event classification: leave-one-event-out on HumAID after removing exact duplicate texts, compared with a random split to show the effect of leakage.
- Human labels: `data/annotations/week7_review_queue.csv` holds 200 stratified claims for two independent reviewers plus adjudication; guide in `docs/WEEK7_REVIEW_GUIDE.md`. No verdicts are filled in.
