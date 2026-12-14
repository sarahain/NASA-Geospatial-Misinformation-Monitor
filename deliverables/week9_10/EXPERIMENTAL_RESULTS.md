# Experimental results

All numbers are from experiments run locally on an Apple M2 (CPU; MPS for one NER run). None of the verification figures are accuracy figures: there are no human truth labels.

## 1. Verification outcomes

Fusion over the 3,102 machine-flagged claims (`data/evaluation/week9_ladder.json`, configuration 4):

| Outcome | Claims |
|---|---|
| Supported | 270 |
| Contradicted | 0 |
| Insufficient evidence | 914 |
| Location ambiguous | 1,237 |
| Date ambiguous | 49 |
| Source unavailable | 17 |
| Out of scope | 615 |

The unified pipeline re-derives event type, place and date for all 3,329 posts and runs offline, so its counts differ (`data/evaluation/pipeline_research_summary.json`): supported 270, insufficient 908, location ambiguous 1,330, date ambiguous 50, source unavailable 62, out of scope 709. Geographic resolution rate for checkable claims 0.911; evidence retrieval rate 0.766; abstention rate 0.897.

## 2. Method ladder (`week9_ladder.json`, chart `ladder_outcomes_all_claims.png`)

| Configuration | Supported | Insufficient | Location amb. | Date amb. | Source unavail. |
|---|---|---|---|---|---|
| 1 Text only | 2,286 | 201 | 0 | 0 | 0 |
| 2 Text + geography | 1,116 | 73 | 1,248 | 50 | 0 |
| 3 + satellite | 122 | 408 | 175 | 16 | 1,766 |
| 4 + environmental sources | 270 | 914 | 1,237 | 49 | 17 |

In configurations 1 and 2 "supported" only means the text (and place) pass the checks; no observation is consulted. Scoring time is 0.7 to 41 microseconds per claim on cached evidence (median of 3); this excludes retrieval.

## 3. Radius sensitivity, 721 wildfire claims, 48 h window (`week9_radius_outcomes.json`)

| Radius | Supported | Insufficient |
|---|---|---|
| 5 km | 32 | 498 |
| 10 km | 63 | 467 |
| 25 km | 122 | 408 |
| 50 km | 160 (lower bound) | 370 |

Stored detections cover about ±0.25° around each claim, so the 50 km figure is incomplete.

## 4. FIRMS negative controls (`week9_firms_controls.json`, chart `firms_threshold_controls.png`)

200 wildfire and 150 flood place-days sampled; 1,915 archive requests, 10 failed. Share of place-days with a detection inside the radius and ±48 h:

| Condition | n | 5 km | 10 km | 25 km | 50 km |
|---|---|---|---|---|---|
| True place and time | 199 | 8.5% | 16.1% | 40.7% | 63.8% |
| Wrong place | 199 | 0.0% | 0.5% | 9.5% | 31.7% |
| 30 days earlier | 200 | 5.0% | 13.0% | 31.0% | 56.0% |
| 365 days earlier | 199 | 5.5% | 12.6% | 35.7% | 62.3% |
| Flood claims (unrelated event) | 150 | 2.7% | 4.0% | 16.0% | 34.0% |

Reading: a match separates the right place from a wrong one, but it does not separate the claimed date from other dates at the same place. `week9_examples.json` reports that of 80 place-days matched at 25 km, 47 also matched 30 days earlier, 52 also matched a year earlier, and 22 matched in neither control. A 50 km radius is too permissive: about a third of wrong-place and unrelated queries match.

Coverage control: 50 claims queried for 1999-09-28, before either archive starts. All 50 returned "source unavailable"; none were contradicted; no requests were sent.

## 5. Event-type classification on HumAID (`week9_event_classification.json`)

43,401 tweets after removing duplicate texts, 13 events, 4 classes (tropical cyclone 31,375; earthquake 6,967; wildfire 3,757; flood 1,302). Labels are the dataset's own event labels.

| System | Accuracy | Macro-F1 |
|---|---|---|
| Rule-based terms (no training; earthquake not in its taxonomy) | 0.425 | 0.400 |
| TF-IDF + logistic regression, leave-one-event-out | 0.753 (95% CI 0.749–0.757) | 0.455 |
| Same model, validation on events seen in training | 0.976 | 0.962 |
| Same model, random 80/20 split | 0.970 | 0.954 |

Some held-out events are almost entirely misclassified (Maryland floods 0.004, Sri Lanka floods 0.016), while hurricanes are above 0.9. Classes are imbalanced. Hyperparameters were not tuned.

## 6. Error analysis (`week9_error_analysis.csv`)

The most common abstention is a severe-weather claim whose place is a state- or country-sized area (661 claims), followed by severe-weather claims where sources returned data but nothing matched (211).

## 7. Metrics not computed

Accuracy, precision, recall, F1 and confusion matrices for claim verification: blocked, 0 human labels. Location extraction accuracy is available only for the Week 3 set of 93 single-annotator place labels (see `docs/week3_error_analysis.md`).
