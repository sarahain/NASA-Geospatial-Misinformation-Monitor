# Limitations

1. **No ground truth for verification.** No claim has a human-verified truth label. Outcome counts describe system behaviour, not correctness.
2. **Machine labels.** Hazard type, relevance and location text for the X corpus come from a local LLM and were not human-reviewed.
3. **"Supported" is not "true".** It means an observation of the right type exists near the claimed place and time.
4. **Weak temporal specificity for fire.** Detections at the same place 30 or 365 days earlier match nearly as often as on the claimed date, so a match in a fire-prone area is weak evidence for the specific claim.
5. **No contradictions are produced.** The current sources rarely make positive statements against a claim, so the system cannot yet flag likely false claims; it can only fail to support them.
6. **Location is the bottleneck.** 1,237 of 2,487 checkable claims name a place too coarse or ambiguous to match.
7. **Dates.** 1,427 of 2,487 event dates default to the posting time.
8. **Coverage.** USGS gauges and NWS storm reports cover the United States only. The 50 km radius result is a lower bound. MODIS, VIIRS and other products are used through FIRMS and the existing adapters; NASA GLOBE Observer is not integrated.
9. **Sampling.** Posts come from keyword searches on X over a limited period and are not representative of all hazard discussion.
10. **Uncalibrated score.** The evidence score is a heuristic.
11. **HumAID experiment** measures hazard-type classification, not veracity, and is dominated by hurricane tweets.
12. **HPC.** Scripts have not been run on the university cluster; no CUDA run has taken place.
13. **Dashboard header.** The header line shows wildfire counts from the earlier Week 5–6 satellite check (787 checked, 470 with satellite support), which uses different rules from the Week 9–10 outcomes (721 wildfire claims, 122 supported at 25 km). The two should not be compared directly.
