"""Week 7 stage 8b -- blind review queue for human verification.

Samples eligible verified claims into a stratified review set for TWO human
reviewers. Machine labels (LLM annotations, rule categories, pipeline verdicts)
are shipped *alongside* but clearly marked -- they are NOT ground truth and
must not be copied into the human label fields.

Strata: category x pipeline verdict x location precision (ambiguous vs
resolved) x evidence availability. Target 200 claims; if the corpus supports
fewer, report the actual n.

Outputs:
    data/processed/week7_review_queue.csv     WITH post text (git-ignored)
    data/annotations/week7_review_queue.csv   text-free index (tracked):
        claim_id, reviewer slots, strata, post_id -- reviewers get text from
        the processed file or the dashboard.
    docs/WEEK7_REVIEW_GUIDE.md                reviewer instructions
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ANN = ROOT / "data" / "annotations"
TARGET = 200
VERDICTS = ["Supported", "Inconclusive", "Insufficient evidence"]
CATS = ["wildfire", "flood", "hydrology", "drought"]

GUIDE = """# Week 7 blind review guide

You are reviewing claims produced by the verification pipeline. Your labels are
the FIRST human ground truth for this project -- machine outputs are not
ground truth and must not be copied.

## What to judge

For each claim ask: **does the physical evidence actually support what the
post asserts, at the place and time the post describes?**

* `supported`      -- evidence matches the asserted event at the claimed
                      place and time (street-level or better for floods;
                      satellite detection for wildfires is *consistent with*
                      but does not prove every detail)
* `contradicted`   -- positive evidence rules out the specific assertion
                      (rare; absence of data is NOT a contradiction)
* `insufficient`   -- evidence exists but cannot settle the claim
* `not_verifiable` -- the post is not a checkable environmental claim
                      (opinion, question, forecast, figurative, repost)
* `unclear`        -- you cannot decide from the evidence shown

## Fields to fill (per reviewer)

* `reviewer1_verdict` / `reviewer2_verdict`: one of the labels above
* `reviewer1_note` / `reviewer2_note`: what evidence decided it, or what is missing
* `adjudicated_verdict`: filled only if reviewers disagree, by discussion

## Rules

* Judge the CLAIM, not the post's tone or the author's credibility.
* A FIRMS detection supports "a fire burned near X around T" -- it does NOT
  verify cause, acreage, damage or blame.
* A dry USGS gauge does not disprove urban/pluvial flooding; a wet gauge on a
  different river does not confirm the claimed river.
* FloodNet sensors cover only their own intersections.
* Do not look at `pipeline_verdict` until after you record your own verdict.
"""


def main(target=TARGET):
    recs = [json.loads(l) for l in (PROC / "claim_verification.jsonl").read_text().splitlines() if l.strip()]
    links = {}
    lp = PROC / "week7_evidence_links.jsonl"
    if lp.exists():
        for line in lp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                links[str(r["claim_id"])] = r
    posts = {str(r["post_id"]): r for r in
             pd.read_csv(PROC / "x_llm_annotated.csv", dtype=str).to_dict("records")}

    elig = [r for r in recs if r.get("verdict") in VERDICTS and r.get("category") in CATS
            and r.get("latitude") and r.get("event_date")]
    # stratify: category x verdict x ambiguity
    strata = {}
    for r in elig:
        key = (r["category"], r["verdict"],
               "ambiguous" if r.get("ambiguity_status") == "ambiguous" else "resolved")
        strata.setdefault(key, []).append(r)
    picked = []
    keys = sorted(strata, key=lambda k: -len(strata[k]))
    # round-robin across strata until target
    idx = {k: 0 for k in keys}
    while len(picked) < target:
        progressed = False
        for k in keys:
            rows = strata[k]
            if idx[k] < len(rows) and len(picked) < target:
                picked.append(rows[idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    rows = []
    for r in picked:
        pid = str(r["claim_id"])
        post = posts.get(pid, {})
        link = links.get(pid, {})
        key = (r["category"], r["verdict"],
               "ambiguous" if r.get("ambiguity_status") == "ambiguous" else "resolved")
        rows.append({
            "claim_id": pid, "stratum": "|".join(key),
            "category": r["category"], "pipeline_verdict_machine_only": r["verdict"],
            "location_text": r.get("location_text"), "display_name": r.get("display_name"),
            "latitude": r.get("latitude"), "longitude": r.get("longitude"),
            "event_date": r.get("event_date"), "published_at": r.get("published_at"),
            "ambiguity_status": r.get("ambiguity_status"),
            "n_evidence_links": link.get("n_evidence_links"),
            "distinct_source_families": "|".join(link.get("distinct_source_families") or []),
            "text": post.get("text") or r.get("original_claim"),
            "created_at": post.get("created_at"),
            # human fields -- left EMPTY on purpose
            "reviewer1_verdict": "", "reviewer1_note": "",
            "reviewer2_verdict": "", "reviewer2_note": "",
            "adjudicated_verdict": "", "adjudicated_note": "",
        })
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "week7_review_queue.csv", index=False)
    idx_df = df.drop(columns=["text"]).copy()
    ANN.mkdir(parents=True, exist_ok=True)
    idx_df.to_csv(ANN / "week7_review_queue.csv", index=False)
    (ROOT / "docs" / "WEEK7_REVIEW_GUIDE.md").write_text(GUIDE)
    print(f"{len(df)} claims queued across {df['stratum'].nunique()} strata "
          f"(target {target}); text file: {PROC/'week7_review_queue.csv'}")
    print(df.groupby(["category", "pipeline_verdict_machine_only"]).size().to_string())
    return df


if __name__ == "__main__":
    main()
