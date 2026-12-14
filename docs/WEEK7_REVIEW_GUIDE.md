# Week 7 blind review guide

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
