"""Week 7 stage 6 -- targeted expansion plan for up to ~5,000 real X posts.

Builds the collection plan FROM the event coverage matrix
(``data/evaluation/week7_events.json``): events are prioritised where physical
evidence exists but our social data are thin -- i.e. high evidence coverage
(FIRMS archive / USGS / FloodNet) and few existing checkable claims, plus the
NYC FloodNet case where street-level posts would directly exercise the new
sensor evidence.

The plan reserves ~20% of the quota for a *broader comparison sample* so we
can measure whether targeted queries over-represent heavily documented places
or obvious positive cases.

**Dry run by default.** ``--pilot N --confirm-paid-run`` executes a small
capped pilot through ``src/x_ingestion.py`` (official X API v2 search/all --
full-archive access is required for these historical windows; recent-search
covers only ~7 days). No keys are stored; cost is reported per retrieved post
with the unit price marked as *estimate -- verify at console.x.com*.

Outputs:
    data/evaluation/week7_collection_plan.json
    docs/WEEK7_COLLECTION_PLAN.md
    data/processed/x_week7_pilot/   (only when executed)
"""
import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
EVAL = ROOT / "data" / "evaluation"
PLAN_JSON = EVAL / "week7_collection_plan.json"
PLAN_MD = ROOT / "docs" / "WEEK7_COLLECTION_PLAN.md"

TOTAL_TARGET = 5000
PILOT_TARGET = 50
COMPARISON_SHARE = 0.20
# Observed funnel yields (week7_inventory): candidates->relevant ~39.5%,
# relevant->checkable (location+date+integrated category) ~33%.
YIELD_RELEVANT_PER_100 = 39.5
YIELD_CHECKABLE_PER_100_RELEVANT = 33.0
# X API v2 pay-per-use list price is ~$0.005/post read for search; pricing
# changes -- always verify at console.x.com before a paid run.
EST_USD_PER_POST = 0.005

WILDFIRE_TERMS = ["wildfire", "fire", "brush fire", "evacuation", "containment", "acres burned", "fire perimeter"]
FLOOD_TERMS = ["flood", "flooding", "flash flood", "street flooding", "evacuation", "underwater", "rain"]


def _place_queries(top_locations, n=3):
    """Turn the event's most common location strings into query aliases."""
    places = []
    for loc, _cnt in top_locations:
        loc = (loc or "").strip()
        if not loc or loc in ("?", "TX"):
            continue
        places.append(loc)
        # also the part before a comma ("San Clemente" from "San Clemente, California")
        head = loc.split(",")[0].strip()
        if head and head != loc:
            places.append(head)
    seen, out = set(), []
    for p in places:
        if p.lower() not in seen and len(p) >= 4:
            seen.add(p.lower())
            out.append(p)
        if len(out) >= n:
            break
    return out


def _event_query(event, hazard_terms):
    places = _place_queries(event.get("top_locations") or [])
    if not places:
        return None
    place_expr = " OR ".join(f'"{p}"' if " " in p else p for p in places[:3])
    hazard_expr = " OR ".join(hazard_terms[:5])
    return f"({hazard_expr}) ({place_expr}) -is:retweet"


def _window(event, pad_days=3):
    try:
        d0 = date.fromisoformat(event["date_min"]) - timedelta(days=pad_days)
        d1 = date.fromisoformat(event["date_max"]) + timedelta(days=pad_days)
    except (TypeError, ValueError):
        return None, None
    return f"{d0.isoformat()}T00:00:00Z", f"{d1.isoformat()}T23:59:59Z"


def event_priority(event):
    """Higher = evidence exists but social coverage is thin."""
    score = 0.0
    if event.get("firms", {}).get("status") == "covered":
        score += 2.0
    if event.get("usgs_coverage"):
        score += 2.0
    if event.get("floodnet_coverage"):
        score += 3.0                      # street-level sensor evidence is rare
    score += min(event.get("n_supported", 0), 20) / 20.0
    score -= min(event.get("checkable_claims", 0), 100) / 100.0   # thin social data bonus
    return score


def build_plan():
    events_path = EVAL / "week7_events.json"
    events = json.loads(events_path.read_text())["events"] if events_path.exists() else []
    cands = []
    for e in events:
        if e.get("checkable_claims", 0) < 3:
            continue
        prio = event_priority(e)
        hazard_terms = WILDFIRE_TERMS if e["category"] == "wildfire" else FLOOD_TERMS
        q = _event_query(e, hazard_terms)
        if not q:
            continue
        start, end = _window(e)
        cands.append({"event_id": e["event_id"], "category": e["category"],
                      "priority": round(prio, 3), "query": q, "start_time": start, "end_time": end,
                      "existing_checkable_claims": e["checkable_claims"],
                      "existing_claims": e["n_claims"], "n_supported": e["n_supported"],
                      "top_locations": e["top_locations"][:3],
                      "evidence": {"firms": e.get("firms", {}).get("status"),
                                   "usgs": e.get("usgs_coverage"),
                                   "floodnet": e.get("floodnet_coverage")}})
    cands.sort(key=lambda c: -c["priority"])
    # allocate ~80% across top events, ~20% comparison sample
    event_quota_total = int(TOTAL_TARGET * (1 - COMPARISON_SHARE))
    comparison_quota = TOTAL_TARGET - event_quota_total
    weights = [max(c["priority"], 0.1) for c in cands[:8]]
    wsum = sum(weights)
    for i, c in enumerate(cands):
        c["target_posts"] = int(round(event_quota_total * weights[i] / wsum)) if i < len(weights) else 0
    comparison = {
        "label": "comparison_broad",
        "query": "(wildfire OR flood OR \"flash flood\" OR evacuation) (damage OR homes OR \"road closed\" OR \"power outage\") -is:retweet",
        "start_time": None, "end_time": None, "target_posts": comparison_quota,
        "note": "recent-search window only (~7 days) unless full-archive enabled; measures whether "
                "targeted queries over-represent documented events",
        "priority": 0.0,
    }
    plan_items = [c for c in cands if c["target_posts"] > 0] + [comparison]
    total = sum(c["target_posts"] for c in plan_items)
    for c in plan_items:
        c["est_posts_retrieved"] = c["target_posts"]
        c["est_relevant"] = round(c["target_posts"] * YIELD_RELEVANT_PER_100 / 100, 1)
        c["est_checkable_claims"] = round(c["est_relevant"] * YIELD_CHECKABLE_PER_100_RELEVANT / 100, 1)
        c["est_cost_usd_at_0.005"] = round(c["target_posts"] * EST_USD_PER_POST, 2)
        c["cost_note"] = "estimate; verify unit price at console.x.com"
    plan = {"total_target_posts": total, "generated": "week7_collection_plan-1.0",
            "endpoint": "https://api.twitter.com/2/tweets/search/all (full-archive; 403 = no archive access)",
            "items": plan_items}
    PLAN_JSON.write_text(json.dumps(plan, indent=2))
    return plan


def render_md(plan):
    lines = ["# Week 7 targeted X collection plan (dry run)", "",
             f"Total target: **{plan['total_total' if 'total_total' in plan else 'total_target_posts']} posts** "
             f"(~{plan['total_target_posts'] * EST_USD_PER_POST:.0f} USD at the *estimated* "
             f"${EST_USD_PER_POST}/post -- verify pricing before enabling).", "",
             "| # | Event | Query | Window (UTC) | Target posts | Est. relevant | Est. checkable | Est. cost |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for i, c in enumerate(plan["items"], 1):
        name = c.get("event_id") or c.get("label")
        lines.append(f"| {i} | {name} | `{c['query'][:90]}` | "
                     f"{c.get('start_time') or 'recent ~7d'} -> {c.get('end_time') or ''} | "
                     f"{c['target_posts']} | {c['est_relevant']} | {c['est_checkable_claims']} | "
                     f"${c['est_cost_usd_at_0.005']} |")
    lines += ["", "## Why this ranking", "",
              "Events are scored by evidence coverage (FIRMS archive / USGS / FloodNet) minus "
              "existing checkable-claim density. The first row is the highest-scoring event. "
              "Check the event's resolved place before paying for a query: an event whose claims "
              "were geocoded to the wrong region inherits that region's evidence coverage.", "",
              "## Guardrails", "",
              "- Dry run unless `--pilot N --confirm-paid-run` is passed explicitly.",
              "- Historical windows need the full-archive endpoint (pay-per-use); a 403 means "
              "archive access is not enabled on the account.",
              "- Checkpointing + resume are handled by `src/x_ingestion.py`; API keys stay in `.env`.",
              "- Native reposts are excluded (`-is:retweet`); quote chains are clustered post-hoc.",
              ""]
    PLAN_MD.write_text("\n".join(lines))


def execute_pilot(plan, pilot_target=PILOT_TARGET, confirm=False):
    """Run a small capped pilot through the official API. Returns stats."""
    import x_ingestion as xi
    if not confirm:
        return {"error": "pilot requires --confirm-paid-run"}
    import collection_budget
    allowed, reason = collection_budget.authorize(pilot_target * 3)   # candidate_limit is 3x the target
    if not allowed:
        return {"error": f"budget guard: {reason}"}
    token = xi.get_bearer_token()
    if not token:
        return {"error": "X_BEARER_TOKEN not set"}
    out_dir = PROC_DIR = ROOT / "data" / "processed" / "x_week7_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    remaining = pilot_target
    for item in plan["items"]:
        if remaining <= 0:
            break
        target = min(remaining, max(5, item["target_posts"] // 10))
        ckpt = out_dir / f"checkpoint_{(item.get('event_id') or item.get('label'))}.json"
        out_csv = out_dir / f"posts_{(item.get('event_id') or item.get('label'))}.csv"
        raw_csv = out_dir / f"raw_{(item.get('event_id') or item.get('label'))}.csv"
        try:
            res = xi.collect_search(
                [(item.get("event_id", item["label"]), item["query"])], token,
                target=target, candidate_limit=target * 3,
                start_time=item.get("start_time"), end_time=item.get("end_time"),
                full_archive=True, exclude_replies=True,
                output_path=str(out_csv), raw_path=str(raw_csv),
                checkpoint_path=str(ckpt))
            res["event_id"] = item.get("event_id", item["label"])
            results.append(res)
            remaining -= res.get("relevant", 0)
        except Exception as exc:
            results.append({"event_id": item.get("event_id", item["label"]),
                            "error": repr(exc)[:200]})
            break
    collection_budget.record("week7_pilot", sum(r.get("candidates_retrieved", 0) for r in results))
    return {"pilot_results": results, "posts_retrieved": sum(r.get("candidates_retrieved", 0) for r in results),
            "est_cost_usd": round(sum(r.get("candidates_retrieved", 0) for r in results) * EST_USD_PER_POST, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", type=int, default=0, help="execute a capped pilot of N posts (needs --confirm-paid-run)")
    ap.add_argument("--confirm-paid-run", action="store_true")
    a = ap.parse_args()
    plan = build_plan()
    render_md(plan)
    print(f"plan: {plan['total_target_posts']} posts across {len(plan['items'])} items -> {PLAN_JSON}")
    for c in plan["items"][:6]:
        print(f"  {(c.get('event_id') or c.get('label')):30s} target={c['target_posts']:5d} est_checkable={c['est_checkable_claims']:6.1f}")
    if a.pilot:
        print(json.dumps(execute_pilot(plan, a.pilot, a.confirm_paid_run), indent=2))
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    sys.exit(main())
