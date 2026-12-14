"""Spending guard and ledger for paid X API collection.

Nothing is collected unless a budget has been set explicitly:

    X_BUDGET_USD          total approved spend (default 0 -> every paid run is refused)
    X_COST_PER_POST_USD   unit price to assume (default 0.005; verify in the X developer console)

    python src/collection_budget.py            # approved budget, spend so far, remaining

``authorize`` is called before a paid run, ``record`` after it; the ledger
(``data/processed/collection_ledger.json``, git-ignored) keeps one entry per run.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths  # noqa: E402

LEDGER = paths.PROCESSED / "collection_ledger.json"
DEFAULT_UNIT_PRICE = 0.005


def unit_price():
    return float(os.environ.get("X_COST_PER_POST_USD") or DEFAULT_UNIT_PRICE)


def approved_budget():
    return float(os.environ.get("X_BUDGET_USD") or 0.0)


def load(ledger=LEDGER):
    p = Path(ledger)
    return json.loads(p.read_text()) if p.exists() else {"runs": []}


def spent(ledger=LEDGER):
    return round(sum(r.get("cost_usd", 0.0) for r in load(ledger)["runs"]), 4)


def status(ledger=LEDGER):
    budget, used = approved_budget(), spent(ledger)
    return {"approved_budget_usd": budget, "spent_usd": used, "remaining_usd": round(max(0.0, budget - used), 4),
            "unit_price_usd": unit_price(), "posts_affordable": int(max(0.0, budget - used) / unit_price()),
            "runs": len(load(ledger)["runs"])}


def authorize(planned_posts, ledger=LEDGER):
    """(allowed, reason). A run is allowed only if its worst-case cost fits the remaining budget."""
    s = status(ledger)
    cost = round(planned_posts * s["unit_price_usd"], 4)
    if s["approved_budget_usd"] <= 0:
        return False, "no budget approved: set X_BUDGET_USD after the spending limit is authorized"
    if cost > s["remaining_usd"]:
        return False, (f"planned {planned_posts} posts (~${cost}) exceeds the remaining budget "
                       f"${s['remaining_usd']} of ${s['approved_budget_usd']}")
    return True, f"~${cost} of ${s['remaining_usd']} remaining"


def record(run_name, posts_returned, ledger=LEDGER, note=None):
    data = load(ledger)
    data["runs"].append({"run": run_name, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "posts_returned": int(posts_returned), "unit_price_usd": unit_price(),
                         "cost_usd": round(posts_returned * unit_price(), 4), "note": note})
    paths.atomic_write_json(ledger, data)
    return data["runs"][-1]


if __name__ == "__main__":
    print(json.dumps(status(), indent=2))
