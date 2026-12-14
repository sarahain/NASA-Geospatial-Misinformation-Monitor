"""Network stage: retrieve live evidence for every checkable claim.

Kept separate from fusion so it can run on a node with outbound internet
(login / data-transfer node) while ``evidence_fusion.py`` runs offline on
compute nodes. Free, keyless sources only (NWS storm reports via IEM, NASA
POWER); responses are cached on disk and the output is resumable.

    python src/evidence_enrich.py                    # all eligible claims
    python src/evidence_enrich.py --sources lsr      # storm reports only
    python src/evidence_enrich.py --limit 50

Output: data/evidence/live_evidence.jsonl  (one line per claim; no post text)
"""
import argparse
import json
import logging
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence_adapters as ea  # noqa: E402
import evidence_fusion  # noqa: E402
import paths  # noqa: E402

log = logging.getLogger("evidence_enrich")
SOURCES = {"lsr": ea.StormReportAdapter, "power": ea.NasaPowerAdapter}


def eligible(rec, adapter):
    return (rec.get("claim_relevance") == "verifiable_claim" and rec.get("category") in adapter.categories
            and rec.get("latitude") not in (None, "") and bool(rec.get("event_date")))


def as_claim(rec):
    return {"claim_id": rec.get("claim_id"), "category": rec.get("category"), "text": rec.get("original_claim"),
            "latitude": rec.get("latitude"), "longitude": rec.get("longitude"), "event_date": rec.get("event_date"),
            "date_uncertainty_days": rec.get("date_uncertainty_days"), "published_at": rec.get("published_at")}


def run(sources=("lsr", "power"), limit=None, output=None, claims=None, adapters=None):
    output = Path(output or evidence_fusion.LIVE_EVIDENCE)
    output.parent.mkdir(parents=True, exist_ok=True)
    adapters = adapters or {name: SOURCES[name]() for name in sources}
    claims = claims if claims is not None else evidence_fusion.load_claims()
    done = {str(r["claim_id"]): set(r.get("sources_queried") or []) for r in paths.read_jsonl(output)}
    todo = [r for r in claims if any(eligible(r, a) for a in adapters.values())
            and not set(adapters) <= done.get(str(r.get("claim_id")), set())][:limit]
    counts, t0 = Counter(), time.time()
    with open(output, "a", encoding="utf-8") as out:
        for i, rec in enumerate(todo, 1):
            records, queried = [], []
            for name, adapter in adapters.items():
                if not eligible(rec, adapter):
                    continue
                found = adapter.fetch(as_claim(rec))
                queried.append(name)
                records += [r.to_dict() for r in found]
                counts[f"{name}_claims_queried"] += 1
                counts[f"{name}_claims_with_records"] += bool(found)
                counts[f"{name}_records"] += len(found)
            out.write(paths.dumps_line({"claim_id": str(rec.get("claim_id")), "sources_queried": queried,
                                        "queried_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                        "records": records}) + "\n")
            out.flush()
            if i % 100 == 0:
                log.info("enriched %d/%d claims in %.0f s", i, len(todo), time.time() - t0)
    return {"claims_processed": len(todo), "already_done": len(done), "seconds": round(time.time() - t0, 1),
            **counts}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", default="lsr,power")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    print(json.dumps(run([s for s in a.sources.split(",") if s], a.limit), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
