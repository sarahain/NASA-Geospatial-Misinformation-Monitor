"""Environmental evidence knowledge graph (NetworkX).

Built from the fusion output, so it contains no post text:

    claim  --about-->       event        (space-time cluster of same-hazard claims)
    claim  --located_in-->  place        (0.25 degree cell)
    claim  --dated-->       date
    event  --located_in-->  place
    observation --supports | context | contradicts--> claim
    observation --from-->   source       (independence group)

One observation node is shared by every claim it was matched to, so the graph
shows which claims rest on the same physical observation and which events have
claims with different outcomes.

Events are DBSCAN clusters per hazard category over a combined space-time
distance: two claims are neighbours when they are within ``eps_km`` AND
``eps_days``. Unclustered claims become single-claim events.

    python src/evidence_graph.py
    trace(graph, claim_id)      # why a claim received its verdict
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths  # noqa: E402

EPS_KM, EPS_DAYS, MIN_SAMPLES = 75.0, 14, 2
CELL_DEG = 0.25
GRAPH_OUT = paths.PROCESSED / "evidence_graph.json"
SUMMARY_OUT = paths.EVALUATION / "evidence_graph_summary.json"
FUSION = paths.PROCESSED / "fusion_verdicts.jsonl"
POSITIVE = {"SUPPORTED", "PARTIALLY_SUPPORTED"}


def _day(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def haversine_matrix(lat, lon):
    lat, lon = np.radians(lat)[:, None], np.radians(lon)[:, None]
    a = np.sin((lat - lat.T) / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin((lon - lon.T) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def cluster_events(rows, eps_km=EPS_KM, eps_days=EPS_DAYS, min_samples=MIN_SAMPLES):
    """Return {claim_id: event_id}. Only claims with coordinates and a date are clustered."""
    from sklearn.cluster import DBSCAN
    by_cat = defaultdict(list)
    for r in rows:
        try:
            lat, lon = float(r["latitude"]), float(r["longitude"])
        except (TypeError, ValueError, KeyError):
            continue
        d = _day(r.get("event_date"))
        if d is not None and r.get("category"):
            by_cat[r["category"]].append((str(r["claim_id"]), lat, lon, d.toordinal()))
    events = {}
    for cat, items in sorted(by_cat.items()):
        lat, lon, day = (np.array([it[k] for it in items], dtype=float) for k in (1, 2, 3))
        dist = np.maximum(haversine_matrix(lat, lon) / eps_km, np.abs(day[:, None] - day[None, :]) / eps_days)
        labels = DBSCAN(eps=1.0, min_samples=min_samples, metric="precomputed").fit(dist).labels_
        starts = {lab: int(day[labels == lab].min()) for lab in set(labels) if lab >= 0}
        for (cid, _, _, d), lab in zip(items, labels):
            events[cid] = (f"{cat}:{date.fromordinal(starts[lab]).isoformat()}:{lab:03d}" if lab >= 0
                           else f"{cat}:single:{cid}")
    return events


def cell_id(lat, lon):
    return f"{round(float(lat) / CELL_DEG) * CELL_DEG:.2f},{round(float(lon) / CELL_DEG) * CELL_DEG:.2f}"


def build(rows, events=None):
    events = events if events is not None else cluster_events(rows)
    g = nx.MultiDiGraph()
    members = defaultdict(list)
    for r in rows:
        cid = str(r["claim_id"])
        claim = f"claim:{cid}"
        g.add_node(claim, kind="claim", category=r.get("category"), verdict=r.get("verdict"),
                   score=r.get("heuristic_evidence_score"), pipeline_verdict=r.get("pipeline_verdict"),
                   granularity=r.get("location_granularity"))
        place = None
        if r.get("latitude") not in (None, ""):
            place = f"place:{cell_id(r['latitude'], r['longitude'])}"
            g.add_node(place, kind="place", label=str(r.get("display_name") or "")[:60])
            g.add_edge(claim, place, relation="located_in")
        if r.get("event_date"):
            day = f"date:{str(r['event_date'])[:10]}"
            g.add_node(day, kind="date")
            g.add_edge(claim, day, relation="dated")
        event_id = events.get(cid)
        if event_id:
            event = f"event:{event_id}"
            g.add_node(event, kind="event", category=r.get("category"))
            g.add_edge(claim, event, relation="about")
            members[event].append(r)
            if place and not g.has_edge(event, place):
                g.add_edge(event, place, relation="located_in")
        for ev in r.get("evidence") or []:
            obs = f"obs:{ev.get('observation_id')}"
            source = f"source:{ev.get('independence_group')}"
            g.add_node(obs, kind="observation", source=ev.get("source"), product=ev.get("product"),
                       reference=ev.get("reference"), observation_time=ev.get("observation_time"),
                       measurement=ev.get("measurement"), value=ev.get("value"), units=ev.get("units"))
            g.add_node(source, kind="source")
            g.add_edge(obs, claim, relation=ev.get("relation"), distance_km=ev.get("distance_km"),
                       time_offset_hours=ev.get("time_offset_hours"), record_score=ev.get("record_score"))
            if not g.has_edge(obs, source):
                g.add_edge(obs, source, relation="from")
    for event, rs in members.items():
        days = sorted(str(r["event_date"])[:10] for r in rs if r.get("event_date"))
        g.nodes[event].update(
            n_claims=len(rs), verdicts=dict(Counter(r["verdict"] for r in rs)),
            first_date=days[0] if days else None, last_date=days[-1] if days else None,
            latitude=round(float(np.mean([float(r["latitude"]) for r in rs])), 3),
            longitude=round(float(np.mean([float(r["longitude"]) for r in rs])), 3))
    return g


def kind(g, k):
    return [n for n, d in g.nodes(data=True) if d.get("kind") == k]


def conflicts(g):
    """Events whose claims reached different outcomes: a contradicted claim
    next to a supported one, or supported and unsupported claims about the
    same place and time."""
    out = []
    for e in kind(g, "event"):
        v = g.nodes[e].get("verdicts") or {}
        positive = sum(v.get(k, 0) for k in POSITIVE)
        if v.get("CONTRADICTED") and positive:
            out.append({"event": e, "type": "contradicted_vs_supported", "verdicts": v})
        elif positive and v.get("INSUFFICIENT_EVIDENCE"):
            out.append({"event": e, "type": "mixed_support", "verdicts": v})
    return sorted(out, key=lambda c: -sum(c["verdicts"].values()))


def trace(g, claim_id):
    """Everything connected to one claim: its event, place, date and the
    observations (with relation and provenance) behind its verdict."""
    node = f"claim:{claim_id}"
    if node not in g:
        return None
    out = {"claim": dict(g.nodes[node], claim_id=str(claim_id)), "event": None, "place": None, "date": None,
           "observations": []}
    for _, target, data in g.out_edges(node, data=True):
        key = {"about": "event", "located_in": "place", "dated": "date"}.get(data.get("relation"))
        if key:
            out[key] = dict(g.nodes[target], id=target)
    for source, _, data in g.in_edges(node, data=True):
        shared = sum(1 for _, t in g.out_edges(source) if t.startswith("claim:")) - 1
        out["observations"].append({**g.nodes[source], **data, "id": source, "shared_with_other_claims": shared})
    out["observations"].sort(key=lambda o: -(o.get("record_score") or 0))
    return out


def event_subgraph(g, event_node, max_claims=40):
    """Claims of one event plus their observations and sources (for display)."""
    claims = [s for s, _, d in g.in_edges(event_node, data=True) if d.get("relation") == "about"][:max_claims]
    nodes = {event_node, *claims}
    for c in claims:
        for obs, _ in g.in_edges(c):
            nodes.add(obs)
            nodes.update(t for _, t in g.out_edges(obs) if t.startswith("source:"))
    return g.subgraph(nodes)


def summarize(g):
    events = kind(g, "event")
    multi = [e for e in events if (g.nodes[e].get("n_claims") or 0) > 1]
    shared = [o for o in kind(g, "observation")
              if sum(1 for _, t in g.out_edges(o) if t.startswith("claim:")) > 1]
    cf = conflicts(g)
    top = sorted(events, key=lambda e: -(g.nodes[e].get("n_claims") or 0))[:15]
    return {
        "nodes": dict(Counter(d.get("kind") for _, d in g.nodes(data=True))),
        "edges": dict(Counter(d.get("relation") for _, _, d in g.edges(data=True))),
        "events": len(events), "events_with_multiple_claims": len(multi),
        "claims_in_multi_claim_events": sum(g.nodes[e]["n_claims"] for e in multi),
        "observations_shared_by_multiple_claims": len(shared),
        "events_with_conflicting_outcomes": dict(Counter(c["type"] for c in cf)),
        "clustering": {"method": "DBSCAN (precomputed space-time distance)", "eps_km": EPS_KM,
                       "eps_days": EPS_DAYS, "min_samples": MIN_SAMPLES},
        "largest_events": [{"event": e, **{k: g.nodes[e].get(k) for k in ("n_claims", "verdicts", "first_date",
                                                                        "last_date", "latitude", "longitude")}}
                           for e in top],
        "conflict_examples": cf[:10],
    }


def save(g, path=GRAPH_OUT):
    paths.atomic_write_json(path, nx.node_link_data(g, edges="links"), indent=None)


def load(path=GRAPH_OUT):
    return nx.node_link_graph(json.loads(Path(path).read_text()), edges="links", directed=True, multigraph=True)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    rows = paths.read_jsonl(FUSION)
    if not rows:
        print(f"no fusion output at {FUSION}; run src/evidence_fusion.py first")
        return 2
    g = build(rows)
    save(g)
    summary = summarize(g)
    paths.atomic_write_json(SUMMARY_OUT, summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("largest_events", "conflict_examples")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
