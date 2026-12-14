"""Scientific validation: human-label workflow, ablation experiments, controls.

    python src/scientific_eval.py experiments   # A-G ablations (+ metrics once human labels exist)
    python src/scientific_eval.py controls      # wrong-place / wrong-time controls (network, cached)
    python src/scientific_eval.py splits        # event-level and temporal holdouts + leakage check
    python src/scientific_eval.py agreement     # reviewer agreement (needs two reviewers' labels)

Human labels live in ``data/annotations/week7_review_queue.csv`` (columns
``reviewer1_verdict``, ``reviewer2_verdict``, ``adjudicated_verdict``) and are
never written by this module. Until two reviewers have labelled a claim it has
no gold label, and no accuracy-type metric is reported for it.

Experiments (same claims, different evidence allowed):
    A  text only (LLM stance and risk; no place, time or observation)
    B  A, abstaining when no place could be resolved
    C  B, abstaining when no event date could be resolved
    D  satellite evidence only (FIRMS active fire)
    E  ground observations only (stream gauges, street sensors, storm reports)
    F  all evidence, every observation counted as independent, no caps
    G  full fusion (independence groups, context down-weighting, caps)
"""
import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dedup  # noqa: E402
import evidence_adapters as ea  # noqa: E402
import evidence_fusion as ef  # noqa: E402
import evidence_graph  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import paths  # noqa: E402

REVIEW_QUEUE = paths.ANNOTATIONS / "week7_review_queue.csv"
RESULTS_JSON = paths.EVALUATION / "experiment_results.json"
EXPERIMENT_CSV = paths.EVALUATION / "experiment_verdicts.csv"
CONTROLS_JSON = paths.EVALUATION / "control_results.json"
SPLITS_JSON = paths.EVALUATION / "splits.json"
AGREEMENT_JSON = paths.EVALUATION / "reviewer_agreement.json"
FIGURES = paths.OUTPUT / "results" / "week8"

HUMAN_TO_VERDICT = {"supported": "SUPPORTED", "partially_supported": "PARTIALLY_SUPPORTED",
                    "contradicted": "CONTRADICTED", "insufficient": "INSUFFICIENT_EVIDENCE",
                    "not_verifiable": "UNVERIFIABLE"}
EXCLUDED_HUMAN = {"unclear"}
ABSTAIN = {"INSUFFICIENT_EVIDENCE", "UNVERIFIABLE"}
EXPERIMENTS = {
    "A_text_only": "Text only",
    "B_text_geo": "Text + place resolved",
    "C_text_geo_time": "Text + place + date resolved",
    "D_satellite": "Satellite evidence only",
    "E_ground": "Ground observations only",
    "F_all_naive": "All evidence, naive counting",
    "G_full_fusion": "Full evidence fusion",
}
SATELLITE_GROUPS = {"satellite_active_fire"}
GROUND_GROUPS = {"stream_gauge", "street_flood_sensor", "storm_report"}


# -------------------------------------------------------------- human labels
def load_reviews(path=REVIEW_QUEUE):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _label(value):
    v = str(value or "").strip().lower()
    if not v:
        return None
    if v in EXCLUDED_HUMAN:
        return "unclear"
    if v not in HUMAN_TO_VERDICT:
        raise ValueError(f"unknown reviewer label {value!r}; allowed: {sorted(HUMAN_TO_VERDICT) + ['unclear']}")
    return HUMAN_TO_VERDICT[v]


def gold_labels(rows):
    """{claim_id: verdict} for claims with a settled human label: the
    adjudicated label, or two independent reviewers who agree. Single-reviewer
    labels and 'unclear' are excluded."""
    gold = {}
    for r in rows:
        r1, r2, adj = (_label(r.get(k)) for k in ("reviewer1_verdict", "reviewer2_verdict", "adjudicated_verdict"))
        final = adj or (r1 if r1 and r1 == r2 else None)
        if final and final != "unclear":
            gold[str(r["claim_id"])] = final
    return gold


def cohen_kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(rows):
    pairs = [(r["claim_id"], _label(r.get("reviewer1_verdict")), _label(r.get("reviewer2_verdict"))) for r in rows]
    both = [(c, a, b) for c, a, b in pairs if a and b]
    out = {"claims_in_queue": len(rows), "labelled_by_reviewer1": sum(bool(a) for _, a, _ in pairs),
           "labelled_by_reviewer2": sum(bool(b) for _, _, b in pairs), "labelled_by_both": len(both),
           "adjudicated": sum(bool(_label(r.get("adjudicated_verdict"))) for r in rows),
           "gold_labels": len(gold_labels(rows))}
    if not both:
        out["status"] = "blocked: no claim has labels from two reviewers"
        return out
    a, b = [x[1] for x in both], [x[2] for x in both]
    out.update(status="ok", raw_agreement=round(sum(x == y for x, y in zip(a, b)) / len(both), 3),
               cohen_kappa=round(cohen_kappa(a, b), 3),
               disagreements=[c for c, x, y in both if x != y],
               confusion={f"{x}|{y}": n for (x, y), n in Counter(zip(a, b)).items()})
    return out


# ------------------------------------------------------------------ metrics
def classification_metrics(gold, pred, labels=None):
    labels = labels or sorted(set(gold) | set(pred))
    n = len(gold)
    per, cm = {}, {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, pred):
        cm.setdefault(g, {}).setdefault(p, 0)
        cm[g][p] += 1
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[lab] = {"precision": round(prec, 3), "recall": round(rec, 3),
                    "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "support": tp + fn}
    present = [lab for lab in labels if per[lab]["support"]]
    return {"n": n, "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / n, 3) if n else None,
            "macro_f1": round(sum(per[lab]["f1"] for lab in present) / len(present), 3) if present else None,
            "weighted_f1": round(sum(per[lab]["f1"] * per[lab]["support"] for lab in present) / n, 3) if n else None,
            "per_class": per, "confusion_matrix": cm}


def bootstrap_ci(gold, pred, metric, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap confidence interval for ``metric(gold, pred)``."""
    if len(gold) < 2:
        return None
    rng, n, values = random.Random(seed), len(gold), []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        v = metric([gold[i] for i in idx], [pred[i] for i in idx])
        if v is not None:
            values.append(v)
    values.sort()
    return [round(values[int(len(values) * alpha / 2)], 3), round(values[int(len(values) * (1 - alpha / 2)) - 1], 3)]


def wilson_interval(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def binary_rates(gold, pred, positive=("SUPPORTED",)):
    """Supported-vs-not rates; false-positive rate = unsupported claims called supported."""
    g, p = [x in positive for x in gold], [x in positive for x in pred]
    tp, fp = sum(a and b for a, b in zip(g, p)), sum((not a) and b for a, b in zip(g, p))
    fn, tn = sum(a and not b for a, b in zip(g, p)), sum((not a) and (not b) for a, b in zip(g, p))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else None,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None}


def coverage_accuracy(gold, pred, scores, steps=10):
    """Accuracy on the claims the system answers when it abstains below a score threshold."""
    out = []
    for i in range(steps + 1):
        t = i / steps
        kept = [(g, p) for g, p, s in zip(gold, pred, scores) if s >= t]
        out.append({"threshold": t, "coverage": round(len(kept) / len(gold), 3) if gold else None,
                    "accuracy": round(sum(g == p for g, p in kept) / len(kept), 3) if kept else None})
    return out


def brier_and_ece(gold_binary, scores, bins=10):
    """Diagnostics for the heuristic score treated as P(supported). The score is
    not calibrated; these numbers measure how far it is from a probability."""
    n = len(scores)
    if not n:
        return None
    brier = sum((s - g) ** 2 for s, g in zip(scores, gold_binary)) / n
    ece = 0.0
    for b in range(bins):
        members = [(s, g) for s, g in zip(scores, gold_binary) if b / bins <= s < (b + 1) / bins or (b == bins - 1 and s == 1)]
        if members:
            ece += len(members) / n * abs(sum(s for s, _ in members) / len(members) - sum(g for _, g in members) / len(members))
    return {"brier": round(brier, 4), "expected_calibration_error": round(ece, 4), "n": n}


def evaluate(gold_map, pred_map, score_map=None):
    """All metrics for one system against the gold labels (claims in both)."""
    ids = sorted(set(gold_map) & set(pred_map))
    if not ids:
        return {"status": "blocked: no human gold labels", "n": 0}
    gold, pred = [gold_map[i] for i in ids], [pred_map[i] for i in ids]
    out = classification_metrics(gold, pred, list(ef.VERDICTS))
    out["status"] = "ok"
    out["accuracy_ci95"] = bootstrap_ci(gold, pred, lambda g, p: sum(a == b for a, b in zip(g, p)) / len(g))
    out["macro_f1_ci95"] = bootstrap_ci(gold, pred, lambda g, p: classification_metrics(g, p)["macro_f1"])
    out["supported_strict"] = binary_rates(gold, pred, ("SUPPORTED",))
    out["supported_lenient"] = binary_rates(gold, pred, ("SUPPORTED", "PARTIALLY_SUPPORTED"))
    out["abstention_rate"] = round(sum(p in ABSTAIN for p in pred) / len(pred), 3)
    if score_map:
        scores = [float(score_map.get(i) or 0) for i in ids]
        out["coverage_accuracy"] = coverage_accuracy(gold, pred, scores)
        out["calibration_diagnostic"] = brier_and_ece([g == "SUPPORTED" for g in gold], scores)
    return out


# -------------------------------------------------------------- experiments
def text_only(post):
    stance = str(post.get("llm_stance") or "").lower()
    risk = str(post.get("llm_misinfo_risk") or "").lower()
    return "SUPPORTED" if stance == "asserts_event" and risk == "low" else "UNVERIFIABLE"


def run_experiments(claims=None, stores=None, cfg=None, posts=None):
    """{experiment: {claim_id: verdict}} plus the full-fusion scores."""
    cfg = cfg or ef.load_config()
    claims = claims if claims is not None else ef.load_claims()
    stores = stores or ef.load_stores()
    if posts is None:
        csv.field_size_limit(10 ** 9)
        with open(paths.PROCESSED / "x_llm_annotated.csv", newline="", encoding="utf-8") as fh:
            posts = {r["post_id"]: r for r in csv.DictReader(fh)}
    preds, scores = {k: {} for k in EXPERIMENTS}, {}
    for rec in claims:
        cid = str(rec.get("claim_id"))
        records = ef.gather(rec, stores)
        ctx = ef.claim_context(rec, stores["units"], cfg)
        a = text_only(posts.get(cid, {}))
        has_place = rec.get("latitude") not in (None, "")
        preds["A_text_only"][cid] = a
        preds["B_text_geo"][cid] = a if has_place else "INSUFFICIENT_EVIDENCE"
        preds["C_text_geo_time"][cid] = a if has_place and rec.get("event_date") else "INSUFFICIENT_EVIDENCE"
        preds["D_satellite"][cid] = ef.fuse(rec, records, cfg, ctx, groups=SATELLITE_GROUPS)["verdict"]
        preds["E_ground"][cid] = ef.fuse(rec, records, cfg, ctx, groups=GROUND_GROUPS)["verdict"]
        preds["F_all_naive"][cid] = ef.fuse(rec, records, cfg, ctx, naive=True)["verdict"]
        full = ef.fuse(rec, records, cfg, ctx)
        preds["G_full_fusion"][cid] = full["verdict"]
        scores[cid] = full["heuristic_evidence_score"]
    return preds, scores


def experiment_report(preds, scores, gold):
    report = {}
    for key, label in EXPERIMENTS.items():
        dist = Counter(preds[key].values())
        n = sum(dist.values())
        report[key] = {
            "description": label, "claims": n, "verdicts": {v: dist.get(v, 0) for v in ef.VERDICTS},
            "abstention_rate": round(sum(dist[v] for v in ABSTAIN) / n, 3) if n else None,
            "supported_rate": round(dist["SUPPORTED"] / n, 3) if n else None,
            "agreement_with_full_fusion": round(sum(preds[key][c] == preds["G_full_fusion"][c] for c in preds[key]) / n,
                                                3) if n else None,
            "human_evaluation": evaluate(gold, preds[key], scores if key == "G_full_fusion" else None)}
    return report


def threshold_sensitivity(claims, stores, cfg, values=(0.4, 0.5, 0.6)):
    """Verdict counts when only the SUPPORTED threshold changes. The threshold
    is a design choice that human labels have not yet validated."""
    out = {}
    for t in values:
        alt = dict(cfg, thresholds=dict(cfg["thresholds"], supported=t))
        out[str(t)] = dict(Counter(ef.fuse(r, ef.gather(r, stores), alt, ef.claim_context(r, stores["units"], alt))
                                   ["verdict"] for r in claims))
    return out


def experiments_main():
    cfg = ef.load_config()
    rows = load_reviews()
    gold = gold_labels(rows)
    with tracking.track("ablation_experiments", config=cfg, seed=0, split="all claims; review queue for human metrics",
                        datasets=[paths.PROCESSED / "claim_verification.jsonl", ef.LIVE_EVIDENCE, REVIEW_QUEUE]) as run:
        claims, stores = ef.load_claims(), ef.load_stores()
        preds, scores = run_experiments(claims, stores, cfg)
        report = {"config_hash": cfg["config_hash"], "human_labels": agreement(rows),
                  "experiments": experiment_report(preds, scores, gold),
                  "supported_threshold_sensitivity": threshold_sensitivity(claims, stores, cfg)}
        queue_ids = {str(r["claim_id"]) for r in rows}
        report["review_queue_subset"] = {
            k: dict(Counter(v for c, v in preds[k].items() if c in queue_ids)) for k in EXPERIMENTS}
        run["results"] = {k: v["verdicts"] for k, v in report["experiments"].items()}
        run["limitations"] = ["no human gold labels: verdict distributions and agreement only, no accuracy"] \
            if not gold else []
    paths.atomic_write_json(RESULTS_JSON, report)
    ids = sorted(preds["G_full_fusion"])
    lines = ["claim_id," + ",".join(EXPERIMENTS) + ",heuristic_evidence_score"]
    lines += [",".join([c] + [preds[k][c] for k in EXPERIMENTS] + [str(scores[c])]) for c in ids]
    paths.atomic_write_text(EXPERIMENT_CSV, "\n".join(lines) + "\n")
    figures(report)
    return report


# ----------------------------------------------------------------- controls
def _shift_lat(lat, degrees=2.0):
    """Move ~220 km along the meridian, staying inside the NWS coverage box."""
    return lat + degrees if lat + degrees <= 48.5 else lat - degrees


def run_controls(claims=None, adapter=None, limit=None, today=None):
    """Does storm-report support depend on the claimed place and time?

    For every eligible US claim, the same matcher is run on the true claim, on
    the claim moved ~220 km, and on the claim moved 30 days earlier. A matcher
    that just finds 'something somewhere' would score the controls as high as
    the true claims."""
    import evidence_enrich
    adapter = adapter or ea.StormReportAdapter()
    claims = claims if claims is not None else ef.load_claims()
    eligible = [evidence_enrich.as_claim(r) for r in claims if evidence_enrich.eligible(r, adapter)
                and ea.in_us(float(r["latitude"]), float(r["longitude"])) and ea.lsr_subtypes(
                    evidence_enrich.as_claim(r))][:limit]

    def supported(claim):
        return any(r.relation == "supports" for r in adapter.fetch(claim, today=today))

    counts, per_cat = Counter(), defaultdict(Counter)
    for c in eligible:
        d0 = date.fromisoformat(str(c["event_date"])[:10])
        variants = {"true": c, "wrong_place": dict(c, latitude=_shift_lat(float(c["latitude"]))),
                    "wrong_time": dict(c, event_date=(d0 - timedelta(days=30)).isoformat())}
        for name, variant in variants.items():
            hit = supported(variant)
            counts[name] += hit
            per_cat[c["category"]][name] += hit
        per_cat[c["category"]]["n"] += 1
    n = len(eligible)
    out = {"source": adapter.name, "claims": n, "radius_km": adapter.radius_km,
           "design": "same matcher on the true claim, the claim moved 2 degrees of latitude (~220 km), "
                     "and the claim moved 30 days earlier",
           "match_rate": {k: {"matched": counts[k], "rate": round(counts[k] / n, 3) if n else None,
                              "ci95": wilson_interval(counts[k], n)} for k in ("true", "wrong_place", "wrong_time")},
           "by_category": {cat: dict(v) for cat, v in per_cat.items()}}
    paths.atomic_write_json(CONTROLS_JSON, out)
    return out


# ------------------------------------------------------------------- splits
def event_holdout(claim_ids, events, test_fraction=0.2, seed=0, text_hashes=None):
    """Split by event so no event contributes claims to both sides. With
    ``text_hashes``, claims sharing an identical text are kept together too
    (copies of one post can appear in different events)."""
    uf = dedup.UnionFind(len(claim_ids))
    first = {}
    for i, cid in enumerate(claim_ids):
        for key in (("event", events.get(cid) or f"single:{cid}"),
                    ("text", (text_hashes or {}).get(cid) or f"single:{cid}")):
            uf.union(i, first.setdefault(key, i))
    groups = defaultdict(list)
    for i, lab in enumerate(uf.labels()):
        groups[lab].append(claim_ids[i])
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    test, target = [], test_fraction * len(claim_ids)
    for k in keys:
        if len(test) + len(groups[k]) <= target * 1.1:
            test += groups[k]
    held = set(test)
    return {"train": sorted(c for c in claim_ids if c not in held), "test": sorted(held)}


def temporal_holdout(dates, test_fraction=0.2):
    """Train on earlier events, test on later ones. ``dates``: {claim_id: ISO date}."""
    ordered = sorted(dates, key=lambda c: (dates[c], c))
    cut = int(len(ordered) * (1 - test_fraction))
    cutoff = dates[ordered[cut]] if cut < len(ordered) else None
    train = [c for c in ordered if cutoff is None or dates[c] < cutoff]
    return {"train": sorted(train), "test": sorted(set(ordered) - set(train)), "cutoff": cutoff}


def leakage(split, events=None, text_hashes=None):
    """Events or duplicate texts present on both sides of a split."""
    train, test = set(split["train"]), set(split["test"])
    out = {"overlapping_ids": len(train & test)}
    if events is not None:
        out["shared_events"] = len({events.get(c) for c in train if events.get(c)}
                                   & {events.get(c) for c in test if events.get(c)})
    if text_hashes is not None:
        out["duplicate_texts_across_split"] = len({text_hashes[c] for c in train if c in text_hashes}
                                                  & {text_hashes[c] for c in test if c in text_hashes})
    return out


def splits_main():
    rows = paths.read_jsonl(ef.OUTPUT)
    events = evidence_graph.cluster_events(rows)
    ids = sorted(events)
    hashes = {str(r["claim_id"]): dedup.text_hash(r.get("original_claim")) for r in ef.load_claims()}
    by_event = event_holdout(ids, events, text_hashes=hashes)
    by_time = temporal_holdout({str(r["claim_id"]): str(r["event_date"])[:10] for r in rows
                                if str(r["claim_id"]) in events})
    random_ids = list(ids)
    random.Random(0).shuffle(random_ids)
    cut = int(0.8 * len(random_ids))
    naive = {"train": random_ids[:cut], "test": random_ids[cut:]}
    out = {"seed": 0, "claims": len(ids),
           "event_holdout": {**by_event, "leakage": leakage(by_event, events, hashes)},
           "temporal_holdout": {**by_time, "leakage": leakage(by_time, events, hashes)},
           "random_split_for_comparison": {"sizes": [len(naive["train"]), len(naive["test"])],
                                           "leakage": leakage(naive, events, hashes)}}
    paths.atomic_write_json(SPLITS_JSON, out)
    return {name: {"train": len(v["train"]), "test": len(v["test"]), "leakage": v["leakage"]}
            for name, v in (("event_holdout", out["event_holdout"]), ("temporal_holdout", out["temporal_holdout"]),
                            ("random_split_for_comparison", {**naive, "leakage": leakage(naive, events, hashes)}))}


# ------------------------------------------------------------------ figures
def figures(report, out_dir=FIGURES):
    """Verdict distribution per experiment. Drawn from the report only."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {"SUPPORTED": "#2e7d32", "PARTIALLY_SUPPORTED": "#9ccc65", "CONTRADICTED": "#c62828",
              "INSUFFICIENT_EVIDENCE": "#90a4ae", "UNVERIFIABLE": "#455a64"}
    keys = list(EXPERIMENTS)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    left = [0] * len(keys)
    for verdict in ef.VERDICTS:
        vals = [report["experiments"][k]["verdicts"][verdict] for k in keys]
        ax.barh(keys, vals, left=left, color=colors[verdict], label=verdict)
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlabel("claims")
    ax.set_title("Verdicts by evidence configuration (automated; no human labels)")
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    fig.tight_layout()
    path = out_dir / "experiment_verdicts.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["experiments", "controls", "splits", "agreement"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if a.command == "experiments":
        report = experiments_main()
        print(json.dumps({"human_labels": report["human_labels"],
                          **{k: v["verdicts"] for k, v in report["experiments"].items()}}, indent=2))
    elif a.command == "controls":
        print(json.dumps(run_controls(limit=a.limit), indent=2))
    elif a.command == "splits":
        print(json.dumps(splits_main(), indent=2))
    else:
        out = agreement(load_reviews())
        paths.atomic_write_json(AGREEMENT_JSON, out)
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
