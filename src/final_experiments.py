"""Weeks 9-10 experiments. Every table and chart is produced by running this
file; nothing is entered by hand.

    python src/final_experiments.py ladder      # 4 evidence configurations on the X claims
    python src/final_experiments.py events      # event-type classification on HumAID (real labels)
    python src/final_experiments.py radius      # outcome counts at 5/10/25/50 km from stored detections
    python src/final_experiments.py examples    # error analysis + representative cases (no post text)
    python src/final_experiments.py charts      # figures from the result files
    python src/final_experiments.py all

What can and cannot be measured:

* Claim *veracity* has no human-verified labels yet (0 of 200 queued claims are
  reviewed), so no accuracy, precision, recall or F1 is reported for verdicts.
  The ladder reports outcome distributions, abstention, agreement, time and
  memory, and the controls in ``firms_controls.py`` test whether a match
  depends on the claimed place and time.
* Event *type* does have real labels: HumAID tweets are grouped by the disaster
  they were collected for. Accuracy, precision, recall, F1 and confusion
  matrices are reported for that stage, with whole events held out so that no
  event contributes tweets to both training and testing.
* Place extraction has 100 tweets labelled by the project annotator
  (``nlp_batch.py compare`` / ``week3_evaluation.py``).
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dedup  # noqa: E402
import env_terms  # noqa: E402
import evidence_fusion as ef  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import paths  # noqa: E402
import scientific_eval as se  # noqa: E402
import verification_outcomes as vo  # noqa: E402

EVAL = paths.EVALUATION
FIGURES = paths.OUTPUT / "results" / "week9_10"
LADDER_JSON = EVAL / "week9_ladder.json"
LADDER_CSV = EVAL / "week9_ladder.csv"
EVENTS_JSON = EVAL / "week9_event_classification.json"
EVENTS_CSV = EVAL / "week9_event_classification.csv"
RADIUS_JSON = EVAL / "week9_radius_outcomes.json"
EXAMPLES_JSON = EVAL / "week9_examples.json"
ERRORS_CSV = EVAL / "week9_error_analysis.csv"

CONFIGS = {
    "1_text_only": "Text only",
    "2_text_geo": "Text + geography",
    "3_text_geo_satellite": "Text + geography + satellite",
    "4_text_geo_satellite_environmental": "Text + geography + satellite + environmental",
}
SATELLITE = {"satellite_active_fire"}
ALL_OUTCOMES = vo.OUTCOMES + (vo.OUT_OF_SCOPE,)
COLORS = {"SUPPORTED": "#2e7d32", "CONTRADICTED": "#c62828", "INSUFFICIENT_EVIDENCE": "#90a4ae",
          "LOCATION_AMBIGUOUS": "#f9a825", "DATE_AMBIGUOUS": "#8e6bbf", "SOURCE_UNAVAILABLE": "#6d4c41",
          "OUT_OF_SCOPE": "#cfd8dc"}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ ladder
def _posts():
    path = paths.PROCESSED / "x_llm_annotated.csv"
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["post_id"]: r for r in csv.DictReader(fh)}


def ladder_outcome(key, rec, records, post, cfg, sat_cfg, ctx):
    """Outcome of one claim under one configuration."""
    if key == "4_text_geo_satellite_environmental":
        return vo.assess(rec, records, cfg, ctx)["outcome"]
    if key == "3_text_geo_satellite":
        return vo.assess(rec, records, sat_cfg, ctx, groups=SATELLITE)["outcome"]
    if rec.get("claim_relevance") != "verifiable_claim":
        return vo.OUT_OF_SCOPE
    accepted = se.text_only(post) == "SUPPORTED"
    if key == "1_text_only":
        return "SUPPORTED" if accepted else "INSUFFICIENT_EVIDENCE"
    blocked = vo.decide(rec, {"verdict": "INSUFFICIENT_EVIDENCE", "n_records": 1,
                              "location_granularity": ctx["granularity"], "caps_applied": ctx["caps"],
                              "temporal_statuses": ctx["temporal_statuses"]},
                        dict(cfg, checkable_categories=list(cfg["checkable_categories"]) + [rec.get("category")]))
    if blocked["outcome"] in ("LOCATION_AMBIGUOUS", "DATE_AMBIGUOUS"):
        return blocked["outcome"]
    return "SUPPORTED" if accepted else "INSUFFICIENT_EVIDENCE"


def run_ladder(claims=None, stores=None, posts=None, cfg=None, repeats=3):
    cfg = cfg or ef.load_config()
    claims = claims if claims is not None else ef.load_claims()
    stores = stores or ef.load_stores()
    posts = posts if posts is not None else _posts()
    sat_cfg = dict(cfg, checkable_categories=["wildfire"])
    prepared = [(r, ef.gather(r, stores), posts.get(str(r.get("claim_id")), {}),
                 ef.claim_context(r, stores["units"], cfg)) for r in claims]
    preds, perf = {}, {}
    for key in CONFIGS:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = {str(r["claim_id"]): ladder_outcome(key, r, recs, post, cfg, sat_cfg, ctx)
                   for r, recs, post, ctx in prepared}
            times.append(time.perf_counter() - t0)
        tracemalloc.start()
        for r, recs, post, ctx in prepared:
            ladder_outcome(key, r, recs, post, cfg, sat_cfg, ctx)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        preds[key] = out
        sec = statistics.median(times)
        perf[key] = {"seconds_median_of_%d" % repeats: round(sec, 4),
                     "microseconds_per_claim": round(1e6 * sec / max(1, len(prepared)), 1),
                     "claims_per_second": round(len(prepared) / sec) if sec else None,
                     "peak_python_memory_mb": round(peak / 1e6, 2)}
    return preds, perf


def ladder_report(preds, perf, claims):
    cats = {str(r["claim_id"]): r.get("category") for r in claims}
    full = preds["4_text_geo_satellite_environmental"]

    def block(ids):
        out = {}
        for key, label in CONFIGS.items():
            dist = Counter(preds[key][c] for c in ids)
            in_scope = sum(dist[o] for o in vo.OUTCOMES)
            out[key] = {
                "description": label, "claims": len(ids), "outcomes": {o: dist.get(o, 0) for o in ALL_OUTCOMES},
                "checkable_claims": in_scope,
                "supported_rate": round(dist["SUPPORTED"] / in_scope, 3) if in_scope else None,
                "abstention_rate": round(sum(dist[o] for o in vo.ABSTAIN) / in_scope, 3) if in_scope else None,
                "agreement_with_full_evidence": round(sum(preds[key][c] == full[c] for c in ids) / len(ids), 3)
                if ids else None,
                "supported_here_but_not_with_full_evidence": sum(
                    preds[key][c] == "SUPPORTED" and full[c] != "SUPPORTED" for c in ids)}
        return out
    ids = sorted(full)
    fire = [c for c in ids if cats[c] == "wildfire"]
    return {"all_claims": block(ids), "wildfire_claims": block(fire), "performance": perf}


def ladder_main():
    cfg = ef.load_config()
    rows = se.load_reviews()
    gold = se.gold_labels(rows)
    with tracking.track("week9_ladder", config=cfg, seed=0,
                        datasets=[paths.PROCESSED / "claim_verification.jsonl", ef.LIVE_EVIDENCE]) as run:
        claims = ef.load_claims()
        preds, perf = run_ladder(claims, cfg=cfg)
        report = {"generated_at": _now(), "config_hash": cfg["config_hash"], **ladder_report(preds, perf, claims),
                  "human_labels": se.agreement(rows),
                  "veracity_metrics": "not reported: no human-verified labels" if not gold else
                  {k: se.evaluate(gold, {c: ("SUPPORTED" if v == "SUPPORTED" else "INSUFFICIENT_EVIDENCE")
                                         for c, v in preds[k].items()}) for k in CONFIGS},
                  "notes": [
                      "Configuration 1 and 2 'SUPPORTED' means the text annotation reads as a low-risk assertion "
                      "of an event; it is not supported by any observation.",
                      "Configuration 3 can only address wildfire claims; other categories are SOURCE_UNAVAILABLE.",
                      "Timings cover the decision step on evidence already retrieved, not network retrieval."]}
        run["results"] = {k: v["outcomes"] for k, v in report["all_claims"].items()}
        run["limitations"] = ["no human-verified veracity labels; distributions and agreement only"]
    paths.atomic_write_json(LADDER_JSON, report)
    lines = ["scope,configuration,description,claims," + ",".join(ALL_OUTCOMES)
             + ",supported_rate,abstention_rate,agreement_with_full_evidence,microseconds_per_claim,peak_python_memory_mb"]
    for scope in ("all_claims", "wildfire_claims"):
        for key, v in report[scope].items():
            p = perf[key]
            lines.append(",".join(str(x) for x in [scope, key, v["description"], v["claims"]]
                                  + [v["outcomes"][o] for o in ALL_OUTCOMES]
                                  + [v["supported_rate"], v["abstention_rate"], v["agreement_with_full_evidence"],
                                     p["microseconds_per_claim"], p["peak_python_memory_mb"]]))
    paths.atomic_write_text(LADDER_CSV, "\n".join(lines) + "\n")
    return report


# ------------------------------------------------- event-type classification
EVENT_CLASS = (("wildfire", "wildfire"), ("flood", "flood"), ("hurricane", "tropical_cyclone"),
               ("cyclone", "tropical_cyclone"), ("earthquake", "earthquake"))
RULE_TO_CLASS = {"wildfire": "wildfire", "flood": "flood", "hydrology": "flood", "severe_weather": "tropical_cyclone"}
CLASSES = ("wildfire", "flood", "tropical_cyclone", "earthquake")


def event_class(event):
    for token, cls in EVENT_CLASS:
        if token in str(event):
            return cls
    return None


def load_humaid(path=None, limit_per_event=None, seed=0):
    path = Path(path or paths.PROCESSED / "humaid_claims.csv")
    if not path.exists():
        return None
    csv.field_size_limit(10 ** 9)
    seen, by_event = set(), defaultdict(list)
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cls, h = event_class(r.get("event")), dedup.text_hash(r.get("original_text"))
            if cls is None or h in seen:
                continue
            seen.add(h)
            by_event[r["event"]].append({"id": r["claim_id"], "text": r["original_text"], "event": r["event"],
                                         "label": cls, "hash": h})
    rng = random.Random(seed)
    rows = []
    for event in sorted(by_event):
        items = by_event[event]
        if limit_per_event and len(items) > limit_per_event:
            items = rng.sample(items, limit_per_event)
        rows += items
    return rows


def rule_predict(text):
    """Week 5-6 rule classifier, no training. Earthquakes are outside its taxonomy."""
    return RULE_TO_CLASS.get(env_terms.classify(text)["primary_category"], "none")


def _metrics(gold, pred, labels):
    m = se.classification_metrics(gold, pred, list(labels))
    return {"n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
            "per_class": {k: v for k, v in m["per_class"].items() if k in CLASSES},
            "confusion_matrix": m["confusion_matrix"]}


def _fit_predict(train, test, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(preprocessor=dedup.normalize, ngram_range=(1, 2), min_df=2, max_features=50000,
                          sublinear_tf=True)
    x = vec.fit_transform([r["text"] for r in train])
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)
    clf.fit(x, [r["label"] for r in train])
    return list(clf.predict(vec.transform([r["text"] for r in test]))) if test else []


def run_events(rows, seed=0, val_fraction=0.1):
    """Leave-one-event-out evaluation of a TF-IDF + logistic-regression
    classifier, against the untrained rule classifier and a random split."""
    events = sorted({r["event"] for r in rows})
    rng = random.Random(seed)
    gold_all, pred_all, val_gold, val_pred, per_event = [], [], [], [], {}
    for held in events:
        test = [r for r in rows if r["event"] == held]
        rest = [r for r in rows if r["event"] != held]
        rng.shuffle(rest)
        cut = int(len(rest) * val_fraction)
        val, train = rest[:cut], rest[cut:]
        assert not {r["event"] for r in train} & {held} and not {r["hash"] for r in train} & {r["hash"] for r in test}
        preds = _fit_predict(train, test + val, seed)
        p_test, p_val = preds[:len(test)], preds[len(test):]
        gold_all += [r["label"] for r in test]
        pred_all += p_test
        val_gold += [r["label"] for r in val]
        val_pred += p_val
        hits = sum(g == p for g, p in zip((r["label"] for r in test), p_test))
        per_event[held] = {"class": test[0]["label"], "n": len(test), "train_n": len(train), "validation_n": len(val),
                           "trained_on_events_of_same_class": sorted({r["event"] for r in train
                                                                       if r["label"] == test[0]["label"]}),
                           "recall_on_held_out_event": round(hits / len(test), 3)}
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = int(0.8 * len(shuffled))
    rnd_train, rnd_test = shuffled[:cut], shuffled[cut:]
    rnd_pred = _fit_predict(rnd_train, rnd_test, seed)
    rule_pred = [rule_predict(r["text"]) for r in rows]
    gold = [r["label"] for r in rows]
    return {
        "labels": "HumAID event of collection (dataset-provided); class = hazard type of that event",
        "tweets": len(rows), "events": {e: sum(r["event"] == e for r in rows) for e in events},
        "class_counts": dict(Counter(gold)),
        "split": {"method": "leave-one-event-out; every tweet is tested exactly once by a model that never saw "
                            "its event; 10% of each training fold is held out for validation",
                  "exact_duplicate_texts_removed_before_splitting": True, "hyperparameters_tuned": False,
                  "shared_events_between_train_and_test": 0, "shared_texts_between_train_and_test": 0},
        "systems": {
            "rule_based_env_terms": {"trained": False, **_metrics(gold, rule_pred, CLASSES + ("none",)),
                                     "abstained_none": rule_pred.count("none"),
                                     "note": "earthquake is outside the rule taxonomy, so its recall is 0 by design"},
            "tfidf_logreg_event_holdout_test": {"trained": True, **_metrics(gold_all, pred_all, CLASSES),
                                                "accuracy_ci95": se.bootstrap_ci(
                                                    gold_all, pred_all,
                                                    lambda g, p: sum(a == b for a, b in zip(g, p)) / len(g), n_boot=300)},
            "tfidf_logreg_validation_seen_events": {"trained": True, **_metrics(val_gold, val_pred, CLASSES),
                                                    "note": "validation tweets come from events also in training"},
            "tfidf_logreg_random_split_for_comparison": {
                "trained": True, **_metrics([r["label"] for r in rnd_test], rnd_pred, CLASSES),
                "note": "tweets from the same event on both sides; optimistic, shown only to expose leakage",
                "shared_events_between_train_and_test": len({r["event"] for r in rnd_train}
                                                            & {r["event"] for r in rnd_test})}},
        "per_event": per_event,
    }


def events_main(limit_per_event=None):
    rows = load_humaid(limit_per_event=limit_per_event)
    if not rows:
        report = {"status": "blocked: data/processed/humaid_claims.csv is not present (run src/humaid_loader.py)"}
        paths.atomic_write_json(EVENTS_JSON, report)
        return report
    with tracking.track("week9_event_classification", seed=0, datasets=[paths.PROCESSED / "humaid_claims.csv"],
                        model="tfidf(1-2gram)+logreg(C=1,balanced)", split="leave-one-event-out",
                        config={"limit_per_event": limit_per_event}) as run:
        t0 = time.perf_counter()
        report = {"generated_at": _now(), "status": "ok", **run_events(rows)}
        report["seconds"] = round(time.perf_counter() - t0, 1)
        run["results"] = {k: {m: v.get(m) for m in ("n", "accuracy", "macro_f1")}
                          for k, v in report["systems"].items()}
        run["limitations"] = ["labels are event membership, not per-tweet hazard mentions and not veracity"]
    report["limitations"] = [
        "The label is the disaster a tweet was collected for. A tweet that never names the hazard still carries "
        "the event's label, which penalises the rule classifier.",
        "Only two wildfire and two flood events exist, so each is tested by a model trained on a single event of "
        "its class.",
        "These are labels of event type, not of whether a claim is true."]
    paths.atomic_write_json(EVENTS_JSON, report)
    lines = ["system,n,accuracy,macro_f1," + ",".join(f"{c}_{m}" for c in CLASSES for m in ("precision", "recall", "f1"))]
    for name, s in report["systems"].items():
        lines.append(",".join(str(x) for x in [name, s["n"], s["accuracy"], s["macro_f1"]]
                              + [s["per_class"][c][m] for c in CLASSES for m in ("precision", "recall", "f1")]))
    paths.atomic_write_text(EVENTS_CSV, "\n".join(lines) + "\n")
    return report


# ------------------------------------------------------------ radius sweep
def radius_main():
    """Outcome of every checkable wildfire claim at each matching radius,
    recomputed from the stored detections (retrieved for a +/-0.25 degree box,
    so radii above ~27 km are a lower bound; firms_controls.py re-queries a
    wider box for the 50 km figures)."""
    cfg, stores = ef.load_config(), ef.load_stores()
    fire = [r for r in ef.load_claims() if r.get("category") == "wildfire"
            and r.get("claim_relevance") == "verifiable_claim"]
    out = {"generated_at": _now(), "claims": len(fire), "window_hours": cfg["groups"]["satellite_active_fire"]["hours"],
           "stored_detection_box_half_width_deg": 0.25, "by_radius_km": {}}
    for radius in vo.RADII_KM:
        dist = Counter()
        for r in fire:
            res = vo.assess(r, ef.gather(r, stores), cfg, ef.claim_context(r, stores["units"], cfg),
                            radius_km=radius, groups=SATELLITE)
            dist[res["outcome"]] += 1
        out["by_radius_km"][str(radius)] = {
            **{o: dist.get(o, 0) for o in vo.OUTCOMES},
            "complete": radius <= 25,
            "note": "" if radius <= 25 else "lower bound: stored detections do not cover the full radius"}
    paths.atomic_write_json(RADIUS_JSON, out)
    return out


# --------------------------------------------------- examples and error analysis
def examples_main(per_outcome=3, seed=0):
    rows = paths.read_jsonl(ef.OUTPUT)
    if not rows or "outcome" not in rows[0]:
        return {"status": "blocked: run src/evidence_fusion.py first"}
    reasons = Counter()
    for r in rows:
        reason = r["outcome_reason"]
        for q in ("'",):
            if q in reason:      # drop the quoted place/date so identical reasons group together
                parts = reason.split(q)
                reason = q.join(p if i % 2 == 0 else "..." for i, p in enumerate(parts))
        reasons[(r["outcome"], r.get("category") or "none", reason)] += 1
    lines = ["outcome,category,reason,claims"] + [
        f"{o},{c},{json.dumps(reason)},{n}" for (o, c, reason), n in sorted(reasons.items(), key=lambda kv: -kv[1])]
    paths.atomic_write_text(ERRORS_CSV, "\n".join(lines) + "\n")

    rng = random.Random(seed)
    cases = {}
    for outcome in ALL_OUTCOMES:
        pool = sorted((r for r in rows if r["outcome"] == outcome), key=lambda r: r["claim_id"])
        rng.shuffle(pool)
        picked, seen_cat = [], set()
        for r in pool:           # spread the examples over hazard categories
            if len(picked) >= per_outcome:
                break
            if r.get("category") in seen_cat and len(pool) > per_outcome * 3:
                continue
            seen_cat.add(r.get("category"))
            picked.append({"claim_id": r["claim_id"], "category": r.get("category"), "outcome": r["outcome_label"],
                           "place": r.get("display_name") or r.get("location_text"), "event_date": r.get("event_date"),
                           "observations": r.get("n_records"), "supporting": r.get("n_supporting"),
                           "heuristic_evidence_score": r.get("heuristic_evidence_score"),
                           "strongest_observation": next(({k: e.get(k) for k in ("source", "product", "distance_km",
                                                                                 "time_offset_hours", "observation_time")}
                                                          for e in r.get("evidence") or []
                                                          if e.get("relation") == "supports"), None),
                           "explanation": r["outcome_explanation"]})
        cases[outcome] = picked

    specificity = None
    detail = EVAL / "week9_firms_controls_detail.csv"
    if detail.exists():
        with open(detail, newline="") as fh:
            d = list(csv.DictReader(fh))
        by = defaultdict(dict)
        for r in d:
            if r["status"] == "ok":
                by[r["claim_id"]][r["condition"]] = float(r["nearest_km"]) if r["nearest_km"] else None
        hit = lambda v: v is not None and v <= 25  # noqa: E731
        true_hit = [c for c, v in by.items() if hit(v.get("true")) and "wrong_year" in v and "wrong_time" in v]
        specificity = {
            "place_days_matched_at_25km": len(true_hit),
            "also_matched_30_days_earlier": sum(hit(by[c]["wrong_time"]) for c in true_hit),
            "also_matched_365_days_earlier": sum(hit(by[c]["wrong_year"]) for c in true_hit),
            "matched_in_neither_control": sum(not hit(by[c]["wrong_time"]) and not hit(by[c]["wrong_year"])
                                              for c in true_hit),
            "reading": "a match that also appears on unrelated dates is likely a persistent heat source or a "
                       "fire-prone area, so it is weak evidence for the specific claim"}
    out = {"generated_at": _now(), "note": "No post text. Claim ids are X post ids.",
           "abstention_reasons_top": [{"outcome": o, "category": c, "reason": reason, "claims": n}
                                      for (o, c, reason), n in reasons.most_common(15)],
           "wildfire_match_specificity": specificity, "cases": cases}
    paths.atomic_write_json(EXAMPLES_JSON, out)
    return out


# ------------------------------------------------------------------ charts
def _load(path):
    path = Path(path)
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except ValueError:
        return None


def charts(out_dir=FIGURES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
        made.append(name)

    ladder = _load(LADDER_JSON)
    if ladder:
        for scope, title in (("all_claims", "all hazard claims"), ("wildfire_claims", "wildfire claims")):
            fig, ax = plt.subplots(figsize=(9, 3.6))
            keys = list(CONFIGS)
            left = [0] * len(keys)
            for o in ALL_OUTCOMES:
                vals = [ladder[scope][k]["outcomes"][o] for k in keys]
                if not any(vals):
                    continue
                ax.barh([CONFIGS[k] for k in keys], vals, left=left, color=COLORS[o], label=vo.LABELS[o])
                left = [a + b for a, b in zip(left, vals)]
            ax.invert_yaxis()
            ax.set_xlabel("claims")
            ax.set_title(f"Outcomes by evidence configuration: {title} (automated; no human labels)", fontsize=10)
            ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.45, -0.48))
            save(fig, f"ladder_outcomes_{scope}.png")
        fig, ax = plt.subplots(figsize=(6.5, 3))
        ax.bar([k.split("_")[0] for k in CONFIGS], [ladder["performance"][k]["microseconds_per_claim"] for k in CONFIGS],
               color="#4c72b0")
        ax.set_ylabel("microseconds per claim")
        ax.set_xlabel("configuration (1 text ... 4 all evidence)")
        ax.set_title("Decision time per claim (evidence already retrieved)", fontsize=10)
        save(fig, "ladder_time_per_claim.png")

    controls = _load(EVAL / "week9_firms_controls.json")
    if controls and controls.get("match_rates"):
        fig, ax = plt.subplots(figsize=(7, 4))
        style = {"true": ("#2e7d32", "o", "claimed place and date"), "wrong_place": ("#c62828", "s", "220 km away"),
                 "wrong_time": ("#f9a825", "^", "30 days earlier"), "wrong_year": ("#8e6bbf", "v", "365 days earlier"),
                 "unrelated_event_flood": ("#1f77b4", "D", "flood claims (unrelated event)")}
        for cond, t in controls["match_rates"].items():
            radii = [int(r) for r in t["by_radius_km"]]
            rates = [v["rate"] for v in t["by_radius_km"].values()]
            if any(r is None for r in rates):
                continue
            lo = [v["rate"] - v["ci95"][0] for v in t["by_radius_km"].values()]
            hi = [v["ci95"][1] - v["rate"] for v in t["by_radius_km"].values()]
            color, marker, label = style.get(cond, ("#333333", "x", cond))
            ax.errorbar(radii, rates, yerr=[lo, hi], color=color, marker=marker, capsize=3,
                        label=f"{label} (n={t['usable']})")
        ax.set_xticks(list(vo.RADII_KM))
        ax.set_ylim(0, 1)
        ax.set_xlabel("matching radius (km), 48 h window")
        ax.set_ylabel("share with a FIRMS detection (95% Wilson interval)")
        ax.set_title("Wildfire claims vs negative controls, NASA FIRMS archive", fontsize=10)
        ax.legend(fontsize=7)
        save(fig, "firms_threshold_controls.png")

    events = _load(EVENTS_JSON)
    if events and events.get("status") == "ok":
        systems = [("rule_based_env_terms", "rules (untrained)"), ("tfidf_logreg_event_holdout_test", "TF-IDF + LR, unseen event"),
                   ("tfidf_logreg_random_split_for_comparison", "TF-IDF + LR, random split (leaky)")]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        width = 0.26
        for i, (key, label) in enumerate(systems):
            ax.bar([j + (i - 1) * width for j in range(len(CLASSES))],
                   [events["systems"][key]["per_class"][c]["f1"] for c in CLASSES], width, label=label)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES)
        ax.set_ylim(0, 1)
        ax.set_ylabel("F1")
        ax.set_title(f"Event-type classification on HumAID ({events['tweets']:,} tweets, dataset labels)", fontsize=10)
        ax.legend(fontsize=7)
        save(fig, "event_classification_f1.png")
        cm = events["systems"]["tfidf_logreg_event_holdout_test"]["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        mat = [[cm[g].get(p, 0) for p in CLASSES] for g in CLASSES]
        ax.imshow(mat, cmap="Blues")
        for i, row in enumerate(mat):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=8,
                        color="white" if v > max(map(max, mat)) / 2 else "black")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("HumAID event class")
        ax.set_title("Confusion matrix, held-out events", fontsize=10)
        save(fig, "event_classification_confusion.png")

    radius = _load(RADIUS_JSON)
    if radius:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        radii = list(radius["by_radius_km"])
        bottom = [0] * len(radii)
        for o in vo.OUTCOMES:
            vals = [radius["by_radius_km"][r][o] for r in radii]
            if any(vals):
                ax.bar([f"{r} km" for r in radii], vals, bottom=bottom, color=COLORS[o], label=vo.LABELS[o])
                bottom = [a + b for a, b in zip(bottom, vals)]
        ax.set_ylabel("wildfire claims")
        ax.set_title("Outcome by matching radius (stored detections; 50 km is a lower bound)", fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        save(fig, "radius_outcomes.png")

    summary = _load(EVAL / "pipeline_research_summary.json")
    if summary:
        stages = [s for s in summary["stages"] if s.get("written")]
        if stages:
            fig, ax = plt.subplots(figsize=(7, 3.2))
            ax.barh([s["stage"] for s in stages], [s["seconds"] for s in stages], color="#4c72b0")
            ax.invert_yaxis()
            ax.set_xlabel("seconds")
            ax.set_title(f"Pipeline stage time, {summary['counts']['valid_posts']:,} posts "
                         f"({summary['hardware'].get('machine')}, {summary['config']['workers']} workers)", fontsize=10)
            save(fig, "pipeline_stage_time.png")
        fig, ax = plt.subplots(figsize=(7, 3))
        o = summary["outcomes"]
        ax.bar([vo.LABELS[k].replace(" ", "\n", 1) for k in o], list(o.values()), color=[COLORS[k] for k in o])
        ax.set_ylabel("posts")
        ax.set_title("Unified pipeline outcomes, research profile", fontsize=10)
        plt.setp(ax.get_xticklabels(), fontsize=7)
        save(fig, "pipeline_outcomes.png")

    ner = EVAL / "ner_model_comparison.csv"
    if ner.exists():
        with open(ner, newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("status") == "ok"]
        if rows:
            fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
            names = [f"{r['model']}\n({r['device']})" for r in rows]
            axes[0].bar(names, [float(r["exact_pct"]) for r in rows], color="#2e7d32", label="exact")
            axes[0].bar(names, [float(r["partial_pct"]) for r in rows], bottom=[float(r["exact_pct"]) for r in rows],
                        color="#9ccc65", label="partial")
            axes[0].set_ylabel("% of 100 labelled tweets")
            axes[0].set_title("Place extraction (human place labels)", fontsize=9)
            axes[0].legend(fontsize=7)
            axes[1].bar(names, [float(r["tweets_per_second"]) for r in rows], color="#4c72b0")
            axes[1].set_ylabel("tweets per second")
            axes[1].set_title("Inference throughput", fontsize=9)
            for a in axes:
                plt.setp(a.get_xticklabels(), fontsize=7)
            save(fig, "ner_model_comparison.png")
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["ladder", "events", "radius", "examples", "charts", "all"])
    ap.add_argument("--limit-per-event", type=int, help="subsample HumAID events (quick runs)")
    a = ap.parse_args(argv)
    out = {}
    if a.command in ("ladder", "all"):
        r = ladder_main()
        out["ladder"] = {k: v["outcomes"] for k, v in r["all_claims"].items()}
        out["ladder_performance"] = r["performance"]
    if a.command in ("events", "all"):
        r = events_main(a.limit_per_event)
        out["events"] = r.get("status") if r.get("status") != "ok" else {
            k: {m: v[m] for m in ("n", "accuracy", "macro_f1")} for k, v in r["systems"].items()}
    if a.command in ("radius", "all"):
        out["radius"] = radius_main()["by_radius_km"]
    if a.command in ("examples", "all"):
        r = examples_main()
        out["examples"] = {"wildfire_match_specificity": r.get("wildfire_match_specificity"),
                           "cases": {k: len(v) for k, v in (r.get("cases") or {}).items()}}
    if a.command in ("charts", "all"):
        out["charts"] = charts()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
