"""Compare the rule-based environmental classifier (src/env_terms.py) with the
existing LLM hazard annotation on the real collection.

This is an AGREEMENT analysis, not an accuracy measurement: the LLM labels are
not ground truth. Precision/recall/F1 are reported only against human labels
in data/annotations/manual_labels.csv (post_id,label) when that file exists.
Outputs are text-free aggregates (safe to commit):
    data/evaluation/env_terms_agreement.csv
    data/evaluation/env_terms_relevance.csv
    data/evaluation/env_terms_summary.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

import env_terms as et

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "processed" / "x_llm_annotated.csv"
LABELS = ROOT / "data" / "annotations" / "manual_labels.csv"
OUT = ROOT / "data" / "evaluation"


def run(input_path=INPUT, labels_path=LABELS, out_dir=OUT):
    df = pd.read_csv(input_path, dtype={"post_id": str})
    rows = []
    for _, r in df.iterrows():
        c = et.combine_with_existing(str(r.get("text", "")), r.get("llm_hazard_type"), r.get("llm_stance"))
        rows.append({"post_id": r["post_id"], "llm_category": c["llm_category"] or "none",
                     "rule_category": c["primary_category"] or "none", "final_category": c["final_category"] or "none",
                     "relevance": c["final_relevance"], "agree": c["rule_llm_agree"]})
    res = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ct = pd.crosstab(res.llm_category, res.rule_category)
    ct.to_csv(out_dir / "env_terms_agreement.csv")
    res.relevance.value_counts().rename_axis("claim_relevance").reset_index(name="posts").to_csv(
        out_dir / "env_terms_relevance.csv", index=False)
    labelled = res[res.llm_category != "none"]
    summary = {"posts": len(res), "llm_labelled_hazard_posts": len(labelled),
               "rule_matches_llm_category": int(labelled.agree.sum()),
               "agreement_rate_vs_llm": round(float(labelled.agree.mean()), 4) if len(labelled) else None,
               "rule_found_no_term": int((res.rule_category == "none").sum()),
               "relevance_counts": res.relevance.value_counts().to_dict(),
               "note": "Agreement with LLM labels, which are NOT ground truth.",
               "terms_version": et.load_config()["version"], "classifier_version": et.VERSION}
    if Path(labels_path).exists():
        from sklearn.metrics import classification_report
        lab = pd.read_csv(labels_path, dtype={"post_id": str}).merge(res, on="post_id")
        if len(lab):
            summary["human_labelled_posts"] = len(lab)
            summary["vs_human_labels"] = classification_report(lab["label"], lab["final_category"],
                                                               output_dict=True, zero_division=0)
    else:
        summary["vs_human_labels"] = "no human labels (data/annotations/manual_labels.csv) - not computed"
    (out_dir / "env_terms_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    if not INPUT.exists():
        sys.exit(f"missing {INPUT} (git-ignored; run on the machine holding the collection)")
    print(json.dumps(run(), indent=2))
