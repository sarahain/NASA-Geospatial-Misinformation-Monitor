"""Week 7 stage 3 -- turn each post into testable claim units.

A post is not one claim: "The river overflowed, Main Street flooded, and the
bridge closed" asserts three things that need different evidence. This module
splits each annotated post into *claim units* -- one per hazard-bearing
sentence (falling back to the whole post when no sentence split helps) -- and
labels each unit with:

* ``categories``     hazard categories found by ``env_terms`` in that sentence
* ``temporal_status`` current_observation / retrospective / forecast_or_warning
                       / question / repost_or_quote / uncertain
* ``event_date``     date the sentence refers to (``date_extraction``)
* ``assertion``      the sentence text (the original post is preserved whole in
                     ``original_claim``; units never replace it)

Geographic precision is kept as text: ``location_text`` on the parent record
plus ``place_mentions`` (capitalised spans / known place patterns) so the
dashboard can show *which* text drove the resolved place. Author profile
location is never used as the disaster location.

Output: ``data/processed/week7_claim_units.jsonl`` (git-ignored: contains text).
"""
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
PROC = ROOT / "data" / "processed"
OUT = PROC / "week7_claim_units.jsonl"

import date_extraction  # noqa: E402
import env_terms  # noqa: E402


def _dump(obj):
    """json.dumps that also escapes U+2028/U+2029/NEL so one record stays on
    one physical line for splitlines()-based readers."""
    return (json.dumps(obj, ensure_ascii=False)
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
            .replace("\x85", "\\u0085"))


VERSION = "week7_claims-1.0"

REPOST_RE = re.compile(r"^\s*(RT\s+@\w+|retweet(?:ed)?\b|via\s+@\w+)", re.I)
QUOTE_RE = re.compile(r"^\s*[\"'“].*[\"'”]\s*$")
PAST_RE = re.compile(r"\b(was|were|had|has been|have been|used to|ago|yesterday|last night|"
                     r"earlier|previously|back in|in \d{4}|on \w+ \d{1,2})\b", re.I)
CURRENT_RE = re.compile(r"\b(is|are|just|now|currently|right now|live|breaking|happening|"
                        r"ongoing|spreading|rising|flooding)\b", re.I)
FORECAST_RE = re.compile(r"\b(will|would|expected|expect|forecast|predict\w*|warning|warn\w*|"
                         r"watch|alert|evacuat\w+ (order|warning|notice)|prepare|advisory|"
                         r"could|might|may|tomorrow|next week|this weekend)\b", re.I)
QUESTION_RE = re.compile(r"\?\s*$|^(who|what|where|when|why|how|is|are|was|were|do|does|did|can|could)\b", re.I)
# Capitalised multi-word spans that look like place names (kept as *hints* only).
PLACE_SPAN_RE = re.compile(r"\b([A-Z][a-zA-Z'.-]*(?:\s+(?:of|the|de|la|di|van|von)\s+|\s+)"
                           r"[A-Z][a-zA-Z'.-]*){1,3}\b")


def temporal_status(text, published=None):
    """Classify how the post/sentence relates to the event time."""
    low = (text or "").strip()
    if not low:
        return "uncertain", []
    if REPOST_RE.match(low) or (len(low) > 30 and low[:30].count("@") >= 1 and low.startswith("@")):
        return "repost_or_quote", ["leading @mention/RT pattern"]
    cues = []
    if QUESTION_RE.search(low):
        cues.append("question mark / interrogative")
    if FORECAST_RE.search(low):
        cues.append("forecast/warning vocabulary")
    if PAST_RE.search(low):
        cues.append("past-tense or earlier-time marker")
    if CURRENT_RE.search(low):
        cues.append("present-tense / ongoing marker")
    if cues and any("forecast" in c or "question" in c for c in cues):
        status = "forecast_or_warning" if any("forecast" in c for c in cues) else "question"
    elif any("past" in c for c in cues) and not any("ongoing" in c or "now" in c or "just" in c for c in cues):
        status = "retrospective"
    elif cues:
        status = "current_observation"
    else:
        status = "uncertain"
    return status, cues


def split_units(text):
    """Hazard-bearing sentences; fall back to the whole text."""
    sentences = [s.strip() for s in env_terms.SENTENCE_RE.split(text or "") if s.strip()]
    units = []
    for i, sent in enumerate(sentences):
        terms = env_terms.extract_terms(sent)
        if terms:
            units.append((i, sent))
    if not units and (text or "").strip():
        units = [(0, (text or "").strip())]
    return units


def place_hints(text):
    """Capitalised place-like spans -- *hints* for reviewers, never a resolved
    location. The authoritative place remains the pipeline's geocoded
    ``location_text``/``display_name``."""
    seen, out = set(), []
    for m in PLACE_SPAN_RE.finditer(text or ""):
        span = m.group(0).strip(" ,.;:!?\"'")
        if 3 <= len(span) <= 60 and span.lower() not in seen:
            seen.add(span.lower())
            out.append(span)
    # single capitalised words mid-sentence ("Malibu", "Queens") -- skip the
    # first word of the text (usually just sentence-initial casing)
    for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b", text or ""):
        span = m.group(1)
        if span.lower() not in seen and span.lower() not in {
                "the", "a", "an", "and", "but", "for", "with", "from", "this", "that",
                "there", "here", "what", "when", "where", "who", "why", "how", "yes",
                "no", "not", "all", "new", "get", "got", "just", "now", "out", "off",
                "still", "been", "have", "has", "had", "are", "was", "were", "will"}:
            seen.add(span.lower())
            out.append(span)
    return out[:6]


def decompose_post(post):
    """One annotated-post dict -> list of claim-unit dicts."""
    text = post.get("text") or post.get("original_claim") or ""
    published = post.get("created_at") or post.get("published_at")
    try:
        pub_dt = date_extraction._as_datetime(published) if published else None
    except (ValueError, TypeError):
        pub_dt = None
    pid = str(post.get("post_id") or post.get("claim_id") or "")
    status, cues = temporal_status(text, published)
    units = []
    for idx, (sent_i, sent) in enumerate(split_units(text)):
        terms = env_terms.extract_terms(sent)
        cats = sorted(terms)
        primary = env_terms.primary_category(terms) or post.get("llm_hazard_type")
        s_status, s_cues = temporal_status(sent)
        dt = None
        if pub_dt:
            try:
                dt = date_extraction.extract_event_date(sent, pub_dt)
            except ValueError:
                dt = None
        units.append({
            "unit_id": f"{pid}#{idx}", "post_id": pid, "sentence_index": sent_i,
            "sentence": sent, "categories": cats, "primary_category": primary,
            "temporal_status": s_status if s_status != "uncertain" else status,
            "temporal_cues": s_cues or cues,
            "event_date": (dt or {}).get("event_date"),
            "date_expression": (dt or {}).get("expression"),
            "date_method": (dt or {}).get("method"),
            "date_uncertainty_days": (dt or {}).get("uncertainty_days"),
            "place_hints": place_hints(sent),
            "parent_llm_hazard_type": post.get("llm_hazard_type"),
            "parent_llm_location": post.get("llm_location"),
            "parent_verdict": post.get("verdict"), "parent_category": post.get("category"),
            "model_version": VERSION,
        })
    return units


def run(input_path=PROC / "x_llm_annotated.csv", output_path=OUT, limit=None):
    posts = list(csv.DictReader(open(input_path, newline="", encoding="utf-8")))
    # attach the pipeline verdict/category for context
    verdicts = {}
    vpath = PROC / "claim_verification.jsonl"
    if vpath.exists():
        for line in vpath.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                verdicts[str(r.get("claim_id"))] = r
    n_units = 0
    with open(output_path, "w", encoding="utf-8") as out:
        for i, post in enumerate(posts):
            if limit and i >= limit:
                break
            pid = str(post.get("post_id") or "")
            v = verdicts.get(pid, {})
            post = dict(post, verdict=v.get("verdict"), category=v.get("category"))
            for u in decompose_post(post):
                out.write(_dump(u) + "\n")
                n_units += 1
    return n_units, len(posts)


def main():
    n, p = run()
    print(f"{p} posts -> {n} claim units -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
