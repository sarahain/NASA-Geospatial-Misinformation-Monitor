import pytest

import date_extraction as de
import env_terms as et


@pytest.mark.parametrize("text,cat,relevance", [
    ("Brush fire near San Clemente tonight #CalFire", "wildfire", "verifiable_claim"),
    ("Massive #wildfires burning outside Boulder", "wildfire", "verifiable_claim"),
    ("wildfie spreading near the highway, evacuate now", "wildfire", "verifiable_claim"),
    ("The Passaic River is rising fast in Paterson", "hydrology", "verifiable_claim"),
    ("Flash flooding on Route 22, roads under water", "flood", "verifiable_claim"),
    ("Drougth is drying up the reservoir, water restrictions now", "drought", "verifiable_claim"),
    ("AQI over 200 in SoCal, smoke everywhere", "air_quality", "verifiable_claim"),
    ("There is no wildfire in Malibu, that's fake", "wildfire", "negated_or_denial"),
    ("Is there a flood in Houston?", "flood", "question_or_rumor"),
    ("Unconfirmed: hearing that the levee breach flooded downtown", "flood", "question_or_rumor"),
    ("Flooding could hit Houston tomorrow", "flood", "hypothetical_or_forecast"),
    ("We walked along the river today, lovely", "hydrology", "unverifiable_mention"),
])
def test_classification(text, cat, relevance):
    r = et.classify(text)
    assert r["primary_category"] == cat
    assert r["claim_relevance"] == relevance


@pytest.mark.parametrize("text", [
    "Tornado Warning in Baldwin, AL until 11:45PM. Seek immediate shelter if in affected areas.",
    "Raging brush fire near San Clemente. Pray the winds calm down, it could get worse.",
    "Flash flooding is ongoing or expected to begin shortly in Clark County.",
    "Wildfire burning near Ojai. Officials say they have not ordered evacuations yet",
])
def test_cues_are_scoped_to_the_hazard_sentence(text):
    assert et.classify(text)["claim_relevance"] == "verifiable_claim"


@pytest.mark.parametrize("text,label", [
    ("Reports of a wildfire in Malibu are a hoax.", "negated_or_denial"),
    ("No flooding on Main Street despite the rain.", "negated_or_denial"),
    ("Hurricane might make landfall near Tampa. Stay safe!", "hypothetical_or_forecast"),
])
def test_unasserted_hazard_sentences(text, label):
    assert et.classify(text)["claim_relevance"] == label


@pytest.mark.parametrize("text", ["My mixtape is on fire", "Great game tonight", "fired up for the playoff",
                                  "A flood of emails this morning"])
def test_non_environmental_or_figurative(text):
    assert et.classify(text)["claim_relevance"] in ("not_environmental", "figurative")


def test_abbreviation_case_sensitive():
    assert "air_quality" in et.extract_terms("AQI is 180")
    assert "air_quality" not in et.extract_terms("the aqiqah ceremony")


def test_regional_alias_and_direction():
    r = et.classify("Creek levels dropping fast in the Bay Area")
    assert r["regional_places"] == ["San Francisco Bay Area"] and r["water_direction"] == "falling"


def test_terms_come_from_config(tmp_path):
    cfg = tmp_path / "t.yaml"
    cfg.write_text("version: t\ncategories:\n  volcano:\n    terms: [lava flow]\n    hashtags: []\n"
                   "    verifiable_with: []\ncues: {}\n")
    c = et.load_config(str(cfg))
    assert et.classify("lava flow reached the road", c)["primary_category"] == "volcano"


def test_combine_keeps_llm_and_records_disagreement():
    r = et.combine_with_existing("Huge brush fire near the park", llm_hazard_type="flood")
    assert r["final_category"] == "wildfire" and r["llm_category"] == "flood" and not r["rule_llm_agree"]
    r = et.combine_with_existing("River rising quickly", llm_hazard_type="flood")
    assert r["final_category"] == "flood"
    r = et.combine_with_existing("Wildfire burning near Napa", llm_hazard_type="wildfire", llm_stance="denies_event")
    assert r["final_relevance"] == "negated_or_denial"


PUB = "2026-10-21T15:00:00Z"   # a Wednesday


@pytest.mark.parametrize("text,expected,method", [
    ("fire on 2026-10-18", "2026-10-18", "explicit_iso"),
    ("flooding since 10/19", "2026-10-19", "explicit_us_numeric"),
    ("flood Oct 3rd", "2026-10-03", "explicit_month_day"),
    ("the 5th of September 2025 fire", "2025-09-05", "explicit_day_month"),
    ("fire last night", "2026-10-20", "relative"),
    ("3 days ago the river crested", "2026-10-18", "relative"),
    ("smoke this morning", "2026-10-21", "relative"),
    ("flood on Monday", "2026-10-19", "weekday"),
    ("big fire", "2026-10-21", "publication_date"),
])
def test_event_dates(text, expected, method):
    r = de.extract_event_date(text, PUB)
    assert r["event_date"] == expected and r["method"] == method


def test_month_without_year_resolves_to_past():
    assert de.extract_event_date("fire Dec 30", "2026-01-02T00:00:00Z")["event_date"] == "2025-12-30"


def test_invalid_date_falls_through():
    assert de.extract_event_date("13/45 was weird", PUB)["method"] == "publication_date"


def test_yaml_terms_are_not_coerced_to_booleans():
    import yaml
    raw = yaml.safe_load(et.TERMS_PATH.read_text())
    values = [v for spec in raw["categories"].values() for k in ("terms", "hashtags", "misspellings", "abbreviations")
              for v in spec.get(k) or []] + [v for vs in raw["cues"].values() for v in vs]
    assert not [v for v in values if isinstance(v, bool)]
