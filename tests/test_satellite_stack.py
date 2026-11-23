"""Satellite layer map: GIBS tile URLs, proven/not-proven table, and a full render."""
import json
from datetime import date

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard import satellite_stack as ss


def _records(path):
    rows = []
    for i, (v, cat) in enumerate([("Supported", "wildfire"), ("Inconclusive", "flood"),
                                  ("Insufficient evidence", "flood"), ("Not verifiable using integrated sources",
                                                                       "severe_weather")]):
        rows.append({"claim_id": f"c{i}", "category": cat, "verdict": v, "published_at": "2025-10-15T12:00:00Z",
                     "event_date": "2025-10-15", "location_text": "Boise, ID", "display_name": "Boise, ID",
                     "latitude": 43.6 + i * 0.1 if i < 3 else None, "longitude": -116.2 if i < 3 else None,
                     "scientific_sources": "NASA FIRMS (VIIRS, MODIS)" if cat == "wildfire" else None,
                     "explanation": "synthetic", "evidence": {}, "claim_relevance": "verifiable_claim"})
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_gibs_url_uses_capabilities_values():
    t = ss.gibs_layer(ss.IMAGERY["MODIS Terra true colour (NASA)"], date(2025, 10, 15), "x", True)
    assert t.tiles == ("https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/MODIS_Terra_CorrectedReflectance_TrueColor/"
                       "default/2025-10-15/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg")
    goes = ss.gibs_layer(ss.OVERLAYS["Fire temperature, GOES-East latest (NOAA)"], date(2025, 10, 15), "g", True)
    assert "/default/default/GoogleMapsCompatible_Level7/" in goes.tiles


def test_proof_table_never_counts_missing_data_as_disproof(tmp_path):
    rec = pd.read_json(_records(tmp_path / "r.jsonl"), lines=True)
    t = ss.proof_table(rec)
    assert t.loc["Wildfire", "Proven"] == 1
    assert t["Disproven"].sum() == 0
    assert t["Not proven"].sum() == 2 and t["Not checkable yet"].sum() == 1


def _page(records):
    import streamlit as st
    from dashboard import satellite_stack
    st.session_state.setdefault("ss_focus", st.session_state.get("_focus", "Whole map"))
    satellite_stack.satellite_page({"detections": None}, records_path=records)


def test_page_renders_whole_map_and_claim_focus(tmp_path):
    path = str(_records(tmp_path / "r.jsonl"))
    at = AppTest.from_function(_page, args=(path,), default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.title[0].value == "Satellite layer map"
    focus = at.selectbox(key="ss_focus")
    focus.set_value(focus.options[1]).run()
    assert not at.exception, [e.message for e in at.exception]
    for mode in ("One satellite", "Compare two (swipe)"):
        at.radio(key="ss_mode").set_value(mode).run()
        assert not at.exception, [e.message for e in at.exception]
    at.multiselect(key="ss_groups").set_value(["Proven"]).run()
    assert not at.exception, [e.message for e in at.exception]
