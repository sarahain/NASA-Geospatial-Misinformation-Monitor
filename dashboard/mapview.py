"""Landing page: the verification map (WebGL / pydeck).

Every located claim is drawn in the colour of its Weeks 9-10 verification
outcome. Clicking a claim zooms to it, draws the matching radius and the
observations it was compared with, and opens its evidence in the side panel.
All values come from data/processed/fusion_verdicts.jsonl and the stored
observations; nothing on this page is simulated.
"""
import base64
import html
import json

import pandas as pd
import pydeck as pdk
import streamlit as st

from dashboard import data as dd
from dashboard import explorer as ex
from dashboard import final

import evidence_fusion as ef  # noqa: E402
import verification_outcomes as vo  # noqa: E402
import whatif  # noqa: E402

HEX = {"SUPPORTED": "#2ecc71", "CONTRADICTED": "#ff4d4f", "INSUFFICIENT_EVIDENCE": "#9fb3c8",
       "LOCATION_AMBIGUOUS": "#f5c542", "DATE_AMBIGUOUS": "#b388ff", "SOURCE_UNAVAILABLE": "#d08a5b",
       "OUT_OF_SCOPE": "#5b6b7f"}
SHORT = {"SUPPORTED": "Supported", "CONTRADICTED": "Contradicted", "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
         "LOCATION_AMBIGUOUS": "Location ambiguous", "DATE_AMBIGUOUS": "Date ambiguous",
         "SOURCE_UNAVAILABLE": "Source unavailable", "OUT_OF_SCOPE": "Not a checkable claim"}
ORDER = list(HEX)
VIEWS = {"United States": (39, -97, 3.4), "World": (20, 0, 1.4), "California": (36.8, -119.4, 5.2),
         "Pacific Northwest": (46, -120.5, 5.2), "Gulf Coast": (30, -90, 5), "Northeast US": (41.5, -74.5, 5.6),
         "Europe": (49, 10, 3.4), "South Asia": (21, 80, 3.6), "Australia": (-26, 134, 3.4)}
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
SATELLITE_STYLE = {
    "version": 8,
    "sources": {"img": {"type": "raster", "tiles": [ESRI.format("World_Imagery")], "tileSize": 256,
                        "attribution": "Esri, Maxar, Earthstar Geographics"},
                "lbl": {"type": "raster", "tiles": [ESRI.format("Reference/World_Boundaries_and_Places")],
                        "tileSize": 256}},
    "layers": [{"id": "img", "type": "raster", "source": "img"}, {"id": "lbl", "type": "raster", "source": "lbl"}],
}
SATELLITE_URL = "data:application/json;base64," + base64.b64encode(json.dumps(SATELLITE_STYLE).encode()).decode()
BASEMAPS = {"Dark": "dark", "Satellite imagery": SATELLITE_URL, "Streets": "road", "Light": "light"}
ZOOM_FOR_RADIUS = {5: 10.6, 10: 9.7, 25: 8.5, 50: 7.6}
TOOLTIP = {"html": "{tip}", "style": {"backgroundColor": "#0f141c", "color": "#e6ebf2", "fontSize": "13px",
                                      "border": "1px solid #2a3a52", "borderRadius": "8px", "padding": "9px 11px",
                                      "maxWidth": "340px"}}
CSS = """
<style>
.vm-kpis{display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin:2px 0 10px}
.vm-kpi{background:#121822;border:1px solid #243042;border-left:4px solid var(--c);border-radius:8px;padding:8px 12px}
.vm-kpi .v{font-size:1.4rem;font-weight:700;line-height:1.15;color:#e9eef5}
.vm-kpi .l{font-size:.74rem;color:#9aa7b8}
.vm-panel{background:#121822;border:1px solid #243042;border-radius:10px;padding:14px 16px;margin-bottom:10px}
.vm-badge{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:.9rem;color:#0b0f14}
.vm-place{font-size:1.05rem;font-weight:600;color:#e9eef5;margin:8px 0 2px}
.vm-meta{color:#9aa7b8;font-size:.82rem}
.vm-post{border-left:3px solid #2a3a52;padding:4px 0 4px 12px;margin:10px 0;color:#c9d1dc;font-size:.92rem}
.vm-why{color:#dbe2ec;font-size:.9rem;line-height:1.45}
.vm-row{display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px solid #1c2533;
        font-size:.9rem;color:#c9d1dc}
.vm-row i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:8px}
.vm-step{color:#c9d1dc;font-size:.9rem;margin:6px 0}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:.84rem;color:#c9d1dc;margin:8px 0 2px}
.legend span i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px}
</style>"""


def _rgb(hex_, alpha=235):
    h = hex_.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def _e(v, n=None):
    s = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    return html.escape(s[:n] + ("..." if n and len(s) > n else ""))


@st.cache_data(show_spinner=False)
def claims_frame(path, mtime):
    """One row per fused claim; ``lat``/``lon`` are NaN when the place was not resolved."""
    rows = final._fusion(path, mtime)
    if not rows or "outcome" not in rows[0]:
        return pd.DataFrame()
    df = pd.DataFrame([{k: r.get(k) for k in ("claim_id", "category", "outcome", "outcome_reason", "location_text",
                                               "display_name", "event_date", "n_records", "n_supporting",
                                               "latitude", "longitude")} for r in rows])
    df["claim_id"] = df.claim_id.astype(str)
    df["lat"] = pd.to_numeric(df.latitude, errors="coerce")
    df["lon"] = pd.to_numeric(df.longitude, errors="coerce")
    df["category"] = df.category.fillna("none")
    df["place"] = df.display_name.fillna(df.location_text).fillna("place not resolved")
    df["n_records"] = df.n_records.fillna(0).astype(int)
    df["tip"] = [
        f"<div style='font-weight:700;color:{HEX.get(o, '#fff')}'>{_e(SHORT.get(o, o))}</div>"
        f"<div>{_e(ex.CATEGORY_LABEL.get(c, c))} &middot; {_e(p, 70)}</div>"
        f"<div style='color:#aab4c3'>event date {_e(d or 'unknown')} &middot; {n} observation(s) compared</div>"
        f"<div style='margin-top:4px;white-space:normal'>{_e(why, 170)}</div>"
        "<div style='color:#7fb3ff;margin-top:5px'>Click to open the evidence</div>"
        for o, c, p, d, n, why in zip(df.outcome, df.category, df.place, df.event_date, df.n_records,
                                      df.outcome_reason)]
    return df


def _label(r):
    return f"{SHORT.get(r.outcome, r.outcome)} · {ex.CATEGORY_LABEL.get(r.category, r.category)} · {r.place[:46]} · {r.event_date or 'no date'}"


def _select(cid):
    st.session_state["vm_sel"] = cid


def _clear():
    st.session_state["vm_sel"] = None
    st.session_state["vm_seen"] = None
    st.session_state["vm_n"] = st.session_state.get("vm_n", 0) + 1
    st.session_state.pop("vm_find", None)


def _kpis(located, counts):
    cells = [f"<div class='vm-kpi' style='--c:#7fb3ff'><div class='v'>{located:,}</div>"
             "<div class='l'>claims on the map</div></div>"]
    cells += [f"<div class='vm-kpi' style='--c:{HEX[o]}'><div class='v'>{int(counts.get(o, 0)):,}</div>"
              f"<div class='l'>{_e(SHORT[o])}</div></div>" for o in ORDER if o != "OUT_OF_SCOPE"]
    st.markdown("<div class='vm-kpis'>" + "".join(cells) + "</div>", unsafe_allow_html=True)


def _assessment(cid, radius):
    """(pipeline record, what-if result) for one claim, or (None, None)."""
    mtime = dd._mtime(dd.PROCESSED / "claim_verification.jsonl")
    rec = final._claims(str(dd.PROCESSED), mtime).get(cid)
    if rec is None:
        return None, None
    stores = final._stores(str(dd.PROCESSED), mtime)
    cfg = ef.load_config()
    records = ef.gather(rec, stores)
    ctx = ef.claim_context(rec, stores["units"], cfg)
    return rec, whatif.assess(rec, records, radius_km=radius, cfg=cfg, context=ctx)


def _observation_frame(res):
    rows = []
    for r in res["records"][:3000]:
        if r.latitude is None or r.longitude is None:
            continue
        supports = r.relation == "supports"
        dist = "" if r.distance_km is None else f"{r.distance_km:.1f} km from the claimed place"
        rows.append({
            "lon": float(r.longitude), "lat": float(r.latitude), "supports": supports,
            "color": [255, 82, 60, 240] if supports else [150, 165, 180, 150],
            "tip": f"<div style='font-weight:700;color:{'#ff8a65' if supports else '#b0bec5'}'>{_e(r.source_name)}</div>"
                   f"<div>{_e(r.product_id)} &middot; observed {_e(str(r.observation_time)[:16])}</div>"
                   f"<div style='color:#aab4c3'>{_e(dist)}</div>"
                   f"<div>{'inside the matching window: supports the claim' if supports else 'outside the matching window'}</div>"})
    return pd.DataFrame(rows)


def _deck(claims, sel_row, res, radius, layers_on, d, view, basemap):
    layers = []
    if "Density heatmap" in layers_on and len(claims):
        layers.append(pdk.Layer("HeatmapLayer", id="heat", data=claims[["lon", "lat"]], get_position="[lon, lat]",
                                radius_pixels=45, opacity=0.45))
    if "All fire detections" in layers_on:
        fires = ex.fires_frame(d.get("detections"), set(claims.claim_id))
        if len(fires):
            layers.append(pdk.Layer("ScatterplotLayer", id="fires",
                                    data=fires[["longitude", "latitude", "color", "tip"]],
                                    get_position="[longitude, latitude]", get_fill_color="color", get_radius=380,
                                    radius_min_pixels=1.5, radius_max_pixels=6, pickable=True))
    data = claims.assign(color=[_rgb(HEX.get(o, "#607d8b"), 90 if sel_row is not None else 235)
                                for o in claims.outcome])
    layers.append(pdk.Layer("ScatterplotLayer", id="claims", data=data[["claim_id", "lon", "lat", "color", "tip"]],
                            get_position="[lon, lat]", get_fill_color="color", get_line_color=[10, 12, 16, 255],
                            stroked=True, line_width_min_pixels=1, get_radius=7000, radius_min_pixels=5,
                            radius_max_pixels=16, pickable=True, auto_highlight=True,
                            highlight_color=[255, 255, 255, 120]))
    lat, lon, zoom = VIEWS[view]
    if sel_row is not None and pd.notna(sel_row.lat):
        lat, lon, zoom = float(sel_row.lat), float(sel_row.lon), ZOOM_FOR_RADIUS[radius]
        outcome = res["outcome"] if res else sel_row.outcome
        here = pd.DataFrame([{"lon": lon, "lat": lat, "tip": f"<b>Claimed place</b><br>{_e(sel_row.place, 80)}<br>"
                                                              f"dashed ring: {radius} km matching radius"}])
        layers.append(pdk.Layer("ScatterplotLayer", id="radius", data=here, get_position="[lon, lat]",
                                get_radius=radius * 1000, filled=True, get_fill_color=_rgb(HEX[outcome], 28),
                                stroked=True, get_line_color=_rgb(HEX[outcome], 230), line_width_min_pixels=2))
        obs = _observation_frame(res) if res else pd.DataFrame()
        if len(obs):
            sup = obs[obs.supports]
            if len(sup):
                links = sup.head(400).assign(src=[[lon, lat]] * len(sup.head(400)))
                links["dst"] = links[["lon", "lat"]].values.tolist()
                layers.append(pdk.Layer("LineLayer", id="links", data=links[["src", "dst"]],
                                        get_source_position="src", get_target_position="dst",
                                        get_color=[255, 110, 60, 110], get_width=1.5))
            layers.append(pdk.Layer("ScatterplotLayer", id="obs", data=obs, get_position="[lon, lat]",
                                    get_fill_color="color", get_line_color=[20, 20, 20, 200], stroked=True,
                                    line_width_min_pixels=0.5, get_radius=420, radius_min_pixels=4,
                                    radius_max_pixels=11, pickable=True))
        layers.append(pdk.Layer("ScatterplotLayer", id="selected", data=here, get_position="[lon, lat]",
                                get_fill_color=_rgb(HEX[outcome], 255), get_line_color=[255, 255, 255, 255],
                                stroked=True, line_width_min_pixels=3, get_radius=600, radius_min_pixels=9,
                                radius_max_pixels=14, pickable=True))
    return pdk.Deck(layers=layers, map_provider="carto", map_style=BASEMAPS[basemap],
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=0),
                    tooltip=TOOLTIP)


def _panel_overview(view, counts_view):
    st.markdown("<div class='vm-panel'><b>How to use this map</b>"
                "<div class='vm-step'>1. Each dot is one real post that makes an environmental claim, placed where "
                "the post says the event happened.</div>"
                "<div class='vm-step'>2. The colour is the verification outcome. Hover for a summary.</div>"
                "<div class='vm-step'>3. Click a dot to zoom in and see the satellite and ground observations it "
                "was compared with.</div></div>", unsafe_allow_html=True)
    rows = "".join(f"<div class='vm-row'><span><i style='background:{HEX[o]}'></i>{_e(SHORT[o])}</span>"
                   f"<b>{int(counts_view.get(o, 0)):,}</b></div>" for o in ORDER if counts_view.get(o, 0))
    st.markdown(f"<div class='vm-panel'><b>Shown on the map now</b>{rows}</div>", unsafe_allow_html=True)
    if len(view):
        top = view.sort_values(["n_records", "claim_id"], ascending=[False, True]).head(300)
        labels = dict(zip(top.claim_id, (_label(r) for r in top.itertuples())))
        st.selectbox("Or pick a claim from a list", [None] + list(labels), key="vm_find",
                     format_func=lambda c: "Choose a claim..." if c is None else labels[c],
                     on_change=lambda: _select(st.session_state.get("vm_find")))
    st.caption(final.ABSENCE_NOTE + " Outcomes are automated and have not been checked by human reviewers.")


def _panel_claim(row, rec, res, radius, d, same_place):
    outcome = res["outcome"] if res else row.outcome
    text = None
    ann = (d or {}).get("annotated")
    if ann is not None and len(ann):
        hit = ann[ann.post_id.astype(str) == row.claim_id]
        text = hit.iloc[0].text if len(hit) else None
    why = (res or {}).get("outcome_explanation") or row.outcome_reason
    st.markdown(
        f"<div class='vm-panel'><span class='vm-badge' style='background:{HEX[outcome]}'>{_e(SHORT[outcome])}</span>"
        f"<div class='vm-place'>{_e(row.place, 90)}</div>"
        f"<div class='vm-meta'>{_e(ex.CATEGORY_LABEL.get(row.category, row.category))} &middot; event date "
        f"{_e(row.event_date or 'unknown')} &middot; post {_e(row.claim_id)}</div>"
        f"<div class='vm-post'>{_e(text, 420) if text else 'Post text is not available in this copy of the data.'}</div>"
        f"<div class='vm-why'><b>Why this outcome.</b> {_e(why)}</div></div>", unsafe_allow_html=True)
    if res:
        a, b, c = st.columns(3)
        a.metric("Observations", f"{res.get('n_records', 0):,}")
        b.metric("Supporting", f"{res.get('n_supporting', 0):,}")
        near = [e.get("distance_km") for e in res.get("evidence") or [] if e.get("relation") == "supports"
                and e.get("distance_km") is not None]
        c.metric("Nearest match", f"{min(near):.1f} km" if near else "none")
        ev = pd.DataFrame(res.get("evidence") or [])
        if len(ev):
            cols = [c for c in ("source", "product", "relation", "distance_km", "time_offset_hours",
                                "observation_time") if c in ev]
            st.dataframe(ev[cols].rename(columns={"distance_km": "km", "time_offset_hours": "hours from claim",
                                                  "observation_time": "observed (UTC)"}),
                         hide_index=True, height=215, width="stretch")
        else:
            st.caption("No observation is attached to this claim. " + final.ABSENCE_NOTE)
    elif rec is None:
        st.caption("The stored observations for this claim are not available in this copy of the data.")
    if len(same_place) > 1:
        labels = dict(zip(same_place.claim_id, (_label(r) for r in same_place.itertuples())))
        st.selectbox(f"{len(same_place)} claims share this location", list(labels),
                     index=list(labels).index(row.claim_id), format_func=labels.get, key=f"vm_same_{row.claim_id}",
                     on_change=lambda: _select(st.session_state.get(f"vm_same_{row.claim_id}")))
    b1, b2 = st.columns(2)
    b1.button("Back to all claims", on_click=_clear, width="stretch", type="primary")
    b2.page_link("views/investigate.py", label="Change place or date", icon=":material/tune:")
    st.caption(final.SCORE_NOTE)


def map_page(d=None):
    d = d or {}
    st.markdown(CSS, unsafe_allow_html=True)
    path = dd.PROCESSED / "fusion_verdicts.jsonl"
    df = claims_frame(str(path), dd._mtime(path))
    st.title("Verification map")
    if not len(df):
        final._missing("Verification outcomes", "python src/evidence_fusion.py --fresh --workers 4")
        return
    st.caption("Where social media says an environmental event happened, and what NASA satellites and ground "
               "sensors recorded at that place and time.")
    located = df.dropna(subset=["lat", "lon"])
    _kpis(len(located), located.outcome.value_counts())

    c1, c2, c3, c4 = st.columns([1.5, 2.3, 1.1, 1.0])
    cats = [c for c in ex.CATEGORY_LABEL if c in set(located.category)]
    cat_sel = c1.pills("Hazard", cats, selection_mode="multi", key="vm_cat",
                       default=[c for c in cats if c != "none"],
                       format_func=lambda c: ex.CATEGORY_LABEL.get(c, c))
    present = [o for o in ORDER if o in set(located.outcome)]
    out_sel = c2.pills("Outcome", present, selection_mode="multi", key="vm_out",
                       default=[o for o in present if o != "OUT_OF_SCOPE"], format_func=SHORT.get)
    place = c3.text_input("Search place", key="vm_place", placeholder="e.g. California")
    basemap = c4.selectbox("Basemap", list(BASEMAPS), key="vm_base")
    f1, f2 = st.columns([3.4, 1.0])
    layers_on = f1.pills("Extra layers", ["All fire detections", "Density heatmap"], selection_mode="multi",
                         default=[], key="vm_layers")
    fly = f2.selectbox("Go to region", list(VIEWS), key="vm_view")

    view = located[located.category.isin(cat_sel or []) & located.outcome.isin(out_sel or [])]
    if place:
        view = view[view.place.str.contains(place, case=False, regex=False)]

    linked = st.query_params.get("claim")
    if linked and "vm_sel" not in st.session_state:
        _select(str(linked))
    cid = st.session_state.get("vm_sel")
    sel_row = None
    if cid is not None and (df.claim_id == cid).any():
        sel_row = df[df.claim_id == cid].iloc[0]

    left, right = st.columns([2.5, 1.0], gap="medium")
    rec = res = None
    radius = 25
    with right:
        if sel_row is not None:
            radius = st.segmented_control("Matching radius (km)", list(vo.RADII_KM), default=25,
                                          key=f"vm_radius_{cid}") or 25
            with st.spinner("Loading observations..."):
                rec, res = _assessment(cid, radius)
    with left:
        deck = _deck(view, sel_row, res, radius, layers_on or [], d, fly, basemap)
        event = st.pydeck_chart(deck, height=660, on_select="rerun", selection_mode="single-object",
                                key=f"vm_map_{st.session_state.get('vm_n', 0)}")
        legend = "".join(f"<span><i style='background:{HEX[o]}'></i>{_e(SHORT[o])}</span>" for o in present)
        legend += ("<span><i style='background:#ff523c'></i>Observation supporting the claim</span>"
                   "<span><i style='background:#96a5b4'></i>Observation outside the matching window</span>")
        st.markdown(f"<div class='legend'>{legend}</div>", unsafe_allow_html=True)
        st.caption(f"{len(view):,} of {len(located):,} located claims shown. "
                   f"{len(df) - len(located):,} claims have no resolvable place and cannot be mapped. "
                   "Scroll to zoom, drag to pan, click a dot for its evidence.")
    picked = (((event or {}).get("selection") or {}).get("objects") or {}).get("claims") or []
    picked_id = str(picked[0]["claim_id"]) if picked else None
    if picked_id and picked_id != st.session_state.get("vm_seen"):
        st.session_state["vm_seen"] = picked_id
        if picked_id != cid:
            _select(picked_id)
            st.rerun()
    with right:
        if sel_row is None:
            _panel_overview(view, view.outcome.value_counts())
        else:
            same = located[(located.lat.round(3) == round(float(sel_row.lat), 3))
                           & (located.lon.round(3) == round(float(sel_row.lon), 3))] if pd.notna(sel_row.lat) \
                else located.iloc[0:0]
            _panel_claim(sel_row, rec, res, radius, d, same)
