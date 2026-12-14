"""Landing-page map explorer (WebGL / pydeck) and the pipeline diagram.

Both pages read data/processed/claim_verification.jsonl (written by
src/claim_pipeline.py) plus the FIRMS detections already on disk; every count
is computed from those files.
"""
import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from dashboard.data import PROCESSED, detections_frame

import usgs_water as uw  # noqa: E402  (src/ on sys.path via dashboard.data)

RECORDS = PROCESSED / "claim_verification.jsonl"
RECORDS_V2 = PROCESSED / "claim_verification_v2.jsonl"   # severe-weather re-run (Open-Meteo)
VERDICTS = ["Supported", "Contradicted", "Inconclusive", "Insufficient evidence",
            "Not verifiable using integrated sources"]
VERDICT_HEX = {"Supported": "#2ecc71", "Contradicted": "#ff4d4f", "Inconclusive": "#f5c542",
               "Insufficient evidence": "#8fa3b8", "Not verifiable using integrated sources": "#5b6b7f"}
CATEGORY_LABEL = {"wildfire": "Wildfire", "flood": "Flood", "hydrology": "River / hydrology", "drought": "Drought",
                  "severe_weather": "Severe weather", "air_quality": "Air quality", "land_change": "Land change",
                  "none": "No hazard term"}
SOURCE_LABEL = {"NASA": "NASA FIRMS (VIIRS + MODIS)", "USGS": "USGS Water Data API"}
VIEWS = {"World": (20, 0, 1.3), "United States": (39, -97, 3.2), "California": (36.8, -119.4, 5.2),
         "Los Angeles": (34.05, -118.25, 9.5),
         "Northeast US": (41.5, -74.5, 5.6), "Gulf Coast": (30, -90, 5), "Europe": (49, 10, 3.4),
         "South Asia": (21, 80, 3.6), "Australia": (-26, 134, 3.4)}
FIRE_RGB, FIRE_MATCHED_RGB, GAUGE_RGB = [255, 120, 40, 150], [255, 60, 30, 230], [41, 182, 246, 235]


def _rgb(hex_, alpha=220):
    h = hex_.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def _mtime(p):
    p = Path(p)
    return p.stat().st_mtime if p.exists() else 0


def _e(v, n=None):
    s = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    return html.escape(s[:n] + ("..." if n and len(s) > n else "")) if n else html.escape(s)


def _source_key(s):
    s = str(s or "")
    return "NASA" if s.startswith("NASA") else "USGS" if s.startswith("USGS") else None


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_records(mtime, path=None):
    p = Path(path) if path else RECORDS
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows) if rows else None


def claims_frame(rec):
    """Located claims ready for the map, one row per claim, with a tooltip."""
    if rec is None or rec.empty:
        return pd.DataFrame()
    df = rec.copy()
    df["lat"] = pd.to_numeric(df.get("latitude"), errors="coerce")
    df["lon"] = pd.to_numeric(df.get("longitude"), errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    if df.empty:
        return df
    ev = df["evidence"] if "evidence" in df else pd.Series([{}] * len(df), index=df.index)
    ev = ev.apply(lambda x: x if isinstance(x, dict) else {})
    df["station_id"] = ev.apply(lambda x: x.get("station_id"))
    df["station_name"] = ev.apply(lambda x: x.get("station_name"))
    df["source"] = df.get("scientific_sources").map(_source_key) if "scientific_sources" in df else None
    df["category"] = df["category"].fillna("none")
    df["place"] = df.get("display_name").fillna(df.get("location_text")) if "display_name" in df else df.get(
        "location_text")
    df["published"] = pd.to_datetime(df.get("published_at"), errors="coerce", utc=True)
    vsrc = df["verdict_combined"].fillna(df["verdict"]) if "verdict_combined" in df else df["verdict"]
    df["color"] = vsrc.map(lambda v: _rgb(VERDICT_HEX.get(str(v).split(" (")[0], "#607d8b")))
    df["tip"] = df.apply(lambda r: (
        f"<div style='font-weight:700;color:{VERDICT_HEX.get(str(r.get('verdict_combined') or r.verdict).split(' (')[0], '#fff')}'>{_e(r.get('verdict_combined') or r.verdict)}</div>"
        f"<div>{_e(CATEGORY_LABEL.get(r.category, r.category))} &middot; {_e(r.place, 60)}</div>"
        f"<div style='color:#aab4c3'>{_e(str(r.published)[:10])} &middot; {_e(SOURCE_LABEL.get(r.source, 'no integrated source'))}</div>"
        f"<div style='margin-top:4px;max-width:320px;white-space:normal'>{_e(r.get('explanation'), 220)}</div>"
        "<div style='color:#7d8796;margin-top:4px'>Click for evidence</div>"), axis=1)
    return df


@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def station_coords(ids):
    """USGS station coordinates for evidence links (one cached API call per 100 ids)."""
    out, ids = {}, sorted(set(i for i in ids if i))
    if not ids:
        return out
    client = uw.USGSClient()
    for i in range(0, len(ids), 100):
        try:
            stations, _ = client.stations(ids=ids[i:i + 100], site_type_code=None, max_items=200)
        except Exception:  # noqa: BLE001 - map still renders without links
            continue
        for s in stations:
            if s.get("latitude") is not None:
                out[s["monitoring_location_id"]] = (s["latitude"], s["longitude"], s.get("monitoring_location_name"))
    return out


def fires_frame(detections, claim_ids=None):
    f = detections_frame(detections or {})
    if f.empty:
        return f
    f = f.dropna(subset=["latitude", "longitude"])
    if claim_ids is not None:
        f = f[f.post_id.astype(str).isin(claim_ids)]
    f = f.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time", "sensor"])
    f["matched"] = f["matched"].fillna(False).astype(bool)
    f["color"] = f["matched"].map(lambda m: FIRE_MATCHED_RGB if m else FIRE_RGB)
    f["tip"] = f.apply(lambda r: (
        f"<div style='font-weight:700;color:#ff8a50'>NASA FIRMS {_e(r.sensor)} fire pixel</div>"
        f"<div>{_e(r.acq_date)} {_e(str(r.acq_time).zfill(4))} UTC &middot; FRP {_e(r.frp)} MW</div>"
        f"<div style='color:#aab4c3'>{'matched to the claim' if r.matched else 'outside the match window'}"
        f" &middot; {r.distance_km:.1f} km from claim</div>" if pd.notna(r.distance_km) else ""), axis=1)
    return f


def evidence_links(claims, fires, coords):
    rows = []
    if len(claims):
        for r in claims[claims.station_id.notna()].itertuples():
            c = coords.get(r.station_id)
            if c:
                rows.append({"src": [r.lon, r.lat], "dst": [c[1], c[0]], "color": _rgb(VERDICT_HEX.get(r.verdict), 200),
                             "tip": f"<b>{_e(r.verdict)}</b><br>Claim &rarr; USGS {_e(r.station_name or r.station_id)}"})
    if fires is not None and len(fires) and len(claims):
        m = fires[fires.matched].sort_values("distance_km").drop_duplicates("post_id")
        pos = claims.set_index(claims.claim_id.astype(str))
        for r in m.itertuples():
            if str(r.post_id) in pos.index:
                c = pos.loc[str(r.post_id)]
                rows.append({"src": [float(c.lon), float(c.lat)], "dst": [r.longitude, r.latitude],
                             "color": [255, 110, 40, 200],
                             "tip": f"<b>{_e(c.verdict)}</b><br>Claim &rarr; FIRMS {_e(r.sensor)} pixel "
                                    f"{r.distance_km:.1f} km away"})
    return pd.DataFrame(rows)


def gauges_frame(claims, coords):
    if not len(claims) or not coords:
        return pd.DataFrame()
    used = claims[claims.station_id.notna()].groupby("station_id").agg(
        claims=("claim_id", "count"), name=("station_name", "first")).reset_index()
    used["lat"] = used.station_id.map(lambda s: (coords.get(s) or (None,))[0])
    used["lon"] = used.station_id.map(lambda s: (coords.get(s) or (None, None))[1])
    used = used.dropna(subset=["lat", "lon"])
    used["tip"] = used.apply(lambda r: (
        f"<div style='font-weight:700;color:#4fc3f7'>USGS gauge {_e(r.station_id)}</div><div>{_e(r['name'])}</div>"
        f"<div style='color:#aab4c3'>evidence for {r.claims} claim(s)</div>"), axis=1)
    return used


# ------------------------------------------------------------------ UI helpers
CSS = """
<style>
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:4px 0 10px}
.kpi{background:linear-gradient(180deg,#151b26,#10151e);border:1px solid #243042;border-radius:10px;padding:10px 14px}
.kpi .v{font-size:1.55rem;font-weight:700;line-height:1.1}
.kpi .l{font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;color:#8b95a5}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.8rem;color:#c9d1dc;margin:6px 0 2px}
.legend span i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.card{background:#121822;border:1px solid #243042;border-radius:10px;padding:14px 16px;margin-top:8px}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-weight:700;font-size:.8rem;color:#0b0f14}
.flow{display:flex;align-items:stretch;gap:0;overflow-x:auto;padding:6px 0 14px}
.stage{min-width:150px;flex:1;background:linear-gradient(180deg,#162033,#101722);border:1px solid #2a3a52;
       border-radius:12px;padding:12px 12px 10px}
.stage .n{font-size:1.45rem;font-weight:800;color:#e9eef5}
.stage .t{font-size:.8rem;font-weight:700;color:#7fb3ff;text-transform:uppercase;letter-spacing:.05em}
.stage .d{font-size:.75rem;color:#93a0b3;margin-top:4px;line-height:1.35}
.stage code{font-size:.68rem;color:#b9c6d8;background:#0c121b;padding:1px 4px;border-radius:4px}
.arrow{display:flex;align-items:center;color:#4a6a95;font-size:1.4rem;padding:0 6px}
</style>"""


def _kpis(items):
    st.markdown("<div class='kpis'>" + "".join(
        f"<div class='kpi'><div class='v' style='color:{c}'>{v:,}</div><div class='l'>{_e(l)}</div></div>"
        for l, v, c in items) + "</div>", unsafe_allow_html=True)


def _legend(extra=()):
    parts = [f"<span><i style='background:{c}'></i>{_e(k)}</span>" for k, c in VERDICT_HEX.items()]
    parts += [f"<span><i style='background:{c}'></i>{_e(k)}</span>" for k, c in extra]
    st.markdown("<div class='legend'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


def _empty_state():
    st.info("No verification results yet. Run `python src/claim_pipeline.py` to create "
            "`data/processed/claim_verification.jsonl`; this map then shows every located claim with its "
            "NASA / USGS evidence.")


# ------------------------------------------------------------------ map page
def explorer_page(d, records_path=None):
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Claim evidence map")
    rec = load_records(_mtime(records_path or RECORDS), str(records_path) if records_path else None)
    if rec is not None and not records_path and RECORDS_V2.exists():
        rec2 = load_records(_mtime(RECORDS_V2), str(RECORDS_V2))
        if rec2 is not None and len(rec2):
            rec = pd.concat([rec, rec2[~rec2.claim_id.isin(set(rec.claim_id))]], ignore_index=True)
    if rec is None:
        _empty_state()
        return
    # Week 7 combined verdicts (e.g. FloodNet upgrades) win for display color
    links_path = PROCESSED / "week7_evidence_links.jsonl"
    if links_path.exists():
        comb = {}
        for line in links_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("verdict_combined"):
                    comb[str(r["claim_id"])] = r["verdict_combined"]
        if comb:
            rec = rec.copy()
            rec["verdict_combined"] = rec["claim_id"].astype(str).map(comb)
    claims_all = claims_frame(rec)
    vc = rec["verdict"].value_counts()
    _kpis([("Posts verified", len(rec), "#e9eef5"), ("Located on map", len(claims_all), "#7fb3ff"),
           ("Supported", int(vc.get("Supported", 0)), VERDICT_HEX["Supported"]),
           ("Inconclusive", int(vc.get("Inconclusive", 0)), VERDICT_HEX["Inconclusive"]),
           ("Insufficient evidence", int(vc.get("Insufficient evidence", 0)), VERDICT_HEX["Insufficient evidence"]),
           ("Not verifiable", int(vc.get(VERDICTS[-1], 0)), "#9aa7b8")])

    c1, c2, c3, c4 = st.columns([1.4, 2.2, 1.1, 0.9])
    cats = [c for c in CATEGORY_LABEL if c in set(claims_all.get("category", []))]
    cat_sel = c1.pills("Event type", cats, selection_mode="multi", default=cats,
                       format_func=lambda c: CATEGORY_LABEL.get(c, c), key="ex_cat")
    present = [v for v in VERDICTS if v in set(claims_all.get("verdict", []))]
    ver_sel = c2.pills("Verdict", present, selection_mode="multi", default=present, key="ex_verdict",
                       format_func=lambda v: "Not verifiable" if v == VERDICTS[-1] else v)
    view = c3.selectbox("Fly to", list(VIEWS), index=1, key="ex_view")
    style = c4.selectbox("Basemap", ["dark", "light", "road"], key="ex_style")
    layers = st.pills("Layers", ["Claims", "3D density", "Heatmap", "NASA FIRMS fire pixels", "USGS gauges",
                                 "Evidence links"], selection_mode="multi",
                      default=["Claims", "3D density", "NASA FIRMS fire pixels", "USGS gauges", "Evidence links"],
                      key="ex_layers")

    if "verdict_combined" in claims_all:
        vdisp = claims_all["verdict_combined"].fillna(claims_all["verdict"]).astype(str).str.split(" (", regex=False).str[0]
    else:
        vdisp = claims_all["verdict"]
    claims = claims_all[claims_all.category.isin(cat_sel or []) & vdisp.isin(ver_sel or [])] \
        if len(claims_all) else claims_all
    ids = set(claims.claim_id.astype(str)) if len(claims) else set()
    fires = fires_frame(d.get("detections"), ids) if "NASA FIRMS fire pixels" in layers or \
        "Evidence links" in layers else pd.DataFrame()
    coords = station_coords(tuple(claims.station_id.dropna().unique())) if len(claims) and (
        "USGS gauges" in layers or "Evidence links" in layers) else {}

    deck_layers = []
    if "3D density" in layers and len(claims):
        deck_layers.append(pdk.Layer("HexagonLayer", id="density", data=claims[["lon", "lat"]], get_position="[lon, lat]",
                                     radius=40000, elevation_scale=600, extruded=True, coverage=0.9, opacity=0.55,
                                     color_range=[[30, 60, 110], [40, 110, 170], [60, 170, 200], [250, 200, 80],
                                                  [250, 130, 50], [230, 60, 50]], pickable=False))
    if "Heatmap" in layers and len(claims):
        deck_layers.append(pdk.Layer("HeatmapLayer", id="heat", data=claims[["lon", "lat"]], get_position="[lon, lat]",
                                     radius_pixels=40, opacity=0.6))
    if "NASA FIRMS fire pixels" in layers and len(fires):
        deck_layers.append(pdk.Layer("ScatterplotLayer", id="fires", data=fires[["longitude", "latitude", "color", "tip"]],
                                     get_position="[longitude, latitude]", get_fill_color="color", get_radius=380,
                                     radius_min_pixels=1.5, radius_max_pixels=6, pickable=True))
    links = evidence_links(claims, fires, coords) if "Evidence links" in layers else pd.DataFrame()
    if len(links):
        deck_layers.append(pdk.Layer("ArcLayer", id="links", data=links, get_source_position="src",
                                     get_target_position="dst", get_source_color="color", get_target_color="color",
                                     get_width=2, get_height=0.6, pickable=True))
    gauges = gauges_frame(claims, coords) if "USGS gauges" in layers else pd.DataFrame()
    if len(gauges):
        deck_layers.append(pdk.Layer("ScatterplotLayer", id="gauges", data=gauges[["lon", "lat", "tip", "claims"]],
                                     get_position="[lon, lat]", get_fill_color=GAUGE_RGB, get_line_color=[10, 30, 50, 255],
                                     stroked=True, line_width_min_pixels=1, get_radius=1500, radius_min_pixels=4,
                                     radius_max_pixels=10, pickable=True))
    if "Claims" in layers and len(claims):
        deck_layers.append(pdk.Layer("ScatterplotLayer", id="claims",
                                     data=claims[["claim_id", "lon", "lat", "color", "tip", "verdict"]],
                                     get_position="[lon, lat]", get_fill_color="color", get_line_color=[10, 12, 16, 255],
                                     stroked=True, line_width_min_pixels=1, get_radius=6000, radius_min_pixels=4,
                                     radius_max_pixels=14, pickable=True, auto_highlight=True))

    lat, lon, zoom = VIEWS[view]
    deck = pdk.Deck(layers=deck_layers, map_provider="carto", map_style=style,
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom,
                                                     pitch=40 if "3D density" in layers else 0),
                    tooltip={"html": "{tip}", "style": {"backgroundColor": "#0f141c", "color": "#e6ebf2",
                                                        "fontSize": "12px", "border": "1px solid #2a3a52",
                                                        "borderRadius": "8px", "padding": "8px 10px"}})
    event = st.pydeck_chart(deck, height=640, on_select="rerun", selection_mode="single-object", key="ex_map")
    _legend([("NASA FIRMS fire pixel", "#ff7828"), ("USGS gauge used as evidence", "#29b6f6")])
    st.caption(f"{len(claims):,} claims shown · {len(fires):,} FIRMS pixels near claims · {len(gauges):,} USGS "
               "gauges · arcs link each claim to the observation it was checked against. Includes the severe-weather "
               "re-run (Open-Meteo ERA5, worldwide). Claims without a resolvable location are not mapped.")

    sel = ((event or {}).get("selection") or {}).get("objects") or {}
    chosen = (sel.get("claims") or [None])[0]
    if chosen:
        claim_card(rec.set_index(rec.claim_id.astype(str)).loc[str(chosen["claim_id"])], d)
    else:
        st.markdown("<div class='card' style='color:#93a0b3'>Click a claim on the map to see its evidence: the "
                    "satellite detections or river-gauge readings it was checked against, distances, time gaps "
                    "and the limitations of the verdict.</div>", unsafe_allow_html=True)


def claim_card(r, d):
    verdict = r.get("verdict_combined") or r.verdict
    col = VERDICT_HEX.get(str(verdict).split(" (")[0], "#607d8b")
    src = SOURCE_LABEL.get(_source_key(r.get("scientific_sources")), "No integrated source")
    st.markdown(
        f"<div class='card'><span class='badge' style='background:{col}'>{_e(verdict)}</span> "
        f"&nbsp;<b>{_e(CATEGORY_LABEL.get(r.category, r.category))}</b> &middot; {_e(r.get('display_name') or r.get('location_text'))}"
        f"<div style='color:#93a0b3;font-size:.8rem;margin:4px 0 8px'>posted {_e(str(r.get('published_at'))[:16])}"
        f" &middot; event date {_e(r.get('event_date'))} ({_e(r.get('date_method'))}) &middot; source: {_e(src)}</div>"
        f"<blockquote>{_e(r.get('original_claim'), 600)}</blockquote>"
        f"<div><b>Why:</b> {_e(r.get('explanation'))}</div></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Distance to evidence", "-" if pd.isna(r.get("distance_km")) else f"{r.distance_km:.1f} km")
    c2.metric("Time gap", "-" if pd.isna(r.get("temporal_difference_hours")) else f"{r.temporal_difference_hours:.0f} h")
    c3.metric("Uncertainty", str(r.get("uncertainty") or "-"))
    ev = r.get("evidence") if isinstance(r.get("evidence"), dict) else {}
    meas = r.get("measurements") if isinstance(r.get("measurements"), list) else []
    if ev.get("station_id") and meas:
        m = pd.DataFrame(meas)
        m["time"] = pd.to_datetime(m["time"], errors="coerce", utc=True)
        fig = px.area(m.dropna(subset=["time"]), x="time", y="value", template="plotly_dark", height=260,
                      labels={"value": f"{ev.get('parameter', '')} ({ev.get('unit', '')})", "time": ""},
                      title=f"USGS {ev.get('station_name', ev['station_id'])}")
        fig.update_traces(line_color="#29b6f6", fillcolor="rgba(41,182,246,.18)")
        fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        hc = ev.get("historical_context") if isinstance(ev.get("historical_context"), dict) else {}
        if hc:
            st.caption("Station history: " + ", ".join(f"{k} = {v}" for k, v in hc.items() if v is not None))
        if ev.get("station_url"):
            st.markdown(f"[USGS station page]({ev['station_url']})")
    elif ev.get("viirs_status") or ev.get("modis_status"):
        st.caption(f"NASA FIRMS: VIIRS {ev.get('viirs_detections_matched', 0)} matched of "
                   f"{ev.get('viirs_detections_total', 0)}, MODIS {ev.get('modis_detections_matched', 0)} matched of "
                   f"{ev.get('modis_detections_total', 0)}; max FRP {ev.get('viirs_max_frp') or ev.get('modis_max_frp')} MW.")
    lim = r.get("limitations")
    if isinstance(lim, list) and lim:
        with st.expander("Limitations of this verdict"):
            st.markdown("\n".join(f"- {_e(x)}" for x in lim))


# ------------------------------------------------------------------ pipeline page
def pipeline_counts(rec, annotated=None):
    n_in = len(annotated) if annotated is not None else None
    loc = rec["latitude"].notna() if "latitude" in rec else pd.Series(False, index=rec.index)
    src = rec.get("scientific_sources").map(_source_key) if "scientific_sources" in rec else pd.Series(
        None, index=rec.index)
    matched = rec["distance_km"].notna() if "distance_km" in rec else pd.Series(False, index=rec.index)
    return {
        "collected": n_in, "hazard": len(rec),
        "verifiable": int((rec.get("claim_relevance") == "verifiable_claim").sum()),
        "located": int(loc.sum()), "dated": int(rec["event_date"].notna().sum()) if "event_date" in rec else 0,
        "firms": int((src == "NASA").sum()), "usgs": int((src == "USGS").sum()),
        "no_source": int(src.isna().sum()), "matched": int(matched.sum()),
        "verdicts": rec["verdict"].value_counts().to_dict(),
    }


def sankey(rec):
    cat = rec["category"].fillna("none").map(lambda c: CATEGORY_LABEL.get(c, c))
    cat = cat.where(cat.isin(["Wildfire", "Flood", "River / hydrology", "Severe weather"]), "Other / no hazard")
    src = rec.get("scientific_sources").map(_source_key).map(SOURCE_LABEL).fillna("No integrated source")
    ver = rec["verdict"].map(lambda v: "Not verifiable" if v == VERDICTS[-1] else v)
    nodes, idx = [], {}

    def node(n):
        if n not in idx:
            idx[n] = len(nodes)
            nodes.append(n)
        return idx[n]

    links = []
    root = f"Hazard posts ({len(rec):,})"
    for a, b in ((pd.Series(root, index=rec.index), cat), (cat, src), (src, ver)):
        for (x, y), n in pd.DataFrame({"a": a, "b": b}).value_counts().items():
            links.append((node(x), node(y), int(n)))
    pal = {**{k if k != VERDICTS[-1] else "Not verifiable": v for k, v in VERDICT_HEX.items()},
           "NASA FIRMS (VIIRS + MODIS)": "#ff7828", "USGS Water Data API": "#29b6f6",
           "No integrated source": "#5b6b7f", "Wildfire": "#ff9f43", "Flood": "#3fa7ff",
           "River / hydrology": "#26c6da", "Severe weather": "#b388ff", "Other / no hazard": "#78909c"}
    colors = [pal.get(n, "#7fb3ff") for n in nodes]
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=nodes, color=colors, pad=18, thickness=18, line=dict(color="#0b0f14", width=0.5)),
        link=dict(source=[s for s, _, _ in links], target=[t for _, t, _ in links], value=[v for _, _, v in links],
                  color=[_rgba(colors[t], .35) for _, t, _ in links])))
    fig.update_layout(template="plotly_dark", height=520, margin=dict(l=10, r=10, t=10, b=10), font=dict(size=13))
    return fig


def _rgba(hex_, a):
    r, g, b, _ = _rgb(hex_)
    return f"rgba({r},{g},{b},{a})"


def pipeline_page(d, records_path=None):
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("How a post becomes a verdict")
    st.caption("Every number is counted from the pipeline output on disk (`data/processed/claim_verification.jsonl`).")
    rec = load_records(_mtime(records_path or RECORDS), str(records_path) if records_path else None)
    if rec is None:
        _empty_state()
        return
    c = pipeline_counts(rec, d.get("annotated"))
    v = c["verdicts"]
    stages = [
        ("Collect", c["collected"] if c["collected"] is not None else c["hazard"], "posts from the official X API v2",
         "src/x_ingestion.py"),
        ("LLM screen", c["hazard"], "flagged as an environmental-hazard claim", "src/llm_annotate.py"),
        ("Classify", c["verifiable"], "verifiable claims after negation / question / forecast checks",
         "src/env_terms.py"),
        ("Locate + date", c["located"], f"geocoded; {c['dated']:,} with an event date", "src/location_resolution.py"),
        ("Pick source", c["firms"] + c["usgs"], f"{c['firms']:,} NASA FIRMS · {c['usgs']:,} USGS", "src/claim_pipeline.py"),
        ("Match evidence", c["matched"], "with a distance + time gap to an observation", "src/water_verification.py"),
        ("Verdict", v.get("Supported", 0), f"Supported · {v.get('Inconclusive', 0):,} Inconclusive · "
         f"{v.get('Insufficient evidence', 0):,} Insufficient", "data/processed/claim_verification.jsonl"),
    ]
    st.markdown("<div class='flow'>" + "<div class='arrow'>&#10140;</div>".join(
        f"<div class='stage'><div class='t'>{i + 1}. {_e(t)}</div><div class='n'>{n:,}</div>"
        f"<div class='d'>{_e(desc)}</div><div class='d'><code>{_e(mod)}</code></div></div>"
        for i, (t, n, desc, mod) in enumerate(stages)) + "</div>", unsafe_allow_html=True)
    st.subheader("Where every hazard post ends up")
    st.plotly_chart(sankey(rec), width="stretch")
    st.caption("Left to right: event type -> scientific source chosen -> verdict. Missing data is never counted as "
               "disproof, so absent detections or gauges lead to Inconclusive / Insufficient evidence, not Contradicted.")
    with st.expander("What each stage does"):
        st.markdown(
            "1. **Collect** - posts are pulled with the official X API v2 and deduplicated (`src/x_ingestion.py`).\n"
            "2. **LLM screen** - a local LLM labels hazard type, stance and location (`src/llm_annotate.py`).\n"
            "3. **Classify** - editable vocabulary (`config/environmental_terms.yaml`) re-checks the category and "
            "filters questions, rumours, forecasts, denials and figurative use, sentence by sentence.\n"
            "4. **Locate + date** - place names are geocoded with confidence and ambiguity flags; the event date is "
            "taken from the text (\"yesterday\", \"Monday\", explicit dates) or the posting date.\n"
            "5. **Pick source** - wildfire -> NASA FIRMS VIIRS + MODIS; flood / river / low-flow -> USGS Water Data "
            "API v1 (US only); other categories are reported as not verifiable with integrated sources.\n"
            "6. **Match evidence** - fire pixels within distance / time windows; for rivers, the most relevant gauge "
            "(named river first), its readings around the event and its own multi-year history.\n"
            "7. **Verdict** - Supported, Contradicted, Inconclusive, Insufficient evidence or Not verifiable, with "
            "explanation, limitations, uncertainty and model version; manual review is stored separately.")
