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

import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pydeck as pdk
import streamlit as st

from dashboard import data as dd
from dashboard import explorer as ex
from dashboard import final
from dashboard import satellite_stack as ss

import firms  # noqa: E402
import usgs_water as uw  # noqa: E402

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
L_STORED, L_LIVE_FIRE, L_GAUGE_EV, L_GAUGE_LIVE, L_HEAT = (
    "Fire detections matched to claims (FIRMS archive)", "Live fires, last 2 days (FIRMS)",
    "USGS gauges used as evidence", "Live USGS river gauges", "Claim density")
L_COL_CLAIMS, L_COL_FIRES = "3D columns: number of claims", "3D columns: number of fire detections"
DATA_LAYERS = [L_COL_CLAIMS, L_COL_FIRES, L_STORED, L_LIVE_FIRE, L_GAUGE_EV, L_GAUGE_LIVE, L_HEAT]


def cell_size(zoom):
    """Grid cell (degrees) for the 3D columns at a given zoom."""
    return 2.0 if zoom < 2.5 else 0.5 if zoom < 4.5 else 0.25 if zoom < 6 else 0.1 if zoom < 8 else 0.03


def claim_columns(claims, cell):
    """One column per grid cell: height = number of claims, colour = most common
    outcome, tooltip = the count of every outcome in the cell."""
    if not len(claims):
        return pd.DataFrame()
    g = claims.assign(cx=(claims.lon // cell) * cell + cell / 2, cy=(claims.lat // cell) * cell + cell / 2)
    rows = []
    for (cx, cy), part in g.groupby(["cx", "cy"]):
        counts = part.outcome.value_counts()
        top = counts.index[0]
        lines = "".join(f"<div><span style='color:{HEX[o]}'>&#9679;</span> {_e(SHORT[o])}: <b>{int(counts[o])}</b></div>"
                        for o in ORDER if o in counts)
        rows.append({"lon": cx, "lat": cy, "n": len(part), "color": _rgb(HEX[top], 215), "cell": f"{cx:.3f},{cy:.3f}",
                     "tip": f"<div style='font-weight:700;font-size:15px'>{len(part):,} claims in this area</div>{lines}"
                            "<div style='color:#7fb3ff;margin-top:5px'>Click the column to list them</div>"})
    return pd.DataFrame(rows)


def fire_columns(points, cell):
    """One column per grid cell: height = number of satellite fire detections."""
    if points is None or not len(points):
        return pd.DataFrame()
    g = points.assign(cx=(points.longitude // cell) * cell + cell / 2, cy=(points.latitude // cell) * cell + cell / 2)
    out = g.groupby(["cx", "cy"]).size().reset_index(name="n").rename(columns={"cx": "lon", "cy": "lat"})
    out["tip"] = [f"<div style='font-weight:700;font-size:15px;color:#ff8a50'>{n:,} satellite fire detections</div>"
                  "<div style='color:#aab4c3'>NASA FIRMS pixels in this grid cell (layers switched on)</div>"
                  for n in out.n]
    return out


def _column_layer(id_, data, cell, color, pickable=True):
    radius = cell * 111_000 * 0.33
    data = data.assign(h=data.n ** 0.5)
    scale = cell * 111_000 * 7.0 / max(1.0, float(data.h.quantile(0.95)))
    return pdk.Layer("ColumnLayer", id=id_, data=data, get_position="[lon, lat]", get_elevation="h",
                     elevation_scale=scale, radius=radius, disk_resolution=16, get_fill_color=color,
                     extruded=True, pickable=pickable, auto_highlight=True, opacity=0.85,
                     material={"ambient": 0.55, "diffuse": 0.6, "shininess": 24, "specularColor": [60, 64, 70]})
LIVE_PRODUCTS = ("VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT", "VIIRS_SNPP_NRT", "MODIS_NRT")
MAX_LIVE_FIRES = 8000
USGS_MAX_SPAN_DEG = 14.0


def map_style(basemap, imagery, overlays, day):
    """Basemap for the deck. With NASA GIBS layers selected, a raster style is
    composed: base tiles, the chosen daily satellite image, overlays, labels."""
    if not imagery and not overlays:
        return BASEMAPS[basemap]
    base = ESRI.format("World_Imagery") if basemap == "Satellite imagery" else ESRI.format(
        "Canvas/World_Dark_Gray_Base")
    labels = ESRI.format("Reference/World_Boundaries_and_Places" if basemap == "Satellite imagery" or imagery
                         else "Canvas/World_Dark_Gray_Reference")
    sources = {"base": {"type": "raster", "tiles": [base], "tileSize": 256, "attribution": "Esri"}}
    layers = [{"id": "base", "type": "raster", "source": "base"}]
    specs = ([(imagery, ss.IMAGERY[imagery], 1.0)] if imagery else []) + [
        (o, ss.OVERLAYS[o], ss.OVERLAYS[o][4]) for o in overlays]
    for i, (_, spec, opacity) in enumerate(specs):
        layer, lvl, ext, kind = spec[:4]
        t = "default" if kind == "latest" else day.isoformat()
        sources[f"g{i}"] = {"type": "raster", "tiles": [ss.GIBS.format(layer=layer, time=t, lvl=lvl, ext=ext)],
                            "tileSize": 256, "maxzoom": lvl, "attribution": "NASA GIBS / EOSDIS"}
        layers.append({"id": f"g{i}", "type": "raster", "source": f"g{i}", "paint": {"raster-opacity": opacity}})
    sources["labels"] = {"type": "raster", "tiles": [labels], "tileSize": 256}
    layers.append({"id": "labels", "type": "raster", "source": "labels"})
    style = {"version": 8, "sources": sources, "layers": layers}
    return "data:application/json;base64," + base64.b64encode(json.dumps(style).encode()).decode()


def view_bbox(lat, lon, zoom):
    """Approximate (west, south, east, north) of the map view."""
    half = min(170.0, 360.0 / (2 ** zoom) * 1.3)
    return (max(-180.0, lon - half), max(-85.0, lat - half * 0.6), min(180.0, lon + half), min(85.0, lat + half * 0.6))


@st.cache_data(ttl=900, show_spinner=False)
def live_fires(bbox, day, _key_fingerprint):
    """FIRMS near-real-time detections in ``bbox`` for the two days ending ``day``.
    Returns (frame, {product: status})."""
    start = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    box = ",".join(f"{v:.2f}" for v in bbox)
    frames, status = [], {}
    for p in LIVE_PRODUCTS:
        dets, st_, msg = firms.fetch_area_status(box, start, source=p, day_range=2)
        status[p] = st_ if st_ == "ok" else f"{st_}: {msg}"[:120]
        if dets:
            f = pd.DataFrame(dets)
            f["product"] = p
            frames.append(f)
    if not frames:
        return pd.DataFrame(), status
    df = pd.concat(frames, ignore_index=True)
    for c in ("latitude", "longitude", "frp"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"]).sort_values("frp", ascending=False)
    total = len(df)
    df = df.head(MAX_LIVE_FIRES)
    df["tip"] = [f"<div style='font-weight:700;color:#ffb74d'>Live fire detection (NASA FIRMS)</div>"
                 f"<div>{_e(p)} &middot; {_e(d_)} {_e(str(t).zfill(4))} UTC</div>"
                 f"<div style='color:#aab4c3'>fire radiative power {_e(frp)} MW &middot; not linked to any claim</div>"
                 for p, d_, t, frp in zip(df["product"], df.acq_date, df.acq_time, df.frp)]
    status["_total"] = total
    return df[["longitude", "latitude", "tip"]], status


@st.cache_data(ttl=900, show_spinner=False)
def live_gauges(bbox):
    """Latest USGS stream readings in ``bbox``. Returns (frame, error or None)."""
    try:
        obs, _ = uw.USGSClient().latest_continuous(bbox=bbox, max_items=3000)
    except Exception as exc:  # noqa: BLE001 - the map still renders without this layer
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"[:160]
    df = pd.DataFrame(obs)
    if df.empty:
        return df, None
    df["lat"] = pd.to_numeric(df.latitude, errors="coerce")
    df["lon"] = pd.to_numeric(df.longitude, errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    df["reading"] = [f"{n or 'reading'} {v if v is not None else '?'} {u or ''}".strip()
                     for n, v, u in zip(df.parameter_name, df.value, df.unit_of_measure)]
    g = df.groupby("monitoring_location_id").agg(lat=("lat", "first"), lon=("lon", "first"),
                                                 reading=("reading", lambda x: "; ".join(sorted({str(v) for v in x}))),
                                                 time=("time", "max")).reset_index()
    g["tip"] = [f"<div style='font-weight:700;color:#4fc3f7'>USGS gauge {_e(i)}</div><div>{_e(r, 120)}</div>"
                f"<div style='color:#aab4c3'>latest reading {_e(str(t)[:16])} UTC (provisional)</div>"
                for i, r, t in zip(g.monitoring_location_id, g.reading, g.time)]
    return g[["lon", "lat", "tip"]], None


def evidence_gauges(claim_ids):
    rec = ex.load_records(ex._mtime(ex.RECORDS), None)
    if rec is None:
        return pd.DataFrame()
    cf = ex.claims_frame(rec)
    cf = cf[cf.claim_id.astype(str).isin(claim_ids) & cf.station_id.notna()] if len(cf) else cf
    if not len(cf):
        return pd.DataFrame()
    return ex.gauges_frame(cf, ex.station_coords(tuple(cf.station_id.dropna().unique())))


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
    st.session_state["vm_cell"] = st.session_state["vm_cell_seen"] = None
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


def _deck(claims, sel_row, res, radius, layers_on, d, view, style, notes):
    layers = []
    lat, lon, zoom = VIEWS[view]
    if sel_row is not None and pd.notna(sel_row.lat):
        lat, lon, zoom = float(sel_row.lat), float(sel_row.lon), ZOOM_FOR_RADIUS[radius]
    bbox = view_bbox(lat, lon, zoom)
    cell = cell_size(zoom)
    fire_points = []
    if L_HEAT in layers_on and len(claims):
        layers.append(pdk.Layer("HeatmapLayer", id="heat", data=claims[["lon", "lat"]], get_position="[lon, lat]",
                                radius_pixels=45, opacity=0.45))
    if L_LIVE_FIRE in layers_on:
        key = firms.get_map_key()
        if not key:
            notes.append("Live fires: FIRMS_MAP_KEY is not set (Setup > Data sources & keys).")
        else:
            today = datetime.now(timezone.utc).date().isoformat()
            with st.spinner("Querying NASA FIRMS..."):
                lf, status = live_fires(tuple(round(v, 1) for v in bbox), today, key[:4])
            bad = {p: v for p, v in status.items() if p != "_total" and v != "ok"}
            total = status.get("_total", 0)
            notes.append(f"Live fires: {total:,} detections in view from NASA FIRMS near-real-time products"
                         + (f" (strongest {MAX_LIVE_FIRES:,} drawn)" if total > MAX_LIVE_FIRES else "")
                         + (f"; unavailable: {', '.join(bad)}" if bad else "") + ".")
            if len(lf):
                fire_points.append(lf[["longitude", "latitude"]])
                layers.append(pdk.Layer("ScatterplotLayer", id="live_fires", data=lf,
                                        get_position="[longitude, latitude]", get_fill_color=[255, 183, 77, 200],
                                        get_radius=500, radius_min_pixels=2, radius_max_pixels=7, pickable=True))
    if L_STORED in layers_on:
        fires = ex.fires_frame(d.get("detections"), set(claims.claim_id))
        if len(fires):
            fire_points.append(fires[["longitude", "latitude"]])
            layers.append(pdk.Layer("ScatterplotLayer", id="fires",
                                    data=fires[["longitude", "latitude", "color", "tip"]],
                                    get_position="[longitude, latitude]", get_fill_color="color", get_radius=380,
                                    radius_min_pixels=1.5, radius_max_pixels=6, pickable=True))
        notes.append(f"Archive fire detections: {len(fires):,} FIRMS pixels retrieved for the claims shown.")
    if L_GAUGE_LIVE in layers_on:
        if bbox[2] - bbox[0] > USGS_MAX_SPAN_DEG:
            notes.append("Live USGS gauges: choose a smaller region or click a claim (the view is too wide to "
                         "request every gauge).")
        else:
            with st.spinner("Querying USGS Water Data..."):
                lg, err = live_gauges(tuple(round(v, 1) for v in bbox))
            notes.append(f"Live USGS gauges: {err}" if err else
                         f"Live USGS gauges: {len(lg):,} stations in view with a current reading (United States only).")
            if len(lg):
                layers.append(pdk.Layer("ScatterplotLayer", id="live_gauges", data=lg, get_position="[lon, lat]",
                                        get_fill_color=[79, 195, 247, 210], get_line_color=[10, 30, 50, 255],
                                        stroked=True, line_width_min_pixels=1, get_radius=900, radius_min_pixels=3,
                                        radius_max_pixels=9, pickable=True))
    if L_GAUGE_EV in layers_on:
        try:
            ge = evidence_gauges(set(claims.claim_id))
        except Exception as exc:  # noqa: BLE001
            ge = pd.DataFrame()
            notes.append(f"USGS evidence gauges: {type(exc).__name__}")
        if len(ge):
            layers.append(pdk.Layer("ScatterplotLayer", id="gauges", data=ge[["lon", "lat", "tip"]],
                                    get_position="[lon, lat]", get_fill_color=ex.GAUGE_RGB,
                                    get_line_color=[255, 255, 255, 255], stroked=True, line_width_min_pixels=1.5,
                                    get_radius=1500, radius_min_pixels=5, radius_max_pixels=11, pickable=True))
        notes.append(f"USGS evidence gauges: {len(ge):,} stations whose readings were used to check a claim shown.")
    three_d = False
    if L_COL_FIRES in layers_on:
        if not fire_points:
            notes.append("3D fire columns: switch on a fire layer (archive or live) to give the columns data.")
        else:
            fc = fire_columns(pd.concat(fire_points, ignore_index=True), cell / 2)
            if len(fc):
                three_d = True
                layers.append(_column_layer("fire_columns", fc, cell / 2, [255, 110, 40, 200]))
                notes.append(f"3D fire columns: {int(fc.n.sum()):,} detections in {len(fc):,} cells of "
                             f"{cell / 2:g} degrees; the tallest holds {int(fc.n.max()):,}.")
    if L_COL_CLAIMS in layers_on and sel_row is None:
        cc = claim_columns(claims, cell)
        if len(cc):
            three_d = True
            layers.append(_column_layer("columns", cc, cell, "color"))
            notes.append(f"3D claim columns: {int(cc.n.sum()):,} claims in {len(cc):,} cells of {cell:g} degrees; "
                         f"taller columns hold more claims (tallest: {int(cc.n.max()):,}), colour is the "
                         "most common outcome in the cell. Heights use a square-root scale so that small cells stay "
                         "visible; hover a column for the exact count.")
    data = claims.assign(color=[_rgb(HEX.get(o, "#607d8b"), 90 if sel_row is not None else 235)
                                for o in claims.outcome])
    layers.append(pdk.Layer("ScatterplotLayer", id="claims", data=data[["claim_id", "lon", "lat", "color", "tip"]],
                            get_position="[lon, lat]", get_fill_color="color", get_line_color=[10, 12, 16, 255],
                            stroked=True, line_width_min_pixels=1, get_radius=7000, radius_min_pixels=5,
                            radius_max_pixels=16, pickable=True, auto_highlight=True,
                            highlight_color=[255, 255, 255, 120]))
    if sel_row is not None and pd.notna(sel_row.lat):
        outcome = res["outcome"] if res else sel_row.outcome
        here = pd.DataFrame([{"lon": lon, "lat": lat, "tip": f"<b>Claimed place</b><br>{_e(sel_row.place, 80)}<br>"
                                                              f"dashed ring: {radius} km matching radius"}])
        layers.append(pdk.Layer("ScatterplotLayer", id="radius", data=here, get_position="[lon, lat]",
                                get_radius=radius * 1000, filled=True, get_fill_color=_rgb(HEX[outcome], 14),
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
    return pdk.Deck(layers=layers, map_provider="carto", map_style=style,
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom,
                                                     pitch=48 if three_d else 0, bearing=-12 if three_d else 0),
                    tooltip=TOOLTIP)


def _panel_overview(view, counts_view):
    st.markdown("<div class='vm-panel'><b>How to use this map</b>"
                "<div class='vm-step'>1. Each dot is one real post that makes an environmental claim, placed where "
                "the post says the event happened.</div>"
                "<div class='vm-step'>2. The colour is the verification outcome. Hover for a summary.</div>"
                "<div class='vm-step'>3. Columns show how many claims fall in each area: taller means more. "
                "Hover for the exact count, click a column to list its claims.</div>"
                "<div class='vm-step'>4. Click a dot to zoom in and see the satellite and ground observations it "
                "was compared with. Right-click and drag (or Ctrl + drag) to tilt and rotate the view.</div></div>", unsafe_allow_html=True)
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
    layers_on = f1.pills("Data layers", DATA_LAYERS, selection_mode="multi", default=[L_COL_CLAIMS, L_STORED, L_GAUGE_EV],
                         key="vm_layers")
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

    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    try:
        claim_day = date.fromisoformat(str(sel_row.event_date)[:10]) if sel_row is not None else None
    except (TypeError, ValueError):
        claim_day = None
    g1, g2, g3 = st.columns([1.6, 0.9, 2.5])
    imagery = g1.selectbox("NASA satellite image of the day", [None] + list(ss.IMAGERY), key="vm_img",
                           format_func=lambda x: "Off" if x is None else x)
    day = g2.date_input("Image date", value=min(claim_day or yesterday, yesterday), max_value=yesterday,
                        min_value=date(2012, 1, 20), key=f"vm_day_{cid}",
                        help="Defaults to the selected claim's event date, so the image shows what the satellite "
                             "saw that day.")
    overlays = g3.multiselect("NASA satellite overlays", list(ss.OVERLAYS), key="vm_ov",
                              placeholder="Flood water, rainfall, smoke, fire temperature, NO2")
    style = map_style(basemap, imagery, overlays or [], day)
    notes = []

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
        deck = _deck(view, sel_row, res, radius, layers_on or [], d, fly, style, notes)
        event = st.pydeck_chart(deck, height=660, on_select="rerun", selection_mode="single-object",
                                key=f"vm_map_{st.session_state.get('vm_n', 0)}")
        legend = "".join(f"<span><i style='background:{HEX[o]}'></i>{_e(SHORT[o])}</span>" for o in present)
        legend += ("<span><i style='background:#ff523c'></i>Observation supporting the claim</span>"
                   "<span><i style='background:#96a5b4'></i>Observation outside the matching window</span>"
                   "<span><i style='background:#ffb74d'></i>Live fire</span>"
                   "<span><i style='background:#29b6f6'></i>USGS gauge</span>")
        st.markdown(f"<div class='legend'>{legend}</div>", unsafe_allow_html=True)
        st.caption(f"{len(view):,} of {len(located):,} located claims shown. "
                   f"{len(df) - len(located):,} claims have no resolvable place and cannot be mapped. "
                   "Scroll to zoom, drag to pan, click a dot for its evidence.")
        if imagery or overlays:
            notes.append(f"NASA GIBS imagery for {day.isoformat()}: " + ", ".join(([imagery] if imagery else [])
                                                                                  + list(overlays or [])) + ".")
        keys = (f"NASA FIRMS key {'set' if firms.get_map_key() else 'missing'} · USGS key "
                f"{'set' if os.environ.get('USGS_API_KEY') else 'not set (public rate limit)'} · NASA GIBS imagery "
                "needs no key")
        with st.expander("What is on this map and where it comes from", expanded=bool(notes)):
            for n in notes:
                st.markdown(f"- {n}")
            st.markdown(
                f"- **Claims:** posts collected earlier through the X API; no new posts are collected here.\n"
                "- **When a claim is selected:** every stored observation with coordinates that it was compared "
                "with: NASA FIRMS (VIIRS, MODIS), NWS storm reports, FloodNet sensors, USGS gauges. Weather "
                "reanalysis (NASA POWER, ERA5) has no point location and appears in the evidence table only.\n"
                "- Live layers show current conditions for context. Claims are only ever compared with "
                "observations from their own dates.\n"
                f"- Connections: {keys}. Key values are never displayed.")
    picked = (((event or {}).get("selection") or {}).get("objects") or {}).get("claims") or []
    picked_id = str(picked[0]["claim_id"]) if picked else None
    if picked_id and picked_id != st.session_state.get("vm_seen"):
        st.session_state["vm_seen"] = picked_id
        if picked_id != cid:
            _select(picked_id)
            st.rerun()
    col = (((event or {}).get("selection") or {}).get("objects") or {}).get("columns") or []
    if col and col[0].get("cell") != st.session_state.get("vm_cell_seen"):
        st.session_state["vm_cell_seen"] = st.session_state["vm_cell"] = col[0]["cell"]
    with right:
        if sel_row is None:
            cell_id = st.session_state.get("vm_cell")
            if cell_id and L_COL_CLAIMS in (layers_on or []):
                size = cell_size(VIEWS[fly][2])
                cx, cy = (float(v) for v in cell_id.split(","))
                inside = view[((view.lon // size) * size + size / 2).round(3).eq(round(cx, 3))
                              & ((view.lat // size) * size + size / 2).round(3).eq(round(cy, 3))]
                if len(inside):
                    inside = inside.sort_values(["n_records", "claim_id"], ascending=[False, True])
                    labels = dict(zip(inside.claim_id, (_label(r) for r in inside.itertuples())))
                    st.markdown(f"<div class='vm-panel'><b>{len(inside):,} claims in the column you clicked</b>"
                                "<div class='vm-step'>Pick one to zoom in and open its evidence.</div></div>",
                                unsafe_allow_html=True)
                    st.selectbox("Claims in this column", [None] + list(labels), key=f"vm_cellpick_{cell_id}",
                                 format_func=lambda c: "Choose a claim..." if c is None else labels[c],
                                 on_change=lambda k=f"vm_cellpick_{cell_id}": _select(st.session_state.get(k)))
            _panel_overview(view, view.outcome.value_counts())
        else:
            same = located[(located.lat.round(3) == round(float(sel_row.lat), 3))
                           & (located.lon.round(3) == round(float(sel_row.lon), 3))] if pd.notna(sel_row.lat) \
                else located.iloc[0:0]
            _panel_claim(sel_row, rec, res, radius, d, same)
