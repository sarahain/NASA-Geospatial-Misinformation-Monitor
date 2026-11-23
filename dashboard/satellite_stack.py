"""Layered satellite map: NASA GIBS imagery from several satellites stacked
under the claims, FIRMS fire pixels split by satellite, USGS evidence gauges,
and a left/right swipe to compare two satellite images of the same day.

Imagery comes from NASA GIBS WMTS (no key). Layer names, formats and zoom
levels were taken from the live GIBS GetCapabilities document.
"""
from datetime import date, timedelta

import folium
import pandas as pd
import streamlit as st
from folium.plugins import Fullscreen, MousePosition, SideBySideLayers
from streamlit_folium import st_folium

from dashboard import explorer as ex
from dashboard import maps

GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/{layer}/default/{time}/GoogleMapsCompatible_Level{lvl}/{{z}}/{{y}}/{{x}}.{ext}"
# label: (GIBS layer id, native zoom level, extension, satellite / agency, time kind)
IMAGERY = {
    "MODIS Terra true colour (NASA)": ("MODIS_Terra_CorrectedReflectance_TrueColor", 9, "jpg", "daily"),
    "MODIS Aqua true colour (NASA)": ("MODIS_Aqua_CorrectedReflectance_TrueColor", 9, "jpg", "daily"),
    "VIIRS NOAA-20 true colour (NASA/NOAA)": ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", 9, "jpg", "daily"),
    "VIIRS NOAA-21 true colour (NASA/NOAA)": ("VIIRS_NOAA21_CorrectedReflectance_TrueColor", 9, "jpg", "daily"),
    "VIIRS Suomi NPP true colour (NASA/NOAA)": ("VIIRS_SNPP_CorrectedReflectance_TrueColor", 9, "jpg", "daily"),
}
OVERLAYS = {
    "Flood water, MODIS 2-day (NASA)": ("MODIS_Combined_Flood_2-Day", 9, "png", "daily", 0.6),
    "Flood water, VIIRS 2-day (NASA)": ("VIIRS_Combined_Flood_2-Day", 9, "png", "daily", 0.6),
    "Rainfall rate, GPM IMERG (NASA)": ("IMERG_Precipitation_Rate", 6, "png", "daily", 0.6),
    "Aerosol / smoke, MODIS Terra AOD (NASA)": ("MODIS_Terra_Aerosol_Optical_Depth_3km", 6, "png", "daily", 0.6),
    "Fire temperature, GOES-East latest (NOAA)": ("GOES-East_ABI_FireTemp", 7, "png", "latest", 0.8),
    "NO2 pollution, TEMPO latest (NASA)": ("TEMPO_L3_NO2_Vertical_Column_Troposphere", 7, "png", "latest", 0.6),
}
FIRE_SATS = {"N20": ("VIIRS NOAA-20", "#ff3d00"), "N21": ("VIIRS NOAA-21", "#ff6d00"), "N": ("VIIRS Suomi NPP", "#ff9100"),
             "Terra": ("MODIS Terra", "#ffd600"), "Aqua": ("MODIS Aqua", "#ffea00")}
PROOF = [  # (group label, verdicts, colour)
    ("Proven: Supported by NASA / USGS data", ["Supported"], "#2ecc71"),
    ("Disproven: Contradicted by measurements", ["Contradicted"], "#ff4d4f"),
    ("Not proven: Inconclusive", ["Inconclusive"], "#f5c542"),
    ("Not proven: Insufficient evidence", ["Insufficient evidence"], "#8fa3b8"),
]
MAX_PIXELS = 6000


def gibs_layer(spec, day, name, overlay, opacity=1.0, show=True):
    layer, lvl, ext, kind = spec[:4]
    t = "default" if kind == "latest" else day.isoformat()
    return folium.TileLayer(tiles=GIBS.format(layer=layer, time=t, lvl=lvl, ext=ext), attr="NASA GIBS / EOSDIS",
                            name=name, overlay=overlay, control=True, opacity=opacity, show=show,
                            max_native_zoom=lvl, max_zoom=18)


def _popup(r):
    return (f"<b style='color:{ex.VERDICT_HEX.get(r.verdict, '#333')}'>{ex._e(r.verdict)}</b><br>"
            f"{ex._e(ex.CATEGORY_LABEL.get(r.category, r.category))} &middot; {ex._e(r.place, 60)}<br>"
            f"<span style='color:#666'>{ex._e(str(r.published)[:10])} &middot; "
            f"{ex._e(ex.SOURCE_LABEL.get(r.source, 'no integrated source'))}</span><br>"
            f"<div style='max-width:280px'>{ex._e(r.get('explanation'), 260)}</div>")


def _claim_label(r):
    return f"{r.verdict} · {ex.CATEGORY_LABEL.get(r.category, r.category)} · {r.place or '?'} · {str(r.published)[:10]}"


def proof_table(rec):
    cat = rec["category"].fillna("none").map(lambda c: ex.CATEGORY_LABEL.get(c, c))
    v = rec["verdict"].map({"Supported": "Proven", "Contradicted": "Disproven", "Inconclusive": "Not proven",
                            "Insufficient evidence": "Not proven"}).fillna("Not checkable yet")
    t = pd.crosstab(cat, v)
    for c in ("Proven", "Disproven", "Not proven", "Not checkable yet"):
        if c not in t:
            t[c] = 0
    t = t[["Proven", "Disproven", "Not proven", "Not checkable yet"]]
    t["Total"] = t.sum(axis=1)
    return t.sort_values("Total", ascending=False)


def satellite_page(d, records_path=None):
    st.markdown(ex.CSS, unsafe_allow_html=True)
    st.title("Satellite layer map")
    rec = ex.load_records(ex._mtime(records_path or ex.RECORDS), str(records_path) if records_path else None)
    if rec is None:
        ex._empty_state()
        return
    claims = ex.claims_frame(rec)
    fires = ex.fires_frame(d.get("detections"))

    c1, c2, c3 = st.columns([2.2, 1, 1])
    focus_opts = ["Whole map"] + [_claim_label(r) for r in claims.sort_values("published", ascending=False)
                                  .itertuples()] if len(claims) else ["Whole map"]
    focus = c1.selectbox("Zoom to a claim (sets the imagery date to its event date)", focus_opts, key="ss_focus")
    picked = None
    if focus != "Whole map":
        picked = claims.iloc[[_claim_label(r) for r in claims.itertuples()].index(focus)]
    default_day = pd.to_datetime(picked.get("event_date") or picked.published).date() if picked is not None \
        else date.today() - timedelta(days=1)
    day = c2.date_input("Imagery date", default_day, max_value=date.today(), key=f"ss_day_{focus}")
    region = c3.selectbox("Region", list(ex.VIEWS), index=1, key="ss_region", disabled=picked is not None)
    c4, c5, c6 = st.columns([1, 1, 2])
    left = c4.selectbox("Swipe: left satellite", list(IMAGERY), index=0, key="ss_left")
    right = c5.selectbox("Swipe: right satellite", list(IMAGERY), index=2, key="ss_right")
    overlays = c6.multiselect("Science overlays", list(OVERLAYS), default=[],
                              key="ss_over")

    if picked is not None:
        center, zoom = (float(picked.lat), float(picked.lon)), 9
    else:
        lat, lon, z = ex.VIEWS[region]
        center, zoom = (lat, lon), int(round(z)) + 1
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=maps.BASEMAPS["Dark (Esri)"][0], attr=maps.BASEMAPS["Dark (Esri)"][1], name="Dark basemap",
                     control=False).add_to(m)
    lt = gibs_layer(IMAGERY[left], day, f"Left: {left}", overlay=True)
    rt = gibs_layer(IMAGERY[right], day, f"Right: {right}", overlay=True)
    lt.add_to(m)
    rt.add_to(m)
    SideBySideLayers(layer_left=lt, layer_right=rt).add_to(m)
    for name in overlays:
        spec = OVERLAYS[name]
        gibs_layer(spec, day, name, overlay=True, opacity=spec[4]).add_to(m)
    folium.TileLayer(tiles=maps.LABELS_DARK[0], attr=maps.LABELS_DARK[1], name="Place names", overlay=True,
                     control=True, opacity=0.9).add_to(m)

    if len(fires):
        f = fires.copy()
        f["acq"] = pd.to_datetime(f["acq_date"], errors="coerce").dt.date
        if picked is not None:
            f = f[f.post_id.astype(str) == str(picked.claim_id)]
        for code, (label, colour) in FIRE_SATS.items():
            sub = f[f.satellite.astype(str) == code]
            if sub.empty:
                continue
            fg = folium.FeatureGroup(name=f"FIRMS fire pixels: {label} ({len(sub):,})", show=True)
            for r in sub.head(MAX_PIXELS).itertuples():
                folium.CircleMarker([r.latitude, r.longitude], radius=3, color=colour, weight=0, fill=True,
                                    fill_opacity=0.9 if r.matched else 0.45,
                                    tooltip=f"{label} · {r.acq_date} {str(r.acq_time).zfill(4)} UTC · FRP {r.frp} MW"
                                            f" · {'matched' if r.matched else 'outside window'}").add_to(fg)
            fg.add_to(m)

    coords = ex.station_coords(tuple(claims.station_id.dropna().unique())) if len(claims) else {}
    gauges = ex.gauges_frame(claims, coords)
    if len(gauges):
        fg = folium.FeatureGroup(name=f"USGS gauges used as evidence ({len(gauges)})")
        for r in gauges.itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=6, color="#0b2a3a", weight=1.5, fill=True, fill_color="#29b6f6",
                                fill_opacity=0.95, tooltip=f"USGS {r.station_id} · {r.name} · {r.claims} claim(s)").add_to(fg)
        fg.add_to(m)

    for label, verdicts, colour in PROOF:
        sub = claims[claims.verdict.isin(verdicts)] if len(claims) else claims
        if sub.empty:
            continue
        fg = folium.FeatureGroup(name=f"<span style='color:{colour}'>&#9679;</span> {label} ({len(sub):,})")
        for r in sub.itertuples():
            big = picked is not None and str(r.claim_id) == str(picked.claim_id)
            folium.CircleMarker([r.lat, r.lon], radius=11 if big else 6, color="#ffffff" if big else "#0b0f14",
                                weight=2 if big else 1, fill=True, fill_color=colour, fill_opacity=0.95,
                                popup=folium.Popup(_popup(pd.Series(r._asdict())), max_width=320)).add_to(fg)
        fg.add_to(m)
    if picked is not None:
        folium.Circle([float(picked.lat), float(picked.lon)], radius=25000, color="#7fb3ff", weight=1, fill=False,
                      dash_array="6", tooltip="25 km evidence search radius").add_to(m)

    Fullscreen().add_to(m)
    MousePosition(position="bottomleft", prefix="lat / lon").add_to(m)
    folium.LayerControl(collapsed=False, position="topright").add_to(m)
    st_folium(m, height=720, use_container_width=True, returned_objects=[], key="ss_map")
    st.caption(f"Drag the slider in the middle of the map to compare **{left}** (left) with **{right}** (right) on "
               f"{day}. Layers stack from bottom to top: basemap, satellite imagery, science overlays, place names, "
               "FIRMS fire pixels, USGS gauges, claims. Untick any layer in the panel on the right. Imagery for a day "
               "can be blank where clouds, night or satellite gaps cover the area.")

    st.subheader("What is proven and what is not")
    st.dataframe(proof_table(rec), width="stretch")
    st.caption("Proven = Supported by NASA FIRMS or USGS measurements. Not proven = data exists but does not settle the "
               "claim (Inconclusive) or no usable observation (Insufficient evidence). Not checkable yet = no connected "
               "data source for that hazard type or not an asserted claim. Missing data is never counted as disproof.")
    if len(fires):
        per = fires.assign(sat=fires.satellite.astype(str).map(lambda s: FIRE_SATS.get(s, (s,))[0])) \
            .groupby("sat").agg(pixels=("matched", "size"), matched=("matched", "sum"),
                                claims=("post_id", "nunique")).sort_values("pixels", ascending=False)
        st.markdown("**FIRMS fire pixels by satellite** (pixels stored for the checked wildfire claims)")
        st.dataframe(per, width="stretch")
