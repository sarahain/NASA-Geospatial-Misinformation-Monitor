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
from folium.plugins import Fullscreen, SideBySideLayers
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


BACKGROUNDS = {  # cloud-free mosaics first; daily imagery is an optional layer on top
    "Cloud-free satellite (Esri World Imagery)": (maps.BASEMAPS["Satellite imagery (Esri)"][0],
                                                  maps.BASEMAPS["Satellite imagery (Esri)"][1], 19, True),
    "Cloud-free Sentinel-2 (EOX, 2016)": (
        "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg",
        "Sentinel-2 cloudless by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2016)", 15, True),
    "NASA Blue Marble (cloud-free)": (
        "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_NextGeneration/default/default/"
        "GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpeg", "NASA Blue Marble / GIBS", 8, True),
    "Dark map": (maps.BASEMAPS["Dark (Esri)"][0], maps.BASEMAPS["Dark (Esri)"][1], 16, False),
    "Light street map": ("OpenStreetMap", None, 19, False),
}
DAILY_MODES = ["Off", "One satellite", "Compare two (swipe)"]
GROUP_OF = {"Supported": "Proven", "Contradicted": "Disproven", "Inconclusive": "Not proven",
            "Insufficient evidence": "Not proven", "Not verifiable using integrated sources": "Not checkable"}
GROUP_STYLE = {"Proven": ("#22c55e", "Supported by NASA FIRMS or USGS measurements"),
               "Disproven": ("#ef4444", "Measurements show the opposite"),
               "Not proven": ("#facc15", "Data exists but does not settle it, or no usable data"),
               "Not checkable": ("#94a3b8", "No connected data source for this hazard")}


def _nearest_claim(claims, click):
    if not click or claims.empty:
        return None
    d = (claims.lat - click["lat"]) ** 2 + (claims.lon - click["lng"]) ** 2
    i = d.idxmin()
    return claims.loc[i] if d.loc[i] < 1e-6 else None


def _claim_card(r):
    group = GROUP_OF.get(r.verdict, "Not checkable")
    colour = GROUP_STYLE[group][0]
    lines = [f"<div style='border-left:4px solid {colour};padding:6px 10px;background:rgba(255,255,255,.03)'>"
             f"<div style='font-weight:700;color:{colour};font-size:1.05rem'>{ex._e(group)}: {ex._e(r.verdict)}</div>"
             f"<div>{ex._e(ex.CATEGORY_LABEL.get(r.category, r.category))} &middot; {ex._e(r.place, 60)}</div>"
             f"<div style='color:#94a3b8'>Posted {ex._e(str(r.published)[:10])} &middot; event "
             f"{ex._e(str(r.get('event_date') or '')[:10])}</div>"
             f"<div style='color:#94a3b8'>Checked against: "
             f"{ex._e(ex.SOURCE_LABEL.get(r.source, 'no integrated source'))}</div></div>"]
    facts = []
    if pd.notna(r.get("distance_km")):
        facts.append(f"Nearest evidence: **{float(r.distance_km):.1f} km** away")
    if pd.notna(r.get("temporal_difference_hours")):
        facts.append(f"Time gap: **{abs(float(r.temporal_difference_hours)):.0f} h**")
    st.markdown("".join(lines), unsafe_allow_html=True)
    if facts:
        st.markdown(" · ".join(facts))
    if r.get("explanation"):
        st.markdown(f"**Why:** {r.explanation}")
    lim = r.get("limitations")
    if isinstance(lim, list) and lim:
        st.caption("Limits: " + "; ".join(map(str, lim[:3])))


def satellite_page(d, records_path=None):
    st.markdown(ex.CSS, unsafe_allow_html=True)
    st.title("Satellite layer map")
    rec = ex.load_records(ex._mtime(records_path or ex.RECORDS), str(records_path) if records_path else None)
    if rec is None:
        ex._empty_state()
        return
    claims = ex.claims_frame(rec)
    if len(claims):
        claims["group"] = claims.verdict.map(GROUP_OF).fillna("Not checkable")
        claims["hazard"] = claims.category.map(lambda c: ex.CATEGORY_LABEL.get(c, c))
    fires = ex.fires_frame(d.get("detections"))

    f1, f2, f3 = st.columns([1.3, 1.3, 1])
    groups = [g for g in GROUP_STYLE if len(claims) and (claims.group == g).any()]
    show_groups = f1.multiselect("Show claims that are", groups, default=groups, key="ss_groups")
    hazards = sorted(claims.hazard.unique()) if len(claims) else []
    show_haz = f2.multiselect("Hazard type", hazards, default=hazards, key="ss_haz")
    region = f3.selectbox("Region", list(ex.VIEWS), index=1, key="ss_region")
    shown = claims[claims.group.isin(show_groups) & claims.hazard.isin(show_haz)] if len(claims) else claims

    labels = {_claim_label(r): r.claim_id for r in shown.sort_values("published", ascending=False).itertuples()}
    focus = st.selectbox("Zoom to a claim (the map flies there and shows imagery from its event date)",
                         ["Whole region"] + list(labels), key="ss_focus")
    picked = shown[shown.claim_id == labels[focus]].iloc[0] if focus in labels else None

    with st.expander("Background and daily satellite imagery", expanded=False):
        b1, b2, b3 = st.columns([1.4, 1.2, 1])
        bg = b1.selectbox("Background (cloud-free)", list(BACKGROUNDS), key="ss_bg")
        mode = b2.radio("Daily satellite imagery", DAILY_MODES, index=0, key="ss_mode", horizontal=True,
                        help="Daily images show that day's real view, including clouds. Cloud-free backgrounds "
                             "are composites from many days.")
        opacity = b3.slider("Daily imagery opacity", 0.2, 1.0, 0.8, 0.1, key="ss_op", disabled=mode == "Off")
        c1, c2, c3 = st.columns([1, 1, 1])
        default_day = pd.to_datetime(picked.get("event_date") or picked.published).date() if picked is not None \
            else date.today() - timedelta(days=1)
        day = c1.date_input("Imagery date", default_day, max_value=date.today(), key=f"ss_day_{focus}",
                            disabled=mode == "Off")
        left = c2.selectbox("Satellite" if mode != "Compare two (swipe)" else "Left satellite", list(IMAGERY),
                            index=0, key="ss_left", disabled=mode == "Off")
        right = c3.selectbox("Right satellite", list(IMAGERY), index=2, key="ss_right",
                             disabled=mode != "Compare two (swipe)")
        overlays = st.multiselect("Science overlays (drawn over the imagery)", list(OVERLAYS), default=[],
                                  key="ss_over")
        t1, t2 = st.columns(2)
        show_fires = t1.toggle("NASA FIRMS fire pixels", value=picked is not None, key=f"ss_fires_{focus}")
        show_gauges = t2.toggle("USGS river gauges", value=True, key="ss_gauges")
        st.caption("Too cloudy? Try the day before or after, or another satellite: Terra passes about 10:30 and "
                   "Aqua about 13:30 local time, and the VIIRS satellites about 13:30.")

    if picked is not None:
        center, zoom = (float(picked.lat), float(picked.lon)), 10
    else:
        lat, lon, z = ex.VIEWS[region]
        center, zoom = (lat, lon), int(round(z)) + 1
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True, prefer_canvas=True)
    url, attr, maxz, imagery = BACKGROUNDS[bg]
    folium.TileLayer(tiles=url, attr=attr or "OpenStreetMap contributors", name=bg, control=False,
                     max_native_zoom=maxz, max_zoom=19).add_to(m)
    if mode == "One satellite":
        gibs_layer(IMAGERY[left], day, f"{left}, {day}", overlay=True, opacity=opacity).add_to(m)
    elif mode == "Compare two (swipe)":
        lt = gibs_layer(IMAGERY[left], day, f"Left: {left}", overlay=True, opacity=opacity)
        rt = gibs_layer(IMAGERY[right], day, f"Right: {right}", overlay=True, opacity=opacity)
        lt.add_to(m)
        rt.add_to(m)
        SideBySideLayers(layer_left=lt, layer_right=rt).add_to(m)
    for name in overlays:
        spec = OVERLAYS[name]
        gibs_layer(spec, day, name, overlay=True, opacity=spec[4]).add_to(m)
    lab = maps.LABELS if imagery or bg.startswith("Light") else maps.LABELS_DARK
    folium.TileLayer(tiles=lab[0], attr=lab[1], name="Place names and borders", overlay=True, control=True,
                     opacity=1.0).add_to(m)

    fire_counts = {}
    if show_fires and len(fires):
        f = fires if picked is None else fires[fires.post_id.astype(str) == str(picked.claim_id)]
        for code, (label, colour) in FIRE_SATS.items():
            sub = f[f.satellite.astype(str) == code]
            if sub.empty:
                continue
            fire_counts[label] = (len(sub), colour)
            fg = folium.FeatureGroup(name=f"Fire pixels: {label} ({len(sub):,})")
            for r in sub.head(MAX_PIXELS).itertuples():
                folium.CircleMarker([r.latitude, r.longitude], radius=4, color="#1a1a1a", weight=1, fill=True,
                                    fill_color=colour,
                                            fill_opacity=0.95 if r.matched else 0.5,
                                            tooltip=f"🔥 {label} · {r.acq_date} {str(r.acq_time).zfill(4)} UTC · "
                                                    f"{'used as evidence' if r.matched else 'outside the 25 km / 48 h window'}"
                                            ).add_to(fg)
            fg.add_to(m)

    gauges = pd.DataFrame()
    if show_gauges and len(shown):
        coords = ex.station_coords(tuple(shown.station_id.dropna().unique()))
        gauges = ex.gauges_frame(shown, coords)
        if len(gauges):
            fg = folium.FeatureGroup(name=f"USGS river gauges ({len(gauges)})")
            for r in gauges.itertuples():
                folium.Marker([r.lat, r.lon], tooltip=f"USGS gauge {r.station_id} · {r.name}",
                              icon=folium.DivIcon(icon_size=(18, 18), icon_anchor=(9, 9), html=(
                                  "<div style='font-size:18px;line-height:18px;color:#0ea5e9;"
                                  "text-shadow:0 0 2px #fff,0 0 2px #fff'>&#9650;</div>"))).add_to(fg)
            fg.add_to(m)

    for g in show_groups:
        sub = shown[shown.group == g]
        if sub.empty:
            continue
        colour = GROUP_STYLE[g][0]
        fg = folium.FeatureGroup(name=f"{g} ({len(sub):,})")
        for r in sub.itertuples():
            big = picked is not None and r.claim_id == picked.claim_id
            folium.CircleMarker([r.lat, r.lon], radius=12 if big else 8, color="#ffffff", weight=3 if big else 2,
                                fill=True, fill_color=colour, fill_opacity=1,
                                tooltip=f"{g}: {r.verdict} · {ex.CATEGORY_LABEL.get(r.category, r.category)} · "
                                        f"{str(r.place)[:40]} · {str(r.published)[:10]} (click for details)").add_to(fg)
        fg.add_to(m)
    if picked is not None:
        folium.Circle([float(picked.lat), float(picked.lon)], radius=25000, color="#ffffff", weight=2, fill=False,
                      dash_array="8", tooltip="25 km evidence search radius").add_to(m)

    Fullscreen().add_to(m)
    folium.LayerControl(collapsed=True, position="topright").add_to(m)

    left_col, right_col = st.columns([3.2, 1])
    with left_col:
        out = st_folium(m, height=680, use_container_width=True, returned_objects=["last_object_clicked"],
                        key="ss_map")
    with right_col:
        st.markdown("**Legend**")
        rows = [f"<div style='margin:3px 0'><span style='display:inline-block;width:13px;height:13px;"
                f"border-radius:50%;background:{GROUP_STYLE[g][0]};border:2px solid #fff;margin-right:6px;"
                f"vertical-align:-2px'></span><b>{g}</b> ({int((shown.group == g).sum()):,})"
                f"<div style='color:#94a3b8;font-size:.8rem;margin-left:21px'>{GROUP_STYLE[g][1]}</div></div>"
                for g in show_groups]
        if len(gauges):
            rows.append("<div style='margin:3px 0'><span style='color:#0ea5e9;font-size:15px;margin-right:6px'>"
                        f"&#9650;</span><b>USGS river gauge</b> ({len(gauges)})</div>")
        for label, (n, colour) in fire_counts.items():
            rows.append(f"<div style='margin:3px 0'><span style='color:{colour};font-size:15px;margin-right:6px'>"
                        f"&#9679;</span>Fire pixel, {label} ({n:,})</div>")
        st.markdown("".join(rows), unsafe_allow_html=True)
        st.divider()
        sel = _nearest_claim(shown, (out or {}).get("last_object_clicked")) if len(shown) else None
        sel = sel if sel is not None else picked
        if sel is not None:
            st.markdown("**Selected claim**")
            _claim_card(sel)
        else:
            st.info("Click a dot on the map, or pick a claim above, to see why it got its verdict.")
    st.caption(f"Background: {bg}. Daily imagery: {mode.lower()}"
               + (f" ({left}{' vs ' + right if mode.startswith('Compare') else ''}, {day})" if mode != "Off" else "")
               + ". Use the layer button at the top right of the map to hide or show individual layers.")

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
