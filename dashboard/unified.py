"""Weeks 5-6 dashboard pages: unified environmental map, USGS water
monitoring, scientific verification results and system / API health.

Every number shown is computed from files on disk or live API responses;
nothing is hard-coded. Data that is older than its source's update cadence is
labelled stale, never "live".
"""
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

from dashboard import maps
from dashboard.data import PROCESSED, ROOT, detections_frame, short

import claim_pipeline as cp  # noqa: E402  (src/ on sys.path via dashboard.data)
import ingest_jobs as ij  # noqa: E402
import usgs_water as uw  # noqa: E402

LIVE = ROOT / "data" / "live"
PLOT_TEMPLATE = "plotly_dark"
VERDICT5_COLORS = {"Supported": "#43a047", "Contradicted": "#e53935", "Inconclusive": "#fbc02d",
                   "Insufficient evidence": "#78909c", "Not verifiable using integrated sources": "#455a64"}
PARAM_COLORS = {"00060": "#29b6f6", "00065": "#26a69a", "00045": "#7e57c2"}
STALE_AFTER = {"usgs-continuous": timedelta(hours=2), "usgs-daily": timedelta(days=2),
               "firms": timedelta(hours=12), "usgs-stations": timedelta(days=14)}
LAYERS = ["Claims (verification result)", "Claim heatmap", "NASA FIRMS / VIIRS / MODIS detections",
          "USGS stations (latest streamflow)", "USGS stations (latest gage height)", "USGS precipitation gauges",
          "GLOBE Observer observations"]


def _mtime(p):
    p = Path(p)
    return p.stat().st_mtime if p.exists() else 0


# ------------------------------------------------------------------ loaders
@st.cache_data(show_spinner=False)
def load_claim_records(mtime):
    path = PROCESSED / "claim_verification.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows) if rows else None


@st.cache_data(show_spinner=False)
def load_reviews(mtime):
    path = PROCESSED / "manual_reviews.csv"
    return pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(
        columns=["claim_id", "reviewer_verdict", "reviewer_note", "reviewed_at"])


@st.cache_data(show_spinner=False)
def load_live_csv(name, mtime):
    path = LIVE / name
    return pd.read_csv(path, dtype={"monitoring_location_id": str, "parameter_code": str}) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_stations(mtime):
    path = LIVE / "usgs_stations.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data(show_spinner=False)
def load_evidence_links(mtime):
    path = PROCESSED / "week7_evidence_links.jsonl"
    if not path.exists():
        return {}
    return {str(r["claim_id"]): r for r in
            (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def unified_claims(d):
    """One claims table across the FIRMS verification CSV and the Weeks 5-6
    pipeline output (pipeline records win when both exist)."""
    frames = []
    ver = d.get("verification")
    if ver is not None and len(ver):
        v = ver.copy()
        frames.append(pd.DataFrame({
            "claim_id": v["post_id"].astype(str), "text": v["text"], "platform": "X",
            "published_at": v["created_at"].astype(str), "category": v["llm_hazard_type"].fillna("other"),
            "location_text": v.get("llm_location"), "latitude": pd.to_numeric(v["latitude"], errors="coerce"),
            "longitude": pd.to_numeric(v["longitude"], errors="coerce"),
            "location_confidence": pd.to_numeric(v.get("location_confidence"), errors="coerce"),
            "verdict": v["verdict"].map(cp.FIRMS_TO_VERDICT).fillna("Inconclusive"),
            "explanation": v["explanation"], "scientific_sources": v.get("evidence_source"),
            "distance_km": pd.to_numeric(v.get("nearest_detection_km"), errors="coerce"),
            "temporal_difference_hours": pd.to_numeric(v.get("nearest_detection_hours"), errors="coerce"),
            "pipeline": "satellite_verification (Week 6)"}))
    rec = load_claim_records(_mtime(PROCESSED / "claim_verification.jsonl"))
    if rec is not None:
        r = rec.copy()
        r["text"] = r["original_claim"]
        r["pipeline"] = r["model_version"]
        for c in ("latitude", "longitude", "location_confidence", "distance_km", "temporal_difference_hours"):
            r[c] = pd.to_numeric(r[c], errors="coerce")
        frames.append(r[[c for c in frames[0].columns if c in r.columns] + ["evidence", "limitations",
                                                                             "claim_relevance"]]
                      if frames else r)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True).drop_duplicates("claim_id", keep="last")
    out["published"] = pd.to_datetime(out["published_at"], errors="coerce", utc=True)
    out["claim_id"] = out["claim_id"].astype(str)
    # Week 7 evidence links add combined verdict, event date, place ambiguity
    links = load_evidence_links(_mtime(PROCESSED / "week7_evidence_links.jsonl"))
    for col in ("verdict_combined", "event_date", "ambiguity_status", "display_name",
                "distinct_source_families", "single_source_dependence"):
        out[col] = out["claim_id"].map(lambda cid: (links.get(cid) or {}).get(col))
    return out


def latest_usgs(bbox=None):
    obs = load_live_csv("usgs_continuous.csv", _mtime(LIVE / "usgs_continuous.csv"))
    if obs is None or obs.empty:
        return None
    obs = obs.sort_values("time").drop_duplicates("time_series_id", keep="last")
    st_meta = load_stations(_mtime(LIVE / "usgs_stations.json"))
    obs["latitude"] = obs["monitoring_location_id"].map(lambda s: (st_meta.get(s) or {}).get("latitude"))
    obs["longitude"] = obs["monitoring_location_id"].map(lambda s: (st_meta.get(s) or {}).get("longitude"))
    obs["station_name"] = obs["monitoring_location_id"].map(
        lambda s: (st_meta.get(s) or {}).get("monitoring_location_name") or s)
    obs = obs.dropna(subset=["latitude", "longitude"])
    if bbox:
        w, s, e, n = bbox
        obs = obs[obs.longitude.between(w, e) & obs.latitude.between(s, n)]
    return obs


def source_status():
    status = ij.read_status(LIVE / "ingestion_status.json")
    now = datetime.now(timezone.utc)
    rows = []
    for job, e in sorted(status.items()):
        kind = job.split(":")[0]
        last_ok = e.get("last_success")
        age = (now - datetime.fromisoformat(last_ok)) if last_ok else None
        stale = age is None or age > STALE_AFTER.get(kind, timedelta(hours=6))
        rows.append({"job": job, "status": e.get("status"), "freshness": "no successful run" if age is None else (
            "stale" if stale else "current"), "last_success": last_ok, "last_attempt": e.get("last_attempt"),
            "last_observation": e.get("last_observation"), "new": e.get("records_new"),
            "total": e.get("records_total"), "consecutive_failures": e.get("consecutive_failures"),
            "error": e.get("error")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- map
def _claim_popup_html(r, verdict, col, place, when):
    """Compact, readable claim card for map popups."""
    import html as _html
    esc = _html.escape
    verdict_short = str(verdict).split(" (")[0]
    expl = esc(short(str(r.get("explanation") or ""), 220))
    text = esc(short(str(r.get("text") or ""), 160))
    amb = " ⚠ ambiguous place" if r.get("ambiguity_status") == "ambiguous" else ""
    return (f"<div style='font-family:system-ui,sans-serif;font-size:12px;line-height:1.45'>"
            f"<span style='display:inline-block;background:{col};color:#fff;padding:1px 8px;"
            f"border-radius:10px;font-weight:600'>{esc(verdict_short)}</span>"
            f" <b>{esc(str(r.category))}</b>{amb}<br>"
            f"<span style='color:#555'>{esc(place)} · {esc(when)}</span><br>"
            f"<i style='color:#333'>&ldquo;{text}&rdquo;</i><br>"
            f"<span style='color:#555'>{expl}</span><br>"
            f"<span style='color:#888;font-size:11px'>Click the map near this marker for full details below.</span>"
            f"</div>")


def _station_popup(r):
    return (f"<b>{r['station_name']}</b><br>{r['monitoring_location_id']}<br>{r['parameter_name']}: "
            f"<b>{r['value']} {r['unit_of_measure']}</b><br>{r['time']} UTC ({r.get('approval_status') or ''})<br>"
            f"<a href='https://waterdata.usgs.gov/monitoring-location/{str(r['monitoring_location_id'])[5:]}/' "
            f"target='_blank'>USGS station page</a><br><i>Click the marker, then see the panel below for charts.</i>")


def _legend(m, layers):
    rows = "<div style='font-weight:600'>Claim verification</div>" + "".join(
        f"<div><span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:{c};"
        f"margin-right:6px'></span>{k}</div>" for k, c in VERDICT5_COLORS.items())
    rows += ("<div style='font-weight:600;margin-top:4px'>Observations</div>"
             "<div><span style='display:inline-block;width:10px;height:10px;background:#ff5252;margin-right:6px'></span>"
             "NASA FIRMS fire pixel (VIIRS red, MODIS orange)</div>"
             "<div><span style='display:inline-block;width:10px;height:10px;transform:rotate(45deg);background:#29b6f6;"
             "margin-right:6px'></span>USGS streamflow (size ~ log flow)</div>"
             "<div><span style='display:inline-block;width:10px;height:10px;transform:rotate(45deg);background:#26a69a;"
             "margin-right:6px'></span>USGS gage height</div>")
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(20,20,24,.9);color:#eee;"
        f"padding:8px 10px;border:1px solid #444;border-radius:6px;font-size:12px;line-height:1.5'>{rows}</div>"))


def _bbox_from_inputs(region, place, coords, radius):
    if coords.strip():
        try:
            lat, lon = (float(x) for x in coords.split(","))
            return uw.bbox_around(lat, lon, radius), (lat, lon), f"{lat:.4f}, {lon:.4f} (+/- {radius} km)"
        except ValueError:
            st.warning("Coordinates must be 'lat, lon'.")
    if place.strip():
        import geocode
        g = geocode.geocode(place.strip())
        if g:
            return uw.bbox_around(g["latitude"], g["longitude"], radius), (g["latitude"], g["longitude"]), \
                g.get("display_name", place)
        st.warning(f"Could not geocode '{place}'. Showing the region instead.")
    b = ij.REGIONS[region]
    return b, ((b[1] + b[3]) / 2, (b[0] + b[2]) / 2), region


def _filter_bbox(df, bbox):
    if df is None or df.empty:
        return df
    w, s, e, n = bbox
    return df[df.longitude.between(w, e) & df.latitude.between(s, n)]


def to_geojson(claims, fires, stations):
    feats = []
    for kind, df, props in (("claim", claims, ["claim_id", "category", "verdict", "published_at", "location_text",
                                                "location_confidence", "scientific_sources"]),
                            ("nasa_firms_detection", fires, ["sensor", "product", "acq_date", "acq_time", "frp",
                                                             "confidence", "satellite"]),
                            ("usgs_observation", stations, ["monitoring_location_id", "station_name", "parameter_code",
                                                            "parameter_name", "value", "unit_of_measure", "time",
                                                            "approval_status"])):
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(r.longitude), float(r.latitude)]},
                          "properties": {"layer": kind, **{p: (None if pd.isna(r.get(p)) else str(r.get(p)))
                                                           for p in props if p in r}}})
    return json.dumps({"type": "FeatureCollection", "features": feats})


def unified_map(d):
    st.title("Unified environmental map")
    st.caption("Social-media claims, NASA satellite fire detections and USGS water observations on one map. "
               "Only data inside the selected area is sent to the browser.")
    claims = unified_claims(d)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 0.8])
        region = c1.selectbox("Region", list(ij.REGIONS), index=0)
        place = c2.text_input("Search a place", placeholder="e.g. Bound Brook, NJ")
        coords = c3.text_input("...or coordinates", placeholder="40.56, -74.53")
        radius = c4.number_input("Radius km", 5, 500, 50, step=5)
        layers = st.multiselect("Layers", LAYERS, default=LAYERS[:1] + LAYERS[2:4])
        c5, c6, c7, c8 = st.columns(4)
        today = date.today()
        dr = c5.date_input("Claim / detection dates", value=(date(2015, 1, 1), today), max_value=today)
        cats = sorted(claims["category"].dropna().unique()) if claims is not None else []
        cat_sel = c6.multiselect("Event type", cats, default=cats)
        verdict_sel = c7.multiselect("Verification status", list(VERDICT5_COLORS), default=list(VERDICT5_COLORS))
        min_conf = c8.slider("Min. location confidence", 0.0, 1.0, 0.0, 0.05)
        c9, c10 = st.columns(2)
        cluster = c9.toggle("Cluster claim markers", value=True)
        basemap = c10.selectbox("Basemap", list(maps.BASEMAPS), index=0)

    bbox, center, label = _bbox_from_inputs(region, place, coords, radius)
    start, end = (dr if isinstance(dr, tuple) and len(dr) == 2 else (date(2015, 1, 1), today))

    vis_claims = None
    if claims is not None:
        c = claims.dropna(subset=["latitude", "longitude"])
        c = c[c.category.isin(cat_sel) & c.verdict.isin(verdict_sel)]
        c = c[c.location_confidence.fillna(1.0) >= min_conf]
        c = c[c.published.isna() | c.published.dt.date.between(start, end)]
        vis_claims = _filter_bbox(c, bbox)

    fires = detections_frame(d.get("detections") or {})
    live_f = load_live_csv("firms_detections.csv", _mtime(LIVE / "firms_detections.csv"))
    if live_f is not None and not live_f.empty:
        live_f = live_f.assign(sensor=live_f["instrument"].fillna("VIIRS"))
        fires = pd.concat([fires, live_f], ignore_index=True)
    for col in ("latitude", "longitude"):
        fires[col] = pd.to_numeric(fires[col], errors="coerce")
    fires = fires.dropna(subset=["latitude", "longitude"])
    fires = fires[pd.to_datetime(fires["acq_date"], errors="coerce").dt.date.between(start, end)] if len(fires) else fires
    vis_fires = _filter_bbox(fires, bbox)
    usgs = latest_usgs(bbox)

    zoom = 9 if (place.strip() or coords.strip()) else 7
    m = maps.base_map(center=center, zoom=zoom, basemap=basemap, prefer_canvas=False)
    w, so, e, n = bbox
    folium.PolyLine([(so, w), (so, e), (n, e), (n, w), (so, w)], color="#90caf9", weight=1, opacity=0.7,
                    tooltip=label).add_to(m)
    if "Claims (verification result)" in layers and vis_claims is not None and len(vis_claims):
        g = MarkerCluster(name="Claims", disableClusteringAtZoom=10) if cluster else folium.FeatureGroup(name="Claims")
        for _, r in vis_claims.iterrows():
            verdict = r.get("verdict_combined") or r.verdict
            col = VERDICT5_COLORS.get(str(verdict).split(" (")[0], "#607d8b")
            place = r.get("display_name") or r.get("location_text") or "unknown place"
            when = str(r.get("event_date") or str(r.published_at)[:10])
            popup = _claim_popup_html(r, verdict, col, place, when)
            folium.CircleMarker((r.latitude, r.longitude), radius=8, color=col, fill=True, fill_opacity=0.9,
                                weight=2,
                                tooltip=f"{verdict} - {r.category} - {short(place, 40)}",
                                popup=folium.Popup(popup, max_width=340)).add_to(g)
        g.add_to(m)
    if "Claim heatmap" in layers and vis_claims is not None and len(vis_claims):
        HeatMap(vis_claims[["latitude", "longitude"]].values.tolist(), name="Claim density", radius=18).add_to(m)
    if "NASA FIRMS / VIIRS / MODIS detections" in layers and len(vis_fires):
        g = folium.FeatureGroup(name="NASA FIRMS detections")
        for _, r in vis_fires.head(5000).iterrows():
            folium.CircleMarker((r.latitude, r.longitude), radius=3, color=maps.SENSOR_COLORS.get(r.get("sensor"), "#ff5252"),
                                fill=True, fill_opacity=0.8, weight=0.5,
                                tooltip=f"{r.get('sensor')} {r.get('acq_date')} {str(r.get('acq_time')).zfill(4)} UTC, "
                                        f"FRP {r.get('frp')} MW").add_to(g)
        g.add_to(m)
    shown_usgs = []
    for lname, code in (("USGS stations (latest streamflow)", "00060"), ("USGS stations (latest gage height)", "00065"),
                        ("USGS precipitation gauges", "00045")):
        if lname in layers and usgs is not None:
            sub = usgs[usgs.parameter_code == code]
            shown_usgs.append(sub)
            g = folium.FeatureGroup(name=lname)
            for _, r in sub.iterrows():
                size = 5
                if code == "00060" and pd.notna(r.value) and r.value > 0:
                    import math
                    size = min(14, 3 + math.log10(r.value + 1) * 2)
                px_ = int(size * 2)
                # Diamond DivIcon (RegularPolygonMarker needs an external plugin that no longer loads).
                folium.Marker((r.latitude, r.longitude), tooltip=f"{r.station_name}: {r.value} {r.unit_of_measure}",
                              popup=folium.Popup(_station_popup(r), max_width=300),
                              icon=folium.DivIcon(icon_size=(px_, px_), icon_anchor=(px_ // 2, px_ // 2), html=(
                                  f"<div style='width:{px_}px;height:{px_}px;transform:rotate(45deg);"
                                  f"background:{PARAM_COLORS[code]};opacity:.85;border:1px solid #0b1e2d'></div>"))
                              ).add_to(g)
            g.add_to(m)
    _legend(m, layers)
    maps.finish(m)
    out = st_folium(m, height=600, use_container_width=True, returned_objects=["last_object_clicked"], key="unified")

    vis_usgs = pd.concat(shown_usgs) if shown_usgs else None
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Claims in view", 0 if vis_claims is None else len(vis_claims))
    k2.metric("NASA fire detections in view", len(vis_fires))
    k3.metric("USGS observations in view", 0 if vis_usgs is None else len(vis_usgs))
    sst = source_status()
    last_ok = sst["last_success"].dropna().max() if len(sst) else None
    k4.metric("Last successful refresh (UTC)", str(last_ok)[:16].replace("T", " ") if last_ok else "never")
    if "GLOBE Observer observations" in layers:
        st.info("GLOBE Observer is not yet ingested in this repository (no GLOBE API connector exists); the layer "
                "is listed so the gap is visible rather than silently absent.")
    if usgs is None and any(lname.startswith("USGS") for lname in layers):
        st.info("No USGS observations stored yet. Use **USGS water monitoring -> Refresh** or run "
                "`python src/ingest_jobs.py usgs-continuous --region \"New Jersey\"`.")

    clicked = (out or {}).get("last_object_clicked")
    if clicked:
        _detail_panel(clicked, vis_claims, vis_usgs)

    e1, e2 = st.columns(2)
    exp_claims = vis_claims.drop(columns=["text", "evidence", "limitations"], errors="ignore") \
        if vis_claims is not None else pd.DataFrame()
    e1.download_button("Export visible features (GeoJSON)", to_geojson(exp_claims, vis_fires, vis_usgs),
                       "unified_map.geojson", "application/geo+json")
    e2.download_button("Export visible claims (CSV, no post text)", exp_claims.to_csv(index=False),
                       "unified_claims.csv", "text/csv")
    with st.expander("Sources and attribution"):
        st.markdown("- **NASA FIRMS** VIIRS (375 m) and MODIS (1 km) active-fire / thermal-anomaly detections - "
                    "NASA LANCE/EOSDIS.\n- **USGS Water Data OGC API v1** (api.waterdata.usgs.gov) - instantaneous "
                    "and daily streamflow, gage height, precipitation; provisional data subject to revision.\n"
                    "- **Claims**: posts collected with the official X API v2, annotated locally.\n"
                    "- USGS gauges are point measurements of rivers and streams, not a complete weather dataset.")


def _nearest(df, lat, lon, tol_km=2.0):
    if df is None or df.empty:
        return None
    dist = df.apply(lambda r: uw.haversine_km(lat, lon, r.latitude, r.longitude), axis=1)
    i = dist.idxmin()
    return df.loc[i] if dist[i] <= tol_km else None


def _detail_panel(clicked, claims, usgs):
    lat, lon = clicked.get("lat"), clicked.get("lng")
    st_row = _nearest(usgs, lat, lon, 0.5)
    near = _claims_near(claims, lat, lon, 0.5)
    if st_row is not None and not near:
        station_panel(st_row["monitoring_location_id"], st_row.get("station_name"))
        return
    if near:
        if len(near) > 1:
            st.info(f"{len(near)} claims overlap here - pick one:")
            pick = st.selectbox("Claim", [r.claim_id for r in near],
                                format_func=lambda cid: (
                                    f"{next(r for r in near if r.claim_id == cid).verdict} — "
                                    f"{short(next(r for r in near if r.claim_id == cid).text, 60)}"),
                                key=f"pick_{lat}_{lon}")
            cl_row = next(r for r in near if r.claim_id == pick)
        else:
            cl_row = near[0]
        claim_panel(cl_row)
    elif st_row is not None:
        station_panel(st_row["monitoring_location_id"], st_row.get("station_name"))


def _claims_near(claims, lat, lon, tol_km=0.5):
    if claims is None or claims.empty:
        return []
    dist = claims.apply(lambda r: uw.haversine_km(lat, lon, r.latitude, r.longitude), axis=1)
    return [r for _, r in claims[dist <= tol_km].iterrows()]


_VERDICT_HELP = {
    "Supported": "Physical observations back up what the post claims.",
    "Contradicted": "Observations rule out the claim at that place and time.",
    "Inconclusive": "Some evidence exists but it doesn't settle the claim either way.",
    "Insufficient evidence": "There wasn't enough usable data to decide.",
    "Not verifiable using integrated sources": "No connected data source covers this kind of claim.",
}


def claim_panel(r):
    verdict = str(r.get("verdict_combined") or r.verdict)
    vkey = verdict.split(" (")[0]
    col = VERDICT5_COLORS.get(vkey, "#607d8b")
    with st.container(border=True):
        st.markdown(f"<div style='background:{col};color:white;padding:6px 12px;border-radius:6px;"
                    f"font-weight:700;font-size:18px'>{vkey}</div>", unsafe_allow_html=True)
        if "(" in verdict:
            st.caption(f"Combined verdict: {verdict}")
        st.caption(_VERDICT_HELP.get(vkey, ""))
        st.markdown(f"> {r.text}")
        place = r.get("display_name") or r.get("location_text") or "unresolved"
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**What kind of claim**  \n{r.category}  \n"
                    f"**Posted**  \n{str(r.published_at)[:19]}  \n"
                    f"**Event date**  \n{r.get('event_date') or 'n/a'}")
        c2.markdown(f"**Place named in post**  \n{r.get('location_text') or 'n/a'}  \n"
                    f"**Resolved to**  \n{place}  \n"
                    f"({r.latitude:.4f}, {r.longitude:.4f})")
        c3.markdown(f"**Evidence sources**  \n{r.get('scientific_sources') or 'n/a'}  \n"
                    f"**Distance to obs.**  \n"
                    f"{r.distance_km if pd.notna(r.distance_km) else 'n/a'} km  \n"
                    f"**Time offset**  \n"
                    f"{r.temporal_difference_hours if pd.notna(r.temporal_difference_hours) else 'n/a'} h")
        if r.get("ambiguity_status") == "ambiguous":
            st.warning("The place name is ambiguous - the system may have picked the wrong real-world place.")
        st.markdown(f"**Why this verdict:** {r.explanation}")
        if vkey in ("Inconclusive", "Insufficient evidence"):
            st.markdown("**What evidence would resolve this:** "
                        + ("a satellite fire detection inside the claim area on the event date, "
                           "or aerial/drone imagery of the burn scar."
                           if r.category == "wildfire" else
                           "a stream gauge on the named water body, street-level flood sensors, "
                           "or satellite flood-extent imagery for that date."))
        ev = r.get("evidence")
        if isinstance(ev, dict) and ev.get("station_id"):
            st.markdown(f"USGS evidence: [{ev.get('station_name')}]({ev.get('station_url')}) - "
                        f"{ev.get('parameter')} ({ev.get('unit')}), {ev.get('series_kind')} values, "
                        f"relevance: {ev.get('hydrologic_relevance')}")
        lim = r.get("limitations")
        if isinstance(lim, list) and lim:
            st.caption("Limitations: " + " ".join(lim))
        fams = r.get("distinct_source_families")
        if isinstance(fams, list) and fams:
            st.caption(f"Independent source families: {', '.join(fams)}"
                       + (" - single-source dependence" if r.get("single_source_dependence") else ""))


@st.cache_data(ttl=900, show_spinner=False)
def station_series(sid, code, kind, span):
    c = uw.USGSClient()
    if kind == "continuous":
        return c.continuous(sid, code, time=span)
    end = date.today()
    return c.daily(sid, code, start=(end - timedelta(days=int(span))).isoformat(), end=end.isoformat())


def station_panel(sid, name=None):
    with st.container(border=True):
        st.subheader(f"{name or sid}")
        st.caption(f"{sid} - [USGS station page](https://waterdata.usgs.gov/monitoring-location/{sid[5:]}/) - "
                   "source: USGS Water Data OGC API v1 (provisional data subject to revision)")
        try:
            params, _ = uw.USGSClient().station_parameters(sid)
        except uw.SourceError as exc:
            st.error(f"USGS metadata unavailable: {exc}")
            return
        p = pd.DataFrame(params)
        if p.empty:
            st.info("No time series listed for this station.")
            return
        active = p[p["end"].fillna("") >= (date.today() - timedelta(days=30)).isoformat()]
        st.dataframe((active if len(active) else p)[["parameter_code", "parameter_name", "statistic_id",
                                                     "unit_of_measure", "begin", "end"]], hide_index=True,
                     width="stretch")
        codes = sorted(set(active.parameter_code) & {"00060", "00065", "00045", "00010", "63680", "72019"}) or ["00060"]
        c1, c2 = st.columns(2)
        code = c1.selectbox("Parameter", codes, key=f"pc_{sid}",
                            format_func=lambda c: uw.PARAMETERS.get(c, {}).get("name", c))
        span = c2.selectbox("Window", ["P1D", "P7D", "P30D"], index=1, key=f"sp_{sid}")
        try:
            obs, meta = station_series(sid, code, "continuous", span)
            daily, _ = station_series(sid, code, "daily", 365)
        except uw.SourceError as exc:
            st.error(f"USGS observations unavailable: {exc}")
            return
        if obs:
            df = pd.DataFrame(obs)
            df["time"] = pd.to_datetime(df["time"])
            fig = px.line(df, x="time", y="value", template=PLOT_TEMPLATE, height=300,
                          title=f"Instantaneous {uw.PARAMETERS.get(code, {}).get('name', code)} ({df.unit_of_measure.iloc[0]}), UTC")
            st.plotly_chart(fig, width="stretch")
            st.caption(f"{len(df)} values, latest {df.time.max()} UTC; retrieved {meta.get('retrieved_at')}.")
        else:
            st.info("No instantaneous values in this window.")
        if daily:
            dd = pd.DataFrame(daily)
            fig = px.line(dd, x="date", y="value", template=PLOT_TEMPLATE, height=260,
                          title="Daily mean, last 365 days (station-local calendar dates)")
            st.plotly_chart(fig, width="stretch")


# --------------------------------------------------------- USGS monitoring
def usgs_monitor(d):
    st.title("USGS water monitoring")
    st.caption("Latest USGS instantaneous observations by region. Continuous values refresh every ~15 min at the "
               "source; daily summaries once a day - they are refreshed separately.")
    c1, c2, c3 = st.columns([1.4, 1, 1])
    region = c1.selectbox("Region", list(ij.REGIONS))
    if c2.button("Refresh continuous now", help="Calls the USGS API for this region"):
        with st.spinner("Querying USGS..."):
            if not ij.read_status(LIVE / "ingestion_status.json").get(f"usgs-stations:{region}"):
                ij.usgs_stations(region, live_dir=LIVE, status_path=LIVE / "ingestion_status.json")
            e = ij.usgs_observations(region, live_dir=LIVE, status_path=LIVE / "ingestion_status.json")
        (st.success if e["status"] == "ok" else st.error)(f"{e['status']}: {e.get('records_new')} new observations")
    if c3.button("Refresh daily summaries"):
        e = ij.usgs_observations(region, daily=True, live_dir=LIVE, status_path=LIVE / "ingestion_status.json")
        (st.success if e["status"] == "ok" else st.error)(f"{e['status']}: {e.get('records_new')} new daily values")
    obs = latest_usgs(ij.REGIONS[region])
    if obs is None or obs.empty:
        st.info("No USGS observations stored for this region yet - press **Refresh continuous now**.")
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stations reporting", obs.monitoring_location_id.nunique())
    m2.metric("Streamflow series", int((obs.parameter_code == "00060").sum()))
    m3.metric("Gage-height series", int((obs.parameter_code == "00065").sum()))
    newest = pd.to_datetime(obs.time, utc=True).max()
    age = datetime.now(timezone.utc) - newest
    m4.metric("Newest observation (UTC)", f"{newest:%Y-%m-%d %H:%M}",
              delta=f"{age.total_seconds() / 3600:.1f} h old", delta_color="off")
    if age > timedelta(hours=3):
        st.warning("Stored observations are older than 3 h - this is cached data, not live.")
    table = obs[["station_name", "monitoring_location_id", "parameter_name", "value", "unit_of_measure", "time",
                 "approval_status"]].sort_values(["station_name", "parameter_name"])
    st.dataframe(table, hide_index=True, width="stretch", height=320)
    sid = st.selectbox("Station detail", sorted(obs.monitoring_location_id.unique()),
                       format_func=lambda s: f"{obs[obs.monitoring_location_id == s].station_name.iloc[0]} ({s})")
    if sid:
        station_panel(sid, obs[obs.monitoring_location_id == sid].station_name.iloc[0])


# ------------------------------------------------- scientific verification
def verification_results(d):
    st.title("Scientific verification")
    st.caption("Claim -> category -> location -> date -> appropriate source (FIRMS for fire, USGS for water) -> "
               "evidence assessment. Missing observations never make a claim 'Contradicted'.")
    claims = unified_claims(d)
    if claims is None:
        st.info("No verification output yet. Run `python src/claim_pipeline.py --limit 200`.")
        return
    counts = claims.verdict.value_counts()
    cols = st.columns(len(VERDICT5_COLORS))
    for col, v in zip(cols, VERDICT5_COLORS):
        col.metric(v, int(counts.get(v, 0)))
    by = claims.groupby(["category", "verdict"]).size().reset_index(name="claims")
    fig = px.bar(by, x="category", y="claims", color="verdict", color_discrete_map=VERDICT5_COLORS,
                 template=PLOT_TEMPLATE, height=320, title="Verification outcome by event type")
    st.plotly_chart(fig, width="stretch")
    reviews = load_reviews(_mtime(PROCESSED / "manual_reviews.csv"))
    view = claims.merge(reviews.drop_duplicates("claim_id", keep="last"), on="claim_id", how="left")
    v1, v2 = st.columns(2)
    cat = v1.multiselect("Event type", sorted(view.category.dropna().unique()))
    ver = v2.multiselect("Verdict", list(VERDICT5_COLORS))
    if cat:
        view = view[view.category.isin(cat)]
    if ver:
        view = view[view.verdict.isin(ver)]
    st.dataframe(view[["claim_id", "category", "verdict", "reviewer_verdict", "published_at", "location_text",
                       "scientific_sources", "explanation"]], hide_index=True, width="stretch", height=320)
    with st.form("review"):
        st.markdown("**Manual review** - stored in `data/processed/manual_reviews.csv`; automated verdicts and "
                    "original labels are never overwritten.")
        r1, r2 = st.columns([1, 1])
        cid = r1.selectbox("Claim", view.claim_id.tolist() or [""])
        rv = r2.selectbox("Reviewer verdict", list(VERDICT5_COLORS))
        note = st.text_input("Note")
        if st.form_submit_button("Save review") and cid:
            path = PROCESSED / "manual_reviews.csv"
            row = pd.DataFrame([{"claim_id": cid, "reviewer_verdict": rv, "reviewer_note": note,
                                 "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}])
            row.to_csv(path, mode="a", header=not path.exists(), index=False)
            st.success("Review saved.")
    if len(view):
        claim_panel(view.iloc[0] if len(view) == 1 else view.set_index("claim_id").loc[
            st.selectbox("Evidence detail", view.claim_id.tolist())].to_frame().T.reset_index().rename(
            columns={"index": "claim_id"}).iloc[0])


# ------------------------------------------------------------ system health
def system_health(d):
    st.title("System & API health")
    import firms
    import os
    ann, ver = d.get("annotated"), d.get("verification")
    claims = unified_claims(d)
    c = st.columns(6)
    c[0].metric("Total posts", 0 if ann is None else len(ann))
    c[1].metric("Environmental claims", 0 if ann is None else int(ann["llm_is_hazard_claim"].sum()))
    c[2].metric("Geolocated claims", 0 if claims is None else int(claims.latitude.notna().sum()))
    reviewed = load_reviews(_mtime(PROCESSED / "manual_reviews.csv")).claim_id.nunique()
    c[3].metric("Pending validation", 0 if claims is None else max(0, len(claims) - reviewed))
    lf = load_live_csv("firms_detections.csv", _mtime(LIVE / "firms_detections.csv"))
    c[4].metric("NASA detections stored", len(detections_frame(d.get("detections") or {})) + (0 if lf is None else len(lf)))
    uc = load_live_csv("usgs_continuous.csv", _mtime(LIVE / "usgs_continuous.csv"))
    c[5].metric("USGS observations stored", 0 if uc is None else len(uc))
    st.subheader("Ingestion jobs")
    sst = source_status()
    if len(sst):
        st.dataframe(sst, hide_index=True, width="stretch")
        ok, bad = int((sst.status == "ok").sum()), int((sst.status != "ok").sum())
        st.caption(f"{ok} job(s) succeeded on their last run, {bad} did not. 'stale' = last success is older than "
                   "the source's update cadence.")
    else:
        st.info("No ingestion job has run yet (`python src/ingest_jobs.py usgs-continuous`).")
    st.subheader("Credentials (values never shown)")
    st.dataframe(pd.DataFrame([
        {"variable": "FIRMS_MAP_KEY", "configured": bool(firms.get_map_key()), "needed for": "NASA FIRMS"},
        {"variable": "X_BEARER_TOKEN", "configured": bool(os.environ.get("X_BEARER_TOKEN")), "needed for": "X API v2"},
        {"variable": "USGS_API_KEY", "configured": bool(os.environ.get("USGS_API_KEY")),
         "needed for": "USGS (optional; raises rate limit)"},
        {"variable": "GOOGLE_GEOCODING_API_KEY", "configured": bool(os.environ.get("GOOGLE_GEOCODING_API_KEY")),
         "needed for": "optional geocoder"}]), hide_index=True, width="stretch")
    if st.button("Probe USGS API now"):
        try:
            _, meta = uw.USGSClient(use_cache=False).stations(ids=["USGS-01403060"], site_type_code=None)
            st.success(f"USGS reachable ({meta['retrieved_at']}).")
        except uw.SourceError as exc:
            st.error(f"USGS unreachable: {exc}")
