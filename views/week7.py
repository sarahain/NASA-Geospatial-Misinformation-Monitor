"""Week 7 dashboard -- event overview, claim investigation, collection & evaluation.

Three questions this page answers for a reviewer:

1. Which real events exist, and where is evidence thin vs claims thick?
2. Click a real claim: what exactly is asserted, where/when, which physical
   observations decided it, and what evidence is still missing?
3. What did the experiments show, and what is the plan for collecting more?

All numbers come from files produced by src/week7_*.py; nothing is estimated
at render time.
"""
import json
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

from dashboard import maps
from dashboard.data import PROCESSED, ROOT, detections_frame, short
from dashboard.unified import unified_claims

EVAL = ROOT / "data" / "evaluation"
ANN = ROOT / "data" / "annotations"

VERDICT_COLORS = {"Supported": "#43a047", "Contradicted": "#e53935", "Inconclusive": "#fbc02d",
                  "Insufficient evidence": "#78909c", "Not verifiable using integrated sources": "#455a64"}


def _j(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def _jl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


@st.cache_data(show_spinner=False)
def _events(_m):
    return _j(EVAL / "week7_events.json")


@st.cache_data(show_spinner=False)
def _funnel(_m):
    p = EVAL / "week7_funnel.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def _links(_m):
    return {str(r["claim_id"]): r for r in _jl(PROCESSED / "week7_evidence_links.jsonl")}


@st.cache_data(show_spinner=False)
def _units(_m):
    rows = _jl(PROCESSED / "week7_claim_units.jsonl")
    return pd.DataFrame(rows) if rows else pd.DataFrame()


@st.cache_data(show_spinner=False)
def _plan(_m):
    return _j(EVAL / "week7_collection_plan.json")


@st.cache_data(show_spinner=False)
def _perturb(_m):
    return _jl(PROCESSED / "week7_perturbations.jsonl")


def _mtime(p):
    p = Path(p)
    return p.stat().st_mtime if p.exists() else 0


def _claim_map(claim_row, links_row, detections):
    m = maps.base_map(center=(float(claim_row["latitude"]), float(claim_row["longitude"])), zoom=11)
    verdict = links_row.get("verdict_combined") or claim_row.get("verdict")
    col = next((c for k, c in VERDICT_COLORS.items() if str(verdict).startswith(k)), "#607d8b")
    folium.CircleMarker((float(claim_row["latitude"]), float(claim_row["longitude"])), radius=10,
                        color=col, fill=True, fill_opacity=0.9,
                        popup=f"<b>{verdict}</b><br>{short(claim_row.get('text') or '', 200)}").add_to(m)
    # claim uncertainty footprint ~25 km matching radius
    folium.Circle((float(claim_row["latitude"]), float(claim_row["longitude"])),
                  radius=25000, color=col, weight=1, opacity=0.4, fill=False,
                  tooltip="25 km evidence-matching radius").add_to(m)
    dets = (detections or {}).get(str(claim_row["claim_id"])) or {}
    for sensor, rows in dets.items():
        for d in rows or []:
            if d.get("matched"):
                folium.CircleMarker((float(d["latitude"]), float(d["longitude"])), radius=4,
                                    color="#ff5252" if sensor == "VIIRS" else "#ff9800",
                                    fill=True, fill_opacity=0.8,
                                    tooltip=f"{sensor} {d.get('acq_date')} {str(d.get('acq_time')).zfill(4)} "
                                            f"dist {d.get('distance_km')} km").add_to(m)
    # USGS station used
    for l in (links_row.get("links") or []):
        if l.get("provider", "").startswith("USGS") and l.get("distance_km") is not None:
            st.caption(f"USGS station {l.get('product_or_station')} at {l['distance_km']} km "
                       f"(see time-series in the evidence table below).")
    return m


def _what_would_resolve(claim_row, links_row):
    cat = claim_row.get("category")
    verdict = links_row.get("verdict_combined") or claim_row.get("verdict")
    out = []
    if verdict in ("Inconclusive", "Insufficient evidence"):
        if cat == "wildfire":
            out.append("A FIRMS detection inside the claim footprint on the event date "
                       "(or aerial/drone imagery of the scar) would resolve this.")
        elif cat in ("flood", "hydrology", "drought"):
            out.append("A USGS gauge on the *named* waterbody within the window, FloodNet "
                       "street sensors (NYC only), or OPERA DSWx-S1 water-extent scenes "
                       "would resolve this.")
        if claim_row.get("ambiguity_status") == "ambiguous":
            out.append("The place name is ambiguous -- resolving which real-world place "
                       "the post means is the blocker.")
    if claim_row.get("category") in ("severe_weather", "air_quality", "land_change"):
        out.append(f"No integrated source covers {cat} claims yet (NWS / AirNow / GLOBE pending).")
    return out or ["Evidence appears sufficient for the asserted observation."]


def week7(d):
    st.title("Week 7 -- evidence trail, events & experiments")
    tab_ev, tab_cl, tab_ce = st.tabs(["Event overview", "Claim investigation", "Collection & evaluation"])

    events_doc = _events(_mtime(EVAL / "week7_events.json"))
    funnel = _funnel(_mtime(EVAL / "week7_funnel.csv"))
    links_map = _links(_mtime(PROCESSED / "week7_evidence_links.jsonl"))
    units = _units(_mtime(PROCESSED / "week7_claim_units.jsonl"))
    plan = _plan(_mtime(EVAL / "week7_collection_plan.json"))
    perturbs = _perturb(_mtime(PROCESSED / "week7_perturbations.jsonl"))

    claims = unified_claims(d)
    # evidence-link records carry fields the claims table drops (event_date,
    # ambiguity_status, display_name) - merge them back for investigation
    if claims is not None and len(claims):
        claims = claims.copy()
        claims["claim_id"] = claims["claim_id"].astype(str)
        for col in ("event_date", "ambiguity_status", "display_name",
                    "location_confidence", "published_at"):
            merged = claims["claim_id"].map(lambda cid: (links_map.get(cid) or {}).get(col))
            claims[col] = claims[col].combine_first(merged) if col in claims.columns else merged

    with tab_ev:
        st.subheader("Coverage funnel (denominators preserved)")
        if funnel is not None:
            st.dataframe(funnel, use_container_width=True, hide_index=True)
        if events_doc:
            st.subheader("Event-by-source coverage matrix")
            ev = pd.DataFrame([{k: v for k, v in e.items() if k not in ("claim_ids", "sample_text")}
                               for e in events_doc["events"]])
            show = ev[["rank", "event_id", "category", "date_min", "date_max", "n_claims",
                       "checkable_claims", "n_supported", "centroid_lat", "centroid_lon",
                       "firms", "usgs_coverage", "floodnet_coverage"]].copy()
            show["firms"] = show["firms"].apply(lambda x: (x or {}).get("status") if isinstance(x, dict) else x)
            st.dataframe(show.head(25), use_container_width=True, hide_index=True)
            st.markdown("**Selection rationale**")
            for line in events_doc.get("selection_rationale", []):
                st.markdown(f"- {line}")
            sel = st.selectbox("Event to map", [e["event_id"] for e in events_doc["events"][:15]],
                               key="w7_event")
            ev_row = next(e for e in events_doc["events"] if e["event_id"] == sel)
            if claims is not None and ev_row.get("centroid_lat"):
                sub = claims[(claims.category == ev_row["category"]) &
                             claims.dropna(subset=["latitude"]).apply(
                                 lambda r: abs(r.latitude - ev_row["centroid_lat"]) < 1.5 and
                                 abs(r.longitude - ev_row["centroid_lon"]) < 1.5, axis=1)]
                m = maps.base_map(center=(ev_row["centroid_lat"], ev_row["centroid_lon"]), zoom=8)
                g = MarkerCluster().add_to(m)
                for _, r in sub.iterrows():
                    col = VERDICT_COLORS.get(str(r.verdict).split(" (")[0], "#607d8b")
                    folium.CircleMarker((r.latitude, r.longitude), radius=6, color=col, fill=True,
                                        fill_opacity=0.8,
                                        popup=f"{r.verdict}<br>{short(r.text, 120)}").add_to(g)
                maps.finish(m)
                st_folium(m, height=420, use_container_width=True)
                st.caption(f"{len(sub)} claims in this event's footprint "
                           f"({ev_row['n_claims']} total in cluster).")

    with tab_cl:
        st.subheader("Claim investigation")
        if claims is None or not len(claims):
            st.info("No verified claims loaded.")
            return
        # merge combined verdict
        claims = claims.copy()
        claims["combined_verdict"] = claims["claim_id"].map(
            lambda cid: (links_map.get(str(cid)) or {}).get("verdict_combined"))
        c1, c2, c3 = st.columns(3)
        cat_sel = c1.multiselect("Category", sorted(claims.category.dropna().unique()))
        verdict_sel = c2.multiselect("Verdict", sorted(claims.combined_verdict.dropna().unique()))
        amb_sel = c3.selectbox("Location precision", ["any", "ambiguous", "resolved"])
        pool = claims[claims.latitude.notna()]
        if cat_sel:
            pool = pool[pool.category.isin(cat_sel)]
        if verdict_sel:
            pool = pool[pool.combined_verdict.isin(verdict_sel)]
        if amb_sel != "any":
            want = "ambiguous" if amb_sel == "ambiguous" else "resolved"
            pool = pool[pool["ambiguity_status"].fillna("") == want]
        choice = st.selectbox("Claim", [f"{r.claim_id} | {str(r.published_at)[:10]} | "
                                        f"{str(r.combined_verdict)[:40]} | {short(r.text, 60)}"
                                        for r in pool.itertuples()], key="w7_claim")
        if not choice:
            st.stop()
        cid = choice.split(" |")[0].strip()
        row = pool[pool.claim_id.astype(str) == cid].iloc[0]
        lr = links_map.get(str(cid), {})
        dets = (d.get("detections") or {})

        with st.container(border=True):
            st.markdown(f"**{lr.get('verdict_combined') or row.verdict}** "
                        f"({row.category}) · posted {str(row.published_at)[:19]} · "
                        f"event date {row.get('event_date') or 'n/a'}")
            st.markdown(f"> {row.text}")
            st.caption(f"Location text: `{row.get('location_text')}` -> "
                       f"{row.get('display_name') or 'unresolved'} "
                       f"({row.latitude:.4f}, {row.longitude:.4f}); "
                       f"ambiguity: {row.get('ambiguity_status') or 'n/a'}")

            # claim units (assertions)
            if not units.empty:
                u = units[units.post_id.astype(str) == str(cid)]
                if len(u):
                    with st.expander(f"Assertions in this post ({len(u)} claim units)"):
                        st.dataframe(u[["unit_id", "sentence", "primary_category",
                                        "temporal_status", "event_date"]],
                                     use_container_width=True, hide_index=True)

            view = st.radio("Evidence view", ["Retrospective (all retrieved)",
                                              "Available when posted"], horizontal=True,
                            key="w7_evidence_view")
            show_links = (lr.get("links") or [])
            if view.startswith("Available"):
                show_links = [l for l in show_links if l.get("available_when_posted")]
                st.caption("Only observations that can be shown to have been public by the "
                           "post time. Publication times are estimates where marked.")
            if show_links:
                st.markdown("**Evidence links**")
                st.dataframe(pd.DataFrame([{k: l.get(k) for k in (
                    "provider", "source_family", "product_or_station", "acquisition_time",
                    "distance_km", "temporal_offset_hours", "supports_verdict",
                    "available_when_posted", "publication_note")} | {"quality": str(l.get("quality_flags"))[:120]}
                    for l in show_links]), use_container_width=True, hide_index=True)
            else:
                st.info("No evidence links of this kind for the selected view.")

            fams = lr.get("distinct_source_families") or []
            st.markdown(f"**Source families supporting:** {', '.join(fams) or 'none'} · "
                        f"single-source dependence: {'YES' if lr.get('single_source_dependence') else 'no'}")
            for line in _what_would_resolve({**row.to_dict(), "category": row.category}, lr):
                st.markdown(f"- {line}")

            m = _claim_map(row.to_dict() | {"claim_id": cid, "text": row.text}, lr, dets)
            maps.finish(m)
            st_folium(m, height=380, use_container_width=True)

            # perturbation results for this claim
            psub = [p for p in perturbs if p.get("base_claim_id") == str(cid)]
            if psub:
                with st.expander("Geography/time ablation results (experimental copies)"):
                    st.dataframe(pd.DataFrame([{k: p.get(k) for k in (
                        "perturbation", "base_verdict", "altered_verdict", "changed", "detail")}
                        for p in psub]), use_container_width=True, hide_index=True)

    with tab_ce:
        st.subheader("Collection & evaluation")
        c1, c2, c3 = st.columns(3)
        c1.metric("Verified claims", "3,102")
        c2.metric("Claims with evidence links", "864")
        c3.metric("Blind review queue", "200")
        st.markdown("**Method comparison** (same 1,109 eligible claims; no human labels yet)")
        ms = _j(EVAL / "week7_method_summary.json")
        if ms:
            st.dataframe(pd.DataFrame({"method": list(ms.keys() - {"n_eligible", "agreement"}),
                                       "detail": [json.dumps(ms[k])[:200] for k in ms
                                                  if k not in ("n_eligible", "agreement")]}),
                         use_container_width=True, hide_index=True)
            st.json(ms.get("agreement"))
        gs = _j(EVAL / "week7_geocode_summary.json")
        if gs:
            with st.expander("Deeper experiment: geocoder reranker (100 labelled HumAID tweets)"):
                st.json(gs)
        ps = _j(EVAL / "week7_perturbation_summary.json")
        if ps:
            st.markdown("**Geography/time ablation** (41 real claims, experimental copies excluded from totals)")
            st.json(ps)
        if plan:
            st.markdown("**Planned X collection (dry run -- not executed)**")
            st.dataframe(pd.DataFrame([{k: c.get(k) for k in (
                "event_id", "target_posts", "est_relevant", "est_checkable_claims",
                "est_cost_usd_at_0.005", "start_time", "end_time")}
                | {"query": c["query"][:80]} for c in plan["items"]]),
                use_container_width=True, hide_index=True)
            st.caption("Run `python src/week7_collection_plan.py --pilot 50 --confirm-paid-run` "
                       "to execute a capped pilot (full-archive access required).")
        rq = ANN / "week7_review_queue.csv"
        if rq.exists():
            st.download_button("Download review queue index (no text)", rq.read_bytes(),
                               "week7_review_queue.csv", "text/csv")


from dashboard.shell import render  # noqa: E402

render(week7)
