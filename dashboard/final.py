"""Final research pages (Weeks 9-10): overview, claim investigation with a
what-if demonstration, experimental results, limitations and exports.

Every figure on these pages is read from a file written by a script in
``src/``; when a file is missing the page says which command creates it.
Post text is shown only from the local, git-ignored corpus. Author ids and
handles are never loaded.
"""
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as dd
from dashboard import maps

import evidence_fusion as ef  # noqa: E402  (dashboard.data puts src/ on the path)
import verification_outcomes as vo  # noqa: E402
import whatif  # noqa: E402

OUTCOME_ORDER = list(vo.OUTCOMES) + [vo.OUT_OF_SCOPE]
COLORS = {"SUPPORTED": "#2e7d32", "CONTRADICTED": "#c62828", "INSUFFICIENT_EVIDENCE": "#90a4ae",
          "LOCATION_AMBIGUOUS": "#f9a825", "DATE_AMBIGUOUS": "#8e6bbf", "SOURCE_UNAVAILABLE": "#8d6e63",
          "OUT_OF_SCOPE": "#546e7a"}
PROVENANCE = {
    "real_live": ("Real observation, retrieved now", "#2e7d32"),
    "real_cached": ("Real observation, historical cache", "#1565c0"),
    "demo": ("Demonstration data (synthetic)", "#9e9e9e"),
    "real_post": ("Real post, X API", "#1565c0"),
}
SCORE_NOTE = ("The evidence score is a heuristic. It has not been calibrated against human-reviewed claims and is "
              "not a probability that a claim is true.")
ABSENCE_NOTE = "A missing detection is never treated as evidence that an event did not happen."
LIMITATIONS = [
    ("No human-verified veracity labels", "None of the 200 queued claims has been reviewed, so the accuracy of "
     "the verification outcomes is unknown. Reported accuracy figures cover event type and place extraction only."),
    ("Absence of evidence", "Satellites miss small, short or cloud-covered fires, and gauges and storm reports "
     "exist only where someone measures or reports. No outcome is 'contradicted' because nothing was found."),
    ("Location is the main bottleneck", "Many posts name a state or country. A point observation cannot be "
     "matched to an area that large, so these claims end as 'location ambiguous'."),
    ("Posting time stands in for event time", "When a post gives no date, the posting date is used. Posts about "
     "earlier events can then be matched to the wrong days."),
    ("Thermal anomalies are not only wildfires", "FIRMS also records industrial heat, flares and agricultural "
     "burning. The negative controls measure how often such sources alone would produce a match."),
    ("Machine annotations", "Hazard type, stance and place were first assigned by a local language model and "
     "rules. They can be wrong and have not been audited at scale."),
    ("Coverage", "USGS gauges and NWS storm reports cover the United States; FloodNet covers instrumented "
     "intersections in New York City. Air quality, drought and land-change claims have no connected source."),
    ("Sample", "Posts come from keyword searches of the X API over specific weeks. They are not a random sample "
     "of social media and over-represent a few large events."),
    ("HPC", "The Slurm scripts have been checked for syntax and run locally without a scheduler. They have not "
     "been executed on the university cluster, and no CUDA run has taken place."),
]


def _json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except ValueError:
        return None


def _missing(what, command):
    st.info(f"{what} not found. Generate it with:")
    st.code(command, language="bash")


def badge(kind):
    label, color = PROVENANCE[kind]
    return (f"<span style='border:1px solid {color};color:{color};border-radius:3px;padding:1px 6px;"
            f"font-size:0.74rem;white-space:nowrap'>{label}</span>")


def _outcome_chart(counts, title, height=280):
    keys = [k for k in OUTCOME_ORDER if counts.get(k)]
    df = pd.DataFrame({"outcome": [vo.LABELS[k] for k in keys], "claims": [counts[k] for k in keys], "key": keys})
    fig = px.bar(df, x="claims", y="outcome", orientation="h", color="key", color_discrete_map=COLORS, title=title,
                 text="claims")
    fig.update_layout(showlegend=False, height=height, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="",
                      yaxis=dict(autorange="reversed"))
    return fig


@st.cache_resource(show_spinner=False)
def _claims(processed, mtime):
    return {str(c["claim_id"]): c for c in ef.load_claims(processed)}


@st.cache_resource(show_spinner=False)
def _stores(processed, mtime):
    return ef.load_stores(processed)


@st.cache_data(show_spinner=False)
def _fusion(path, mtime):
    rows = []
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _fusion_rows():
    path = dd.PROCESSED / "fusion_verdicts.jsonl"
    return _fusion(str(path), dd._mtime(path))


# ------------------------------------------------------------------ overview
def overview(d=None):
    st.title("Research overview")
    st.markdown(
        "**Question.** Can a location-based environmental claim made on social media be checked against "
        "physical observations of the place and time it describes, instead of being judged by its wording?\n\n"
        "**Method.** Each post is classified by event type, its place and date are extracted and resolved to "
        "coordinates, and observations for *that* place and date are retrieved from NASA FIRMS (VIIRS and MODIS "
        "active fire), USGS stream gauges, NWS storm reports, NASA POWER and ERA5 reanalysis, and New York "
        "FloodNet sensors. A transparent rule set compares claim and observations and returns one of six outcomes "
        "with a written explanation.")
    st.caption("Undergraduate research project, CAHSI-funded, supervised by Dr. Navya Martin Kollapally. "
               "Outcomes are automated assessments of claims, not judgements about the people who posted them.")

    audit = _json(dd.EVAL / "dataset_audit.json")
    if not audit:
        _missing("Dataset audit", "python src/dataset_audit.py")
    else:
        t, f = audit["totals_by_provenance"], audit.get("verification_funnel") or {}
        st.subheader("Dataset statistics")
        cols = st.columns(6)
        cols[0].metric("X API posts collected", f"{t.get('LIVE_API_posts_collected') or 0:,}")
        cols[1].metric("In analysis corpus", f"{t.get('LIVE_API_posts_in_analysis_corpus') or 0:,}")
        cols[2].metric("Checkable claims", f"{f.get('checkable_claims', 0):,}")
        cols[3].metric("Place and date resolved", f"{f.get('with_place_and_date', 0):,}")
        cols[4].metric("With observations", f"{f.get('with_any_observation', 0):,}")
        cols[5].metric("Human-verified labels", f"{t.get('HUMAN_veracity_labels') or 0:,}",
                       help="Veracity labels assigned by a person. Accuracy cannot be reported until these exist.")
        st.caption(f"Counted from the files on {audit['generated_at'][:10]} by `src/dataset_audit.py`. "
                   f"Separate corpora, never added together: HumAID public dataset "
                   f"{t.get('PUBLIC_DATASET_posts') or 0:,} tweets; synthetic test records "
                   f"{t.get('SYNTHETIC_records') or 0:,}; id-only references {t.get('ID_ONLY_references') or 0:,}; "
                   f"human place labels {t.get('HUMAN_place_labels') or 0:,}.")
        left, right = st.columns(2)
        if f.get("outcomes"):
            left.plotly_chart(_outcome_chart(f["outcomes"], "Verification outcomes, all processed claims"),
                              width="stretch")
        hz = (audit["corpora"].get("x_annotated") or {}).get("hazard_types")
        if hz:
            fig = px.bar(pd.DataFrame({"hazard": list(hz), "posts": list(hz.values())}), x="hazard", y="posts",
                         title="Annotated posts by machine-assigned hazard type")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="")
            right.plotly_chart(fig, width="stretch")

    st.subheader("How to read the data on these pages")
    st.markdown(
        f"{badge('real_post')} &nbsp; posts returned by the official X API; text stays on this machine.<br>"
        f"{badge('real_cached')} &nbsp; observations retrieved earlier for the claim's own dates and stored.<br>"
        f"{badge('real_live')} &nbsp; observations requested from the source during this session.<br>"
        f"{badge('demo')} &nbsp; authored test records; never mixed into results.", unsafe_allow_html=True)
    st.caption(f"{ABSENCE_NOTE} {SCORE_NOTE}")

    status = _json(dd.EVAL / "api_status.json")
    if status:
        st.subheader("Evidence sources")
        df = pd.DataFrame(status["evidence_sources"])
        keep = [c for c in ("source", "product", "categories", "state", "credentials", "note") if c in df.columns]
        st.dataframe(df[keep], width="stretch", hide_index=True)
        st.caption(f"Connectivity measured {status['checked_at']} by `python src/api_status.py`. 'not implemented' "
                   "and 'blocked' sources contribute no evidence.")
    arch = dd.ROOT / "results" / "week9_10" / "system_architecture.png"
    if arch.exists():
        st.subheader("System architecture")
        st.image(str(arch))


# ------------------------------------------------------- claim investigation
def _label(r):
    place = (r.get("display_name") or r.get("location_text") or "no place")[:48]
    return f"{r['claim_id']} · {r.get('category') or 'none'} · {place} · {r.get('event_date') or 'no date'}"


def _evidence_table(records, kind):
    rows = []
    for r in records:
        rows.append({"provenance": PROVENANCE[kind][0], "source": r.source_name, "product": r.product_id,
                     "observed": r.observation_time, "lat": r.latitude, "lon": r.longitude,
                     "distance_km": r.distance_km, "hours_from_claim": r.time_offset_hours,
                     "measurement": r.measurement, "value": r.value, "units": r.units, "relation": r.relation,
                     "retrieved_at": r.retrieved_at})
    df = pd.DataFrame(rows)
    return df.sort_values(["relation", "distance_km"], ascending=[False, True], na_position="last") if len(df) else df


def _map(orig, res, radius_km):
    import folium
    from streamlit_folium import st_folium
    claim = res["claim"]
    lat, lon = float(claim["latitude"]), float(claim["longitude"])
    m = maps.base_map(center=(lat, lon), zoom=9 if radius_km <= 25 else 8)
    if res["modified"]:
        folium.CircleMarker((float(orig["latitude"]), float(orig["longitude"])), radius=6, color="#9e9e9e",
                            fill=True, fill_opacity=0.6, tooltip="original claimed place").add_to(m)
    folium.CircleMarker((lat, lon), radius=9, color=COLORS[res["outcome"]], fill=True, fill_opacity=0.95,
                        tooltip="claimed place" + (" (modified)" if res["modified"] else "")).add_to(m)
    maps.add_radius(m, lat, lon, km=radius_km)
    for r in res["records"][:1500]:
        if r.latitude is None or r.longitude is None:
            continue
        supports = r.relation == "supports"
        folium.CircleMarker((float(r.latitude), float(r.longitude)), radius=4 if supports else 3,
                            color="#ff5252" if supports else "#78909c", weight=1, fill=True,
                            fill_opacity=0.9 if supports else 0.45,
                            tooltip=f"{r.source_name} · {r.observation_time} · {r.distance_km} km · {r.relation}").add_to(m)
    st_folium(m, height=430, width=None, returned_objects=[], key=f"final_map_{claim.get('claim_id')}")
    st.caption("Large marker: claimed place. Dashed circle: matching radius. Red: observations that support the "
               "claim. Grey: observations retrieved but outside the matching window.")


def investigate(d=None):
    st.title("Claim investigation")
    rows = _fusion_rows()
    if not rows or "outcome" not in rows[0]:
        _missing("Verification outcomes", "python src/evidence_fusion.py --fresh --workers 4")
        return
    st.caption("Select a real post, inspect the place, date and observations behind its outcome, then change the "
               "place, date or matching window to see how the outcome responds.")
    df = pd.DataFrame([{k: r.get(k) for k in ("claim_id", "category", "outcome", "location_text", "display_name",
                                               "event_date", "n_records", "heuristic_evidence_score")} for r in rows])
    c1, c2, c3 = st.columns(3)
    cats = c1.multiselect("Hazard", sorted(x for x in df.category.dropna().unique()), default=["wildfire"],
                          key="inv_cat")
    outcomes = c2.multiselect("Outcome", OUTCOME_ORDER, default=["SUPPORTED"], format_func=vo.LABELS.get,
                              key="inv_outcome")
    place = c3.text_input("Place contains", key="inv_place")
    view = df
    if cats:
        view = view[view.category.isin(cats)]
    if outcomes:
        view = view[view.outcome.isin(outcomes)]
    if place:
        view = view[(view.display_name.fillna("") + " " + view.location_text.fillna("")).str.contains(
            place, case=False, regex=False)]
    view = view.sort_values(["n_records", "claim_id"], ascending=[False, True])
    st.caption(f"{len(view):,} of {len(df):,} claims match the filters.")
    if not len(view):
        st.info("No claim matches these filters.")
        return
    by_id = {r["claim_id"]: r for r in rows}
    cid = st.selectbox("Claim", view.claim_id.head(400).tolist(), format_func=lambda c: _label(by_id[c]),
                       key="inv_claim")
    fused = by_id[cid]
    mtime = dd._mtime(dd.PROCESSED / "claim_verification.jsonl")
    rec = _claims(str(dd.PROCESSED), mtime).get(cid)
    if rec is None:
        st.warning("The pipeline record for this claim is not available locally; showing the stored outcome only.")
        st.write(fused.get("outcome_explanation"))
        return
    stores = _stores(str(dd.PROCESSED), mtime)
    cfg = ef.load_config()
    records = ef.gather(rec, stores)
    ctx = ef.claim_context(rec, stores["units"], cfg)

    st.markdown(f"#### Post &nbsp; {badge('real_post')}", unsafe_allow_html=True)
    ann = (d or {}).get("annotated")
    text = None
    if ann is not None and len(ann):
        hit = ann[ann.post_id.astype(str) == str(cid)]
        text = hit.iloc[0].text if len(hit) else None
    st.markdown(f"> {text}" if text else "> Post text is not available in this copy of the data.")
    a, b, c, e = st.columns(4)
    a.metric("Event type", rec.get("category") or "none")
    b.metric("Place used", (rec.get("location_text") or "none")[:28],
             help=rec.get("display_name") or "not resolved")
    c.metric("Event date", rec.get("event_date") or "none",
             help=f"method: {rec.get('date_method')}; posted {rec.get('published_at')}")
    e.metric("Place status", rec.get("ambiguity_status") or "unresolved",
             help=f"geocoder confidence {rec.get('location_confidence')}; precision: {fused.get('location_granularity')}")

    st.markdown("#### Change the claim or the matching window")
    w1, w2, w3, w4, w5 = st.columns(5)
    radius = w1.selectbox("Radius (km)", list(vo.RADII_KM), index=2, key="inv_radius")
    hours = w2.selectbox("Time window (hours)", [12, 24, 48, 72], index=2, key="inv_hours")
    north = w3.number_input("Move north (km)", -500.0, 500.0, 0.0, 5.0, key="inv_north")
    east = w4.number_input("Move east (km)", -500.0, 500.0, 0.0, 5.0, key="inv_east")
    shift = w5.number_input("Shift date (days)", -400, 30, 0, 1, key="inv_shift")

    fresh, kind = None, "real_cached"
    live_key = f"inv_live_{cid}_{north}_{east}_{shift}"
    needs_live = rec.get("latitude") not in (None, "") and not whatif.within_cached_coverage(north, east, shift)
    if needs_live and rec.get("category") == "wildfire":
        import firms
        if not firms.get_map_key():
            st.caption("FIRMS_MAP_KEY is not set, so observations for the modified place and date cannot be retrieved.")
        elif st.button("Retrieve NASA FIRMS observations for the modified place and date", key="inv_fetch"):
            with st.spinner("Querying the NASA FIRMS archive for the modified date"):
                st.session_state[live_key] = whatif.query_firms(rec, north, east, shift)
        if live_key in st.session_state:
            fresh, statuses = st.session_state[live_key]
            if fresh is None:
                st.warning(f"FIRMS returned no usable response: {statuses}")
            else:
                kind = "real_live"
    base = whatif.assess(rec, records, cfg=cfg, context=ctx)
    res = whatif.assess(rec, records, north, east, int(shift), radius, hours, cfg, ctx, fresh_records=fresh)
    if fresh is not None:
        res["claim"]["evidence"] = statuses["evidence"]
        res = {**res, **vo.assess(res["claim"], fresh, cfg, ctx, radius_km=radius, hours=hours)}

    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"<div style='padding:10px 14px;border-left:6px solid {COLORS[res['outcome']]};"
                    f"background:#161b26;font-size:1.05rem'><b>{res['outcome_label']}</b></div>",
                    unsafe_allow_html=True)
        if res["modified"] or radius != 25 or hours != 48:
            changed = "changed" if res["outcome"] != base["outcome"] else "did not change"
            st.markdown(f"Outcome with the original place, date and 25 km / 48 h window: "
                        f"**{base['outcome_label']}**. With the settings above it **{changed}**.")
        st.write(res["outcome_explanation"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Heuristic evidence score", res["heuristic_evidence_score"], help=SCORE_NOTE)
        m2.metric("Observations used", res["records_used"])
        m3.metric("Supporting", sum(r.relation == "supports" for r in res["records"]))
        st.caption(f"Evidence basis: {res['coverage']}. {ABSENCE_NOTE}")
        if res.get("caps_applied"):
            st.markdown("**Why this is not fully supported**")
            for cap in res["caps_applied"]:
                st.markdown(f"- {cap}")
        if res.get("limitations"):
            with st.expander("Limitations of the evidence used"):
                for lim in res["limitations"]:
                    st.markdown(f"- {lim}")
    with right:
        if res["claim"].get("latitude") not in (None, ""):
            _map(rec, res, radius)
        else:
            st.info("This claim has no resolved place, so there is nothing to map.")

    st.markdown(f"#### Observations &nbsp; {badge(kind)}", unsafe_allow_html=True)
    table = _evidence_table(res["records"], kind)
    if len(table):
        sat = table[table.source.str.contains("FIRMS")]
        env = table[~table.source.str.contains("FIRMS")]
        t1, t2 = st.tabs([f"NASA satellite evidence ({len(sat)})", f"Environmental evidence ({len(env)})"])
        with t1:
            st.dataframe(sat, width="stretch", hide_index=True, height=260) if len(sat) else st.caption(
                "No satellite observation is attached to this claim.")
        with t2:
            st.dataframe(env, width="stretch", hide_index=True, height=260) if len(env) else st.caption(
                "No gauge, storm-report, sensor or reanalysis observation is attached to this claim.")
        st.download_button("Download these observations (CSV)", table.to_csv(index=False).encode(),
                           file_name=f"observations_{cid}.csv", mime="text/csv")
    else:
        st.caption("No observation is available for these settings. This is missing data, not a finding about "
                   "the claim.")


# ------------------------------------------------------------------ results
def _ci_line(table):
    styles = {"true": ("claimed place and date", "#2e7d32"), "wrong_place": ("220 km away", "#c62828"),
              "wrong_time": ("30 days earlier", "#f9a825"), "wrong_year": ("365 days earlier", "#8e6bbf"),
              "unrelated_event_flood": ("flood claims (unrelated event)", "#1f77b4")}
    fig = go.Figure()
    for cond, t in table.items():
        vals = t["by_radius_km"]
        if any(v["rate"] is None for v in vals.values()):
            continue
        label, color = styles.get(cond, (cond, "#888"))
        fig.add_trace(go.Scatter(
            x=[int(r) for r in vals], y=[v["rate"] for v in vals.values()], mode="lines+markers",
            name=f"{label} (n={t['usable']})", line=dict(color=color),
            error_y=dict(type="data", symmetric=False, array=[v["ci95"][1] - v["rate"] for v in vals.values()],
                         arrayminus=[v["rate"] - v["ci95"][0] for v in vals.values()])))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="matching radius (km), 48 h window",
                      yaxis_title="share with a FIRMS detection", yaxis_range=[0, 1],
                      xaxis=dict(tickvals=list(vo.RADII_KM)), legend=dict(orientation="h", y=-0.25))
    return fig


def results(d=None):
    st.title("Experimental results")
    ladder = _json(dd.EVAL / "week9_ladder.json")
    labels = (ladder or {}).get("human_labels") or _json(dd.EVAL / "reviewer_agreement.json") or {}
    if not labels.get("gold_labels"):
        st.warning("No accuracy, precision or recall is reported for verification outcomes: "
                   f"{labels.get('gold_labels', 0)} of {labels.get('claims_in_queue', 0)} queued claims have a "
                   "human-verified label. The sections below report what was measured: outcome distributions, "
                   "negative controls, and accuracy for the two stages that do have labels (event type, place).")
    t_ladder, t_ctl, t_events, t_place, t_perf, t_cases = st.tabs(
        ["Method comparison", "Thresholds and controls", "Event classification", "Place extraction",
         "System performance", "Example cases"])

    with t_ladder:
        if not ladder:
            _missing("Method comparison", "python src/final_experiments.py ladder")
        else:
            scope = st.radio("Claims", ["all_claims", "wildfire_claims"], horizontal=True, key="res_scope",
                             format_func=lambda s: s.replace("_", " "))
            block = ladder[scope]
            long = pd.DataFrame([{"configuration": v["description"], "outcome": vo.LABELS[o], "key": o, "claims": n}
                                 for v in block.values() for o, n in v["outcomes"].items() if n])
            fig = px.bar(long, x="claims", y="configuration", color="key", orientation="h",
                         color_discrete_map=COLORS, hover_data=["outcome"])
            fig.for_each_trace(lambda t: t.update(name=vo.LABELS.get(t.name, t.name)))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="",
                              yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.3, title=""))
            st.plotly_chart(fig, width="stretch")
            table = pd.DataFrame([{"configuration": v["description"], "checkable claims": v["checkable_claims"],
                                   "supported": v["outcomes"]["SUPPORTED"], "supported rate": v["supported_rate"],
                                   "abstention rate": v["abstention_rate"],
                                   "agreement with full evidence": v["agreement_with_full_evidence"],
                                   "supported here, not with full evidence":
                                       v["supported_here_but_not_with_full_evidence"],
                                   "µs per claim": ladder["performance"][k]["microseconds_per_claim"]}
                                  for k, v in block.items()])
            st.dataframe(table, width="stretch", hide_index=True)
            for note in ladder.get("notes", []):
                st.caption(note)

    with t_ctl:
        controls = _json(dd.EVAL / "week9_firms_controls.json")
        if not controls or not controls.get("match_rates"):
            _missing("FIRMS negative controls", "python src/firms_controls.py --max-keys 200")
        else:
            st.markdown("Real wildfire claims are matched against the NASA FIRMS archive for their own dates, and "
                        "again after moving the claim in space or time. If controls match as often as the true "
                        "claims, a match says little.")
            st.plotly_chart(_ci_line(controls["match_rates"]), width="stretch")
            dsg = controls["design"]
            st.caption(f"{controls['wildfire_place_days_sampled']} distinct wildfire place-days and "
                       f"{controls['flood_place_days_sampled']} flood place-days; {controls['requests_sent']} archive "
                       f"requests, {controls['failed_requests']} failed (excluded, not counted as 'no fire'). "
                       f"Window {dsg['window_hours']:.0f} h. Bars are 95% Wilson intervals. "
                       f"Generated {controls['generated_at']}.")
            cov = controls.get("coverage_control") or {}
            if cov.get("outcomes"):
                st.markdown(f"**Coverage control.** Asking for {cov['query_date']}, before the VIIRS and MODIS "
                            f"archives begin, returned `{cov['firms_status']}` for {cov['claims']} claims. Outcomes: "
                            f"`{cov['outcomes']}`; contradicted: **{cov['contradicted']}**.")
        radius = _json(dd.EVAL / "week9_radius_outcomes.json")
        if radius:
            st.subheader("Outcome of wildfire claims by matching radius")
            rdf = pd.DataFrame([{"radius_km": int(r), **{vo.LABELS[o]: v[o] for o in vo.OUTCOMES}, "complete": v["complete"]}
                                for r, v in radius["by_radius_km"].items()])
            st.dataframe(rdf, width="stretch", hide_index=True)
            st.caption("Recomputed from stored detections (a 0.25 degree box around each claim), so the 50 km row "
                       "is a lower bound.")
        lsr = _json(dd.EVAL / "control_results.json")
        if lsr and lsr.get("match_rate"):
            st.subheader("Storm-report controls (Week 8)")
            st.dataframe(pd.DataFrame([{"condition": k, **{x: v[x] for x in ("matched", "rate")},
                                        "ci95": str(v["ci95"])} for k, v in lsr["match_rate"].items()]),
                         width="stretch", hide_index=True)
            st.caption(f"{lsr['claims']} claims, {lsr['radius_km']} km. {lsr['design']}.")

    with t_events:
        ev = _json(dd.EVAL / "week9_event_classification.json")
        if not ev or ev.get("status") != "ok":
            _missing("Event classification experiment", "python src/final_experiments.py events")
        else:
            st.markdown(f"Event type on **{ev['tweets']:,} HumAID tweets** with dataset-provided labels. "
                        f"{ev['split']['method'].capitalize()}.")
            names = {"rule_based_env_terms": "Rules (untrained)",
                     "tfidf_logreg_event_holdout_test": "TF-IDF + logistic regression, unseen events (test)",
                     "tfidf_logreg_validation_seen_events": "TF-IDF + logistic regression, validation (seen events)",
                     "tfidf_logreg_random_split_for_comparison": "TF-IDF + logistic regression, random split (leaky)"}
            st.dataframe(pd.DataFrame([{"system": names[k], "n": s["n"], "accuracy": s["accuracy"],
                                        "macro F1": s["macro_f1"],
                                        **{f"{c} F1": s["per_class"][c]["f1"] for c in s["per_class"]}}
                                       for k, s in ev["systems"].items()]), width="stretch", hide_index=True)
            pick = st.selectbox("Per-class detail", list(names), format_func=names.get, index=1, key="res_ev_sys")
            s = ev["systems"][pick]
            a, b = st.columns(2)
            a.dataframe(pd.DataFrame(s["per_class"]).T, width="stretch")
            classes = list(s["per_class"])
            cm = s["confusion_matrix"]
            preds = classes + (["none"] if any("none" in v for v in cm.values()) else [])
            fig = px.imshow([[cm[g].get(p, 0) for p in preds] for g in classes], x=preds, y=classes, text_auto=True,
                            color_continuous_scale="Blues", labels=dict(x="predicted", y="HumAID event class"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
            b.plotly_chart(fig, width="stretch")
            st.dataframe(pd.DataFrame([{"held-out event": e, **{k: v for k, v in x.items()
                                                                if k != "trained_on_events_of_same_class"},
                                        "same-class training events": len(x["trained_on_events_of_same_class"])}
                                       for e, x in ev["per_event"].items()]), width="stretch", hide_index=True)
            for lim in ev.get("limitations", []):
                st.caption(lim)

    with t_place:
        ner = dd.EVAL / "ner_model_comparison.csv"
        if not ner.exists():
            _missing("Place-extraction comparison", "python src/nlp_batch.py compare")
        else:
            df = pd.read_csv(ner)
            st.markdown("Place extraction on 100 HumAID tweets whose place was labelled by the project annotator.")
            st.dataframe(df, width="stretch", hide_index=True)
        geo = _json(dd.EVAL / "week7_geocode_summary.json")
        if geo:
            st.caption(f"Geocoding of the same {geo['n']} tweets (Week 7): resolver exact {geo['resolver']['exact']}, "
                       f"partial {geo['resolver']['partial']}, incorrect {geo['resolver']['incorrect']}, "
                       f"missing {geo['resolver']['missing']}; within 25 km of the labelled place: "
                       f"{geo['resolver']['within_25km']}.")

    with t_perf:
        summ = _json(dd.EVAL / "pipeline_research_summary.json") or _json(dd.EVAL / "pipeline_demo_summary.json")
        if not summ:
            _missing("Pipeline run summary", "python src/pipeline.py --profile research")
        else:
            hw = summ["hardware"]
            c = st.columns(5)
            c[0].metric("Posts processed", f"{summ['counts']['valid_posts']:,}")
            c[1].metric("Wall time (s)", summ["wall_seconds"])
            c[2].metric("Peak memory (MB)", summ["peak_rss_mb"])
            c[3].metric("Geographic resolution", f"{100 * (summ['rates']['geographic_resolution_rate_checkable'] or 0):.1f}%")
            c[4].metric("Evidence retrieval", f"{100 * (summ['rates']['evidence_retrieval_rate_checkable'] or 0):.1f}%")
            st.caption(f"Profile '{summ['profile']}' on {hw.get('platform')} · {hw.get('cpu_count')} CPUs · "
                       f"{hw.get('ram_gb')} GB RAM · device {summ['config']['device']} · MPS {hw.get('mps')} · "
                       f"CUDA {hw.get('cuda')} · started {summ['started_at']}. Rates are over checkable claims.")
            st.dataframe(pd.DataFrame(summ["stages"])[["stage", "records", "written", "skipped_done", "failed",
                                                       "seconds", "rss_mb_after"]], width="stretch", hide_index=True)
        st.caption("Scaling and device benchmarks are on the HPC benchmarks page.")

    with t_cases:
        ex = _json(dd.EVAL / "week9_examples.json")
        if not ex or not ex.get("cases"):
            _missing("Example cases", "python src/final_experiments.py examples")
        else:
            spec = ex.get("wildfire_match_specificity")
            if spec:
                st.markdown(f"**How specific is a wildfire match?** Of {spec['place_days_matched_at_25km']} "
                            f"place-days with a detection within 25 km, {spec['also_matched_30_days_earlier']} also "
                            f"matched 30 days earlier and {spec['also_matched_365_days_earlier']} a year earlier; "
                            f"{spec['matched_in_neither_control']} matched in neither control.")
            st.subheader("Most frequent reasons for each outcome")
            st.dataframe(pd.DataFrame(ex["abstention_reasons_top"]), width="stretch", hide_index=True)
            st.subheader("Representative cases")
            pick = st.selectbox("Outcome", [o for o in OUTCOME_ORDER if ex["cases"].get(o)], format_func=vo.LABELS.get,
                                key="res_case")
            for case in ex["cases"][pick]:
                st.markdown(f"**{case['claim_id']}** · {case['category']} · {case['place']} · {case['event_date']}")
                st.write(case["explanation"])
            st.caption(ex["note"])


# ----------------------------------------------------- limitations and export
def _zip_results():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dd.EVAL.glob("week9_*")) + sorted(dd.EVAL.glob("pipeline_*")) + [dd.EVAL / "dataset_audit.json"]:
            if p.exists():
                z.write(p, p.name)
    return buf.getvalue()


def limitations(d=None):
    st.title("Limitations and exports")
    st.subheader("Research limitations")
    for title, body in LIMITATIONS:
        st.markdown(f"**{title}.** {body}")
    st.subheader("Exports")
    st.caption("Exports contain post ids, places, dates and outcomes. They contain no post text, author ids or "
               "handles.")
    rows = _fusion_rows()
    c1, c2, c3 = st.columns(3)
    if rows:
        cols = ["claim_id", "category", "outcome", "outcome_label", "outcome_reason", "verdict",
                "heuristic_evidence_score", "n_records", "n_supporting", "location_text", "display_name", "latitude",
                "longitude", "event_date", "location_granularity"]
        df = pd.DataFrame([{k: r.get(k) for k in cols} for r in rows])
        c1.download_button("Verification outcomes (CSV)", df.to_csv(index=False).encode(),
                           file_name="verification_outcomes.csv", mime="text/csv")
    else:
        c1.caption("Outcomes not generated yet.")
    c2.download_button("Experiment results (ZIP of JSON/CSV)", _zip_results(), file_name="week9_10_results.zip",
                       mime="application/zip")
    geo = dd.DATA / "exports" / "events_public.geojson"
    if geo.exists():
        c3.download_button("Event-level GeoJSON (generalized)", geo.read_bytes(), file_name="events_public.geojson",
                           mime="application/geo+json")
    audit = _json(dd.EVAL / "dataset_audit.json")
    if audit:
        st.subheader("Data inventory")
        st.dataframe(pd.DataFrame([{"corpus": k, "provenance": v.get("provenance"), "records": v.get("records"),
                                    "source": v.get("source") or v.get("note"),
                                    "restriction": v.get("restriction", "")}
                                   for k, v in audit["corpora"].items()]), width="stretch", hide_index=True)
        st.download_button("Dataset audit (JSON)", json.dumps(audit, indent=2).encode(),
                           file_name="dataset_audit.json", mime="application/json")
