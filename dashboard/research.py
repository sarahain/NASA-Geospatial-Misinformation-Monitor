"""Research pages (Weeks 7-8): evidence fusion, evidence graph, evaluation and
data quality, HPC benchmarks.

Every number is read from files written by the scripts in ``src/`` and
``benchmarks/``; nothing is computed from scratch or estimated at render time.
The pages only need those files, so results produced on an HPC cluster can be
copied back and viewed on a laptop.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import data as dd
from dashboard import maps

VERDICTS = ["SUPPORTED", "PARTIALLY_SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE", "UNVERIFIABLE"]
COLORS = {"SUPPORTED": "#2e7d32", "PARTIALLY_SUPPORTED": "#9ccc65", "CONTRADICTED": "#c62828",
          "INSUFFICIENT_EVIDENCE": "#90a4ae", "UNVERIFIABLE": "#455a64"}
KIND_COLORS = {"event": "#ffb300", "claim": "#42a5f5", "observation": "#ef5350", "source": "#ab47bc"}
SCORE_NOTE = ("Scores are heuristic evidence scores. They are not calibrated against human-reviewed claims and "
              "are not probabilities that a claim is true. Verdicts are automated assessments of claims, "
              "not judgements about the people who posted them.")


def _json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except ValueError:
        return None


@st.cache_data(show_spinner=False)
def _jsonl(path, _mtime):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _fusion_rows():
    path = dd.PROCESSED / "fusion_verdicts.jsonl"
    return _jsonl(str(path), dd._mtime(path))


def _missing(what, command):
    st.info(f"{what} not found. Generate it with:")
    st.code(command, language="bash")


def _download(df, label, name):
    st.download_button(label, df.to_csv(index=False).encode(), file_name=name, mime="text/csv")


def _counts_chart(counts, title):
    df = pd.DataFrame({"verdict": [v for v in VERDICTS if counts.get(v)],
                       "claims": [counts[v] for v in VERDICTS if counts.get(v)]})
    fig = px.bar(df, x="claims", y="verdict", orientation="h", color="verdict", color_discrete_map=COLORS, title=title)
    fig.update_layout(showlegend=False, height=260, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="")
    return fig


# ------------------------------------------------------------ evidence fusion
def fusion(d):
    st.title("Evidence fusion verdicts")
    rows = _fusion_rows()
    summary = _json(dd.EVAL / "fusion_summary.json")
    if not rows or not summary:
        _missing("Fusion output", "python src/evidence_enrich.py\npython src/evidence_fusion.py --workers 4")
        return
    st.caption(SCORE_NOTE)
    cols = st.columns(len(VERDICTS))
    for col, v in zip(cols, VERDICTS):
        col.metric(v.replace("_", " ").title(), f"{summary['verdicts'].get(v, 0):,}")
    left, right = st.columns(2)
    left.plotly_chart(_counts_chart(summary["verdicts"], "All evidence retrieved to date"), use_container_width=True)
    right.plotly_chart(_counts_chart(summary["verdicts_as_posted"], "Only evidence public when the post was made"),
                       use_container_width=True)

    tab_claims, tab_tables = st.tabs(["Claims and explanations", "Summary tables"])
    df = pd.DataFrame([{k: r.get(k) for k in ("claim_id", "category", "verdict", "verdict_as_posted",
                                               "pipeline_verdict", "heuristic_evidence_score", "n_records",
                                               "location_text", "location_granularity", "event_date")} for r in rows])
    with tab_tables:
        st.subheader("Verdicts by hazard category")
        st.dataframe(pd.DataFrame(summary["by_category"]).T.reindex(columns=VERDICTS).fillna(0).astype(int),
                     use_container_width=True)
        st.subheader("Pipeline verdict (Weeks 5-6) to fusion verdict")
        st.dataframe(pd.DataFrame(summary["transitions"]), use_container_width=True, hide_index=True)
        st.subheader("Why supported claims were capped at partially supported")
        st.dataframe(pd.DataFrame(sorted(summary["cap_reasons"].items(), key=lambda kv: -kv[1]),
                                  columns=["reason", "claims"]), use_container_width=True, hide_index=True)
        _download(df, "Download verdict table (no post text)", "fusion_verdicts.csv")
        geo = dd.DATA / "exports" / "events_public.geojson"
        if geo.exists():
            st.download_button("Download event-level GeoJSON (generalized locations)", geo.read_bytes(),
                               file_name="events_public.geojson", mime="application/geo+json")

    with tab_claims:
        c1, c2, c3 = st.columns(3)
        cats = c1.multiselect("Hazard", sorted(x for x in df.category.dropna().unique()), key="fusion_cat")
        verdicts = c2.multiselect("Verdict", VERDICTS, default=["SUPPORTED", "PARTIALLY_SUPPORTED"], key="fusion_v")
        query = c3.text_input("Place contains", key="fusion_place")
        view = df
        if cats:
            view = view[view.category.isin(cats)]
        if verdicts:
            view = view[view.verdict.isin(verdicts)]
        if query:
            view = view[view.location_text.fillna("").str.contains(query, case=False, regex=False)]
        view = view.sort_values("heuristic_evidence_score", ascending=False)
        st.caption(f"{len(view):,} of {len(df):,} claims")
        st.dataframe(view.head(500), use_container_width=True, hide_index=True)
        if not len(view):
            return
        cid = st.selectbox("Claim", view.claim_id.head(500).tolist(), key="fusion_claim")
        _claim_detail(next(r for r in rows if r["claim_id"] == cid), d)


def _claim_detail(r, d):
    st.markdown(f"### {r['verdict'].replace('_', ' ')}  ·  {r.get('category')}")
    a, b, c, e = st.columns(4)
    a.metric("Heuristic evidence score", r["heuristic_evidence_score"])
    b.metric("As posted", r["verdict_as_posted"].replace("_", " ").title())
    c.metric("Independent groups", len(r.get("independent_groups_supporting") or []))
    e.metric("Place precision", f"{r.get('location_granularity')} (~{r.get('geographic_uncertainty_km')} km)")
    ann = (d or {}).get("annotated")
    if ann is not None and len(ann):
        hit = ann[ann.post_id.astype(str) == str(r["claim_id"])]
        if len(hit):
            st.markdown(f"> {hit.iloc[0].text}")
    st.write(r["explanation"])
    st.caption(f"Place: {r.get('display_name') or r.get('location_text') or 'unresolved'} · "
               f"event date: {r.get('event_date')} · posted: {r.get('published_at')} · "
               f"earlier pipeline verdict: {r.get('pipeline_verdict')}")
    if r.get("evidence"):
        ev = pd.DataFrame(r["evidence"]).drop(columns=["observation_id"], errors="ignore")
        st.dataframe(ev, use_container_width=True, hide_index=True)
    else:
        st.caption("No observation is attached to this claim.")
    if r.get("caps_applied"):
        st.markdown("**Why this is not fully supported**")
        for cap in r["caps_applied"]:
            st.markdown(f"- {cap}")
    if r.get("limitations"):
        with st.expander("Limitations of the evidence used"):
            for lim in r["limitations"]:
                st.markdown(f"- {lim}")
    if r.get("latitude") not in (None, ""):
        import folium
        from streamlit_folium import st_folium
        lat, lon = float(r["latitude"]), float(r["longitude"])
        m = maps.base_map(center=(lat, lon), zoom=9)
        folium.CircleMarker((lat, lon), radius=9, color=COLORS[r["verdict"]], fill=True, fill_opacity=0.9,
                            tooltip="claimed place").add_to(m)
        folium.Circle((lat, lon), radius=1000 * float(r.get("geographic_uncertainty_km") or 5), weight=1,
                      color=COLORS[r["verdict"]], fill=False, tooltip="place uncertainty").add_to(m)
        st_folium(m, height=360, use_container_width=True, returned_objects=[], key=f"fusion_map_{r['claim_id']}")


# ------------------------------------------------------------ evidence graph
@st.cache_resource(show_spinner=False)
def _graph(path, _mtime):
    import evidence_graph
    return evidence_graph.load(path)


def _network_figure(sub):
    import networkx as nx
    pos = nx.spring_layout(nx.Graph(sub), seed=0, k=0.6)
    fig = go.Figure()
    for relation, color in (("supports", "#2e7d32"), ("context", "#9e9e9e"), ("contradicts", "#c62828"),
                            ("about", "#ffb300"), ("from", "#ce93d8")):
        xs, ys = [], []
        for u, v, data in sub.edges(data=True):
            if data.get("relation") == relation:
                xs += [pos[u][0], pos[v][0], None]
                ys += [pos[u][1], pos[v][1], None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=1, color=color), name=relation,
                                     hoverinfo="skip"))
    for kind, color in KIND_COLORS.items():
        nodes = [n for n, data in sub.nodes(data=True) if data.get("kind") == kind]
        if not nodes:
            continue
        text = []
        for n in nodes:
            data = sub.nodes[n]
            if kind == "claim":
                text.append(f"claim · {data.get('verdict')} · score {data.get('score')}")
            elif kind == "observation":
                text.append(f"{data.get('source')} · {data.get('measurement')} · {data.get('observation_time')}")
            elif kind == "event":
                text.append(f"{n} · {data.get('n_claims')} claims")
            else:
                text.append(n)
        marker = dict(size=16 if kind == "event" else 9, color=color)
        if kind == "claim":
            marker["color"] = [COLORS.get(sub.nodes[n].get("verdict"), color) for n in nodes]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
                                 marker=marker, name=kind, text=text, hoverinfo="text"))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(visible=False),
                      yaxis=dict(visible=False), legend=dict(orientation="h"))
    return fig


def graph(d=None):
    st.title("Evidence knowledge graph")
    import evidence_graph
    path = dd.PROCESSED / "evidence_graph.json"
    summary = _json(dd.EVAL / "evidence_graph_summary.json")
    if not path.exists() or not summary:
        _missing("Evidence graph", "python src/evidence_fusion.py --workers 4\npython src/evidence_graph.py")
        return
    g = _graph(str(path), dd._mtime(path))
    st.caption("Claims, events, places, dates and observations as one graph. An observation node is shared by "
               "every claim it was matched to. Contains no post text.")
    cols = st.columns(5)
    cols[0].metric("Claims", f"{summary['nodes'].get('claim', 0):,}")
    cols[1].metric("Events", f"{summary['events']:,}")
    cols[2].metric("Multi-claim events", f"{summary['events_with_multiple_claims']:,}")
    cols[3].metric("Observations", f"{summary['nodes'].get('observation', 0):,}")
    cols[4].metric("Shared observations", f"{summary['observations_shared_by_multiple_claims']:,}")

    events = pd.DataFrame(summary["largest_events"])
    st.subheader("Largest events")
    st.dataframe(events.assign(verdicts=events.verdicts.astype(str)), use_container_width=True, hide_index=True)
    event = st.selectbox("Event", events.event.tolist(), key="graph_event")
    limit = st.slider("Claims shown", 5, 60, 25, key="graph_limit")
    sub = evidence_graph.event_subgraph(g, event, max_claims=limit)
    st.plotly_chart(_network_figure(sub), use_container_width=True)
    st.caption("Claim colour = fusion verdict. Green edges = supporting observation, grey = context.")

    st.subheader("Events whose claims reached different outcomes")
    conflicts = summary.get("conflict_examples") or []
    if conflicts:
        st.dataframe(pd.DataFrame([{**c, "verdicts": str(c["verdicts"])} for c in conflicts]),
                     use_container_width=True, hide_index=True)
        st.caption("mixed_support: some claims about the same place and time were supported and others were not, "
                   "usually because they name different places or dates within the event.")
    else:
        st.caption("None found.")

    st.subheader("Trace a claim")
    claims = [n.split(":", 1)[1] for n in sub.nodes if n.startswith("claim:")]
    if claims:
        cid = st.selectbox("Claim in this event", claims, key="graph_claim")
        st.json(evidence_graph.trace(g, cid), expanded=False)


# ------------------------------------------------- evaluation and data quality
def evaluation(d=None):
    st.title("Evaluation and data quality")
    tab_exp, tab_ctl, tab_models, tab_data, tab_src = st.tabs(
        ["Evidence experiments", "Controls and splits", "NLP models", "Dataset quality", "Evidence sources"])

    with tab_exp:
        res = _json(dd.EVAL / "experiment_results.json")
        if not res:
            _missing("Experiment results", "python src/scientific_eval.py experiments")
        else:
            labels = res["human_labels"]
            if labels.get("gold_labels"):
                st.success(f"{labels['gold_labels']} claims have settled human labels "
                           f"(Cohen's kappa {labels.get('cohen_kappa')}).")
            else:
                st.warning(f"No human labels yet: {labels['labelled_by_both']} of {labels['claims_in_queue']} "
                           "queued claims have labels from two reviewers. The tables below show how verdicts "
                           "change with the evidence allowed. No accuracy, precision or recall is reported.")
            table = pd.DataFrame([{"experiment": k, "description": v["description"], **v["verdicts"],
                                   "abstention_rate": v["abstention_rate"],
                                   "agreement_with_full_fusion": v["agreement_with_full_fusion"],
                                   **({"accuracy": v["human_evaluation"].get("accuracy"),
                                       "macro_f1": v["human_evaluation"].get("macro_f1")}
                                      if v["human_evaluation"].get("status") == "ok" else {})}
                                  for k, v in res["experiments"].items()])
            st.dataframe(table, use_container_width=True, hide_index=True)
            long = table.melt(id_vars=["experiment"], value_vars=VERDICTS, var_name="verdict", value_name="claims")
            fig = px.bar(long, x="claims", y="experiment", color="verdict", orientation="h",
                         color_discrete_map=COLORS, category_orders={"verdict": VERDICTS})
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("Sensitivity to the SUPPORTED threshold")
            st.dataframe(pd.DataFrame(res["supported_threshold_sensitivity"]).T.reindex(columns=VERDICTS).fillna(0)
                         .astype(int).rename_axis("threshold"), use_container_width=True)
            _download(table, "Download experiment table", "experiment_results.csv")

    with tab_ctl:
        ctl = _json(dd.EVAL / "control_results.json")
        if not ctl:
            _missing("Control results", "python src/scientific_eval.py controls")
        else:
            st.subheader("Wrong-place and wrong-time controls (storm reports)")
            st.caption(ctl["design"])
            rows = []
            for cat, v in ctl["by_category"].items():
                n = v.get("n", 0)
                for key in ("true", "wrong_place", "wrong_time"):
                    rows.append({"category": cat, "condition": key, "claims": n, "matched": v.get(key, 0),
                                 "match_rate": round(v.get(key, 0) / n, 3) if n else None})
            cdf = pd.DataFrame(rows)
            st.dataframe(cdf, use_container_width=True, hide_index=True)
            fig = px.bar(cdf[cdf.claims > 20], x="category", y="match_rate", color="condition", barmode="group")
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
        splits = _json(dd.EVAL / "splits.json")
        if splits:
            st.subheader("Holdout splits and leakage")
            st.dataframe(pd.DataFrame([
                {"split": name, "train": len(s.get("train", [])) or (s.get("sizes") or [None])[0],
                 "test": len(s.get("test", [])) or (s.get("sizes") or [None, None])[1], **s["leakage"]}
                for name, s in splits.items() if isinstance(s, dict)]), use_container_width=True, hide_index=True)
            st.caption("shared_events / duplicate_texts_across_split count events or identical texts that appear "
                       "on both sides. The random split is shown only to quantify the leakage it would cause.")

    with tab_models:
        path = dd.EVAL / "ner_model_comparison.csv"
        if not path.exists():
            _missing("Model comparison", "python src/nlp_batch.py compare")
        else:
            st.subheader("Location extraction on 100 human-labelled HumAID tweets")
            st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
            st.caption("exact / partial / incorrect / missing use the Week 3 scoring rule. Speeds are from one run "
                       "on the listed device and include no model-loading time.")

    with tab_data:
        q = _json(dd.EVAL / "dataset_quality.json")
        if not q:
            _missing("Dataset quality report", "python src/dedup.py --semantic")
        else:
            for key, title in (("raw_candidates", "Raw X candidates"), ("annotated_posts", "Annotated posts")):
                part = q.get(key)
                if not part:
                    continue
                st.subheader(title)
                cols = st.columns(4)
                cols[0].metric("Posts", f"{part['n']:,}")
                cols[1].metric("Exact duplicates", f"{part['exact']['redundant_posts']:,}")
                cols[2].metric("Near duplicates", f"{part['near']['redundant_posts']:,}")
                cols[3].metric("Semantic duplicates", f"{part['semantic']['redundant_posts']:,}"
                               if part.get("semantic") else "not run")
                st.caption(f"Reposts flagged: {part['reposts']} · empty texts: {part['empty_text']} · "
                           f"duplicate ids: {part['duplicate_ids']}. Duplicate counts are posts beyond the first in "
                           "each group; near and semantic counts include exact duplicates.")
            if q.get("annotated_posts"):
                st.bar_chart(pd.Series(q["annotated_posts"]["hazard_types"], name="posts"))

    with tab_src:
        status = _json(dd.EVAL / "api_status.json")
        if not status:
            _missing("Source status", "python src/api_status.py")
        else:
            st.caption(f"Checked {status['checked_at']}. 'connected' means a live request succeeded at that time.")
            st.dataframe(pd.DataFrame(status["evidence_sources"]), use_container_width=True, hide_index=True)
            st.dataframe(pd.DataFrame(status["other_services"]), use_container_width=True, hide_index=True)


# -------------------------------------------------------------- HPC benchmarks
def hpc(d=None):
    st.title("HPC benchmarks and experiment runs")
    bench_dir = dd.ROOT / "benchmarks" / "results"
    files = sorted(bench_dir.glob("benchmark_*.json")) if bench_dir.exists() else []
    if not files:
        _missing("Benchmark results", "python benchmarks/run_benchmarks.py")
    else:
        name = st.selectbox("Benchmark run", [f.name for f in files], key="bench_file")
        res = _json(bench_dir / name)
        hw = res["hardware"]
        st.caption(f"{res['label']} · {res['started_at']} · {hw.get('platform')} · {hw.get('cpu_count')} CPUs · "
                   f"{hw.get('ram_gb')} GB RAM · CUDA: {hw.get('cuda')} · MPS: {hw.get('mps')}. {res['note']}")
        fusion_rows = pd.DataFrame([r for r in res.get("fusion", []) if r.get("status") == "ok"])
        if len(fusion_rows):
            st.subheader("Evidence fusion scaling (synthetic benchmark claims)")
            st.dataframe(fusion_rows.drop(columns=["status", "data"], errors="ignore"), use_container_width=True,
                         hide_index=True)
            fusion_rows["claims"] = fusion_rows.records.map("{:,}".format)
            a, b = st.columns(2)
            a.plotly_chart(px.line(fusion_rows, x="workers", y="records_per_second", color="claims", markers=True,
                                   title="Throughput"), use_container_width=True)
            b.plotly_chart(px.line(fusion_rows, x="workers", y="speedup_vs_1_worker", color="claims", markers=True,
                                   title="Speedup vs 1 worker"), use_container_width=True)
        emb = pd.DataFrame(res.get("embedding", []))
        if len(emb):
            st.subheader("Sentence-embedding throughput by device")
            st.dataframe(emb, use_container_width=True, hide_index=True)
        if res.get("spacy"):
            st.subheader("spaCy NER")
            st.dataframe(pd.DataFrame(res["spacy"]), use_container_width=True, hide_index=True)
        if res.get("distance"):
            st.subheader("Distance computation")
            st.json(res["distance"], expanded=False)
        if res.get("storage"):
            st.subheader("Storage")
            st.json(res["storage"], expanded=False)

    st.subheader("Recorded experiment runs")
    runs_dir = dd.ROOT / "experiments" / "runs"
    runs = [_json(p) for p in sorted(runs_dir.glob("*.json"))] if runs_dir.exists() else []
    runs = [r for r in runs if r]
    if not runs:
        st.caption("No runs recorded yet.")
        return
    st.dataframe(pd.DataFrame([{"run_id": r["run_id"], "status": r["status"], "started_at": r["started_at"],
                                "seconds": r.get("wall_seconds"), "git_commit": str(r["git"].get("commit"))[:7],
                                "uncommitted_changes": r["git"].get("dirty"), "config_hash": r["config_hash"],
                                "seed": r.get("seed"), "model": r.get("model"),
                                "cpus": r["hardware"].get("cpu_count")} for r in runs]),
                 use_container_width=True, hide_index=True)
    pick = st.selectbox("Run details", [r["run_id"] for r in runs][::-1], key="run_pick")
    st.json(next(r for r in runs if r["run_id"] == pick), expanded=False)
