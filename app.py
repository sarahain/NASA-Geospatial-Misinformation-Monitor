"""NASA Geospatial Misinformation Monitor -- Streamlit application.

Run from the repository root:

    streamlit run app.py
"""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Geospatial Misinformation Monitor", page_icon=":material/public:",
                   layout="wide", initial_sidebar_state="collapsed")

import sys  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dashboard.data import load_summary  # noqa: E402

st.markdown("""
<style>
  #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
  .block-container {padding-top: 0.6rem; padding-bottom: 2rem; max-width: 1680px;}
  [data-testid="stSidebarCollapsedControl"] {display: none;}
  h1 {font-size: 1.55rem; font-weight: 600; margin-bottom: 0.2rem;}
  h2 {font-size: 1.2rem; font-weight: 600; margin-top: 1.4rem;}
  h3, h4 {font-weight: 600;}
  div[data-testid="stMetric"] {padding: 4px 0;}
  div[data-testid="stMetricLabel"] p {font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em; color: #8b95a5;}
  div[data-testid="stMetricValue"] {font-size: 1.6rem;}
  blockquote {border-left: 3px solid #3d4756; padding: 4px 12px; margin: 6px 0; color: #d6dae2;}
  .site-header {display:flex; align-items:baseline; justify-content:space-between; border-bottom:1px solid #2a3140;
                padding: 4px 0 10px; margin-bottom: 4px;}
  .site-header .title {font-size: 1.05rem; font-weight: 600; letter-spacing: .01em;}
  .site-header .sub {font-size: 0.8rem; color: #8b95a5;}
  div[data-testid="stCaptionContainer"] {color: #8b95a5;}
</style>
""", unsafe_allow_html=True)

summary = load_summary()
stats = (f"{summary.get('annotated_posts', 0):,} posts · {summary.get('wildfire_posts_verified', 0):,} wildfire claims "
         f"checked · {summary.get('supported', 0):,} with satellite support") if summary else ""
try:
    from dashboard import final as _final  # noqa: E402
    _rows = _final._fusion_rows()
    if _rows and "outcome" in _rows[0]:
        stats = (f"{summary.get('annotated_posts', 0):,} posts · {len(_rows):,} claims assessed · "
                 f"{sum(r['outcome'] == 'SUPPORTED' for r in _rows):,} supported by observations · "
                 "0 human-reviewed")
except Exception:  # noqa: BLE001 - the header falls back to the Week 6 summary
    pass
st.markdown(f"<div class='site-header'><span class='title'>NASA Geospatial Misinformation Monitor "
            f"<span class='sub'>&nbsp; undergraduate research project</span></span>"
            f"<span class='sub'>{stats}</span></div>", unsafe_allow_html=True)


NAV = {
    "Final results": [
        st.Page("views/map_final.py", title="Verification map", url_path="verification-map", default=True,
                icon=":material/public:"),
        st.Page("views/overview_final.py", title="Research overview", url_path="research"),
        st.Page("views/investigate.py", title="Claim investigation", url_path="investigate"),
        st.Page("views/results.py", title="Experimental results", url_path="results"),
        st.Page("views/limitations.py", title="Limitations and exports", url_path="limitations"),
    ],
    "Explore": [
        st.Page("views/explorer.py", title="Evidence map (Week 6)", url_path="map-explorer"),
        st.Page("views/satellites.py", title="Satellite layers", url_path="satellites", icon=":material/satellite_alt:"),
        st.Page("views/pipeline.py", title="Pipeline", url_path="pipeline", icon=":material/account_tree:"),
    ],
    "Project": [
        st.Page("views/overview.py", title="Overview", url_path="overview"),
        st.Page("views/data.py", title="Collected data", url_path="data"),
    ],
    "Monitoring": [
        st.Page("views/unified.py", title="Unified map", url_path="unified"),
        st.Page("views/usgs.py", title="USGS water monitoring", url_path="usgs"),
        st.Page("views/science.py", title="Scientific verification", url_path="science"),
        st.Page("views/week7.py", title="Week 7 evidence trail", url_path="week7", icon=":material/troubleshoot:"),
    ],
    "Research": [
        st.Page("views/fusion.py", title="Evidence fusion", url_path="fusion", icon=":material/merge_type:"),
        st.Page("views/graph.py", title="Evidence graph", url_path="graph", icon=":material/hub:"),
        st.Page("views/research_eval.py", title="Evaluation & data quality", url_path="research-eval",
                icon=":material/science:"),
        st.Page("views/hpc.py", title="HPC benchmarks", url_path="hpc", icon=":material/memory:"),
    ],
    "Satellite evidence": [
        st.Page("views/live.py", title="Live fire map", url_path="live"),
        st.Page("views/map.py", title="Claims map", url_path="map"),
        st.Page("views/dataset.py", title="Annotated dataset", url_path="dataset"),
        st.Page("views/verification.py", title="Verification", url_path="verification"),
        st.Page("views/check.py", title="Check a claim", url_path="check"),
    ],
    "Analysis": [
        st.Page("views/claims.py", title="Claim explorer", url_path="claims"),
        st.Page("views/evaluation.py", title="Evaluation", url_path="evaluation"),
        st.Page("views/cases.py", title="Case studies", url_path="cases"),
    ],
    "Setup": [st.Page("views/sources.py", title="Data sources & keys", url_path="sources"),
              st.Page("views/health.py", title="System & API health", url_path="health")],
}

st.navigation(NAV, position="top").run()
