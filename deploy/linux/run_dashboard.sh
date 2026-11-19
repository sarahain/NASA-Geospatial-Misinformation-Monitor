#!/usr/bin/env bash
# Start the Streamlit dashboard bound to localhost only. Reach it through an SSH
# tunnel instead of opening a public port:
#   ssh -L 8501:localhost:8501 <user>@<vm-or-login-node>   then open http://localhost:8501
# Do NOT run this on HPC compute nodes unless the centre allows interactive web
# services there (e.g. via Open OnDemand) -- that policy is UNKNOWN for Kean.
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=${PORT:-8501}
exec .venv/bin/streamlit run app.py --server.port "$PORT" --server.address 127.0.0.1 --server.headless true
