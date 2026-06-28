#!/bin/bash
# Double-click launcher (macOS) for the Streamlit web app.
cd "$(dirname "$0")"
source .venv/bin/activate 2>/dev/null || true
# Listen on all interfaces so others on your network can open the app (use the Network URL shown).
streamlit run web_app.py --server.address 0.0.0.0
