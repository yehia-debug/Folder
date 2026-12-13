#!/bin/sh
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/pip ] || python3 -m venv .venv
echo "Checking requirements. The first run takes a few minutes..."
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -m streamlit run app.py
