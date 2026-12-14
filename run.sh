#!/usr/bin/env bash
# Lance le traducteur de langue des signes.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi

export GLOG_minloglevel=2
exec .venv/bin/python app.py
