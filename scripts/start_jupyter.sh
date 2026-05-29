#!/usr/bin/env bash
# Start Jupyter with webpdf patch so File -> Download as PDF works without LaTeX.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export JUPYTER_CONFIG_DIR="${ROOT}/jupyter_config"
export PYTHONPATH="${ROOT}/jupyter_config:${PYTHONPATH:-}"
export PATH="/opt/homebrew/bin:${PATH}"

if [[ ! -d "${ROOT}/.venv" ]]; then
  echo "ERROR: .venv missing. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

exec "${ROOT}/.venv/bin/jupyter" notebook notebooks/price_forecast_case_study.ipynb "$@"
