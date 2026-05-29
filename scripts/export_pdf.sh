#!/usr/bin/env bash
# Export notebook to PDF (webpdf — no LaTeX required; works in browser export alternative).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

NB="notebooks/price_forecast_case_study.ipynb"
OUT="notebooks/price_forecast_case_study.pdf"

"${ROOT}/.venv/bin/pip" install -q 'nbconvert[webpdf]' 2>/dev/null || true
"${ROOT}/.venv/bin/playwright" install chromium 2>/dev/null || true

"${ROOT}/.venv/bin/jupyter" nbconvert --to webpdf "${NB}" --output-dir notebooks/
echo "Wrote ${ROOT}/${OUT}"
