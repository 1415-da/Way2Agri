# Way2Agri — Monthly Price Forecast Case Study

Single Jupyter notebook covering data cleaning, SARIMA forecasting, evaluation, business recommendations, and production architecture (design only).

## Quick start

```bash
cd Way2Agri
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/price_forecast_case_study.ipynb
```

Run all cells from the **project root** (`Way2Agri/`) so `Data/price_data.csv` resolves correctly.

## Export to PDF

**File → Download as PDF** failed because **Pandoc** was missing. Fix:

1. **Stop** the running Jupyter server (Ctrl+C in the terminal).
2. **Start** with the project launcher (uses WebPDF — no LaTeX needed):

```bash
./scripts/start_jupyter.sh
```

3. In the notebook, use **File → Download as PDF** again.

**Or** export from the command line (creates `notebooks/price_forecast_case_study.pdf`):

```bash
./scripts/export_pdf.sh
```

Optional (only if you use LaTeX-based export without the launcher): `brew install pandoc tectonic`

## Contents

| File | Description |
|------|-------------|
| `Data/price_data.csv` | Historical monthly average prices |
| `notebooks/price_forecast_case_study.ipynb` | Full case study (all rubric questions) |
| `scripts/build_notebook.py` | Regenerates the notebook if needed |

## Regenerate notebook

```bash
python scripts/build_notebook.py
```
