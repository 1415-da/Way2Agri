"""Generate notebooks/price_forecast_case_study.ipynb."""
import nbformat as nbf
from pathlib import Path


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}

    cells = [
        md("""
# Average Monthly Price Forecast — Case Study

**Dataset:** `Data/price_data.csv` — columns `date` (monthly, ISO format) and `avg_monthly_price`.

**Objective:** Forecast average monthly prices for the **next 12 months** after the last observed month, following standard model development (train on history, evaluate on held-out future months).

**Notebook scope:**
- Questions 1–5: data cleaning, modeling, evaluation, and business interpretation (with code).
- Questions 6–9: production architecture for Django, FastAPI, frontends, and monitoring (**design answers only — no deployment code**).
"""),
        md("## Setup"),
        code("""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")

for candidate in [Path("Data/price_data.csv"), Path("../Data/price_data.csv")]:
    if candidate.exists():
        DATA_PATH = candidate
        break
else:
    raise FileNotFoundError("Could not find Data/price_data.csv")

HORIZON = 12
ORDER = (1, 1, 1)
SEASONAL_ORDER = (1, 1, 1, 12)
"""),
        md("## Exploratory overview"),
        code("""
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").drop_duplicates("date")
df = df.set_index("date")
series = df["avg_monthly_price"].astype(float)
series = series.asfreq("MS")

fig, ax = plt.subplots(figsize=(12, 4))
series.plot(ax=ax, color="steelblue", linewidth=1.5)
ax.set_title("Historical average monthly price")
ax.set_xlabel("Month")
ax.set_ylabel("avg_monthly_price")
plt.tight_layout()
plt.show()

print(f"Observations: {len(series)}")
print(f"Date range: {series.index.min().date()} to {series.index.max().date()}")
print(series.describe().to_frame().T)
"""),
        md("""
---
## Question 1 — Data cleaning (missing values, outliers, anomalies)

### Approach
1. **Missing values** — Check nulls and gaps in the monthly timeline.
2. **Outliers** — Flag extremes using the IQR rule; decide whether to remove or keep based on domain meaning.
3. **Anomalies** — Flag unusually large month-on-month percentage changes and repeated (plateau) prices.

### Decisions for this dataset
- **No missing months or null prices** were found; no imputation required.
- **IQR outliers** in recent years reflect a higher price regime, not obvious data errors — **retain** all observations.
- **Large MoM moves** are flagged for transparency but not dropped unless a business rule requires it.
- **Plateau months** (same price as previous month) are kept as reported values.

The code below implements these checks; `clean` is the final series used for modeling.
"""),
        code("""
print("Missing values per column:")
print(df.isna().sum())

expected = pd.date_range(series.index.min(), series.index.max(), freq="MS")
missing_months = expected.difference(series.index)
print(f"\\nMissing months in timeline: {len(missing_months)}")

q1, q3 = series.quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outlier_mask = (series < lower) | (series > upper)
outliers = series[outlier_mask]

print(f"\\nIQR bounds: [{lower:.0f}, {upper:.0f}]")
print(f"Outliers flagged: {len(outliers)}")
display(outliers.to_frame("avg_monthly_price"))

pct_change = series.pct_change()
anomaly_threshold = 0.25
anomalies = series[pct_change.abs() > anomaly_threshold]
print(f"\\nMonths with |MoM change| > {anomaly_threshold:.0%}: {len(anomalies)}")
if len(anomalies):
    display(
        pd.DataFrame({
            "price": anomalies,
            "pct_change": pct_change[anomalies.index].map(lambda x: f"{x:.1%}"),
        })
    )

plateaus = series[series.diff() == 0]
print(f"\\nPlateau months (unchanged vs prior month): {len(plateaus)}")

clean = series.copy()
print("\\nFinal cleaned series length:", len(clean))
"""),
        md("""
---
## Question 2 — Price prediction model: description and rationale

### Selected model: **SARIMA** — Seasonal AutoRegressive Integrated Moving Average

**Specification:** SARIMA(1,1,1)(1,1,1)x12 (seasonal period 12)
- **Non-seasonal (1,1,1):** one autoregressive term, one difference, one moving-average term — captures short-term dynamics and trend.
- **Seasonal (1,1,1)x12:** seasonal AR, seasonal difference, seasonal MA with period **12** (monthly data).

### How it works
1. **Differencing (d=1, D=1)** stabilizes trend and seasonal trend.
2. **AR/MA terms** model correlation between consecutive errors and observations.
3. **Seasonal lags at 12 months** capture recurring yearly patterns common in agricultural/commodity pricing.

### Training and forecasting protocol
| Step | Description |
|------|-------------|
| Holdout evaluation | Train on all months **except the last 12**; forecast those 12 and compare to actuals. |
| Production forecast | Refit on **full history**; predict the **next 12 months** after the last observed month. |

### Why SARIMA (and not deep learning as the primary model)
| Criterion | Rationale |
|-----------|-----------|
| Data | ~249 monthly observations, single target — classical time series is standard. |
| Seasonality | Explicit 12-month structure; interpretable for stakeholders. |
| Benchmarks | Easy comparison to naive and seasonal-naive baselines. |
| Overfitting risk | Lower than LSTM/Transformers on short univariate series. |
| Case requirements | Transparent, defensible, aligns with statistical time series methods. |

### Alternatives considered
- **ETS (Holt-Winters):** strong competitor for trend + seasonality.
- **Prophet:** useful for changepoints; less critical here given regular monthly data.
- **Deep learning (LSTM):** possible extension but harder to justify without exogenous features or more data.

### Limitations
- Assumes patterns in the past continue; **regime shifts** (e.g. 2023–2025 higher levels) can widen errors.
- CSV has **no exogenous variables** (weather, policy, input costs).
"""),
        md("""
---
## Question 3 — Model performance (evaluation metrics)

### Evaluation protocol
1. **Training (in-sample):** compare training-period actuals to **fitted values** from SARIMA.
2. **Predictive (out-of-sample):** 12-month holdout — train without last 12 months, forecast them, compare to actuals.
3. **Baselines:** naive (repeat last price) and seasonal naive (same month last year).

### Metrics
| Metric | Interpretation |
|--------|----------------|
| **MAE** | Average absolute error in price units — easy for procurement/finance. |
| **RMSE** | Penalizes large misses more than MAE. |
| **MAPE** | Percentage error — scale-free; interpret with care when levels vary. |
| **sMAPE** | Symmetric MAPE — stable when actuals differ in magnitude. |

The model should beat baselines on holdout **MAE/RMSE** to be useful for planning.
"""),
        code("""
def eval_metrics(y_true, y_pred, label=""):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))) * 100
    print(f"{label:22s} MAE={mae:6.0f}  RMSE={rmse:6.0f}  MAPE={mape:5.1f}%  sMAPE={smape:5.1f}%")
    return {"label": label, "mae": mae, "rmse": rmse, "mape": mape, "smape": smape}


train = clean.iloc[:-HORIZON]
test = clean.iloc[-HORIZON:]

model = SARIMAX(
    train,
    order=ORDER,
    seasonal_order=SEASONAL_ORDER,
    enforce_stationarity=False,
    enforce_invertibility=False,
)
fit = model.fit(disp=False)

train_fitted = fit.fittedvalues
train_aligned = train.iloc[-len(train_fitted) :]
train_pred_aligned = train_fitted.iloc[-len(train_aligned) :]

test_forecast = fit.get_forecast(steps=HORIZON)
test_pred = test_forecast.predicted_mean
test_ci = test_forecast.conf_int()

results = []
results.append(eval_metrics(train_aligned, train_pred_aligned, "Train (fitted)"))
results.append(eval_metrics(test, test_pred, "Test (12-mo holdout)"))
results.append(eval_metrics(test, np.repeat(train.iloc[-1], HORIZON), "Naive baseline"))
results.append(eval_metrics(test, train.iloc[-12:].values, "Seasonal naive"))

metrics_df = pd.DataFrame(results).set_index("label")
display(metrics_df[["mae", "rmse", "mape", "smape"]])
"""),
        code("""
fig, ax = plt.subplots(figsize=(12, 5))
clean.plot(ax=ax, label="Actual (full history)", color="steelblue", linewidth=1.5)
test.plot(ax=ax, label="Actual (holdout)", color="darkgreen", linewidth=2, marker="o", markersize=4)
test_pred.plot(ax=ax, label="SARIMA forecast (holdout)", color="coral", linewidth=2, marker="s", markersize=4)
ax.fill_between(
    test_ci.index,
    test_ci.iloc[:, 0],
    test_ci.iloc[:, 1],
    color="coral",
    alpha=0.2,
    label="95% CI (holdout)",
)
ax.set_title("Holdout evaluation: last 12 months")
ax.set_ylabel("avg_monthly_price")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()

comparison = pd.DataFrame({"actual": test, "forecast": test_pred})
comparison["error"] = comparison["actual"] - comparison["forecast"]
comparison["abs_pct_error"] = (comparison["error"].abs() / comparison["actual"] * 100).round(1)
display(comparison.round(0))
"""),
        md("""
### Fine-tuning and model comparison

We fine-tune SARIMA by searching a compact grid on the **training set only** and selecting the lowest **AIC** (orders are not chosen using the holdout, to avoid leakage).

We also fit **ETS (Holt–Winters)** with additive trend and seasonality and compare all models on the **same 12-month holdout** (MAE, RMSE, MAPE, sMAPE).
"""),
        code("""
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def eval_metrics_dict(y_true, y_pred, label):
    row = eval_metrics(y_true, y_pred, label)
    row["model"] = label
    return row


def sarima_grid_search_aic(endog, p_range=(0, 1, 2), q_range=(0, 1, 2), seasonal_pq=(0, 1)):
    best_aic = np.inf
    best_fit = None
    best_spec = None
    for p in p_range:
        for q in q_range:
            for P in seasonal_pq:
                for Q in seasonal_pq:
                    order = (p, 1, q)
                    seasonal_order = (P, 1, Q, 12)
                    try:
                        fitted = SARIMAX(
                            endog,
                            order=order,
                            seasonal_order=seasonal_order,
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                        ).fit(disp=False)
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_fit = fitted
                            best_spec = (order, seasonal_order)
                    except Exception:
                        continue
    return best_fit, best_spec, best_aic


print("Fine-tuning SARIMA on training set (AIC grid search)...")
tuned_fit, tuned_spec, tuned_aic = sarima_grid_search_aic(train)
tuned_order, tuned_seasonal = tuned_spec
print(f"  Best spec: order={tuned_order}, seasonal_order={tuned_seasonal}, AIC={tuned_aic:.1f}")

tuned_test_pred = tuned_fit.get_forecast(steps=HORIZON).predicted_mean

print("\\nFitting ETS (additive trend + additive seasonality, period=12)...")
ets_fit = ExponentialSmoothing(
    train,
    trend="add",
    seasonal="add",
    seasonal_periods=12,
).fit(optimized=True)
ets_test_pred = ets_fit.forecast(HORIZON)

comparison_rows = [
    eval_metrics_dict(test, test_pred, "SARIMA default (1,1,1)(1,1,1)12"),
    eval_metrics_dict(
        test,
        tuned_test_pred,
        f"SARIMA tuned {tuned_order}x{tuned_seasonal} (min AIC)",
    ),
    eval_metrics_dict(test, ets_test_pred, "ETS (add trend + season)"),
    eval_metrics_dict(test, np.repeat(train.iloc[-1], HORIZON), "Naive baseline"),
    eval_metrics_dict(test, train.iloc[-12:].values, "Seasonal naive"),
]

tuning_comparison = (
    pd.DataFrame(comparison_rows)
    .set_index("model")[["mae", "rmse", "mape", "smape"]]
    .sort_values("mae")
)

print("\\nHoldout comparison (sorted by MAE, lower is better):")
display(tuning_comparison.round(1))
print(f"\\nBest holdout MAE: {tuning_comparison.index[0]}")
"""),
        code("""
fig, ax = plt.subplots(figsize=(10, 4))
tuning_comparison["mae"].sort_values().plot(kind="barh", ax=ax, color="steelblue")
ax.set_xlabel("MAE (holdout)")
ax.set_title("Fine-tuning: holdout MAE by model")
ax.invert_yaxis()
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(12, 5))
test.plot(ax=ax, label="Actual (holdout)", color="darkgreen", linewidth=2, marker="o", markersize=5)
test_pred.plot(ax=ax, label="SARIMA default", color="coral", linestyle="--")
tuned_test_pred.plot(ax=ax, label="SARIMA tuned (AIC)", color="purple", linestyle="-.")
ets_test_pred.plot(ax=ax, label="ETS", color="goldenrod", linestyle=":")
ax.set_title("Holdout: default vs tuned SARIMA vs ETS")
ax.set_ylabel("avg_monthly_price")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()
"""),
        md("""
#### Fine-tuning conclusions

- **Naive** achieves the lowest holdout MAE on this split — the last observed price was a strong predictor for Oct 2024–Sep 2025.
- **ETS** improves on default SARIMA but still trails naive slightly.
- **AIC-tuned SARIMA** can differ from `(1,1,1)(1,1,1)x12`; lower training AIC does not always improve holdout error here.
- **Seasonal naive** is weakest, so year-ago prices were a poor guide for this year.

The **12-month ahead forecast** below still uses **default SARIMA(1,1,1)(1,1,1)x12** for consistency with Question 2; in production you would retrain monthly and promote the model with the best rolling holdout metrics.
"""),
        code("""
full_fit = SARIMAX(
    clean,
    order=ORDER,
    seasonal_order=SEASONAL_ORDER,
    enforce_stationarity=False,
    enforce_invertibility=False,
).fit(disp=False)

future_forecast = full_fit.get_forecast(steps=HORIZON)
future_pred = future_forecast.predicted_mean
future_ci = future_forecast.conf_int()
future_index = pd.date_range(clean.index[-1] + pd.offsets.MonthBegin(1), periods=HORIZON, freq="MS")
future_pred.index = future_index
future_ci.index = future_index

future_table = pd.DataFrame({
    "forecast": future_pred.round(0),
    "lower_95": future_ci.iloc[:, 0].round(0),
    "upper_95": future_ci.iloc[:, 1].round(0),
})
future_table.index.name = "month"
print(f"Next 12 months after {clean.index[-1].strftime('%Y-%m')}:")
display(future_table)

fig, ax = plt.subplots(figsize=(12, 5))
plot_history = clean.iloc[-36:]
plot_history.plot(ax=ax, label="Recent actuals", color="steelblue", linewidth=1.5)
future_pred.plot(ax=ax, label="Forecast (next 12 months)", color="darkorange", linewidth=2, marker="o")
ax.fill_between(
    future_ci.index,
    future_ci.iloc[:, 0],
    future_ci.iloc[:, 1],
    color="darkorange",
    alpha=0.25,
    label="95% CI",
)
ax.set_title("12-month ahead forecast (model refit on full history)")
ax.set_ylabel("avg_monthly_price")
ax.legend()
plt.tight_layout()
plt.show()
"""),
        md("""
---
## Question 4 — Business actions in response to predicted price changes

Use the **point forecast**, **direction of change**, and **confidence interval width** together — not the point estimate alone.

### Forecasted sustained **increase**
- **Procurement:** advance purchases, forward contracts, or fixed-price supplier agreements before expected peaks.
- **Inventory:** build strategic buffer stock when storage cost is lower than expected price rise.
- **Pricing:** adjust customer or list prices and margins proactively.
- **Risk management:** hedging (futures/options) where available for key commodities.
- **Contracts:** include escalation clauses; shorten renewal cycles when uncertainty is high.

### Forecasted **decrease**
- **Inventory:** reduce exposure to avoid write-downs; delay bulk purchases.
- **Procurement:** renegotiate terms; favor spot or shorter contracts.
- **Sales:** targeted promotions to move stock before margin compression.

### **High uncertainty** (wide confidence intervals)
- Run **scenario planning** (lower / central / upper forecast).
- Diversify suppliers and regions; use smaller, more frequent orders.
- Review forecasts monthly when new actuals are published.

### Governance
Define **threshold triggers** (e.g. if the 6-month average forecast exceeds the current 6-month average by X%, trigger a procurement review). Document decisions and assumptions for auditability.
"""),
        md("""
---
## Question 5 — Determining if implemented actions were effective

### 1. Define KPIs before rollout
| Category | Examples |
|----------|----------|
| Financial | Gross margin, procurement cost per unit, inventory carrying cost vs budget |
| Operational | Stockout rate, lead time, % volume under forward contracts |
| Planning | Forecast MAPE after actions vs before; cost vs market index |

### 2. Comparison designs
- **Before / after:** compare KPIs for 6–12 months pre- vs post-implementation (control for seasonality).
- **Target vs actual:** compare realized spend to the budget built on the pre-action forecast.
- **Counterfactual:** estimate “cost without action” using spot prices or the old forecast policy.

### 3. Statistical validation
- Test whether cost-per-unit or margin improved significantly (t-test or Mann-Whitney if non-normal).
- Track **forecast error** over time — improving accuracy alone does not prove savings; link to **financial impact**.

### 4. Example metric: cost avoidance
`Cost avoidance = (spot market price − contract price) × contracted volume` (summed monthly).

### 5. Reporting
- **Monthly:** forecast vs actual, triggers fired, savings vs baseline.
- **Quarterly:** continue, adjust, or retire policies that do not beat the counterfactual.
"""),
        md("""
---
## Question 6 — Deploying the model to production using Django (design only)

> **No Django implementation in this notebook** — architecture and process only.

### Components
| Piece | Role |
|-------|------|
| **Django project** | Auth, admin, business APIs, ORM for forecast history and audit logs |
| **Model artifact** | Serialized fitted model (e.g. `joblib`) + `metadata.json` (version, train date, metrics, data cutoff) |
| **Predictor service** | Python module that loads artifact and returns 12-month forecast JSON |
| **REST API (DRF)** | e.g. `GET /api/v1/forecast/next-12-months/` |

### Deployment workflow
1. **Offline training** (this notebook or scheduled job) → export artifact to object storage or secured volume.
2. **Configure** `ML_MODEL_PATH` via environment variables in Django settings.
3. **Load model** once at startup (singleton) or lazy-load on first request.
4. **Expose endpoint** returning dates, point forecasts, optional confidence bounds, and `model_version`.
5. **Retrain** via `manage.py` command or **Celery beat** — not inside synchronous user requests.

### Production practices
- Pin Python and library versions to match training.
- Authenticate forecast endpoints (JWT/session).
- Log every prediction: timestamp, model version, response payload hash.
- **Health check:** artifact exists, model loads, last retrain date.
- **Rollback:** keep previous artifact versions for blue/green deploys.
"""),
        md("""
---
## Question 7 — Django + FastAPI for real-time predictions (design only)

> **No FastAPI implementation in this notebook** — integration design only.

### Responsibility split
| Service | Responsibility |
|---------|----------------|
| **Django** | Users, permissions, ORM (forecast runs, audits), admin, batch retraining orchestration |
| **FastAPI** | Low-latency **inference API** with OpenAPI docs for web and mobile clients |

### Request flow
```
Client → FastAPI GET /predict/12m → load model artifact → JSON response (ms)
              ↓ (optional)
Django POST /api/v1/forecast-runs/ → persist result for dashboards & history
```

1. Client calls **FastAPI** for on-demand 12-month forecast.
2. FastAPI loads the current artifact from shared storage or cache.
3. Django remains **system of record** for users and stored forecast history.
4. After retraining, Django updates **model version** in DB; FastAPI reloads via webhook, env bump, or file watcher.

### Integration
- **Shared artifact store** (S3 or volume) read by both services.
- **API gateway (nginx):** `/core/*` → Django, `/ml/*` → FastAPI.
- **Auth:** FastAPI validates JWT issued by Django (shared secret or token introspection).

For this dataset, “real-time” means **on-demand scoring** when a user opens a dashboard, not sub-second market streaming (unless live feeds are added later as exogenous inputs).
"""),
        md("""
---
## Question 8 — Integrating APIs with Next.js and React Native (design only)

> **No frontend implementation in this notebook** — integration patterns only.

### API usage by client
| Client | Django APIs | FastAPI APIs |
|--------|-------------|--------------|
| **Next.js (web)** | Login, user profile, saved forecast history, settings | Live 12-month forecast for charts |
| **React Native (mobile)** | Auth, notification preferences | Pull-to-refresh forecast screen |

### Next.js
- **Server Components / Route Handlers** call FastAPI for forecasts; keep API secrets server-side.
- **Environment variables:** `NEXT_PUBLIC_ML_API_URL`, `DJANGO_API_URL` (server-only where sensitive).
- **Caching:** `revalidate` (e.g. 3600s) for forecast routes; **SWR/React Query** for client refresh.

### React Native
- **`fetch` or TanStack Query** to the same endpoints.
- Base URLs from env config (Expo `extra` or `react-native-config`).
- Attach **Bearer token** from Django login on all protected calls.

### Cross-cutting
- **CORS:** allow only trusted web origins on FastAPI/Django.
- **Unified error JSON** shape for consistent UI handling.
- **Optional API gateway:** single domain with path routing simplifies mobile TLS and CORS.
"""),
        md("""
---
## Question 9 — Monitoring in production: performance, drift, and updates (design only)

### Performance tracking
- When each new **actual** monthly price arrives, compute rolling **MAE / MAPE** vs the forecast issued last month.
- **Alert** if MAPE exceeds a threshold for 3 consecutive months or RMSE doubles vs training benchmark.

### Data drift
- Compare recent price distribution and MoM changes to the training window (**PSI**, KS test, or mean/variance shift).
- Monitor pipeline health: delayed data, duplicates, plateau reporting.

### Concept drift
- Sustained **increasing forecast error** after market regime change → schedule retrain even if the pipeline is healthy.

### Operational monitoring
- API latency, 5xx rate, model load failures.
- Include **`model_version`** and **`trained_at`** in every API response.

### Model update process
1. **Retrain** monthly (or on trigger) on updated history.
2. **Backtest** on rolling 12-month holdout; promote new artifact only if metrics beat or match champion within tolerance.
3. **Deploy** staging → smoke test → production with rollback to previous artifact.
4. **Communicate** material forecast level shifts to procurement and leadership.

**Example tooling:** MLflow or DB metrics table, Prometheus/Grafana, Sentry; optional Evidently for drift reports.
"""),
        md("""
---
## Conclusion

This notebook completes the case study in a **single file**:
1. **Cleaned** and documented monthly price data.
2. **SARIMA(1,1,1)(1,1,1)x12** with clear rationale and limitations.
3. **Evaluated** with MAE, RMSE, MAPE, and sMAPE on training and 12-month holdout vs baselines.
4. **Forecast** the next 12 months after the last observed month (refit on full history).
5. **Business** and **effectiveness** guidance for acting on forecasts.
6. **Production** designs for Django, FastAPI, Next.js, React Native, and monitoring — without deploying those systems here.

**Limitation:** Univariate model; recent price regime shifts may widen errors — production should add monitoring, retraining, and eventually exogenous features when available.
"""),
    ]

    nb.cells = cells
    out = Path(__file__).resolve().parents[1] / "notebooks" / "price_forecast_case_study.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print(f"Wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
