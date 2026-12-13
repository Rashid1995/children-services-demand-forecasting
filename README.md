# Children's Services Demand Forecasting

**Forecasting children in need demand across English local authorities — and testing honestly whether machine learning beats simply assuming next year looks like this year.**

An independently developed portfolio project by Rashid Al-Mahmud, a Data Scientist working in UK local government. It is not employer work and uses only published open data.

![Trend](reports/figures/trend.svg)

## Executive summary

Children's social care leaders must plan social-worker capacity, assessment throughput and budgets a year or more ahead, yet demand varies enormously between places and is only partly explained by deprivation. This project builds a reproducible panel-data forecasting system for the rate of children in need at 31 March per 10,000 children, for every upper-tier local authority in England, combining:

- **Department for Education** Children in Need statistics by local authority, 2013–2026 (2,129 authority-years, 163 authorities including predecessor geographies).
- **MHCLG English Indices of Deprivation 2019** upper-tier summaries: IMD, income, employment, education, health, crime, barriers to housing/services, living environment and IDACI (income deprivation affecting children).

Models are evaluated by **rolling-origin backtesting** (train only on years before each test year, 2021–2026, 898 predictions) — the evaluation design that matches how the forecast would actually be used, and which prevents the leakage that flatters most portfolio projects.

## Headline results (actual, reproducible)

| Model | MAE (per 10k) | RMSE | MAPE |
|---|---:|---:|---:|
| **Ridge regression** | **31.9** | 56.1 | 8.3% |
| Persistence (next year = this year) | 32.2 | 57.4 | 8.4% |
| Extra trees | 32.3 | 56.8 | 8.5% |
| Random forest | 32.9 | 59.9 | 8.6% |
| Histogram gradient boosting | 33.9 | 59.1 | 8.8% |

The honest finding matters more than a leaderboard: **demand is highly persistent, so complex models add almost nothing over last year's value.** Ridge regression wins narrowly because it shrinks noisy authority-level swings while still using deprivation and flow information. Gradient boosting — the default "advanced" choice — is worst here. Choosing the simpler, better-validated model is the senior decision, and the backtest is what proves it.

Other findings:

- Deprivation is associated with demand but does not determine it: correlation between IMD average score and the latest CIN rate is **0.40**; for IDACI, **0.37**. Two authorities with similar deprivation can have very different recorded demand, reflecting thresholds, practice, recording and service configuration as well as need.
- Permutation importance (2023 onwards) ranks last year's rate first, then IMD and income deprivation — consistent with persistence plus structural context.
- K-means segmentation (4 segments) separates a high-demand/high-deprivation group (mean rate 470 per 10k, IMD 31.8) from a lower-demand/lower-deprivation group (317 per 10k, IMD 15.8), a mid group whose demand has fallen, and two very small-population authorities (City of London, Isles of Scilly) whose rates are volatile because denominators are tiny — a data-quality lesson, not a service conclusion.
- Median authority forecast: **353 per 10k in 2027, 357 in 2028, 349 in 2029**, with 80% intervals from backtest residuals (`reports/forecasts.csv`). Intervals widen with horizon; treat point forecasts as planning scenarios, not promises.

![Backtest](reports/figures/backtest.svg)
![Segments](reports/figures/segments.svg)
![Importance](reports/figures/importance.svg)

## Business problem

A director of children's services asking "how much demand should we plan for?" needs three things: a defensible baseline forecast per authority, an uncertainty range for capacity scenarios, and peer context (are we high because of deprivation, or high relative to similar places?). This project supplies all three, with an audit trail from open data to forecast.

## Methodology

```mermaid
flowchart LR
  A[DfE Children in Need CSV] --> C[Validation & panel build]
  B[MHCLG IoD2019 upper-tier XLSX] --> C
  C --> D[Lag / rolling / flow features]
  D --> E[Rolling-origin backtest 2021-2026]
  E --> F[Model selection by MAE]
  F --> G[Recursive 3-year forecast + intervals]
  C --> H[K-means segmentation]
  G --> I[Reports & Plotly dashboard]
  H --> I
```

Features use only information available before the forecast year: lagged CIN rates (1–2 years), 3-year rolling mean, recent trend, lagged started/ended/awaiting-assessment rates, IMD domain scores and year. No same-year flows leak into the target. Missing IMD matches (2.4% of rows, mainly reorganised authorities) are median-imputed inside the pipeline, never before splitting.

## Run it

```bash
git clone https://github.com/Rashid1995/children-services-demand-forecasting.git
cd children-services-demand-forecasting
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python run_pipeline.py     # downloads open data, backtests, forecasts, writes reports/
pytest -q
open dashboard/index.html  # interactive Plotly dashboard
```

## Repository structure

```
config/        data source URLs and settings
src/           data loading, feature engineering, models, pipeline
notebooks/     exploratory walkthrough
tests/         leakage and metric unit tests
reports/       scores, forecasts, segments, figures (SVG), summary.json
dashboard/     static interactive Plotly dashboard
docs/          methodology, data dictionary, limitations, interview guide
.github/       CI running the test suite
```

## Limitations — read before quoting

- Recorded children in need reflect **identified and recorded demand**, shaped by referral behaviour, thresholds and recording practice — not underlying need alone.
- IMD is from 2019 and relative, not absolute; it is structural context, not a causal lever. Nothing here shows that changing a deprivation score changes demand.
- Authority reorganisations create predecessor/successor geographies; 30 authority-years have missing targets (including known DfE gaps) and are excluded, not invented.
- Annual data means no seasonality can be estimated; within-year operational forecasting would need monthly referrals/assessments data.
- Small-population authorities have unstable rates. Forecasts for them should be pooled or suppressed in operational use.
- This is a portfolio project on published aggregates. Operational deployment would need local case-management data, safeguarding review, equality impact assessment and human oversight. It must never be used to make decisions about individual children or families.

## Future work

Monthly referral/assessment flows for within-year forecasting; LSOA-level IDACI concentration features; hierarchical/partial-pooling models for small authorities; conformal prediction intervals; linking DfE primary-need and child-protection-plan series; a Power BI semantic model over `reports/` outputs for council BI teams.

## Data sources & licence

DfE Explore Education Statistics, Children in Need (reporting year 2026 release) and MHCLG English Indices of Deprivation 2019, both under the Open Government Licence v3.0. Full URLs in `config/config.json`; see `docs/data.md`.
