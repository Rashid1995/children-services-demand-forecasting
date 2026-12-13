# Interview guide

## Two-minute introduction
"I built a forecasting system for children in need demand across English local authorities using DfE and MHCLG open data. The design choice I would defend first is evaluation: rolling-origin backtesting, training only on the past, because that is how the forecast would be used. The result was humbling and useful — demand is so persistent that gradient boosting lost to ridge regression and barely beat assuming next year equals this year. So the deliverable is not a fancy model; it is a defensible baseline with uncertainty intervals, deprivation context and peer segmentation that a service director could actually plan with, plus a clear statement of what the data cannot tell you."

## Likely questions
- **Why not XGBoost?** Tested gradient boosting; it overfit authority-level noise and scored worst in backtest. Model choice followed evidence.
- **Leakage?** All features lagged >=1 year; imputation inside pipelines; temporal splits only. A unit test asserts lag correctness.
- **Why is deprivation only 0.40 correlated?** Recorded demand also reflects thresholds, practice and recording. That gap is itself an insight for benchmarking.
- **Intervals?** Residual-based, horizon-scaled, labelled approximate. Conformal methods are future work.
- **Bias/ethics?** Aggregate planning only; never individual decisions. Deprivation features could stigmatise places if misused, so outputs are framed as resource-planning context with limitations attached.
- **What would you do with council data?** Monthly referrals, assessments, caseloads and workforce capacity; hierarchical pooling for small areas; forecast accuracy monitored by segment.
