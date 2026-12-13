# Reproducibility

`python run_pipeline.py` downloads both sources from URLs in config/config.json, rebuilds the panel, backtest, forecasts, segments, figures and dashboard, and writes reports/summary.json. Random states fixed at 42. CI runs pytest on every push. Processed panel is committed for inspection; raw downloads are not.
