# Demand Forecasting + Replenishment Decision System

SKU-level daily demand forecasting with machine learning, turned into executable
replenishment decisions (safety stock, reorder point, suggested order quantity),
and validated by inventory simulation against a traditional moving-average baseline.

**Why this project:** planners don't get paid for forecast accuracy — they get paid
for not stocking out and not overstocking. This project closes the loop:
data → features → model → evaluation → inventory decision → cost/service simulation → interactive demo.

Author background: raw-materials planning with SAP/NetSuite MRP (500+ SKUs),
CPIM/CSCP certified, B.S. Computer Science (AI concentration).

## Status

- [x] **Milestone 1 — Data + baselines**: UCI Online Retail II cleaned into a
      50-SKU × 739-day demand panel; best baseline is 28-day moving average
      (WAPE 91.38% on the last-28-days holdout). See `reports/milestone1_baseline.md`.
- [x] **Milestone 2 — ML model**: LightGBM global model (one model, 50 SKUs,
      lag/rolling/calendar features). Objective chosen on the 28 days before
      the holdout (tweedie), holdout scored once: **WAPE 82.63% vs 91.38%**
      for the best baseline (28-day moving average), same rows, same
      one-step-ahead protocol. See `reports/milestone2_lightgbm.md`.
- [ ] **Milestone 3 — Replenishment layer**: forecast error → safety stock at
      90/95/99% service levels, reorder point, inventory simulation
      (stockout rate, average inventory, total cost): moving average vs ML vs perfect forecast.
- [ ] **Milestone 4 — Demo**: Streamlit dashboard, deployed.

## Data

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
(2009-12-01 – 2011-12-09). Raw transactions are not committed to this repo;
`src/baseline.py` documents the cleaning rules (cancellations/returns removed,
SKUs require ≥365 selling days to exclude one-off wholesale orders).

## Reproduce

```bash
pip install -r requirements.txt
# download online_retail_II.xlsx from UCI into data/
python src/baseline.py
python src/model.py
```

## Key design choices

- **WAPE as primary metric, not MAPE**: 30.13% of SKU-days have zero demand —
  MAPE divides by zero and explodes on small-demand days.
- **Time-based split, never random**: random splits leak the future into training.
- **Cancellations/returns excluded**: they are not demand to forecast.
