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
- [x] **Milestone 3 — Replenishment layer (v2, corrected ordering logic)**:
      daily-review order-up-to simulation over the last 180 days (assumed
      7-day lead time, 90/95/99% service levels). v1 scaled a one-day
      forecast ×7 into the target level, amplifying single-day spikes into
      orders and ratcheting inventory up (+50–87% vs MA28) — that pile-up
      was mostly an ordering-design artefact, not a forecast failure:
      forecasting and ordering are separate layers, and ordering must be
      driven by lead-time demand, not a single day. v2 forecasts lead-time
      demand directly (LightGBM direct multi-horizon: label = next-7-days
      sum, same parameters; MA28 = 7 × 28-day mean) with safety stock
      z·σ_e on the 7-day-sum error basis (no √7). Honest v2 result: the
      inventory gap shrinks to +9.5–22.0% vs MA28 for +0.2–1.5pp fill rate,
      but AI still does not save inventory — the direct model over-forecasts
      in the simulation period (lead-time WAPE 63.56% vs MA28 53.79%), which
      is the next thing to investigate, not tune away. See
      `reports/milestone3_replenishment_v2.md` (v1 kept for comparison in
      `reports/milestone3_replenishment.md`).
- [x] **Milestone 4 — Demo**: Streamlit dashboard (`app/streamlit_app.py`),
      three tabs — overview with the honest headline, per-SKU holdout
      forecast comparison, and an interactive replenishment simulator
      (service level 90/95/99% × lead time 3/7/14 days; each lead time's
      direct model retrained offline with the matching label, not scaled
      from the 7-day model). All inputs are precomputed into `app/data/`
      by `app/precompute.py`, so the page opens instantly and never
      retrains; lead-time-7 results reproduce the milestone-3 v2 report
      exactly. Deployment to Streamlit Community Cloud is pending the
      author's GitHub authorisation (steps below).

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
python src/replenishment.py      # v1 (flawed x7 ordering, kept for comparison)
python src/replenishment_v2.py   # v2 (direct lead-time demand forecast)
python app/precompute.py         # rebuild the demo's precomputed inputs
```

## Demo

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The demo reads only the small precomputed files in `app/data/`
(holdout forecasts, simulation inputs for lead times 3/7/14, SKU labels),
so it runs without the raw dataset and without retraining anything.

**Deploying to Streamlit Community Cloud** (free; the repo owner does
this once, it needs their GitHub authorisation):

1. Push this repo to GitHub (including `app/data/`).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and authorise Streamlit to read the repository.
3. Click **Create app**, pick this repository and branch `main`, set the
   main file path to `app/streamlit_app.py`, and deploy. Dependencies
   come from `requirements.txt`; no secrets are needed.
4. The app gets a public `*.streamlit.app` URL to put on a résumé; every
   later push to `main` redeploys it automatically.

## Key design choices

- **WAPE as primary metric, not MAPE**: 30.13% of SKU-days have zero demand —
  MAPE divides by zero and explodes on small-demand days.
- **Time-based split, never random**: random splits leak the future into training.
- **Cancellations/returns excluded**: they are not demand to forecast.
