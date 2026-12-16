"""Streamlit demo: Demand Forecasting + Replenishment Decision System.

Run locally:  streamlit run app/streamlit_app.py

Everything shown is precomputed offline by app/precompute.py (exact
milestone 1-3 code paths and parameters) into app/data/, so the page
opens instantly and never retrains. The replenishment simulator re-runs
the (fast) inventory simulation live from those stored forecasts when
you move the sliders.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
SERVICE_Z = {90: 1.2816, 95: 1.6449, 99: 2.3263}

st.set_page_config(page_title="Demand Forecasting + Replenishment",
                   layout="wide")


@st.cache_data
def load_holdout() -> pd.DataFrame:
    return pd.read_csv(DATA / "holdout_forecasts.csv", parse_dates=["date"],
                       dtype={"StockCode": str})


@st.cache_data
def load_sim_inputs() -> pd.DataFrame:
    return pd.read_csv(DATA / "sim_inputs.csv", parse_dates=["date"], dtype={"StockCode": str})


@st.cache_data
def load_labels() -> pd.DataFrame:
    return pd.read_csv(DATA / "sku_labels.csv", dtype={"StockCode": str})


def simulate(sim: pd.DataFrame, target: np.ndarray, lead: int) -> dict:
    """Daily-review order-up-to simulation (same engine as
    src/replenishment.py): order up to target = lead-time demand forecast
    + z * sigma_e, orders arrive after `lead` days, lost sales."""
    total_demand = total_filled = on_hand_sum = 0.0
    stockout_days = n_rows = 0
    df = sim.assign(target=target)
    for _, g in df.groupby("StockCode", sort=False):
        demand = g["demand"].to_numpy(dtype=float)
        tgt = g["target"].to_numpy(dtype=float)
        on_hand = tgt[0]  # initial inventory = first-day target level
        pipeline = np.zeros(len(g) + lead + 1)
        on_order = 0.0
        for t in range(len(g)):
            on_hand += pipeline[t]
            on_order -= pipeline[t]
            order = max(0.0, tgt[t] - on_hand - on_order)
            pipeline[t + lead] += order
            on_order += order
            filled = min(on_hand, demand[t])
            on_hand -= filled
            total_demand += demand[t]
            total_filled += filled
            on_hand_sum += on_hand
            stockout_days += int(demand[t] > filled)
            n_rows += 1
    return {
        "Fill rate (%)": round(100 * total_filled / total_demand, 2),
        "Avg on-hand (units/SKU-day)": round(on_hand_sum / n_rows, 1),
        "Stockout SKU-days": int(stockout_days),
    }


st.title("Demand Forecasting + Replenishment Decision System")
st.caption("SKU-level daily demand forecasting with machine learning, turned "
           "into executable replenishment decisions — and honestly "
           "validated by inventory simulation.")

tab_overview, tab_forecast, tab_sim = st.tabs(
    ["Overview", "Forecast comparison", "Replenishment simulator"])

# ---------------------------------------------------------------- Overview
with tab_overview:
    st.subheader("What this is")
    st.write(
        "Planners don't get paid for forecast accuracy — they get paid for "
        "not stocking out and not overstocking. This project closes the "
        "loop: forecast SKU-level daily demand with a LightGBM model, "
        "convert the forecast into safety stock and order-up-to levels, "
        "then simulate 180 days of inventory to see whether the ML "
        "forecast actually beats a traditional 28-day moving average "
        "(MA28) where it matters: fill rate vs. inventory held.")
    st.write(
        "**Data:** [UCI Online Retail II]"
        "(https://archive.ics.uci.edu/dataset/502/online+retail+ii) "
        "(2009-12-01 – 2011-12-09), cleaned into a 50-SKU × 739-day daily "
        "demand panel. Cancellations/returns removed; SKUs need ≥365 "
        "selling days so one-off wholesale orders don't pollute the panel. "
        "30.13% of SKU-days have zero demand.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Best baseline (MA28) WAPE", "91.38%",
                help="Last-28-days holdout, one-step-ahead")
    col2.metric("LightGBM WAPE", "82.63%", delta="-8.75 pp vs MA28",
                delta_color="inverse",
                help="Same holdout, same rows, scored once")
    col3.metric("Simulation verdict", "AI ≈ MA28",
                help="See Replenishment simulator tab")
    st.info(
        "**Honest headline:** the ML forecast is clearly more accurate "
        "(WAPE 82.63% vs 91.38%), but in the replenishment simulation it "
        "does **not** yet save inventory at the same service level — it "
        "holds slightly more stock for a slightly higher fill rate. The "
        "gap shrank dramatically after fixing an ordering-logic bug (see "
        "the simulator tab); the remaining gap is a systematic "
        "over-forecast in the simulation period, which is the next thing "
        "to investigate, not tune away.")

    st.subheader("Method")
    st.code(
        "Transactions ──► clean (drop cancellations/returns, ≥365 selling days)\n"
        "             ──► 50 SKU × 739-day demand panel\n"
        "             ──► baselines: naive / seasonal-naive / MA7 / MA28 / exp. smoothing\n"
        "             ──► LightGBM global model (1 model, 50 SKUs;\n"
        "                   lag + rolling + calendar features, all shifted;\n"
        "                   objective chosen on validation, holdout scored once)\n"
        "             ──► direct lead-time-demand forecast (label = next-L-days sum)\n"
        "             ──► order-up-to = lead-time forecast + z·σ_e safety stock\n"
        "             ──► 180-day inventory simulation vs MA28 and a\n"
        "                 perfect-forecast oracle (fill rate 100%, ~8 units held)",
        language=None)
    st.write(
        "**Key design choices:** WAPE as the headline metric, not MAPE "
        "(30% zero-demand days make MAPE divide by zero and explode on "
        "small days); strictly time-based splits, never random (random "
        "splits leak the future into training); one global model with SKU "
        "as a categorical feature instead of 50 separate models (pooling "
        "shares weekly seasonality across sparse series).")
    st.caption("Author background: raw-materials planning with SAP/NetSuite "
               "MRP (500+ SKUs), CPIM/CSCP certified, B.S. Computer "
               "Science (AI concentration).")

# ------------------------------------------------------- Forecast comparison
with tab_forecast:
    st.subheader("Holdout forecast: actual vs MA28 vs LightGBM")
    st.write("Last 28 days of the panel (2011-11-12 – 2011-12-09), "
             "one-step-ahead: each day is predicted only from actuals "
             "strictly before it. Pick a SKU:")

    hold = load_holdout()
    labels = load_labels()
    label_of = {r.StockCode: (f"{r.StockCode} — {r.Description.title()}"
                              if r.Description else r.StockCode)
                for r in labels.itertuples()}
    skus = sorted(hold["StockCode"].unique())
    sku = st.selectbox("SKU", skus, format_func=lambda s: label_of.get(s, s))

    one = hold[hold["StockCode"] == sku].set_index("date")
    chart = one.rename(columns={"actual": "Actual", "ma28": "MA28",
                                "lgbm": "LightGBM"})[
        ["Actual", "MA28", "LightGBM"]]
    st.line_chart(chart)

    def sku_wape(col: str) -> float:
        return 100 * (one["actual"] - one[col]).abs().sum() / one["actual"].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Actual demand (28 days)", f"{one['actual'].sum():,.0f} units")
    c2.metric("MA28 WAPE (this SKU)", f"{sku_wape('ma28'):.1f}%")
    c3.metric("LightGBM WAPE (this SKU)", f"{sku_wape('lgbm'):.1f}%")
    st.caption("Per-SKU WAPE is noisy over 28 days — the model is judged "
               "on all 50 SKUs together, below.")

    st.subheader("All 50 SKUs, same holdout rows")
    table = pd.DataFrame([
        ("Naive (yesterday)", 69.39, 116.47),
        ("Seasonal naive (same day last week)", 58.10, 97.53),
        ("Moving average, 7 days", 55.98, 93.97),
        ("Exponential smoothing (α=0.3)", 57.63, 96.74),
        ("Moving average, 28 days (best baseline)", 54.44, 91.38),
        ("LightGBM global model", 49.23, 82.63),
    ], columns=["Method", "MAE (units/day)", "WAPE (%)"])
    st.dataframe(table, hide_index=True, width='stretch')
    st.bar_chart(table.set_index("Method")["WAPE (%)"])
    st.write(
        "WAPE = total absolute error ÷ total actual demand. It stays "
        "meaningful with 30% zero-demand days, where MAPE breaks. The "
        "LightGBM objective (tweedie) was chosen on the 28 days *before* "
        "the holdout; the holdout was scored exactly once.")

# --------------------------------------------------- Replenishment simulator
with tab_sim:
    st.subheader("180-day inventory simulation: MA28 vs LightGBM")
    st.write(
        "Daily-review order-up-to policy over the last 180 days "
        "(2011-06-13 – 2011-12-09), all 50 SKUs, lost sales. Target level "
        "= lead-time demand forecast + safety stock z·σ_e, where σ_e is "
        "each method's own per-SKU forecast-error standard deviation "
        "measured out-of-sample before the simulation period.")

    col_a, col_b = st.columns(2)
    service = col_a.select_slider("Service level (%)",
                                  options=[90, 95, 99], value=95)
    lead = col_b.select_slider("Lead time (days)",
                               options=[3, 7, 14], value=7)
    st.caption(
        "Lead times 3 and 14 are not scaled approximations of the 7-day "
        "model: for each lead time L the direct model was retrained "
        "offline with label = next-L-days demand sum (same parameters, "
        "same leakage rules), and MA28 uses L × 28-day mean. Forecasts "
        "and σ_e are precomputed; moving the sliders re-runs only the "
        "inventory simulation.")

    sims = load_sim_inputs()
    sim = sims[sims["lead_time"] == lead]
    z = SERVICE_Z[service]
    results = {}
    for name, method in (("MA28", "ma28_lead"), ("LightGBM", "lgbm_lead")):
        target = (sim[method] + z * sim[f"sigma_{method}"]).to_numpy()
        results[name] = simulate(sim, target, lead)
    res = pd.DataFrame(results).T
    st.dataframe(res, width='stretch')

    chart_col1, chart_col2 = st.columns(2)
    chart_col1.bar_chart(res["Fill rate (%)"])
    chart_col1.caption("Fill rate (%) — higher is better")
    chart_col2.bar_chart(res["Avg on-hand (units/SKU-day)"])
    chart_col2.caption("Average on-hand inventory — lower is better")

    ma, ai = results["MA28"], results["LightGBM"]
    inv_diff = 100 * (ai["Avg on-hand (units/SKU-day)"]
                      / ma["Avg on-hand (units/SKU-day)"] - 1)
    st.write(
        f"At {service}% service level and {lead}-day lead time, LightGBM "
        f"holds **{inv_diff:+.1f}%** inventory vs MA28 for a fill rate of "
        f"{ai['Fill rate (%)']:.2f}% vs {ma['Fill rate (%)']:.2f}%. "
        "A perfect-forecast oracle would fill 100% holding ~8 "
        "units/SKU-day — the distance from that bound is forecast error, "
        "and most of it is demand randomness no model can remove.")

    st.subheader("The bug this project caught in itself")
    st.write(
        "Version 1 of this simulation set the target level to **7 × the "
        "one-day-ahead forecast**. That treats a single spike day as if "
        "it would repeat for the whole lead time: after a big order day, "
        "the AI's one-day forecast jumps, the ×7 amplifies the jump into "
        "the order, and because orders only go up, inventory ratcheted "
        "to +50–87% above MA28. It looked like 'AI forecasting doesn't "
        "help replenishment' — but the pile-up was mostly an "
        "**ordering-design artefact**, not a forecast failure. "
        "Forecasting and ordering are separate layers: ordering must be "
        "driven by demand *over the lead time*, not by a single day "
        "scaled up.")
    st.write(
        "Version 2 (what you're running above) forecasts lead-time "
        "demand directly. The inventory gap collapsed to roughly "
        "+10–22% at 7-day lead time, and the day-to-day swing of the "
        "target level fell from 356 to 98 units. The remaining gap is "
        "real and reported as-is: the direct model over-forecasts in "
        "this period (lead-time WAPE 63.56% vs MA28's 53.79%). Catching "
        "and fixing the v1 logic — instead of tuning parameters until "
        "the chart looked good — is the point of the exercise.")
