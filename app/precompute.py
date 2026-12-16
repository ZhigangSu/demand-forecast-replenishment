"""Precompute small data files for the Streamlit demo (app/streamlit_app.py).

The app must open fast and never retrain on page load, so everything it
shows is computed here, offline, with the exact milestone 1-3 code paths
and parameters (nothing retuned):

1. data/holdout_forecasts.csv -- last-28-days holdout, per SKU per day:
   actual vs MA28 vs LightGBM one-step-ahead forecast (milestone 2 model,
   retrained exactly as src/model.py does; WAPE asserted against the
   published 82.63% / 91.38%).
2. data/sim_inputs.csv -- replenishment simulation inputs for lead
   times 3 / 7 / 14 days: per SKU per sim day, actual demand, MA28 and
   LightGBM lead-time-demand forecasts, and each method's per-SKU sigma_e.
   Lead time 7 reproduces milestone 3 v2 exactly (asserted against
   reports/milestone3_replenishment_v2.json). Lead times 3 and 14 are NOT
   approximations of the 7-day model: the direct multi-horizon model is
   retrained with the label = next-L-days demand sum, same parameters,
   same leakage rules (training target windows end before the period
   being forecast; 56 sigma origins ending before the sim period).
3. data/sku_labels.csv -- StockCode + product description for the picker.

Run:  python app/precompute.py     (needs data/sku_day_panel_top50.parquet
and data/online_retail_II.xlsx, i.e. after src/baseline.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import FEATURES, add_features, train  # noqa: E402

PANEL = ROOT / "data" / "sku_day_panel_top50.parquet"
OUT = Path(__file__).resolve().parent / "data"
HOLDOUT_DAYS = 28
SIM_DAYS = 180
SIGMA_ORIGINS = 56
LEAD_TIMES = (3, 7, 14)


def wape(actual: pd.Series, pred: np.ndarray) -> float:
    return round(100 * np.abs(actual.to_numpy() - pred).sum()
                 / actual.sum(), 2)


def holdout_forecasts(panel: pd.DataFrame) -> pd.DataFrame:
    """Milestone 2 exactly: tweedie (chosen on validation), retrained on
    everything before the holdout, scored once on the last 28 days."""
    feat = add_features(panel)
    feat = feat.dropna(subset=["lag_28", "roll_mean_28"]).reset_index(drop=True)
    test_start = feat["date"].max() - pd.Timedelta(days=HOLDOUT_DAYS - 1)
    test = feat[feat["date"] >= test_start].copy()
    model = train(feat[feat["date"] < test_start], "tweedie")
    test["lgbm"] = np.clip(model.predict(test[FEATURES]), 0, None)
    assert wape(test["demand"], test["lgbm"].to_numpy()) == 82.63
    assert wape(test["demand"], test["ma_28"].to_numpy()) == 91.38
    out = test.rename(columns={"demand": "actual", "ma_28": "ma28"})
    return out[["StockCode", "date", "actual", "ma28", "lgbm"]] \
        .sort_values(["StockCode", "date"]).reset_index(drop=True)


def train_direct(train_df: pd.DataFrame) -> lgb.LGBMRegressor:
    """Milestone-2 parameters unchanged; label is next-L-days demand sum.
    (Same function as src/replenishment_v2.py, generalised over L.)"""
    model = lgb.LGBMRegressor(
        objective="tweedie", n_estimators=600, learning_rate=0.03,
        num_leaves=31, min_child_samples=40, subsample=0.9,
        subsample_freq=1, colsample_bytree=0.9, random_state=42, verbose=-1)
    model.fit(train_df[FEATURES], train_df["lead_demand"],
              categorical_feature=["sku"])
    return model


def sim_inputs_for_lead_time(panel: pd.DataFrame, lead: int) -> pd.DataFrame:
    """Milestone 3 v2 protocol generalised to an arbitrary lead time L:
    forecast target = sum of demand over the next L days for both methods;
    sigma_e per SKU from 56 origins whose target windows end before the
    sim period; sim model retrained on rows usable before the sim period.
    """
    dates = np.sort(panel["date"].unique())
    sim_start = pd.Timestamp(dates[-SIM_DAYS])
    last_sigma_origin = sim_start - pd.Timedelta(days=lead)
    sigma_origin_start = last_sigma_origin - pd.Timedelta(
        days=SIGMA_ORIGINS - 1)

    feat = add_features(panel)
    feat["lead_demand"] = feat.groupby("StockCode")["demand"].transform(
        lambda s: s.rolling(lead).sum().shift(-(lead - 1)))
    feat = feat.dropna(subset=["lag_28", "roll_mean_28"]).reset_index(drop=True)
    feat["ma28_lead"] = lead * feat["ma_28"]

    def usable_train(cutoff: pd.Timestamp) -> pd.DataFrame:
        rows = feat[feat["date"] < cutoff - pd.Timedelta(days=lead - 1)]
        return rows.dropna(subset=["lead_demand"])

    model_a = train_direct(usable_train(sigma_origin_start))
    sigma_rows = feat[(feat["date"] >= sigma_origin_start)
                      & (feat["date"] <= last_sigma_origin)].copy()
    sigma_rows["lgbm_lead"] = np.clip(
        model_a.predict(sigma_rows[FEATURES]), 0, None)

    model_b = train_direct(usable_train(sim_start))
    sim = feat[feat["date"] >= sim_start].copy()
    sim["lgbm_lead"] = np.clip(model_b.predict(sim[FEATURES]), 0, None)

    for method in ("ma28_lead", "lgbm_lead"):
        err = sigma_rows["lead_demand"] - sigma_rows[method]
        sigma = err.groupby(sigma_rows["StockCode"]).std(ddof=1)
        sim[f"sigma_{method}"] = sim["StockCode"].map(sigma)

    sim["lead_time"] = lead
    cols = ["lead_time", "StockCode", "date", "demand",
            "ma28_lead", "lgbm_lead", "sigma_ma28_lead", "sigma_lgbm_lead"]
    return sim[cols].sort_values(["StockCode", "date"]).reset_index(drop=True)


def simulate(sim: pd.DataFrame, target: np.ndarray, lead: int) -> dict:
    """Same engine as src/replenishment.py, lead time parameterised.
    Used here only to assert lead-time-7 results match the published v2."""
    total_demand = total_filled = on_hand_sum = 0.0
    stockout_days = n_rows = 0
    df = sim.assign(target=target)
    for _, g in df.groupby("StockCode", sort=False):
        demand = g["demand"].to_numpy(dtype=float)
        tgt = g["target"].to_numpy(dtype=float)
        on_hand = tgt[0]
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
        "fill_rate_pct": round(100 * total_filled / total_demand, 2),
        "avg_on_hand_per_sku_day": round(on_hand_sum / n_rows, 1),
        "stockout_sku_days": int(stockout_days),
    }


def sku_labels(panel: pd.DataFrame) -> pd.DataFrame:
    xlsx = ROOT / "data" / "online_retail_II.xlsx"
    frames = []
    for sheet in (0, 1):
        frames.append(pd.read_excel(
            xlsx, sheet_name=sheet, usecols=["StockCode", "Description"]))
    desc = (pd.concat(frames).dropna()
            .assign(StockCode=lambda d: d["StockCode"].astype(str).str.strip(),
                    Description=lambda d: d["Description"].astype(str).str.strip())
            .drop_duplicates("StockCode"))
    skus = pd.DataFrame({"StockCode": sorted(panel["StockCode"].unique())})
    out = skus.merge(desc, on="StockCode", how="left")
    out["Description"] = out["Description"].fillna("")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL).sort_values(["StockCode", "date"])

    hold = holdout_forecasts(panel)
    hold.to_csv(OUT / "holdout_forecasts.csv", index=False)
    print(f"holdout_forecasts.csv: {len(hold)} rows, "
          f"WAPE lgbm={wape(hold['actual'], hold['lgbm'].to_numpy())} "
          f"ma28={wape(hold['actual'], hold['ma28'].to_numpy())}")

    sims = pd.concat([sim_inputs_for_lead_time(panel, lead)
                      for lead in LEAD_TIMES], ignore_index=True)
    sims.to_csv(OUT / "sim_inputs.csv", index=False, float_format="%.4f")
    print(f"sim_inputs.csv: {len(sims)} rows, lead times {LEAD_TIMES}")

    # Assert lead-time-7 reproduces the published milestone-3 v2 numbers.
    published = json.loads(
        (ROOT / "reports" / "milestone3_replenishment_v2.json").read_text())
    sim7 = sims[sims["lead_time"] == 7]
    for method in ("ma28_lead", "lgbm_lead"):
        for level, z in ((90, 1.2816), (95, 1.6449), (99, 2.3263)):
            target = (sim7[method] + z * sim7[f"sigma_{method}"]).to_numpy()
            got = simulate(sim7, target, 7)
            want = published["results"][f"{method}@{level}"]
            for key in got:
                assert got[key] == want[key], (method, level, key, got, want)
    print("lead-time-7 simulation matches milestone3 v2 report exactly")

    labels = sku_labels(panel)
    labels.to_csv(OUT / "sku_labels.csv", index=False)
    print(f"sku_labels.csv: {len(labels)} SKUs, "
          f"{(labels['Description'] != '').sum()} with descriptions")


if __name__ == "__main__":
    main()
