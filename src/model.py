"""Milestone 2: LightGBM global model, same protocol as the milestone-1 baselines.

Protocol (must stay identical to baseline.py or the comparison is meaningless):
- Same 50-SKU x 739-day panel, same last-28-days holdout, one-step-ahead:
  each test day is predicted only from actuals strictly before that day
  (lag/rolling features are all shifted, so today never sees itself).
- Model selection does NOT touch the holdout: the objective is chosen on the
  28 days immediately before the holdout (validation), then the chosen model
  is retrained on everything before the holdout and scored once on it.
- One global model for all 50 SKUs (SKU as a categorical feature), not 50
  separate models: daily SKU demand is sparse/noisy, so pooling lets SKUs
  share weekly seasonality and level effects. This is also how production
  forecasting systems are usually built.
- Features: lags (1/7/14/28), shifted rolling mean/std/max (7/28), days since
  last non-zero demand, calendar (day of week, month, weekend). No price
  feature yet: the panel kept only demand; adding price needs re-aggregating
  transactions and is noted as future work rather than faked.
- Headline metric WAPE, same reasoning as milestone 1 (30% zero-demand days).
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "sku_day_panel_top50.parquet"
OUT_DIR = ROOT / "reports"
HOLDOUT_DAYS = 28

FEATURES = [
    "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_mean_28", "roll_std_28", "roll_max_28",
    "days_since_sale", "dow", "month", "is_weekend", "sku",
]


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["StockCode", "date"]).copy()
    g = panel.groupby("StockCode")["demand"]
    for lag in (1, 7, 14, 28):
        panel[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(1)
    panel["roll_mean_7"] = shifted.groupby(panel["StockCode"]).transform(
        lambda s: s.rolling(7).mean())
    panel["roll_mean_28"] = shifted.groupby(panel["StockCode"]).transform(
        lambda s: s.rolling(28).mean())
    panel["roll_std_28"] = shifted.groupby(panel["StockCode"]).transform(
        lambda s: s.rolling(28).std())
    panel["roll_max_28"] = shifted.groupby(panel["StockCode"]).transform(
        lambda s: s.rolling(28).max())

    def days_since_sale(s: pd.Series) -> pd.Series:
        # Days since the last non-zero demand strictly before today.
        out, gap = [], np.nan
        for v in s.shift(1):
            out.append(gap)
            gap = 1 if v > 0 else (gap + 1 if not np.isnan(gap) else np.nan)
        return pd.Series(out, index=s.index)

    panel["days_since_sale"] = panel.groupby("StockCode")["demand"].transform(days_since_sale)
    panel["dow"] = panel["date"].dt.day_of_week
    panel["month"] = panel["date"].dt.month
    panel["is_weekend"] = (panel["dow"] >= 5).astype(int)
    panel["sku"] = panel["StockCode"].astype("category")
    return panel


def metrics(actual: pd.Series, pred: np.ndarray) -> dict:
    err = actual.to_numpy() - pred
    nz = actual.to_numpy() != 0
    return {
        "MAE": round(float(np.abs(err).mean()), 3),
        "RMSE": round(float(np.sqrt((err ** 2).mean())), 3),
        "WAPE_pct": round(float(np.abs(err).sum() / actual.sum() * 100), 2),
        "MAPE_nonzero_pct": round(float((np.abs(err[nz]) / actual.to_numpy()[nz]).mean() * 100), 2),
        "bias_units_per_day": round(float(err.mean()), 3),
    }


def train(train_df: pd.DataFrame, objective: str) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective=objective,
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        random_state=42,
        verbose=-1,
    )
    model.fit(train_df[FEATURES], train_df["demand"], categorical_feature=["sku"])
    return model


def main() -> None:
    panel = add_features(pd.read_parquet(PANEL))
    # First 28 days lack full lag/rolling history; drop them everywhere.
    panel = panel.dropna(subset=["lag_28", "roll_mean_28"]).reset_index(drop=True)

    test_start = panel["date"].max() - pd.Timedelta(days=HOLDOUT_DAYS - 1)
    valid_start = test_start - pd.Timedelta(days=HOLDOUT_DAYS)
    test = panel[panel["date"] >= test_start]
    valid = panel[(panel["date"] >= valid_start) & (panel["date"] < test_start)]
    train_for_valid = panel[panel["date"] < valid_start]
    train_full = panel[panel["date"] < test_start]

    # Choose the objective on validation only. Demand is count-like and
    # over-dispersed, so tweedie/poisson are plausible; squared error (the
    # default) chases big spikes. The holdout decides nothing here.
    candidates = {}
    for objective in ("regression", "tweedie", "poisson"):
        m = train(train_for_valid, objective)
        pred = np.clip(m.predict(valid[FEATURES]), 0, None)
        candidates[objective] = metrics(valid["demand"], pred)
    chosen = min(candidates, key=lambda o: candidates[o]["WAPE_pct"])

    model = train(train_full, chosen)
    test_pred = np.clip(model.predict(test[FEATURES]), 0, None)
    result = metrics(test["demand"], test_pred)

    # Baseline numbers recomputed on the identical test rows.
    baseline = {
        name: metrics(test["demand"], test[name].to_numpy())
        for name in ("ma_7", "ma_28", "es_03", "seasonal_naive_7")
    }
    best_base = min(baseline, key=lambda b: baseline[b]["WAPE_pct"])

    importance = sorted(
        zip(FEATURES, model.feature_importances_.tolist()),
        key=lambda x: x[1], reverse=True,
    )
    report = {
        "protocol": "last-28-days holdout, one-step-ahead, identical rows to milestone 1",
        "test_start": str(test_start.date()),
        "test_end": str(panel["date"].max().date()),
        "test_rows": int(len(test)),
        "validation_objective_choice": {"candidates": candidates, "chosen": chosen},
        "lightgbm_holdout": result,
        "baselines_same_rows": baseline,
        "best_baseline": best_base,
        "wape_improvement_vs_best_baseline_pp": round(
            baseline[best_base]["WAPE_pct"] - result["WAPE_pct"], 2),
        "feature_importance_splits": importance,
    }
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "milestone2_lightgbm.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# 里程碑 2：LightGBM 全局模型 vs 基線（同口徑）",
        "",
        f"- 口徑與里程碑 1 完全相同：50 SKU 面板、最後 28 天（{report['test_start']} 至 "
        f"{report['test_end']}）留出集、一步前滾動預測（特徵全部 shift，今日看不到自己）。",
        "- 一個全局模型管 50 個 SKU（SKU 作類別特徵），不做 50 個獨立模型："
        "SKU 日需求稀疏多噪，池化可共享星期季節性與水平效應，亦是生產系統常見做法。",
        "- 特徵：lag 1/7/14/28、shift 後 rolling mean/std/max（7/28 天）、距上次有銷售天數、"
        "星期/月份/週末。未加價格特徵：面板只保留需求，加價格要重新聚合交易，列為後續工作，不造假。",
        f"- 目標函數在留出集之前的 28 天驗證集上選（不碰留出集調參）："
        + "；".join(f"{k} WAPE {v['WAPE_pct']}%" for k, v in candidates.items())
        + f" → 選 **{chosen}**，再用留出集之前全部數據重訓，留出集只評一次。",
        "",
        "| 模型 | MAE | RMSE | WAPE | MAPE(非零日) | 偏差/天 |",
        "|---|---|---|---|---|---|",
        f"| **LightGBM ({chosen})** | {result['MAE']} | {result['RMSE']} | "
        f"**{result['WAPE_pct']}%** | {result['MAPE_nonzero_pct']}% | {result['bias_units_per_day']} |",
    ]
    for name, r in baseline.items():
        lines.append(
            f"| {name} | {r['MAE']} | {r['RMSE']} | {r['WAPE_pct']}% | "
            f"{r['MAPE_nonzero_pct']}% | {r['bias_units_per_day']} |")
    lines += [
        "",
        f"**結論：LightGBM WAPE {result['WAPE_pct']}%，最佳基線 {best_base} "
        f"{baseline[best_base]['WAPE_pct']}%，改善 "
        f"{report['wape_improvement_vs_best_baseline_pp']} 個百分點。**"
        "WAPE 仍高是這類稀疏批發需求的本質（單日大單不可預測），"
        "里程碑 3 的價值不在把 WAPE 壓到多低，而在把預測誤差轉成安全庫存後，"
        "同等服務水平下平均庫存比移動平均法低多少。",
        "",
        "特徵重要性（split 次數）：" + "、".join(f"{f} {n}" for f, n in importance) + "。",
        "",
        "面試要點：點解全局模型唔係逐 SKU 建模（稀疏池化）；點解目標函數要用驗證集選、"
        "唔可以睇住留出集調（調參洩漏）；點解所有 rolling 特徵要先 shift（今日需求洩漏入今日預測）；"
        "WAPE 改善咗但絕對值仍高點解釋（不可預測的大額批發單，重點轉去庫存決策層）。",
    ]
    (OUT_DIR / "milestone2_lightgbm.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
