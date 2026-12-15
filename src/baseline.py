"""Milestone 1: clean UCI Online Retail II into SKU-day demand and run baselines.

Method (the part to be able to explain in an interview):
- Demand = units sold per StockCode per calendar day.
- Cancelled invoices (Invoice starts with 'C'), non-positive quantity/price rows,
  and non-product stock codes (POST, DOT, M, ...) are excluded: returns and
  postage are not demand a planner would forecast.
- Keep the top-N SKUs by total units among SKUs sold on at least 365 distinct
  days. Ranking by volume alone picks one-off wholesale bulk orders (e.g. SKU
  23843: 80,995 units on a single day, zero every other day) which no planner
  forecasts as daily demand and which would dominate every metric;
  complete the date grid per SKU and fill missing days with 0 (no sale that day).
- Hold out the last HOLDOUT_DAYS as the test set (time split, never random:
  random splits leak the future into training).
- Baselines are one-step-ahead rolling forecasts: each test day is predicted
  only from actuals before that day. LightGBM in milestone 2 must beat these
  numbers under the exact same protocol.
- Report MAE / RMSE / WAPE. MAPE is reported only on non-zero-demand days
  because MAPE is undefined (division by zero) on zero-demand days, which are
  common at SKU-day level -- WAPE is the headline metric.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "online_retail_II.xlsx"
OUT_DIR = ROOT / "reports"
TOP_N_SKUS = 50
HOLDOUT_DAYS = 28
NON_PRODUCT = {"POST", "DOT", "M", "PADS", "BANK CHARGES", "AMAZONFEE", "CRUK", "D", "S"}


def load_clean() -> pd.DataFrame:
    sheets = pd.read_excel(RAW, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    stats = {"raw_rows": int(len(df))}

    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    cancelled = df["Invoice"].str.startswith("C")
    stats["cancelled_rows"] = int(cancelled.sum())
    df = df[~cancelled]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df[~df["StockCode"].isin(NON_PRODUCT)]
    # Real product codes in this dataset are 5 digits, sometimes + a letter.
    df = df[df["StockCode"].str.fullmatch(r"\d{5}[A-Z]?")]
    stats["clean_rows"] = int(len(df))
    stats["date_min"] = str(df["InvoiceDate"].min().date())
    stats["date_max"] = str(df["InvoiceDate"].max().date())
    stats["distinct_skus"] = int(df["StockCode"].nunique())
    return df, stats


def sku_day_panel(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(date=df["InvoiceDate"].dt.normalize())
    daily = (
        df.groupby(["StockCode", "date"], as_index=False)["Quantity"]
        .sum()
        .rename(columns={"Quantity": "demand"})
    )
    agg = daily.groupby("StockCode")["demand"].agg(total="sum", active_days=lambda s: (s > 0).sum())
    top = (
        agg[agg["active_days"] >= 365]
        .sort_values("total", ascending=False)
        .head(TOP_N_SKUS)
        .index
    )
    daily = daily[daily["StockCode"].isin(top)]
    all_dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    panel = (
        daily.set_index(["StockCode", "date"])
        .reindex(pd.MultiIndex.from_product([top, all_dates], names=["StockCode", "date"]))
        .fillna(0)
        .reset_index()
        .sort_values(["StockCode", "date"])
    )
    return panel


def add_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby("StockCode")["demand"]
    panel = panel.assign(
        naive=g.shift(1),
        seasonal_naive_7=g.shift(7),
        ma_7=g.transform(lambda s: s.shift(1).rolling(7).mean()),
        ma_28=g.transform(lambda s: s.shift(1).rolling(28).mean()),
        # Exponential smoothing (alpha=0.3), shifted so today never sees itself.
        es_03=g.transform(lambda s: s.shift(1).ewm(alpha=0.3, adjust=False).mean()),
    )
    return panel


def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    err = actual - pred
    nz = actual != 0
    return {
        "MAE": round(float(err.abs().mean()), 3),
        "RMSE": round(float(np.sqrt((err**2).mean())), 3),
        "WAPE_pct": round(float(err.abs().sum() / actual.sum() * 100), 2),
        "MAPE_nonzero_pct": round(float((err[nz].abs() / actual[nz]).mean() * 100), 2),
        "bias_units_per_day": round(float(err.mean()), 3),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df, stats = load_clean()
    panel = add_baselines(sku_day_panel(df))

    cutoff = panel["date"].max() - pd.Timedelta(days=HOLDOUT_DAYS - 1)
    test = panel[panel["date"] >= cutoff].dropna()
    stats.update(
        top_n_skus=TOP_N_SKUS,
        panel_days=int(panel["date"].nunique()),
        zero_demand_share_pct=round(float((panel["demand"] == 0).mean() * 100), 2),
        test_start=str(cutoff.date()),
        test_end=str(panel["date"].max().date()),
        test_rows=int(len(test)),
        mean_daily_demand_top50=round(float(panel["demand"].mean()), 2),
    )
    models = ["naive", "seasonal_naive_7", "ma_7", "ma_28", "es_03"]
    results = {m: metrics(test["demand"], test[m]) for m in models}
    best = min(results, key=lambda m: results[m]["WAPE_pct"])

    panel.to_parquet(ROOT / "data" / "sku_day_panel_top50.parquet", index=False)
    report = {"data": stats, "baselines_last28d_one_step_ahead": results, "best_baseline": best}
    (OUT_DIR / "milestone1_baseline.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# 里程碑 1：数据清洗 + 基线结果",
        "",
        f"- 数据：UCI Online Retail II，{stats['date_min']} 至 {stats['date_max']}；"
        f"原始 {stats['raw_rows']:,} 行，剔除取消单 {stats['cancelled_rows']:,} 行及退货/非产品编码后剩 {stats['clean_rows']:,} 行，"
        f"共 {stats['distinct_skus']:,} 个 SKU。",
        f"- 面板：有销售天数 ≥365 天的 SKU 中销量前 {TOP_N_SKUS} 个（按总销量选会选进单日 8 万件的一次性批发单，如 SKU 23843，只卖过 1 天） × {stats['panel_days']} 天，SKU-日需求，缺失日填 0；"
        f"零需求日占 {stats['zero_demand_share_pct']}%，平均每 SKU 每天 {stats['mean_daily_demand_top50']} 件。",
        f"- 测试集：最后 {HOLDOUT_DAYS} 天（{stats['test_start']} 至 {stats['test_end']}），时间划分；"
        "基线为一步前滚动预测（预测当天只用当天之前的数据）。",
        "",
        "| 模型 | MAE | RMSE | WAPE | MAPE(非零日) | 偏差/天 |",
        "|---|---|---|---|---|---|",
    ]
    for m in models:
        r = results[m]
        lines.append(
            f"| {m} | {r['MAE']} | {r['RMSE']} | {r['WAPE_pct']}% | {r['MAPE_nonzero_pct']}% | {r['bias_units_per_day']} |"
        )
    lines += [
        "",
        f"**最佳基线：{best}（WAPE {results[best]['WAPE_pct']}%）。里程碑 2 的 LightGBM 必须在同一口径下打赢它。**",
        "",
        "面试要点：为什么不用 MAPE 做主指标（零需求日除零、且对小需求日权重爆炸，"
        f"本数据零需求日占 {stats['zero_demand_share_pct']}%）；为什么时间划分不能随机划分（未来泄漏）；"
        "为什么剔除取消单/退货（那不是要预测的需求）。",
    ]
    (OUT_DIR / "milestone1_baseline.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
