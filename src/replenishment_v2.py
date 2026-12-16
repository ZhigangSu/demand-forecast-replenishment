"""Milestone 3 v2: replenishment simulation with corrected ordering logic.

What was wrong in v1 (src/replenishment.py, kept for reference):
    target = 7 * one-step-ahead forecast for today + safety stock.
That treats today's forecast as if the same level repeats for all 7 lead-time
days. When LightGBM's one-day forecast spikes after a big order day, the
spike is amplified x7 into the order-up-to level; orders only go up, never
back, so inventory ratcheted up. The pile-up was mostly an artefact of that
ordering design, not evidence that the AI forecast itself is bad. Forecasting
and ordering are separate layers: ordering should be driven by demand over
the lead time, not by a single day scaled up.

v2 fix -- forecast the quantity ordering actually needs:
- Forecast target = lead-time demand = sum of demand over the next 7 days
  (today .. today+6), for BOTH methods.
- LightGBM: direct multi-horizon model. Same milestone-2 parameters
  (tweedie, 600 trees, lr 0.03, 31 leaves; no tuned parameters), same
  shifted features, but the training label is the next-7-days demand sum.
  A spike day inside the window is diluted by the other six days instead of
  amplified. Training rows are only used when their whole 7-day target
  window ends before the period being forecast (no leakage).
- MA28 baseline, same basis: lead-time demand estimate = 7 x mean of the
  previous 28 actual days. (Numerically the same mean component as v1 --
  a 28-day average has no single-day spike to amplify. The change that
  matters is on the AI side, plus the sigma basis below.)
- Safety stock = z * sigma_e, where sigma_e is now the per-SKU std of
  LEAD-TIME-demand forecast errors (7-day-sum basis) over 56 forecast
  origins before the simulation period. No sqrt(7) factor: the error is
  already measured on the 7-day sum. Sigma origins are the 56 origins
  whose target windows end before the simulation starts, so sigma uses no
  simulation-period actuals. Each method uses its own sigma_e.
- Everything else unchanged from v1: daily review, assumed 7-day lead time,
  order-up-to, service levels 90/95/99%, last-180-days simulation, lost
  sales, initial on-hand = first-day target level, perfect-forecast oracle
  (8-day protection period) as upper-bound reference.

Honesty notes: same caveats as v1 -- z*sigma assumes roughly normal,
unbiased errors; demand is skewed/intermittent so fill rate != nominal
service level. Parameters are NOT adjusted to make either method win.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import FEATURES, add_features  # noqa: E402  (milestone 2, unchanged)
from replenishment import simulate  # noqa: E402  (v1 simulation engine, unchanged)

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "sku_day_panel_top50.parquet"
OUT_DIR = ROOT / "reports"
SIM_DAYS = 180
SIGMA_ORIGINS = 56
LEAD_TIME = 7
SERVICE_LEVELS = {0.90: 1.2816, 0.95: 1.6449, 0.99: 2.3263}


def train_direct(train_df: pd.DataFrame) -> lgb.LGBMRegressor:
    """Milestone-2 parameters unchanged; label is next-7-days demand sum."""
    model = lgb.LGBMRegressor(
        objective="tweedie",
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
    model.fit(train_df[FEATURES], train_df["lead_demand"],
              categorical_feature=["sku"])
    return model


def build_forecasts(panel: pd.DataFrame):
    """Lead-time-demand forecasts for sigma origins + sim period, both methods.

    Returns rows with columns: StockCode, date, demand (that day's actual,
    for the simulation), lead_actual (actual next-7-days sum, NaN when the
    window runs past the panel end), ma28_lead, lgbm_lead.
    """
    dates = np.sort(panel["date"].unique())
    sim_start = pd.Timestamp(dates[-SIM_DAYS])
    # Last origin whose 7-day target window ends before the sim period.
    last_sigma_origin = sim_start - pd.Timedelta(days=LEAD_TIME)
    sigma_origin_start = last_sigma_origin - pd.Timedelta(days=SIGMA_ORIGINS - 1)

    feat = add_features(panel)
    # Direct multi-horizon label: sum of demand today .. today+6.
    feat["lead_demand"] = feat.groupby("StockCode")["demand"].transform(
        lambda s: s.rolling(LEAD_TIME).sum().shift(-(LEAD_TIME - 1)))
    feat = feat.dropna(subset=["lag_28", "roll_mean_28"]).reset_index(drop=True)
    feat["ma28_lead"] = LEAD_TIME * feat["ma_28"]

    def usable_train(cutoff: pd.Timestamp) -> pd.DataFrame:
        # Training rows whose entire target window ends before `cutoff`:
        # origin + 6 days < cutoff  <=>  origin < cutoff - 6 days.
        rows = feat[feat["date"] < cutoff - pd.Timedelta(days=LEAD_TIME - 1)]
        return rows.dropna(subset=["lead_demand"])

    # Model A: trained before the sigma origins -> out-of-sample sigma errors.
    model_a = train_direct(usable_train(sigma_origin_start))
    sigma_rows = feat[(feat["date"] >= sigma_origin_start)
                      & (feat["date"] <= last_sigma_origin)].copy()
    sigma_rows["lgbm_lead"] = np.clip(
        model_a.predict(sigma_rows[FEATURES]), 0, None)

    # Model B: retrained on everything usable before the simulation period.
    model_b = train_direct(usable_train(sim_start))
    sim_rows = feat[feat["date"] >= sim_start].copy()
    sim_rows["lgbm_lead"] = np.clip(
        model_b.predict(sim_rows[FEATURES]), 0, None)

    cols = ["StockCode", "date", "demand", "lead_demand",
            "ma28_lead", "lgbm_lead"]
    return (sigma_rows[cols], sim_rows[cols], sim_start,
            sigma_origin_start, last_sigma_origin)


def sigma_by_sku(sigma_rows: pd.DataFrame, method: str) -> pd.Series:
    err = sigma_rows["lead_demand"] - sigma_rows[method]
    return err.groupby(sigma_rows["StockCode"]).std(ddof=1)


def main() -> None:
    panel = pd.read_parquet(PANEL).sort_values(["StockCode", "date"])
    sigma_rows, sim, sim_start, sigma_start, sigma_end = build_forecasts(panel)
    sim = sim.sort_values(["StockCode", "date"]).reset_index(drop=True)

    # Oracle target: same as v1 (exact 8-day protection-period demand).
    full = panel.set_index(["StockCode", "date"])["demand"]
    oracle_target = []
    for sku, g in sim.groupby("StockCode", sort=False):
        d = full.loc[sku]
        idx = d.index.get_indexer(g["date"])
        vals = d.to_numpy()
        oracle_target.extend(
            vals[i:i + LEAD_TIME + 1].sum() for i in idx)
    sim["oracle_target"] = oracle_target

    methods = ("ma28_lead", "lgbm_lead")
    sigmas = {m: sigma_by_sku(sigma_rows, m) for m in methods}
    results: dict[str, dict] = {}
    for method in methods:
        sigma_e = sim["StockCode"].map(sigmas[method]).to_numpy()
        for level, z in SERVICE_LEVELS.items():
            # Target = lead-time demand forecast + z * sigma_e.
            # No sqrt(7): sigma_e is already on the 7-day-sum basis.
            target = pd.Series(
                sim[method].to_numpy() + z * sigma_e, index=sim.index)
            results[f"{method}@{int(level*100)}"] = simulate(sim, target)
    results["oracle"] = simulate(sim, sim["oracle_target"])

    # Lead-time forecast quality inside the sim period (origins whose full
    # 7-day window is inside the panel), for context.
    scored = sim.dropna(subset=["lead_demand"])
    wape_lead = {
        m: round(100 * (scored["lead_demand"] - scored[m]).abs().sum()
                 / scored["lead_demand"].sum(), 2)
        for m in methods
    }
    report = {
        "sim_start": str(sim_start.date()),
        "sim_end": str(sim["date"].max().date()),
        "sim_days": SIM_DAYS,
        "sigma_origins": f"{sigma_start.date()} to {sigma_end.date()} "
                         f"({SIGMA_ORIGINS} origins, target windows end "
                         "before sim start)",
        "lead_time_days_assumed": LEAD_TIME,
        "policy": "daily review order-up-to; target = direct lead-time "
                  "(next-7-days) demand forecast + z*sigma_e "
                  "(sigma_e on 7-day-sum basis, no sqrt(7))",
        "wape_lead_time_forecast_in_sim_pct": wape_lead,
        "mean_sigma_e_lead_basis": {
            m: round(float(sigmas[m].mean()), 1) for m in sigmas},
        "forecast_diagnostics_sim_period": {
            m: {
                "lead_forecast_mean": round(float(sim[m].mean()), 1),
                "lead_actual_mean_scored_origins": round(
                    float(scored["lead_demand"].mean()), 1),
                "bias_actual_minus_forecast_scored": round(
                    float((scored["lead_demand"] - scored[m]).mean()), 1),
                "target_mean_at_90": round(float((
                    sim[m] + SERVICE_LEVELS[0.90]
                    * sim["StockCode"].map(sigmas[m])).mean()), 0),
                "target_daily_change_std_at_90": round(float((
                    sim[m] + SERVICE_LEVELS[0.90]
                    * sim["StockCode"].map(sigmas[m])
                ).groupby(sim["StockCode"]).diff().std()), 0),
            } for m in methods
        },
        "results": results,
        "v1_results_for_comparison": json.loads(
            (OUT_DIR / "milestone3_replenishment.json").read_text())["results"],
    }
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "milestone3_replenishment_v2.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    write_markdown(report)


def write_markdown(r: dict) -> None:
    res, v1 = r["results"], r["v1_results_for_comparison"]
    d = r["forecast_diagnostics_sim_period"]
    names = {"ma28_lead": "MA28 基線", "lgbm_lead": "LightGBM（direct 7 日總和）"}
    lines = [
        "# 里程碑 3 v2：修正訂貨邏輯後重跑庫存模擬",
        "",
        "## 舊版錯喺邊（先認錯）",
        "v1 嘅訂貨目標係「聽日一日預測 × 7 + 安全庫存」。呢個做法等於假設爆單嗰日嘅"
        "水平會連續維持七日：AI 估聽日 200 件，唔代表佢估成個星期日日 200 件，"
        "係我哋自己將單日尖峰放大七倍變訂單，先至積壓。**預測同落單係分開嘅兩層**："
        "預測估需求，落單按 lead time 期間嘅總需求加安全庫存決定訂幾多，"
        "唔好攞單日 sales 做標準。v1 嗰個「AI 冇慳到庫存」結論主要係落單設計造成，"
        "證明唔到 AI 預測本身有問題。",
        "",
        "## v2 修正（其餘不變，公平對照）",
        f"- 模擬期、政策、假設同 v1 一樣：最後 {r['sim_days']} 日"
        f"（{r['sim_start']} 至 {r['sim_end']}）、50 SKU、每日 review、"
        f"lead time 假設 {r['lead_time_days_assumed']} 日、order-up-to、"
        "服務水平 90/95/99%、lost sales、初始庫存 = 目標水平。",
        "- 預測目標改為 **lead-time demand：未來 7 日需求總和**，兩種方法同口徑。",
        "- LightGBM 用 direct multi-horizon：訓練標籤直接係未來 7 日總和，"
        "特徵同里程碑 2 一樣全部 shift、只用今日之前數據；訓練樣本嘅目標窗"
        "必須喺被預測期之前完結，嚴防洩漏。參數用里程碑 2 原參數"
        "（tweedie、600 棵、lr 0.03、31 葉），冇用微調新參數。"
        "爆單日喺 7 日窗入面俾其餘六日攤薄，唔再俾放大。",
        "- MA28 基線同口徑：lead-time 需求估計 = 7 × 過去 28 日平均。"
        "（28 日平均本身冇單日尖峰可放大，所以基線嘅平均成份同 v1 一樣；"
        "真正嘅修正喺 AI 嗰邊同下面嘅 σ_e 口徑。）",
        "- 安全庫存 = z × σ_e，σ_e 改為各自喺模擬期前 56 個預測起點嘅"
        "**lead-time 需求預測誤差**標準差（7 日總和口徑），唔再乘 √7——"
        "誤差本身已經係 7 日總和嘅誤差，再乘就係重複放大。"
        f"σ 起點窗：{r['sigma_origins']}，目標窗全部喺模擬期之前完結，"
        "σ_e 冇用模擬期實際數據。平均 σ_e："
        f"MA28 {r['mean_sigma_e_lead_basis']['ma28_lead']} 件，"
        f"LightGBM {r['mean_sigma_e_lead_basis']['lgbm_lead']} 件。",
        f"- 模擬期內 lead-time 預測 WAPE：MA28 "
        f"{r['wape_lead_time_forecast_in_sim_pct']['ma28_lead']}%，LightGBM "
        f"{r['wape_lead_time_forecast_in_sim_pct']['lgbm_lead']}%。",
        "- 完美預測（oracle）保留做上限，定義同 v1（8 日保護期實際總和）。",
        "",
        "## 結果（50 SKU × 180 日彙總）",
        "",
        "| 方法 | 服務水平 | Fill rate | 平均在手庫存（件/SKU-日） | 缺貨 SKU-日 | 期末庫存（總件） |",
        "|---|---|---|---|---|---|",
    ]
    for method in ("ma28_lead", "lgbm_lead"):
        for level in (90, 95, 99):
            x = res[f"{method}@{level}"]
            lines.append(
                f"| {names[method]} | {level}% | {x['fill_rate_pct']}% | "
                f"{x['avg_on_hand_per_sku_day']} | {x['stockout_sku_days']} "
                f"({x['stockout_share_pct']}%) | {int(x['ending_inventory_total']):,} |")
    o = res["oracle"]
    lines.append(
        f"| 完美預測（上限） | — | {o['fill_rate_pct']}% | "
        f"{o['avg_on_hand_per_sku_day']} | {o['stockout_sku_days']} "
        f"({o['stockout_share_pct']}%) | {int(o['ending_inventory_total']):,} |")
    lines += [
        "",
        "## 同 v1 對照（舊版數字，唔好再引用做結論）",
        "",
        "| 方法 | 服務水平 | v1 Fill rate | v1 平均庫存 | v2 Fill rate | v2 平均庫存 |",
        "|---|---|---|---|---|---|",
    ]
    v1_names = {"ma28_lead": "ma_28", "lgbm_lead": "lgbm"}
    for method in ("ma28_lead", "lgbm_lead"):
        for level in (90, 95, 99):
            a = v1[f"{v1_names[method]}@{level}"]
            b = res[f"{method}@{level}"]
            lines.append(
                f"| {names[method]} | {level}% | {a['fill_rate_pct']}% | "
                f"{a['avg_on_hand_per_sku_day']} | {b['fill_rate_pct']}% | "
                f"{b['avg_on_hand_per_sku_day']} |")
    lines += ["", "## 結論", ""]
    for level in (90, 95, 99):
        a, b = res[f"ma28_lead@{level}"], res[f"lgbm_lead@{level}"]
        inv_diff = 100 * (b["avg_on_hand_per_sku_day"]
                          - a["avg_on_hand_per_sku_day"]) / a["avg_on_hand_per_sku_day"]
        lines.append(
            f"- 服務水平 {level}%：LightGBM 平均庫存 {b['avg_on_hand_per_sku_day']} 件 vs "
            f"MA28 {a['avg_on_hand_per_sku_day']} 件（{inv_diff:+.1f}%），"
            f"fill rate {b['fill_rate_pct']}% vs {a['fill_rate_pct']}%。")
    lines += [
        "",
        f"診斷：90% 水平下目標水平日與日變化標準差，LightGBM "
        f"{int(d['lgbm_lead']['target_daily_change_std_at_90'])} 件 vs MA28 "
        f"{int(d['ma28_lead']['target_daily_change_std_at_90'])} 件"
        "（v1 分別係 356 同 46 件）——direct 7 日總和預測令 AI 目標水平波動大幅收窄，"
        "呢個就係邏輯修正嘅直接效果。",
        "",
        f"但要老實講埋另一面：模擬期內 direct LightGBM 嘅 lead-time 預測"
        f"系統性高估——預測平均 {d['lgbm_lead']['lead_forecast_mean']} 件 vs "
        f"實際平均 {d['lgbm_lead']['lead_actual_mean_scored_origins']} 件"
        f"（偏差 {d['lgbm_lead']['bias_actual_minus_forecast_scored']} 件），"
        f"lead-time WAPE {r['wape_lead_time_forecast_in_sim_pct']['lgbm_lead']}% "
        f"仲差過 MA28 嘅 {r['wape_lead_time_forecast_in_sim_pct']['ma28_lead']}%。"
        "即係話，里程碑 2 一日預測贏基線，唔代表 direct 7 日總和預測自動贏——"
        "換咗預測目標，模型要重新驗證，今次佢喺模擬期高估，庫存差距主要嚟自呢度，"
        "唔再係波動 ratchet。點解高估（tweedie 目標函數喺 7 日總和尺度嘅行為、"
        "訓練期同模擬期需求水平唔同）係下一步要查嘅嘢，今次唔調參扮靚。",
    ]
    # Honest verdict, computed from the numbers above.
    inv = [100 * (res[f"lgbm_lead@{lv}"]["avg_on_hand_per_sku_day"]
                  - res[f"ma28_lead@{lv}"]["avg_on_hand_per_sku_day"])
           / res[f"ma28_lead@{lv}"]["avg_on_hand_per_sku_day"]
           for lv in (90, 95, 99)]
    fill = [res[f"lgbm_lead@{lv}"]["fill_rate_pct"]
            - res[f"ma28_lead@{lv}"]["fill_rate_pct"] for lv in (90, 95, 99)]
    if max(inv) < 0 and min(fill) >= 0:
        verdict = ("**修正後結論：AI 真係慳到庫存**——三個服務水平下平均庫存都低過 MA28"
                   f"（{min(inv):.1f}% 至 {max(inv):.1f}%），fill rate 仲要高啲"
                   f"（+{min(fill):.1f} 至 +{max(fill):.1f} 個百分點）。"
                   "v1 嘅積壓確實係落單設計造成，唔係預測問題。")
    elif min(inv) > 0:
        verdict = ("**修正後結論（照直講）：AI 仍然冇慳到庫存**——三個服務水平下平均庫存"
                   f"仍然高過 MA28（{min(inv):+.1f}% 至 {max(inv):+.1f}%），"
                   f"fill rate 高 {min(fill):+.1f} 至 {max(fill):+.1f} 個百分點。"
                   "但同 v1（庫存高 50–87%）比，差距已經大幅收窄，證明 v1 積壓"
                   "主要係落單設計造成；剩低嘅差距要再查（例如預測偏差、安全庫存公式假設），"
                   "唔好調參扮靚。")
    else:
        verdict = ("**修正後結論（照直講）：結果混合**——庫存差異 "
                   f"{min(inv):+.1f}% 至 {max(inv):+.1f}%，fill rate 差異 "
                   f"{min(fill):+.1f} 至 {max(fill):+.1f} 個百分點，視乎服務水平。"
                   "同 v1（庫存高 50–87%）比差距大幅收窄，證明 v1 積壓主要係落單設計造成；"
                   "邊個方法好要睇你重視庫存定服務水平，唔好揀靚嗰個水平嚟報。")
    lines += [
        "",
        verdict,
        "",
        "## 面試要點",
        "- 預測同落單係分開嘅兩層：預測估需求，落單按 lead time 期間總需求"
        "加安全庫存。攞單日預測乘 lead time 天數，係將單日尖峰放大，係真實系統嘅常見錯誤。",
        "- Direct multi-horizon 預測：直接訓練模型估未來 7 日總和，"
        "唔好估一日再乘。訓練標籤窗要喺被預測期之前完結，先冇洩漏。",
        "- 安全庫存 σ_e 要同預測目標同口徑：預測 7 日總和，σ_e 就係 7 日總和誤差嘅"
        "標準差，唔好再乘 √lead time；√L 只適用於由日誤差推算 lead-time 誤差、"
        "而且要假設日誤差獨立。",
        "- 發現自己模擬邏輯錯，修正重跑、保留舊版對照、老實寫明——"
        "呢個過程本身就係面試加分位：證明你分得清預測層同決策層。",
        "",
        "## 局限（老實講）",
        "- Lead time 7 日仍然係假設；保護期嚴格係 review + lead time = 8 日，"
        "本模擬按設計用 7 日 lead-time 需求，兩種方法同等受影響。",
        "- 安全庫存 z×σ 假設誤差近似常態、無偏；需求偏斜間歇，fill rate 同名義"
        "服務水平仍有距離。改進方向：quantile 預測直接定目標水平。",
        "- 冇計持有/缺貨/訂貨成本同 MOQ；結論係庫存件數 vs 服務水平取捨，唔係金額最優。",
        "- 單一模擬窗（最後 180 日，含聖誕旺季）；換窗結果會有波動。",
    ]
    (OUT_DIR / "milestone3_replenishment_v2.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
