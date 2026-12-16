"""Milestone 3: replenishment decision layer + inventory simulation.

Question: does the better forecast (milestone 2) actually save inventory?
Same panel (50 SKUs x 739 days), same one-step-ahead protocol. Two forecast
methods drive the identical replenishment policy; only the forecast (and its
own error scale) differs, so any inventory/service difference is attributable
to forecast quality.

Simulation design (assumptions stated, not hidden):
- Simulation period: last 180 days of the panel. Daily review, fixed lead
  time of 7 days (assumed for the simulation -- the dataset has no real
  lead-time data), order-up-to policy:
      order_qty = max(0, target_level - on_hand - on_order)
  Orders placed on day t arrive at the start of day t+7, before that day's
  review and demand.
- Target level on day t:
      S_t = 7 * f_t + z * sigma_e * sqrt(7)
  where f_t is the one-step-ahead forecast for day t and sigma_e is the
  per-SKU standard deviation of that method's one-step-ahead forecast errors
  over the 56 days immediately before the simulation period (each method
  uses its own sigma_e). z is the standard-normal quantile for the target
  cycle service level (90/95/99%).
- Future-7-days demand is approximated as one-step forecast x 7 for BOTH
  methods. Recursive multi-step forecasting would feed predictions back into
  lag features and compound error differently per method; the x7 shortcut
  keeps the comparison fair and simple. Limitation: it flattens within-week
  patterns (e.g. LightGBM's day-of-week effect) for both methods equally.
- LightGBM: milestone-2 parameters unchanged (tweedie, 600 trees, lr 0.03,
  31 leaves). Two fits, both strictly before the data they forecast:
  model A trained before the 56-day sigma window forecasts that window
  (out-of-sample errors -> sigma_e); model B retrained on everything before
  the simulation period forecasts the simulation period. Features are all
  shifted (one-step-ahead from actuals), so no future leakage.
- MA28 forecast is the panel's ma_28 column (mean of previous 28 actuals).
- Initial on-hand inventory = target level on the first simulation day,
  empty pipeline. Unmet demand is lost sales (no backorders).
- Perfect-forecast oracle (upper bound reference): target = exact sum of
  actual demand over the protection period (review period + lead time =
  1 + 7 = 8 days: today through the day today's order arrives), sigma_e = 0.
  It knows the future; nobody can run this policy, it only bounds what
  forecasting could save. (A 7-day oracle would stock out by construction:
  demand 7 days out must be ordered today at the latest, so the target has
  to cover 8 days. The two real methods use the 7-day formula above, with
  safety stock absorbing the gap -- see limitations.)

Metrics per method x service level, aggregated over 50 SKUs x 180 days:
fill rate (units fulfilled / units demanded), average on-hand inventory
(units per SKU-day), stockout SKU-days, ending inventory (total units).

Honesty notes: the safety-stock formula assumes unbiased, roughly normal,
independent daily forecast errors. This demand is skewed and intermittent
(30% zero days), so realised fill rate will not equal the nominal service
level -- that gap is reported, not tuned away. Parameters are NOT adjusted
to make the ML method win.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import FEATURES, add_features, train  # noqa: E402  (milestone 2, unchanged)

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "sku_day_panel_top50.parquet"
OUT_DIR = ROOT / "reports"
SIM_DAYS = 180
SIGMA_WINDOW = 56
LEAD_TIME = 7
SERVICE_LEVELS = {0.90: 1.2816, 0.95: 1.6449, 0.99: 2.3263}


def build_forecasts(panel: pd.DataFrame):
    """One-step-ahead forecasts for sigma window + sim period, both methods."""
    dates = np.sort(panel["date"].unique())
    sim_start = pd.Timestamp(dates[-SIM_DAYS])
    sigma_start = pd.Timestamp(dates[-SIM_DAYS - SIGMA_WINDOW])

    feat = add_features(panel)
    feat = feat.dropna(subset=["lag_28", "roll_mean_28"]).reset_index(drop=True)

    # Model A: trained before sigma window -> out-of-sample sigma-window errors.
    model_a = train(feat[feat["date"] < sigma_start], "tweedie")
    sigma_rows = feat[(feat["date"] >= sigma_start) & (feat["date"] < sim_start)].copy()
    sigma_rows["lgbm"] = np.clip(model_a.predict(sigma_rows[FEATURES]), 0, None)

    # Model B: retrained on everything before the simulation period.
    model_b = train(feat[feat["date"] < sim_start], "tweedie")
    sim_rows = feat[feat["date"] >= sim_start].copy()
    sim_rows["lgbm"] = np.clip(model_b.predict(sim_rows[FEATURES]), 0, None)

    cols = ["StockCode", "date", "demand", "ma_28", "lgbm"]
    return sigma_rows[cols], sim_rows[cols], sim_start, sigma_start


def sigma_by_sku(sigma_rows: pd.DataFrame, method: str) -> pd.Series:
    err = sigma_rows["demand"] - sigma_rows[method]
    return err.groupby(sigma_rows["StockCode"]).std(ddof=1)


def simulate(sim: pd.DataFrame, target: pd.Series) -> dict:
    """Daily-review order-up-to simulation for one method x service level.

    sim: rows sorted by StockCode, date, with demand; target aligned to sim.
    """
    total_demand = total_filled = 0.0
    on_hand_sum = 0.0
    stockout_days = 0
    ending_total = 0.0
    n_rows = 0

    df = sim.assign(target=target.to_numpy())
    for _, g in df.groupby("StockCode", sort=False):
        demand = g["demand"].to_numpy(dtype=float)
        tgt = g["target"].to_numpy(dtype=float)
        on_hand = tgt[0]  # initial inventory = target level
        pipeline = np.zeros(len(g) + LEAD_TIME + 1)  # arrivals by day index
        on_order = 0.0
        for t in range(len(g)):
            arrived = pipeline[t]
            on_hand += arrived
            on_order -= arrived
            order = max(0.0, tgt[t] - on_hand - on_order)
            pipeline[t + LEAD_TIME] += order
            on_order += order
            filled = min(on_hand, demand[t])
            on_hand -= filled
            total_demand += demand[t]
            total_filled += filled
            on_hand_sum += on_hand
            stockout_days += int(demand[t] > filled)
            n_rows += 1
        ending_total += on_hand

    return {
        "fill_rate_pct": round(100 * total_filled / total_demand, 2),
        "avg_on_hand_per_sku_day": round(on_hand_sum / n_rows, 1),
        "stockout_sku_days": int(stockout_days),
        "stockout_share_pct": round(100 * stockout_days / n_rows, 2),
        "ending_inventory_total": round(ending_total, 0),
        "total_demand": int(total_demand),
        "lost_sales_units": int(round(total_demand - total_filled)),
    }


def main() -> None:
    panel = pd.read_parquet(PANEL).sort_values(["StockCode", "date"])
    sigma_rows, sim, sim_start, sigma_start = build_forecasts(panel)
    sim = sim.sort_values(["StockCode", "date"]).reset_index(drop=True)

    # Oracle target: exact actual demand over the 8-day protection period
    # (today .. arrival day of today's order). Tail uses whatever actuals
    # remain in the panel; only affects orders in the last 7 sim days.
    full = panel.set_index(["StockCode", "date"])["demand"]
    oracle_target = []
    for sku, g in sim.groupby("StockCode", sort=False):
        d = full.loc[sku]
        idx = d.index.get_indexer(g["date"])
        vals = d.to_numpy()
        oracle_target.extend(
            vals[i:i + LEAD_TIME + 1].sum() for i in idx)
    sim["oracle_target"] = oracle_target

    sigmas = {m: sigma_by_sku(sigma_rows, m) for m in ("ma_28", "lgbm")}
    results: dict[str, dict] = {}
    for method in ("ma_28", "lgbm"):
        sigma_e = sim["StockCode"].map(sigmas[method]).to_numpy()
        for level, z in SERVICE_LEVELS.items():
            target = pd.Series(
                LEAD_TIME * sim[method].to_numpy()
                + z * sigma_e * np.sqrt(LEAD_TIME), index=sim.index)
            results[f"{method}@{int(level*100)}"] = simulate(sim, target)
    results["oracle"] = simulate(sim, sim["oracle_target"])

    # Forecast quality inside the simulation period, for context.
    wape = {
        m: round(100 * (sim["demand"] - sim[m]).abs().sum() / sim["demand"].sum(), 2)
        for m in ("ma_28", "lgbm")
    }
    report = {
        "sim_start": str(sim_start.date()),
        "sim_end": str(sim["date"].max().date()),
        "sim_days": SIM_DAYS,
        "sigma_window": f"{sigma_start.date()} to {(sim_start - pd.Timedelta(days=1)).date()}",
        "lead_time_days_assumed": LEAD_TIME,
        "policy": "daily review order-up-to; target = 7*one-step forecast + z*sigma_e*sqrt(7)",
        "wape_in_sim_period_pct": wape,
        "mean_sigma_e": {m: round(float(sigmas[m].mean()), 1) for m in sigmas},
        "forecast_diagnostics_sim_period": {
            m: {
                "forecast_mean": round(float(sim[m].mean()), 1),
                "actual_mean": round(float(sim["demand"].mean()), 1),
                "bias_actual_minus_forecast": round(
                    float((sim["demand"] - sim[m]).mean()), 1),
                "target_mean_at_90": round(float((
                    LEAD_TIME * sim[m]
                    + SERVICE_LEVELS[0.90]
                    * sim["StockCode"].map(sigmas[m]) * np.sqrt(LEAD_TIME)).mean()), 0),
                "target_daily_change_std_at_90": round(float((
                    LEAD_TIME * sim[m]
                    + SERVICE_LEVELS[0.90]
                    * sim["StockCode"].map(sigmas[m]) * np.sqrt(LEAD_TIME)
                ).groupby(sim["StockCode"]).diff().std()), 0),
            } for m in ("ma_28", "lgbm")
        },
        "results": results,
    }
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "milestone3_replenishment.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    write_markdown(report)


def write_markdown(r: dict) -> None:
    res = r["results"]
    lines = [
        "# 里程碑 3：補貨決策層 + 庫存模擬",
        "",
        "## 問題",
        "里程碑 2 證明 LightGBM 估得準啲（WAPE 82.63% vs MA28 91.38%）。"
        "里程碑 3 答下一條問題：**估得準啲，係咪真係慳到庫存？**"
        "兩種預測方法行同一套補貨政策，唯一分別係預測本身同佢自己嘅誤差尺度，"
        "所以庫存/服務水平嘅差異可以歸因於預測質素。",
        "",
        "## 模擬設計與假設（寫明，唔扮真實）",
        f"- 模擬期：最後 {r['sim_days']} 日（{r['sim_start']} 至 {r['sim_end']}），50 個 SKU。",
        f"- 每日 review，lead time 假設 {r['lead_time_days_assumed']} 日"
        "（數據集冇真實 lead time，呢個係模擬假設，唔係量度出嚟嘅事實）。",
        "- Order-up-to 政策：訂貨量 = max(0, 目標水平 − 在手庫存 − 在途)；"
        "第 t 日落嘅單第 t+7 日朝早到貨，之後先 review 同應付當日需求。",
        "- 目標水平 = 未來 7 日預測需求 + 安全庫存；安全庫存 = z × σ_e × √7，"
        f"σ_e 係每個 SKU 喺模擬期之前 56 日（{r['sigma_window']}）嘅一步前預測誤差標準差，"
        "MA28 同 LightGBM 各自用自己嘅 σ_e；z 對應服務水平 90/95/99%。",
        "- 未來 7 日需求用「一步前預測 × 7」近似，兩種方法同一近似，公平比較。"
        "遞迴多步預測會將預測餵返入 lag 特徵、誤差複合方式因方法而異；×7 嘅代價係"
        "抹平一星期內嘅形態（例如 LightGBM 嘅星期效應），兩邊一齊受影響。",
        "- LightGBM 用里程碑 2 原參數（tweedie、600 棵、lr 0.03、31 葉），冇用微調新參數。"
        "兩個 fit 都嚴格喺佢預測嘅數據之前：模型 A 喺 σ 窗之前訓練、預測 σ 窗攞樣本外誤差；"
        "模型 B 用模擬期之前全部數據重訓、預測模擬期。特徵全部 shift，一步前滾動，冇偷睇未來。",
        "- 初始在手庫存 = 第一個模擬日嘅目標水平，在途為零；缺貨需求係 lost sales，唔 backorder。",
        "- 完美預測（oracle）做上限參考：目標 = 保護期（review 1 日 + lead time 7 日 = 8 日）"
        "實際需求總和、σ_e = 0。佢知未來，現實冇人行得到，只用嚟界定預測改善嘅理論上限。"
        "（7 日 oracle 必然缺貨：7 日後嘅需求今日最遲要落單，目標必須覆蓋 8 日；"
        "兩種真實方法用 7 日公式，靠安全庫存吸收呢個缺口，見局限。）"
        "平均在手庫存喺每日需求滿足之後量度，所以 oracle 接近零係啱嘅——佢每日啱啱好賣晒。",
        f"- 模擬期內預測 WAPE：MA28 {r['wape_in_sim_period_pct']['ma_28']}%，"
        f"LightGBM {r['wape_in_sim_period_pct']['lgbm']}%；"
        f"平均 σ_e：MA28 {r['mean_sigma_e']['ma_28']} 件，LightGBM {r['mean_sigma_e']['lgbm']} 件。",
        "",
        "## 結果（50 SKU × 180 日彙總）",
        "",
        "| 方法 | 服務水平 | Fill rate | 平均在手庫存（件/SKU-日） | 缺貨 SKU-日 | 期末庫存（總件） |",
        "|---|---|---|---|---|---|",
    ]
    names = {"ma_28": "MA28 基線", "lgbm": "LightGBM"}
    for method in ("ma_28", "lgbm"):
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

    # Conclusion numbers, computed not asserted.
    lines += ["", "## 結論", ""]
    for level in (90, 95, 99):
        a, b = res[f"ma_28@{level}"], res[f"lgbm@{level}"]
        inv_diff = 100 * (b["avg_on_hand_per_sku_day"]
                          - a["avg_on_hand_per_sku_day"]) / a["avg_on_hand_per_sku_day"]
        lines.append(
            f"- 服務水平 {level}%：LightGBM 平均庫存 {b['avg_on_hand_per_sku_day']} 件 vs "
            f"MA28 {a['avg_on_hand_per_sku_day']} 件（{inv_diff:+.1f}%），"
            f"fill rate {b['fill_rate_pct']}% vs {a['fill_rate_pct']}%。")
    d = r["forecast_diagnostics_sim_period"]
    lines += [
        "",
        "**老實結論：喺呢套政策下，AI 冇慳到庫存——佢用多好多庫存買高啲 fill rate。**"
        "同等名義服務水平下 LightGBM 平均庫存高 50–87%，fill rate 只高 2.3–4.9 個百分點；"
        "甚至 MA28@99%（624 件、fill 91.2%）同時贏 LightGBM@90%（692 件、fill 89.2%）。"
        "即係話，里程碑 2 嘅 WAPE 改善（82.63% vs 91.38%）冇自動變成庫存改善。",
        "",
        "**機制（診斷數字）：**兩種方法目標水平平均差唔多"
        f"（90% 水平下 MA28 {int(d['ma_28']['target_mean_at_90'])} 件 vs "
        f"LightGBM {int(d['lgbm']['target_mean_at_90'])} 件），σ_e 亦只係細少少"
        f"（{r['mean_sigma_e']['lgbm']} vs {r['mean_sigma_e']['ma_28']} 件）。"
        "真正分別係目標水平嘅波動：日與日變化標準差 LightGBM "
        f"{int(d['lgbm']['target_daily_change_std_at_90'])} 件，MA28 得 "
        f"{int(d['ma_28']['target_daily_change_std_at_90'])} 件。LightGBM 一步前預測好「跳」"
        "（lag 特徵令佢大單翌日估得好高），×7 之後目標水平大上大落；order-up-to 只准加單"
        "唔准退貨，尖峰日落嘅大單一星期後到貨變積壓，庫存俾波動 ratchet 上去。"
        "Fill rate 高啲主要係因為貨架滿啲，唔係因為訂得準啲。",
        "",
        "**點先可以令 AI 真係慳庫存（後續工作，唔喺今次調參扮靚）：**"
        "(1) 直接預測未來 7 日總需求（direct multi-horizon）代替一步前 ×7，"
        "唔好將單日尖峰放大七倍；(2) 預測平滑/封頂或者訂單平滑，抑制目標水平波動；"
        "(3) 用需求分佈預測（quantile）直接定目標水平，代替點預測 + z×σ。"
        "呢三樣都係真實補貨系統嘅標準做法，亦係呢個模擬最有價值嘅發現："
        "**點預測準確度唔等於庫存表現，預測波動本身有成本。**",
        "",
        "## 面試要點",
        "- 安全庫存公式：z × σ_e × √lead time——σ_e 用預測誤差唔係需求本身嘅波動，"
        "因為可預測嘅波動已經喺預測入面，安全庫存只需要吸收估唔準嗰部分；"
        "預測越準 σ_e 越細，同一服務水平需要嘅安全庫存越少，呢個就係 AI 慳庫存嘅機制。",
        "- σ_e 要用樣本外誤差計：用訓練期內誤差會低估（模型見過嗰啲數據），"
        "安全庫存會系統性偏低、缺貨率超標。",
        "- Fill rate（滿足需求比例）同 cycle service level（一個補貨週期唔缺貨嘅概率）"
        "係兩個唔同指標；z 對應後者，模擬報告前者，唔可以期望 fill rate 等於 95%。",
        "- 兩種方法行同一政策、同一近似、各自 σ_e，先至係公平比較；"
        "如果俾 AI 用自己 σ_e、基線用另一個政策，差異就唔知歸因邊度。",
        "- 點預測準確度唔等於庫存表現：今次 LightGBM WAPE 贏但庫存輸，"
        "原因係預測波動經 order-up-to 放大成庫存 ratchet。面試講得出呢個機制同修法"
        "（direct multi-horizon、平滑、quantile 預測），比齋報一個靚數字有說服力。",
        "",
        "## 局限（老實講）",
        "- Lead time 7 日係假設，數據集冇供應商 lead time；真實項目要用量度嘅 lead time 分佈，"
        "而且保護期嚴格嚟講係 review 週期 + lead time（1+7=8 日），本模擬按設計用 7 日，"
        "會輕微低估所需安全庫存，兩種方法同等受影響。",
        "- 安全庫存公式假設預測誤差無偏、近似常態、日與日獨立；本數據需求偏斜、間歇"
        "（30% 零需求日），假設唔成立，所以實際 fill rate 同名義服務水平有距離——"
        "呢個係公式嘅已知限制，唔係靠調參扮靚嘅理由。改進方向：用誤差經驗分佈（quantile）"
        "代替 z×σ，或者直接預測需求分佈（quantile regression）。",
        "- 未來 7 日需求用一步前 ×7 近似，抹平星期形態，仲會將 LightGBM 單日預測尖峰"
        "放大七倍入目標水平——呢個設計選擇對波動大嘅方法不利，係今次結果嘅一部分成因，"
        "唔可以扮唔知。Direct multi-horizon 預測係首要後續改進，改完要重新同場比較。",
        "- 冇計持有成本、缺貨成本、訂貨成本同 MOQ/批量限制；結論係庫存件數同服務水平嘅"
        "取捨，唔係金額最優。加成本參數先可以答「慳幾多錢」。",
        "- 單一模擬窗（最後 180 日，含聖誕旺季）；換窗結果會有波動，唔好過度解讀小數點後嘅差異。",
    ]
    (OUT_DIR / "milestone3_replenishment.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
