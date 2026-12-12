"""P4（补充）：用 Polymarket 的真实成交价检验套利是否可执行。

用法（在项目根目录，先跑完 08、09）：
    .venv/bin/python experiments/10_executable_check.py

09 脚本里 Polymarket 一腿只能按"中间价"或"中间价 + 假设的半个价差"成交，因为没有历史盘口。
这里换一个不需要假设的口径：Polymarket 的每一笔 taker 成交都说明"那一刻确实能以这个价格成交"，
把它和 Kalshi 同一分钟的买一 / 卖一配成两腿，算扣费后的利润。

  - taker 在 Polymarket 以 x 买到 YES ⇒ 当时可以：Polymarket 买 YES（付 x）+ Kalshi 买 NO（付 1 − bid）
  - taker 在 Polymarket 把 YES 卖在 x ⇒ 当时可以：Polymarket 买 NO（付 1 − x）+ Kalshi 买 YES（付 ask）

范围：选举类的 28 对（美联储、NFL 的成交笔数太多，逐笔抓取代价过高，没有做）。
每个市场从最新的成交往回翻，最多 MAX_PAGES 页（每页 1000 笔），所以成交量大的市场只覆盖到收盘前的几天。
另外用"相邻的买方成交和卖方成交的价差"估计 Polymarket 的实际买卖价差。

写：results/p4_executable.csv、results/p4_executable.md
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pm import arb, http, kalshi, polymarket  # noqa: E402

MATCHED_PATH = ROOT / "data" / "matched_events.csv"
RESULTS = ROOT / "results"
WINDOW_DAYS = 30
MAX_PAGES = 25
MINUTE_CHUNK = 4800 * 60  # 分钟线一次请求最多 5000 根
QUOTE_MAX_AGE = 3600  # Kalshi 报价最多沿用一小时
PAIR_WINDOW = 120  # 估计价差时，买方成交和卖方成交最多相隔的秒数
DOC_ELECTION_RATE = 0.05  # 官方费率文档里"Politics — elections"的 taker 费率
http.HOST_INTERVAL["data-api.polymarket.com"] = 0.1


def kalshi_minute_quotes(series: str, ticker: str, start: int, end: int) -> pd.DataFrame:
    rows = []
    lo = start
    while lo < end:
        hi = min(lo + MINUTE_CHUNK, end)
        rows.extend(kalshi.candlesticks(series, ticker, lo, hi, period_minutes=1))
        lo = hi
    q = pd.DataFrame(rows, columns=["ts", "yes_bid", "yes_ask", "last"]).drop_duplicates("ts").sort_values("ts")
    q = q.dropna(subset=["yes_bid", "yes_ask"])
    return q[(q["yes_bid"] > 0) & (q["yes_ask"] < 1) & (q["yes_bid"] <= q["yes_ask"])]


def spread_estimate(t: pd.DataFrame) -> tuple[float, int]:
    """相邻（PAIR_WINDOW 秒内）的卖一侧成交价 − 买一侧成交价，取中位数，作为买卖价差的估计。"""
    asks = t[t["at_ask"]][["ts", "yes_price"]].rename(columns={"yes_price": "ask_px"})
    bids = t[~t["at_ask"]][["ts", "yes_price"]].rename(columns={"yes_price": "bid_px"})
    if asks.empty or bids.empty:
        return float("nan"), 0
    m = pd.merge_asof(asks, bids, on="ts", direction="nearest", tolerance=PAIR_WINDOW).dropna()
    return (float((m["ask_px"] - m["bid_px"]).median()), len(m)) if len(m) else (float("nan"), 0)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    matched = pd.read_csv(MATCHED_PATH, dtype={"polymarket_id": str, "polymarket_yes_token": str})
    matched = matched[matched["category"].str.startswith("election")]
    index = pd.read_csv(
        polymarket.RAW_DIR / "markets_index.csv.gz", dtype=str, keep_default_na=False, low_memory=False,
        usecols=["market_id", "condition_id"],
    ).set_index("market_id")["condition_id"]
    series_meta = kalshi.load_series_categories()

    per_pair, all_trades = [], []
    for row in matched.itertuples(index=False):
        start, end = arb.common_window(
            kalshi.to_ts(row.kalshi_open), kalshi.to_ts(row.kalshi_close),
            row.polymarket_start, row.polymarket_end, row.polymarket_closed, WINDOW_DAYS,
        )
        raw = pd.DataFrame(polymarket.trades(index[row.polymarket_id], start, max_pages=MAX_PAGES))
        raw = raw[(raw["ts"] < end) & raw["outcome_index"].isin([0, 1])]
        if raw.empty:
            continue
        t = arb.yes_equivalent(raw).sort_values("ts")
        quotes = kalshi_minute_quotes(row.kalshi_series, row.kalshi_ticker, int(t["ts"].min()) - QUOTE_MAX_AGE, end)
        # 分钟线的 ts 是这一分钟的结束时刻；只用成交之前已经结束的那一分钟，避免用到成交之后的报价
        t = pd.merge_asof(t, quotes[["ts", "yes_bid", "yes_ask"]].rename(columns={"ts": "quote_ts"}),
                          left_on="ts", right_on="quote_ts", direction="backward", tolerance=QUOTE_MAX_AGE)
        # 稳健性：再取成交之后第一根分钟线的报价。两腿不可能同时成交，
        # 如果只有用"之前"的报价才有利润，多半是 Kalshi 的报价马上就变了，实际吃不到。
        after = quotes[["ts", "yes_bid", "yes_ask"]].rename(
            columns={"ts": "quote_ts_after", "yes_bid": "bid_after", "yes_ask": "ask_after"})
        t = pd.merge_asof(t, after, left_on="ts", right_on="quote_ts_after", direction="forward",
                          tolerance=QUOTE_MAX_AGE, allow_exact_matches=False)
        t = t.dropna(subset=["yes_bid", "yes_ask", "bid_after", "ask_after"])
        if t.empty:
            continue
        t["quote_age"] = t["ts"] - t["quote_ts"]
        mult = float(series_meta.get(row.kalshi_series, {}).get("fee_multiplier", 1.0))
        kw = {"kalshi_fee_multiplier": mult, "polymarket_fee_rate": float(row.polymarket_fee_rate)}
        t["profit_nofee"] = arb.executable_profit(t["yes_price"], t["at_ask"], t["yes_bid"], t["yes_ask"], with_fees=False)
        t["profit_fee"] = arb.executable_profit(t["yes_price"], t["at_ask"], t["yes_bid"], t["yes_ask"], **kw)
        # 敏感性：官方费率文档把"政治—选举"列为 0.05，而这些市场自己的 feeSchedule.rate 是 0.01。
        # 基准用市场字段；这里再按文档的 0.05 算一遍。
        kw_doc = {**kw, "polymarket_fee_rate": max(DOC_ELECTION_RATE, kw["polymarket_fee_rate"])}
        t["profit_fee_doc"] = np.minimum(
            arb.executable_profit(t["yes_price"], t["at_ask"], t["yes_bid"], t["yes_ask"], **kw_doc),
            arb.executable_profit(t["yes_price"], t["at_ask"], t["bid_after"], t["ask_after"], **kw_doc),
        )
        after_profit = arb.executable_profit(t["yes_price"], t["at_ask"], t["bid_after"], t["ask_after"], **kw)
        t["profit_robust"] = np.minimum(t["profit_fee"], after_profit)  # 前后两个报价下都成立才算
        t["k_fee_mult"] = mult
        t["pair_id"], t["hours_to_end"] = row.pair_id, (end - t["ts"]) / 3600
        spread, n_pairs = spread_estimate(t)
        ok = t["profit_fee"] > 0
        per_pair.append({
            "pair_id": row.pair_id, "label": row.label, "trades": len(t),
            "days_covered": (end - t["ts"].min()) / 86400, "truncated": len(raw) >= MAX_PAGES * 1000 - 1000,
            "pm_spread_est": spread, "pm_spread_pairs": n_pairs,
            "share_nofee": (t["profit_nofee"] > 0).mean(), "share_fee": ok.mean(),
            "share_fee_size_weighted": t.loc[ok, "size"].sum() / t["size"].sum(),
            "share_robust": (t["profit_robust"] > 0).mean(),
            "mean_profit_robust": t.loc[t["profit_robust"] > 0, "profit_robust"].mean() if (t["profit_robust"] > 0).any() else 0.0,
            "share_robust_doc_rate": (t["profit_fee_doc"] > 0).mean(),
            "quote_age_median": t["quote_age"].median(), "kalshi_fee_multiplier": mult,
            "polymarket_fee_rate": float(row.polymarket_fee_rate),
            "p_bid_side_share_of_profit": (ok & ~t["at_ask"]).sum() / max(ok.sum(), 1),
            "mean_profit_fee": t.loc[ok, "profit_fee"].mean() if ok.any() else 0.0,
            "p99_profit_fee": t["profit_fee"].quantile(0.99),
            "median_profit_fee": t["profit_fee"].median(),
            "shares_with_profit": t.loc[ok, "size"].sum(),
            "dollars_if_all_taken": (t.loc[ok, "profit_fee"] * t.loc[ok, "size"]).sum(),
        })
        all_trades.append(t)
        print(f"{row.pair_id:22s} 成交 {len(t):>6,} 笔，覆盖 {per_pair[-1]['days_covered']:.1f} 天，"
              f"价差估计 {100 * spread:.1f}¢，扣费后有利润的成交 {ok.mean():.2%}")

    pairs = pd.DataFrame(per_pair)
    RESULTS.mkdir(exist_ok=True)
    pairs.to_csv(RESULTS / "p4_executable.csv", index=False, float_format="%.6g")
    A = pd.concat(all_trades, ignore_index=True)

    thresholds = [0.0, 0.005, 0.01, 0.02]
    by_threshold = pd.DataFrame({
        "扣费后每份利润 >": [f"{100 * x:.1f}¢" for x in thresholds],
        "成交笔数占比": [f"{(A['profit_fee'] > x).mean():.2%}" for x in thresholds],
        "按份数加权占比": [f"{A.loc[A['profit_fee'] > x, 'size'].sum() / A['size'].sum():.2%}" for x in thresholds],
        "成交前后两个报价下都成立": [f"{(A['profit_robust'] > x).mean():.2%}" for x in thresholds],
        "同上，Polymarket 费率按文档的 0.05": [f"{(A['profit_fee_doc'] > x).mean():.2%}" for x in thresholds],
        "涉及的配对数": [int((A[A["profit_fee"] > x].groupby("pair_id").size() > 0).sum()) for x in thresholds],
    })
    A["phase"] = pd.cut(A["hours_to_end"], [-1, 6, 24, 72, 168, 1e9],
                        labels=["最后 6 小时", "6–24 小时", "1–3 天", "3–7 天", "7 天以上"])
    by_phase = A.groupby("phase", observed=True).agg(
        n=("profit_fee", "size"), share=("profit_fee", lambda s: (s > 0).mean()),
        share1=("profit_fee", lambda s: (s > 0.01).mean()), med=("profit_fee", "median"),
        robust=("profit_robust", lambda s: (s > 0).mean()),
    ).reset_index()
    by_phase_fmt = pd.DataFrame({
        "距结束": by_phase["phase"], "成交笔数": by_phase["n"].map("{:,}".format),
        "扣费后有利润": by_phase["share"].map("{:.2%}".format),
        "前后报价都成立": by_phase["robust"].map("{:.2%}".format),
        "利润 > 1¢": by_phase["share1"].map("{:.2%}".format),
        "利润中位数（美分）": (100 * by_phase["med"]).map("{:.2f}".format),
    })
    top = pairs.sort_values("share_fee", ascending=False)
    top_fmt = pd.DataFrame({
        "配对": top["label"], "成交笔数": top["trades"].map("{:,}".format),
        "覆盖天数": top["days_covered"].map("{:.1f}".format),
        "Polymarket 价差估计（美分）": (100 * top["pm_spread_est"]).map("{:.1f}".format),
        "不扣费有利润": top["share_nofee"].map("{:.1%}".format),
        "扣费后有利润": top["share_fee"].map("{:.1%}".format),
        "前后报价都成立": top["share_robust"].map("{:.1%}".format),
        "费率按 0.05": top["share_robust_doc_rate"].map("{:.1%}".format),
        "有利润时平均（美分）": (100 * top["mean_profit_fee"]).map("{:.2f}".format),
    })
    ok = A["profit_fee"] > 0
    rob = A["profit_robust"] > 0
    text = [
        "# P4 补充：按 Polymarket 真实成交价检验套利是否可执行",
        "",
        f"选举类 {len(pairs)} 对，Polymarket taker 成交 {len(A):,} 笔（每个市场从收盘往回最多 {MAX_PAGES} 页 × 1000 笔，"
        f"其中 {int(pairs['truncated'].sum())} 个市场因此没有覆盖满 {WINDOW_DAYS} 天）。",
        "每笔成交配 Kalshi 在它之前最近一分钟的买一 / 卖一，算两腿扣费后的利润（每份合约，结算时赔付 1 美元）。",
        "",
        f"- Polymarket 买卖价差的估计（{PAIR_WINDOW} 秒内相邻的买方、卖方成交价之差的中位数，再对各市场取中位数）："
        f"**{100 * pairs['pm_spread_est'].median():.1f} 美分**，各市场在 "
        f"{100 * pairs['pm_spread_est'].min():.1f}–{100 * pairs['pm_spread_est'].max():.1f} 美分之间。",
        f"- 不扣费时有利润的成交占 **{(A['profit_nofee'] > 0).mean():.2%}**，扣费后占 **{ok.mean():.2%}**"
        f"（按份数加权 {A.loc[ok, 'size'].sum() / A['size'].sum():.2%}）。",
        f"- 稳健口径（用成交之前和之后各一根 Kalshi 分钟线的报价，两者都有利润才算）：**{rob.mean():.2%}**，"
        f"有利润时平均每份 **{100 * A.loc[rob, 'profit_robust'].mean():.2f} 美分**。"
        f"Kalshi 报价距成交的时间中位数是 {A['quote_age'].median():.0f} 秒。",
        f"- **费率的不确定性**：以上 Polymarket 一腿用的是每个市场自己的 `feeSchedule.rate`（这 28 个市场都是 0.01）。"
        f"但官方费率文档把「政治—选举」列为 0.05。如果实际收的是 0.05，稳健口径下有利润的成交降到 "
        f"**{(A['profit_fee_doc'] > 0).mean():.2%}**，有利润时平均每份 "
        f"**{100 * A.loc[A['profit_fee_doc'] > 0, 'profit_fee_doc'].mean():.2f} 美分**。",
        f"- 方向很集中：有利润的成交里 **{(ok & ~A['at_ask']).sum() / ok.sum():.1%}** 是"
        "「Polymarket 买 NO + Kalshi 买 YES」，也就是 Polymarket 上 YES 的买一价高过 Kalshi 上 YES 的卖一价加两边手续费。",
        f"- 扣费后有利润时，平均每份 **{100 * A.loc[ok, 'profit_fee'].mean():.2f} 美分**；全部成交的利润中位数是 "
        f"**{100 * A['profit_fee'].median():.2f} 美分**。",
        f"- 假如把这些成交全部按原数量吃下，扣费后的利润合计约 **{(A.loc[ok, 'profit_fee'] * A.loc[ok, 'size']).sum():,.0f} 美元**"
        f"（这是上限：没有考虑 Kalshi 一侧的挂单量、两腿之间的时间差和资金占用）。",
        "",
        "## 按利润门槛",
        "",
        md_table(by_threshold),
        "",
        "## 按距结束的时间",
        "",
        md_table(by_phase_fmt),
        "",
        "## 各配对",
        "",
        md_table(top_fmt),
    ]
    (RESULTS / "p4_executable.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text))
    print(f"\n网络请求 {http.stats['requests']} 次，重试 {http.stats['retries']} 次，缓存命中 {http.stats['cache_hits']} 次")


if __name__ == "__main__":
    main()
