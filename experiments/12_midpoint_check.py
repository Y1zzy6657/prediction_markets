"""P3（补充）：Polymarket 在 7 天、30 天时"YES 被高估"，是真的偏差还是中间价的假象？

用法（在项目根目录，先跑完 05）：
    .venv/bin/python experiments/12_midpoint_check.py

Polymarket 的历史价格是买卖报价的中间价。一个还没人交易的市场，盘口可能是买 0.01 / 卖 0.99，
中间价就是 0.5，但没有任何人按 0.5 成交过。P3 里 0.3–0.6 这一段价格的 YES 实际赢的比例远低于价格，
这里抽一部分这样的观测，用逐笔成交直接看：
  - 在观测时刻 T − τ 之前，这个市场到底有没有成交过？
  - 有成交的话，最后一笔成交价（换算成 YES 口径）和中间价差多少？哪个更接近实际结果？

读：data/raw/panel.csv.gz、Polymarket 市场列表（取 condition_id）
写：results/p3_midpoint_check.md
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pm import arb, http, polymarket  # noqa: E402

PANEL_PATH = ROOT / "data" / "raw" / "panel.csv.gz"
RESULTS = ROOT / "results"
N_SAMPLE = 400
SEED = 20261212
MAX_PAGES = 3  # 成交超过 3000 笔还没翻到观测时刻的市场不查（它们不是这里关心的冷清市场）
RECENT = 86400  # "最近有成交"：观测时刻之前 24 小时内
http.HOST_INTERVAL["data-api.polymarket.com"] = 0.1


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def last_trade(condition_id: str, obs_ts: int) -> dict:
    """观测时刻之前的最后一笔成交（YES 口径）。reached = 是否翻到了观测时刻之前。"""
    rows = polymarket.trades(condition_id, 0, max_pages=MAX_PAGES)
    if not rows:
        return {"reached": True, "n_before": 0, "last_px": np.nan, "last_age": np.nan}
    t = arb.yes_equivalent(pd.DataFrame(rows)[lambda d: d["outcome_index"].isin([0, 1])])
    reached = len(rows) < MAX_PAGES * 1000 or t["ts"].min() <= obs_ts
    before = t[t["ts"] <= obs_ts].sort_values("ts")
    if before.empty:
        return {"reached": reached, "n_before": 0, "last_px": np.nan, "last_age": np.nan}
    return {"reached": True, "n_before": len(before), "last_px": float(before["yes_price"].iloc[-1]),
            "last_age": float(obs_ts - before["ts"].iloc[-1])}


def main() -> None:
    panel = pd.read_csv(PANEL_PATH, dtype={"market_id": str, "event_id": str})
    pool = panel[
        (panel["platform"] == "polymarket") & panel["usable"] & panel["tau"].isin(["7d", "30d"])
        & (panel["price"] >= 0.3) & (panel["price"] < 0.6)
    ]
    sample = pool.sample(n=min(N_SAMPLE, len(pool)), random_state=SEED).reset_index(drop=True)
    cond = pd.read_csv(
        polymarket.RAW_DIR / "markets_index.csv.gz", dtype=str, keep_default_na=False, low_memory=False,
        usecols=["market_id", "condition_id"],
    ).set_index("market_id")["condition_id"]

    with ThreadPoolExecutor(6) as ex:
        info = list(ex.map(lambda r: last_trade(cond[r.market_id], int(r.obs_ts)), sample.itertuples()))
    s = pd.concat([sample, pd.DataFrame(info)], axis=1)
    s = s[s["reached"]]

    def group(row) -> str:
        if row["n_before"] == 0:
            return "之前没有任何成交"
        return "24 小时内有成交" if row["last_age"] <= RECENT else "有成交，但最后一笔在 24 小时之前"

    s["group"] = s.apply(group, axis=1)
    order = ["之前没有任何成交", "有成交，但最后一笔在 24 小时之前", "24 小时内有成交"]
    rows = []
    for name in order + ["合计"]:
        g = s if name == "合计" else s[s["group"] == name]
        if g.empty:
            continue
        has = g.dropna(subset=["last_px"])
        rows.append({
            "观测时刻之前的成交情况": name, "观测数": len(g), "占比": f"{len(g) / len(s):.1%}",
            "中间价均值": f"{g['price'].mean():.3f}",
            "最后成交价均值": f"{has['last_px'].mean():.3f}" if len(has) else "–",
            "YES 实际赢的比例": f"{g['y'].mean():.3f}",
            "Brier（中间价）": f"{((g['price'] - g['y']) ** 2).mean():.3f}",
            "Brier（最后成交价）": f"{((has['last_px'] - has['y']) ** 2).mean():.3f}" if len(has) else "–",
        })
    table = pd.DataFrame(rows)
    none, recent = s[s["group"] == order[0]], s[s["group"] == order[2]]
    text = [
        "# P3 补充：Polymarket 的「YES 被高估」是不是中间价的假象",
        "",
        f"从面板里 Polymarket、τ ∈ {{7d, 30d}}、价格在 [0.3, 0.6) 的 {len(pool):,} 个可用观测中随机抽 {len(sample)} 个"
        f"（种子 {SEED}），查每个市场的逐笔成交；其中 {len(s)} 个能确定观测时刻之前的成交情况。这里不加抽样权重，只是诊断。",
        "",
        md_table(table),
        "",
        f"- **{len(none) / len(s):.1%}** 的观测在那个时刻之前一笔成交都没有：中间价均值 {none['price'].mean():.3f}，"
        f"而 YES 实际只赢了 {none['y'].mean():.1%}。这些价格只是空盘口的中点，没有人按这个价格成交过。"
        if len(none) else "- 没有发现观测时刻之前完全没有成交的市场。",
        f"- 24 小时内有成交的观测：中间价均值 {recent['price'].mean():.3f}，YES 实际赢的比例 {recent['y'].mean():.1%}。"
        if len(recent) else "",
        "",
        "所以 P3 里 Polymarket 在 7 天、30 天时的偏差，要分开看：没有成交支撑的那部分是报价口径造成的，不能当作可以交易的偏差。",
    ]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "p3_midpoint_check.md").write_text("\n".join(t for t in text if t is not None) + "\n", encoding="utf-8")
    print("\n".join(text))
    print(f"\n网络请求 {http.stats['requests']} 次，重试 {http.stats['retries']} 次，缓存命中 {http.stats['cache_hits']} 次")


if __name__ == "__main__":
    main()
