"""P1.4：合成面板 + 数据概览表 + 数据检查。

用法（在项目根目录，先跑完 01–04）：
    .venv/bin/python experiments/05_build_panel.py

读：data/raw/{kalshi,polymarket}/prices_sample.csv.gz 和两个平台的 markets_index.csv.gz
写：data/raw/panel.csv.gz                   面板（不进 git）
    results/p1_population.csv              总体：各平台 × 类别的市场数、作废数、成交量分位数
    results/p1_sample.csv                  样本：各平台 × 类别 × τ 的抽中数、有价格数、可用数
    results/p1_overview.md                 上面两张表的 Markdown 版 + 检查结果
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from pm import categories, kalshi, polymarket  # noqa: E402
from pm import panel as panel_mod  # noqa: E402

PANEL_PATH = ROOT / "data" / "raw" / "panel.csv.gz"
RESULTS = ROOT / "results"
TAU_ORDER = ["1h", "1d", "7d", "30d"]


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def kalshi_population() -> pd.DataFrame:
    """Kalshi 2026-11 全部非组合市场，按统一类别汇总。"""
    df = pd.read_csv(
        kalshi.RAW_DIR / "markets_index.csv.gz",
        usecols=["event_ticker", "status", "result", "volume_fp"],
        dtype={"status": "category", "result": "category", "volume_fp": "float64"},
    )
    series = kalshi.load_series_categories()
    cat_of = {s: categories.kalshi_category(meta["category"]) for s, meta in series.items()}
    df["category"] = df["event_ticker"].str.split("-").str[0].map(cat_of).fillna("other")
    settled = df["status"] == "finalized"
    binary = settled & df["result"].isin(["yes", "no"])
    df["kind"] = "未结算"
    df.loc[settled, "kind"] = "作废或非二元"  # result 不是 yes / no（接口里记为 scalar：按中间价结算）
    df.loc[binary, "kind"] = "二元已结算"
    return summarize(df, "volume_fp", "kalshi")


def polymarket_population() -> pd.DataFrame:
    """Polymarket endDate 在 2026-11 的全部已关闭市场，按统一类别汇总。"""
    df = pd.read_csv(
        polymarket.RAW_DIR / "markets_index.csv.gz",
        usecols=["resolution", "volume", "tags"],
        dtype={"tags": str},
        keep_default_na=False,
    )
    df["category"] = df["tags"].map(categories.polymarket_category)
    df["kind"] = df["resolution"].map(
        {"yes": "二元已结算", "no": "二元已结算", "void": "作废或非二元", "not_binary": "作废或非二元"}
    ).fillna("未结算")
    return summarize(df, "volume", "polymarket")


def summarize(df: pd.DataFrame, vol_col: str, platform: str) -> pd.DataFrame:
    rows = []
    for cat, g in df.groupby("category"):
        b = g[g["kind"] == "二元已结算"]
        traded = b[b[vol_col] > 0][vol_col]
        rows.append(
            {
                "platform": platform,
                "category": cat,
                "markets_all": len(g),
                "binary_settled": len(b),
                "void_or_nonbinary": int((g["kind"] == "作废或非二元").sum()),
                "unsettled": int((g["kind"] == "未结算").sum()),
                "yes_share": round(float((b["resolution"] == "yes").mean()), 4) if "resolution" in b else
                round(float((b["result"] == "yes").mean()), 4),
                "with_volume": len(traded),
                "volume_total": round(float(traded.sum()), 0),
                "volume_median": round(float(traded.median()), 1) if len(traded) else 0.0,
                "volume_p90": round(float(traded.quantile(0.9)), 1) if len(traded) else 0.0,
                "volume_p99": round(float(traded.quantile(0.99)), 1) if len(traded) else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("binary_settled", ascending=False)


def sample_summary(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby(["platform", "category", "tau"])
    out = g.agg(
        sampled=("market_id", "size"),
        has_price=("price", lambda s: int(s.notna().sum())),
        usable=("usable", "sum"),
        events_usable=("event_id", lambda s: s[panel.loc[s.index, "usable"]].nunique()),
    ).reset_index()
    out["usable_share"] = (out["usable"] / out["sampled"]).round(3)
    out["tau"] = pd.Categorical(out["tau"], TAU_ORDER, ordered=True)
    return out.sort_values(["platform", "category", "tau"]).reset_index(drop=True)


def main() -> None:
    k = pd.read_csv(kalshi.RAW_DIR / "prices_sample.csv.gz", dtype={"market_id": str, "event_id": str})
    p = pd.read_csv(polymarket.RAW_DIR / "prices_sample.csv.gz", dtype={"market_id": str, "event_id": str})
    panel = panel_mod.build_panel(k, p, kalshi.load_series_categories())
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False)

    population = pd.concat([kalshi_population(), polymarket_population()], ignore_index=True)
    sample = sample_summary(panel)
    RESULTS.mkdir(exist_ok=True)
    population.to_csv(RESULTS / "p1_population.csv", index=False)
    sample.to_csv(RESULTS / "p1_sample.csv", index=False)

    checks = panel_mod.validate(panel)
    by_platform_tau = (
        panel.groupby(["platform", "tau"])
        .agg(sampled=("market_id", "size"), has_price=("price", lambda s: int(s.notna().sum())), usable=("usable", "sum"))
        .reset_index()
    )
    by_platform_tau["tau"] = pd.Categorical(by_platform_tau["tau"], TAU_ORDER, ordered=True)
    by_platform_tau = by_platform_tau.sort_values(["platform", "tau"])
    n_markets = panel.groupby("platform")["market_id"].nunique()

    text = [
        "# P1 数据概览",
        "",
        "窗口：2026-11（UTC）。Kalshi 按 `close_time`，Polymarket 按 `endDate`。原始数据抓取于 2026-12-12（UTC）。",
        "",
        "## 总体：各平台 × 类别的市场数和成交量",
        "",
        "成交量单位：Kalshi 是合约张数，Polymarket 是美元。分位数只在有成交的二元已结算市场上算。",
        "`void_or_nonbinary` 是作废、按中间价结算或不是二元的市场，不进入后面的分析。",
        "",
        md_table(population),
        "",
        "## 样本：面板里抽中的市场",
        "",
        f"- Kalshi：{n_markets.get('kalshi', 0):,} 个市场；Polymarket：{n_markets.get('polymarket', 0):,} 个市场",
        "- 抽样框：二元已结算、有成交、存续 ≥ 1 小时；按（类别 × 存续时间档）分层，每层随机抽，",
        "  Kalshi 每层最多 300 个、Polymarket 每层最多 500 个；权重 = 层内总体数 / 抽中数",
        "- `has_price`：T − τ 之前有过价格；`usable`：价格离 T − τ 不超过 max(1 小时, τ / 4)",
        "",
        md_table(by_platform_tau),
        "",
        "按平台 × 类别 × τ 的明细见 `results/p1_sample.csv`。",
        "",
        "## 数据检查",
        "",
    ]
    text += [f"- [{'x' if ok else ' '}] {name}" for name, ok in checks]
    (RESULTS / "p1_overview.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    print(f"\n面板 {len(panel):,} 行，写入 {PANEL_PATH.relative_to(ROOT)}")
    if not all(ok for _, ok in checks):
        sys.exit("有数据检查没通过。")


if __name__ == "__main__":
    main()
