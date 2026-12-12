"""P4：跨平台价差。同一事件在 Kalshi 和 Polymarket 上的价格差多少，扣费后有没有套利空间。

用法（在项目根目录，先确认 data/matched_events.csv 存在）：
    .venv/bin/python experiments/09_cross_platform.py

读：data/matched_events.csv（44 对，含两边结算规则的差异）
抓：Kalshi 小时 K 线（买一 / 卖一）、Polymarket 30 分钟价格序列（中间价），都有本地缓存
写：results/p4_pairs.csv            每对的价差和套利统计
    results/p4_summary.md           汇总
    figures/p4_gap_distribution.png |g_t| 的分布（按类别）
    figures/p4_gap_examples.png     四个例子的价格和价差随时间的变化

时间窗：每对取两边共同的"最后一段"——结束于 min(Kalshi close_time, Polymarket min(endDate, closedTime))，
选举和美联储往前 30 天，NFL 往前 7 天（Kalshi 的比赛市场只提前十来天开盘）。
每小时一个观测。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pm import arb, http, kalshi, plotting, polymarket  # noqa: E402
from pm.plotting import plt  # noqa: E402

MATCHED_PATH = ROOT / "data" / "matched_events.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WINDOW_DAYS = {"election_senate": 30, "election_governor": 30, "election_control": 30, "fed": 30, "nfl": 7}
CATEGORY_LABEL = {
    "election_senate": "Senate races", "election_governor": "Governor races",
    "election_control": "Control of Congress", "fed": "Fed decisions", "nfl": "NFL games",
}
CATEGORY_COLOR = {  # 参考色板的前五个类别色，顺序固定
    "election_senate": "#257de0", "election_governor": "#f47230", "election_control": "#00b894",
    "fed": "#f2a600", "nfl": "#ee7fac",
}
HALF_SPREAD = 0.005  # Polymarket 每腿比中间价多付 0.5 美分（实测买卖价差约 1 美分，见 10 脚本）
DOC_ELECTION_RATE = 0.05  # 官方费率文档里"Politics — elections"的 taker 费率
http.HOST_INTERVAL["data-api.polymarket.com"] = 0.06


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def pair_series(row, series_meta: dict) -> pd.DataFrame:
    """一对市场对齐后的小时序列，带三种口径的套利利润。"""
    start, end = arb.common_window(
        kalshi.to_ts(row.kalshi_open), kalshi.to_ts(row.kalshi_close),
        row.polymarket_start, row.polymarket_end, row.polymarket_closed, WINDOW_DAYS[row.category],
    )
    k = kalshi.candlesticks(row.kalshi_series, row.kalshi_ticker, start, end)
    p = polymarket.price_history(str(row.polymarket_yes_token), start - 3 * 3600, end + 1)
    df = arb.align(k, p)
    if df.empty:
        return df
    mult = float(series_meta.get(row.kalshi_series, {}).get("fee_multiplier", 1.0))
    kw = {"kalshi_fee_multiplier": mult, "polymarket_fee_rate": float(row.polymarket_fee_rate)}
    df["profit_nofee"] = arb.arb_costs(df, with_fees=False)["profit"].to_numpy()
    df["profit_fee"] = arb.arb_costs(df, **kw)["profit"].to_numpy()
    df["profit_fee_spread"] = arb.arb_costs(df, polymarket_half_spread=HALF_SPREAD, **kw)["profit"].to_numpy()
    # 敏感性：官方费率文档把"政治—选举"列为 0.05，而选举市场自己的 feeSchedule.rate 是 0.01
    doc_rate = max(DOC_ELECTION_RATE, kw["polymarket_fee_rate"]) if row.category.startswith("election") else kw["polymarket_fee_rate"]
    df["profit_fee_spread_doc"] = arb.arb_costs(
        df, polymarket_half_spread=HALF_SPREAD, kalshi_fee_multiplier=mult, polymarket_fee_rate=doc_rate
    )["profit"].to_numpy()
    df["hours_to_end"] = (end - df["ts"]) / 3600
    return df


def pair_stats(row, df: pd.DataFrame) -> dict:
    g = df["gap"].abs()
    out = {
        "pair_id": row.pair_id, "category": row.category, "label": row.label, "hours": len(df),
        "gap_mean": df["gap"].mean(), "abs_gap_mean": g.mean(), "abs_gap_median": g.median(),
        "abs_gap_p95": g.quantile(0.95), "abs_gap_max": g.max(),
        "kalshi_spread_mean": (df["ask_k"] - df["bid_k"]).mean(),
    }
    for name in ["nofee", "fee", "fee_spread", "fee_spread_doc"]:
        flag = df[f"profit_{name}"] > 0
        runs = arb.episodes(df["ts"].tolist(), flag.tolist())
        out[f"arb_share_{name}"] = flag.mean()
        out[f"arb_episodes_{name}"] = len(runs)
        out[f"arb_mean_hours_{name}"] = float(np.mean(runs)) if runs else 0.0
        out[f"arb_max_hours_{name}"] = max(runs) if runs else 0
        out[f"arb_mean_profit_{name}"] = df.loc[flag, f"profit_{name}"].mean() if flag.any() else 0.0
        out[f"arb_max_profit_{name}"] = df[f"profit_{name}"].max()
    return out


def plot_distribution(all_rows: pd.DataFrame) -> None:
    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    grid = np.linspace(0, 0.08, 161)
    for cat, label in CATEGORY_LABEL.items():
        g = all_rows.loc[all_rows["category"] == cat, "gap"].abs().to_numpy()
        if len(g) == 0:
            continue
        share = [(g > x).mean() for x in grid]
        ax.plot(100 * grid, share, color=CATEGORY_COLOR[cat], linewidth=2, label=f"{label} (n = {len(g):,} hours)")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1)
    ax.set_xlim(0, 8)
    ax.set_xlabel("Absolute price gap between platforms |g| (cents)")
    ax.set_ylabel("Share of hours with a gap larger than x")
    ax.set_title("Most of the time the two platforms agree to within 1–2 cents", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(FIGURES / "p4_gap_distribution.png")
    plt.close(fig)


def plot_examples(series: dict, matched: pd.DataFrame, stats: pd.DataFrame) -> None:
    """每类挑价差最大的一对（国会控制权并入参议院一类），画两边价格。"""
    plotting.apply_style()
    picks = []
    for cats in [["election_senate"], ["election_governor", "election_control"], ["fed"], ["nfl"]]:
        s = stats[stats["category"].isin(cats) & (stats["hours"] >= 48)]
        if len(s):
            picks.append(s.sort_values("abs_gap_mean", ascending=False).iloc[0]["pair_id"])
    fig, axes = plt.subplots(2, len(picks), figsize=(3.4 * len(picks), 5.2), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1]}, squeeze=False)
    for j, pid in enumerate(picks):
        df = series[pid]
        label = matched.loc[matched["pair_id"] == pid, "label"].iloc[0]
        x = -df["hours_to_end"] / 24
        ax = axes[0, j]
        ax.fill_between(x, df["bid_k"], df["ask_k"], color=plotting.COLORS["kalshi"], alpha=0.25, linewidth=0)
        ax.plot(x, df["mid_k"], color=plotting.COLORS["kalshi"], linewidth=1.6, label="Kalshi (bid–ask band, mid)")
        ax.plot(x, df["p_p"], color=plotting.COLORS["polymarket"], linewidth=1.6, label="Polymarket (mid)")
        ax.set_title(label if len(label) < 38 else label[:36] + "…", loc="left", fontsize=9)
        ax.set_ylim(0, 1)
        if j == 0:
            ax.set_ylabel("Price of YES")
            ax.legend(loc="best", fontsize=7)
        ax2 = axes[1, j]
        ax2.axhline(0, color=plotting.INK_2, linewidth=1)
        ax2.plot(x, 100 * df["gap"], color=plotting.INK, linewidth=1.2)
        ax2.set_xlabel("Days before close")
        if j == 0:
            ax2.set_ylabel("Gap K − P (cents)")
    fig.suptitle("Cross-platform prices for the pair with the largest average gap in each group",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=plotting.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES / "p4_gap_examples.png")
    plt.close(fig)


def main() -> None:
    matched = pd.read_csv(MATCHED_PATH, dtype={"polymarket_id": str, "polymarket_yes_token": str})
    series_meta = kalshi.load_series_categories()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    series, stats = {}, []
    for row in matched.itertuples(index=False):
        df = pair_series(row, series_meta)
        if len(df) < 24:
            print(f"跳过 {row.pair_id}（对齐后只有 {len(df)} 小时）")
            continue
        series[row.pair_id] = df.assign(pair_id=row.pair_id, category=row.category)
        stats.append(pair_stats(row, df))
    stats = pd.DataFrame(stats)
    stats.to_csv(RESULTS / "p4_pairs.csv", index=False, float_format="%.6g")
    all_rows = pd.concat(series.values(), ignore_index=True)

    plot_distribution(all_rows)
    plot_examples(series, matched, stats)

    def summarize(g: pd.DataFrame, s: pd.DataFrame, name: str) -> dict:
        a = g["gap"].abs()
        row = {
            "类别": name, "配对数": len(s), "小时数": f"{len(g):,}",
            "|g| 中位数": f"{100 * a.median():.2f}", "|g| 均值": f"{100 * a.mean():.2f}",
            "|g| 95% 分位": f"{100 * a.quantile(0.95):.2f}", "|g| 最大": f"{100 * a.max():.1f}",
            "Kalshi 买卖价差均值": f"{100 * (g['ask_k'] - g['bid_k']).mean():.2f}",
        }
        for key, label in [("nofee", "不扣费"), ("fee", "扣费后"), ("fee_spread", "扣费+半价差"),
                           ("fee_spread_doc", "扣费+半价差，选举费率 0.05")]:
            flag = g[f"profit_{key}"] > 0
            runs = [r for pid, d in g.groupby("pair_id") for r in arb.episodes(d["ts"].tolist(), (d[f"profit_{key}"] > 0).tolist())]
            row[f"套利时间占比（{label}）"] = f"{flag.mean():.2%}"
            row[f"平均持续小时（{label}）"] = f"{np.mean(runs):.1f}" if runs else "–"
            row[f"套利时平均利润（{label}，美分）"] = f"{100 * g.loc[flag, f'profit_{key}'].mean():.2f}" if flag.any() else "–"
        return row

    rows = [summarize(all_rows, stats, "全部")]
    for cat in CATEGORY_LABEL:
        g = all_rows[all_rows["category"] == cat]
        if len(g):
            rows.append(summarize(g, stats[stats["category"] == cat], cat))
    summary = pd.DataFrame(rows)

    # 离结束越近价差越大吗
    all_rows["phase"] = pd.cut(all_rows["hours_to_end"], [-1, 6, 24, 72, 168, 1e9],
                               labels=["最后 6 小时", "6–24 小时", "1–3 天", "3–7 天", "7 天以上"])
    by_phase = all_rows.groupby("phase", observed=True).agg(
        小时数=("gap", "size"),
        abs_gap_median=("gap", lambda s: 100 * s.abs().median()),
        abs_gap_mean=("gap", lambda s: 100 * s.abs().mean()),
        arb_fee=("profit_fee", lambda s: (s > 0).mean()),
        arb_fee_spread=("profit_fee_spread", lambda s: (s > 0).mean()),
    ).reset_index()
    by_phase_fmt = pd.DataFrame({
        "距结束": by_phase["phase"], "小时数": by_phase["小时数"].map("{:,}".format),
        "|g| 中位数（美分）": by_phase["abs_gap_median"].map("{:.2f}".format),
        "|g| 均值（美分）": by_phase["abs_gap_mean"].map("{:.2f}".format),
        "套利时间占比（扣费后）": by_phase["arb_fee"].map("{:.2%}".format),
        "套利时间占比（扣费+半价差）": by_phase["arb_fee_spread"].map("{:.2%}".format),
    })

    top = stats.sort_values("arb_share_fee", ascending=False).head(10)
    top_fmt = pd.DataFrame({
        "配对": top["label"], "小时数": top["hours"],
        "|g| 均值（美分）": (100 * top["abs_gap_mean"]).map("{:.2f}".format),
        "套利时间占比（扣费后）": top["arb_share_fee"].map("{:.1%}".format),
        "最长持续小时": top["arb_max_hours_fee"],
        "最大利润（美分）": (100 * top["arb_max_profit_fee"]).map("{:.2f}".format),
    })

    text = [
        "# P4 跨平台价差",
        "",
        f"配对 {len(stats)} 对（配对表 `data/matched_events.csv` 共 {len(matched)} 对），每小时一个观测，共 {len(all_rows):,} 个小时。",
        "价差 g = Kalshi 中间价 − Polymarket 中间价，单位美分。",
        "套利口径：一边买 YES、另一边买 NO，两腿总成本 < 1 美元。Kalshi 一腿按当时的买一 / 卖一成交；",
        f"Polymarket 没有历史盘口，按中间价成交，另给一个每腿多付 {100 * HALF_SPREAD:.1f} 美分（半个价差）的版本，",
        "以及在此基础上把选举类的 Polymarket 费率从市场字段的 0.01 换成官方费率文档的 0.05 的版本。",
        "用真实成交价做的检验见 `p4_executable.md`。",
        "",
        "## 汇总",
        "",
        md_table(summary.T.reset_index().rename(columns={"index": "指标"}).pipe(lambda d: d.set_axis(d.iloc[0], axis=1).iloc[1:])),
        "",
        "## 按距结束的时间",
        "",
        md_table(by_phase_fmt),
        "",
        "## 扣费后套利时间占比最高的 10 对",
        "",
        md_table(top_fmt),
        "",
        "![价差分布](../figures/p4_gap_distribution.png)",
        "",
        "![例子](../figures/p4_gap_examples.png)",
    ]
    (RESULTS / "p4_summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[:22]))
    print(f"\n网络请求 {http.stats['requests']} 次，重试 {http.stats['retries']} 次，缓存命中 {http.stats['cache_hits']} 次")


if __name__ == "__main__":
    main()
