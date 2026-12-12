"""P2：校准。Brier、对数损失、Murphy 分解、可靠性图。

用法（在项目根目录，先跑完 05）：
    .venv/bin/python experiments/06_calibration.py

读：data/raw/panel.csv.gz
写：results/p2_scores.csv          平台 × 类别 × τ 的 BS、LL、REL、RES、UNC（category = all 是全平台合计）
    results/p2_reliability.csv     平台 × τ 的可靠性表（每个价格箱一行）
    results/p2_summary.md          上面的 Markdown 摘要
    figures/p2_reliability.png     可靠性图
    figures/p2_brier_by_tau.png    BS 随 τ 的变化

所有估计都用抽样权重（还原到"有成交的二元已结算市场"这个总体），
置信区间是按事件聚类的 bootstrap（1000 次）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pm import calibration, plotting  # noqa: E402
from pm.plotting import COLORS, LABELS, TAU_LABEL, TAU_ORDER, plt  # noqa: E402

PANEL_PATH = ROOT / "data" / "raw" / "panel.csv.gz"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PLATFORMS = ["kalshi", "polymarket"]
MIN_N = 100  # 类别明细里，可用市场少于这个数的格子不报
N_BOOT = 1000


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def scores(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for platform in PLATFORMS:
        for tau in TAU_ORDER:
            sub = panel[(panel["platform"] == platform) & (panel["tau"] == tau)]
            groups = [("all", sub)] + [(c, g) for c, g in sub.groupby("category")]
            for cat, g in groups:
                if len(g) < MIN_N:
                    continue
                s = calibration.score_table(g["price"], g["y"], g["event_id"], g["weight"], n_boot=N_BOOT)
                unweighted = calibration.murphy(g["price"], g["y"])
                rows.append(
                    {"platform": platform, "category": cat, "tau": tau, **s,
                     "BS_unweighted": unweighted["BS"], "REL_unweighted": unweighted["REL"]}
                )
    out = pd.DataFrame(rows)
    cols = ["platform", "category", "tau", "n", "n_events", "n_eff", "y_mean", "p_mean", "BS", "BS_lo", "BS_hi",
            "LL", "REL", "REL_lo", "REL_hi", "RES", "UNC", "residual", "BS_unweighted", "REL_unweighted"]
    return out[cols]


def reliability(panel: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for platform in PLATFORMS:
        for tau in TAU_ORDER:
            g = panel[(panel["platform"] == platform) & (panel["tau"] == tau)]
            if len(g) < MIN_N:
                continue
            t = calibration.reliability_table(g["price"], g["y"], g["event_id"], g["weight"], n_boot=N_BOOT)
            t.insert(0, "tau", tau)
            t.insert(0, "platform", platform)
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def plot_reliability(rel: pd.DataFrame, sc: pd.DataFrame) -> None:
    plotting.apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.6), sharex=True, sharey=True)
    for i, platform in enumerate(PLATFORMS):
        for j, tau in enumerate(TAU_ORDER):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=plotting.INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            t = rel[(rel["platform"] == platform) & (rel["tau"] == tau) & (rel["n"] >= 10)]
            if len(t):
                err = np.vstack([(t["y_mean"] - t["y_lo"]).clip(lower=0), (t["y_hi"] - t["y_mean"]).clip(lower=0)])
                ax.errorbar(t["p_mean"], t["y_mean"], yerr=err, fmt="o", color=COLORS[platform], markersize=5,
                            markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.4, capsize=2.5, zorder=3)
            s = sc[(sc["platform"] == platform) & (sc["tau"] == tau) & (sc["category"] == "all")]
            if len(s):
                s = s.iloc[0]
                ax.text(0.04, 0.95, f"n = {int(s['n']):,}\nBrier = {s['BS']:.3f}\nREL = {s['REL']:.4f}",
                        transform=ax.transAxes, va="top", ha="left", fontsize=8, color=plotting.INK_2)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_title(f"{LABELS[platform]} · {TAU_LABEL[tau]} before close", loc="left")
            if i == 1:
                ax.set_xlabel("Price (mean of bin)")
            if j == 0:
                ax.set_ylabel("Share resolved YES")
    fig.suptitle("Reliability: realised frequency vs. price, November 2026 markets",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=plotting.INK)
    fig.text(0.01, 0.005, "Points: price bins (weighted by sampling weights). Bars: 95% event-clustered bootstrap intervals. "
             "Dashed line: perfect calibration.", fontsize=8, color=plotting.INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(FIGURES / "p2_reliability.png")
    plt.close(fig)


def plot_brier(sc: pd.DataFrame) -> None:
    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(TAU_ORDER))
    for k, platform in enumerate(PLATFORMS):
        s = sc[(sc["platform"] == platform) & (sc["category"] == "all")].set_index("tau").reindex(TAU_ORDER)
        off = (k - 0.5) * 0.06
        err = np.vstack([s["BS"] - s["BS_lo"], s["BS_hi"] - s["BS"]])
        ax.errorbar(x + off, s["BS"], yerr=err, color=COLORS[platform], marker="o", markersize=6, linewidth=2,
                    markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.4, capsize=3, label=LABELS[platform])
        last = s["BS"].dropna()
        if len(last):
            ax.annotate(LABELS[platform], (x[-1] + off, s["BS"].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=plotting.INK)
    ax.set_xticks(x, [TAU_LABEL[t] for t in TAU_ORDER])
    ax.set_xlim(-0.3, len(TAU_ORDER) - 0.3)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time before close")
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Prices get more accurate closer to resolution", loc="left")
    ax.legend(loc="upper left")
    fig.savefig(FIGURES / "p2_brier_by_tau.png")
    plt.close(fig)


def main() -> None:
    panel = pd.read_csv(PANEL_PATH, dtype={"market_id": str, "event_id": str})
    panel = panel[panel["usable"]]
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    sc = scores(panel)
    rel = reliability(panel)
    sc.to_csv(RESULTS / "p2_scores.csv", index=False, float_format="%.6g")
    rel.to_csv(RESULTS / "p2_reliability.csv", index=False, float_format="%.6g")
    plot_reliability(rel, sc)
    plot_brier(sc)

    def fmt(df):
        out = pd.DataFrame(
            {
                "平台": df["platform"], "类别": df["category"], "τ": df["tau"], "n": df["n"].map("{:,}".format),
                "事件数": df["n_events"].map("{:,}".format), "n_eff": df["n_eff"].round(0).astype(int),
                "ȳ": df["y_mean"].map("{:.3f}".format),
                "BS [95% CI]": [f"{a:.4f} [{b:.4f}, {c:.4f}]" for a, b, c in zip(df["BS"], df["BS_lo"], df["BS_hi"])],
                "LL": df["LL"].map("{:.4f}".format),
                "REL [95% CI]": [f"{a:.5f} [{b:.5f}, {c:.5f}]" for a, b, c in zip(df["REL"], df["REL_lo"], df["REL_hi"])],
                "RES": df["RES"].map("{:.4f}".format), "UNC": df["UNC"].map("{:.4f}".format),
            }
        )
        return md_table(out)

    pooled = sc[sc["category"] == "all"]
    by_cat = sc[sc["category"] != "all"].copy()
    by_cat["tau"] = pd.Categorical(by_cat["tau"], TAU_ORDER, ordered=True)
    by_cat = by_cat.sort_values(["platform", "category", "tau"])
    text = [
        "# P2 校准结果",
        "",
        "BS = Brier 分数，LL = 对数损失，REL = 可靠性（越小校准越好），RES = 分辨力，UNC = 不确定性。",
        "全部用抽样权重加权；区间是按事件聚类的 bootstrap（1000 次）。n_eff 是 Kish 有效样本量。",
        "",
        "## 各平台合计",
        "",
        fmt(pooled),
        "",
        f"## 按类别（只列可用市场 ≥ {MIN_N} 的格子）",
        "",
        fmt(by_cat),
        "",
        "![可靠性图](../figures/p2_reliability.png)",
        "",
        "![BS 随 τ 变化](../figures/p2_brier_by_tau.png)",
    ]
    (RESULTS / "p2_summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[:8]))


if __name__ == "__main__":
    main()
