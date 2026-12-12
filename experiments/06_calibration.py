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


def balanced(panel: pd.DataFrame, taus: list[str], seed: int = 0) -> pd.DataFrame:
    """同一批市场在不同 τ 的 Brier 分数。

    各 τ 的样本本来不是同一批市场（τ = 30d 只含存续 30 天以上的市场），直接比较会混进市场构成的差别。
    这里只留在 taus 里每个 τ 都有可用价格的市场，再比较；差值的区间用按事件聚类的配对自助法。
    返回每个平台 × τ 一行：BS、区间，以及 BS(τ) − BS(最短 τ) 和它的区间。
    """
    rows = []
    for platform in PLATFORMS:
        g = panel[(panel["platform"] == platform) & panel["tau"].isin(taus)]
        wide = g.pivot(index="market_id", columns="tau", values="price").dropna()
        if len(wide) < MIN_N:
            continue
        meta = g.drop_duplicates("market_id").set_index("market_id").loc[wide.index, ["y", "weight", "event_id"]]
        y, w = meta["y"].to_numpy(float), meta["weight"].to_numpy(float)
        contrib = np.column_stack([w * (wide[t].to_numpy() - y) ** 2 for t in taus] + [w])
        per = calibration.cluster_totals(contrib, meta["event_id"].to_numpy())
        tot = per.sum(axis=0)
        boot = calibration.bootstrap_totals(per, N_BOOT, seed)
        bs, bs_boot = tot[:-1] / tot[-1], boot[:, :-1] / boot[:, -1:]
        for j, t in enumerate(taus):
            d = bs_boot[:, j] - bs_boot[:, 0]
            rows.append({
                "platform": platform, "set": "+".join(taus), "tau": t, "n": len(wide),
                "n_events": meta["event_id"].nunique(), "n_eff": w.sum() ** 2 / (w ** 2).sum(),
                "BS": bs[j], "BS_lo": np.quantile(bs_boot[:, j], 0.025), "BS_hi": np.quantile(bs_boot[:, j], 0.975),
                "diff": bs[j] - bs[0], "diff_lo": np.quantile(d, 0.025), "diff_hi": np.quantile(d, 0.975),
            })
    return pd.DataFrame(rows)


def plot_brier(bal: pd.DataFrame) -> None:
    """同一批市场（在 1h、1d、7d 都有可用价格）的 Brier 分数随 τ 的变化。"""
    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    taus = ["1h", "1d", "7d"]
    x = np.arange(len(taus))
    for k, platform in enumerate(PLATFORMS):
        s = bal[(bal["platform"] == platform) & (bal["set"] == "+".join(taus))].set_index("tau").reindex(taus)
        if s["BS"].isna().all():
            continue
        off = (k - 0.5) * 0.06
        err = np.vstack([s["BS"] - s["BS_lo"], s["BS_hi"] - s["BS"]])
        n = int(s["n"].iloc[0])
        ax.errorbar(x + off, s["BS"], yerr=err, color=COLORS[platform], marker="o", markersize=6, linewidth=2,
                    markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.4, capsize=3,
                    label=f"{LABELS[platform]} (same {n:,} markets)")
    ax.set_xticks(x, [TAU_LABEL[t] for t in taus])
    ax.set_xlim(-0.3, len(taus) - 0.7)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time before close")
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Brier score of the same markets at three horizons", loc="left")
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
    bal = pd.concat([balanced(panel, ["1h", "1d", "7d"]), balanced(panel, ["1h", "1d", "7d", "30d"])], ignore_index=True)
    bal.to_csv(RESULTS / "p2_balanced.csv", index=False, float_format="%.6g")
    plot_reliability(rel, sc)
    plot_brier(bal)
    bal_fmt = pd.DataFrame({
        "平台": bal["platform"], "市场集合": bal["set"], "τ": bal["tau"], "n": bal["n"].map("{:,}".format),
        "事件数": bal["n_events"].map("{:,}".format), "n_eff": bal["n_eff"].round(0).astype(int),
        "BS [95% CI]": [f"{a:.4f} [{b:.4f}, {c:.4f}]" for a, b, c in zip(bal["BS"], bal["BS_lo"], bal["BS_hi"])],
        "BS(τ) − BS(1h) [95% CI]": [
            "–" if t == "1h" else f"{a:+.4f} [{b:+.4f}, {c:+.4f}]"
            for t, a, b, c in zip(bal["tau"], bal["diff"], bal["diff_lo"], bal["diff_hi"])
        ],
    }) if len(bal) else pd.DataFrame()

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
        "注意两点：(1) 各 τ 的样本不是同一批市场，跨 τ 比较请看「同一批市场」一节；",
        "(2) 分箱算出的 REL 有正的小样本偏差（箱内频率的抽样噪声也会被算进去），"
        "自助法重抽后偏差更大，所以 REL 的区间下界有时会高于点估计。校准好坏的检验以 P3 的回归为准。",
        "",
        "## 各平台合计",
        "",
        fmt(pooled),
        "",
        "## 同一批市场在不同 τ 的 Brier 分数",
        "",
        "只留在所列每个 τ 都有可用价格的市场；差值的区间是按事件聚类的配对自助法。差值为正表示离结算越远越不准。",
        "",
        md_table(bal_fmt) if len(bal) else "（可用市场不足）",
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
    print("\n".join(text[:22]))


if __name__ == "__main__":
    main()
