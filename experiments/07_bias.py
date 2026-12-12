"""P3：系统性偏差。校准回归 + 按价格箱的买入收益（扣费前后）。

用法（在项目根目录，先跑完 05）：
    .venv/bin/python experiments/07_bias.py

读：data/raw/panel.csv.gz
写：results/p3_regression.csv      校准回归 Pr(y=1) = σ(a + b·logit p) 的 a、b 和聚类标准误，
                                   按平台 × τ，再按类别、成交量高低分组
    results/p3_returns.csv         平台 × τ × 价格箱：买 YES 的毛收益、扣费后买 YES / 买 NO 的收益
    results/p3_summary.md          Markdown 摘要
    figures/p3_returns_by_bin.png  每个价格箱的平均收益（扣费前、扣费后），带置信区间
    figures/p3_slope.png           各平台、各 τ 的斜率 b

收益的单位是"每张合约的美元"（合约赢了付 1 美元），按抽样权重加权。
手续费按 taker 算：每张 c·p·(1−p)，c 是面板里的 fee_rate（见 pm/bias.py 的说明）。
注意：价格是最后成交价（Polymarket 是历史价格序列），不是当时能成交的买卖报价，
真实交易还要付买卖价差，所以这里的"扣费后收益"是偏乐观的上界。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pm import bias, plotting  # noqa: E402
from pm.plotting import COLORS, LABELS, TAU_LABEL, TAU_ORDER, plt  # noqa: E402

PANEL_PATH = ROOT / "data" / "raw" / "panel.csv.gz"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PLATFORMS = ["kalshi", "polymarket"]
MIN_N = 200  # 回归分组里，可用市场少于这个数的不报
N_BOOT = 1000
MAX_B = 10  # 斜率超过这个数视为近似完全分离，不报


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def fit(g: pd.DataFrame) -> dict | None:
    # 结果全是 0 或全是 1、或价格几乎不变时，回归没有意义
    if len(g) < MIN_N or g["y"].nunique() < 2 or g["price"].nunique() < 5:
        return None
    try:
        res = bias.calibration_regression(g["price"], g["y"], g["event_id"], g["weight"])
    except np.linalg.LinAlgError:
        return None
    # 价格几乎完全区分了结果（近似完全分离）时，b 会发散，这样的估计不报
    return None if abs(res["b"]) > MAX_B else res


def regressions(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for platform in PLATFORMS:
        for tau in TAU_ORDER:
            sub = panel[(panel["platform"] == platform) & (panel["tau"] == tau)]
            if sub.empty:
                continue
            groups = [("all", "all", sub)]
            groups += [("category", c, g) for c, g in sub.groupby("category")]
            # 成交量高低：在（平台, τ）内按加权中位数一分为二。成交量是最终总量，属于事后信息。
            order = sub.sort_values("volume")
            cum = order["weight"].cumsum() / order["weight"].sum()
            median = order.loc[cum >= 0.5, "volume"].iloc[0]
            groups += [("volume", "low", sub[sub["volume"] <= median]), ("volume", "high", sub[sub["volume"] > median])]
            for kind, name, g in groups:
                r = fit(g)
                if r is not None:
                    rows.append({"platform": platform, "tau": tau, "group_by": kind, "group": name, **r})
    return pd.DataFrame(rows)


def returns(panel: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for platform in PLATFORMS:
        for tau in TAU_ORDER:
            g = panel[(panel["platform"] == platform) & (panel["tau"] == tau)]
            if len(g) < MIN_N:
                continue
            fee = g["fee_rate"].to_numpy() * g["price"].to_numpy() * (1 - g["price"].to_numpy())
            t = bias.returns_by_bin(g["price"], g["y"], fee, g["event_id"], g["weight"], n_boot=N_BOOT)
            t.insert(0, "tau", tau)
            t.insert(0, "platform", platform)
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def plot_returns(ret: pd.DataFrame) -> None:
    plotting.apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2), sharex=True, sharey=True)
    for i, platform in enumerate(PLATFORMS):
        for j, tau in enumerate(TAU_ORDER):
            ax = axes[i, j]
            ax.axhline(0, color=plotting.INK_2, linewidth=1)
            t = ret[(ret["platform"] == platform) & (ret["tau"] == tau) & (ret["n"] >= 10)]
            if len(t):
                x = t["p_mean"].to_numpy()
                for name, label, marker, fill, dx in [
                    ("gross", "Before fees", "o", COLORS[platform], -0.008),
                    ("net_yes", "After taker fee", "s", "white", 0.008),
                ]:
                    err = np.vstack([(t[name] - t[f"{name}_lo"]).clip(lower=0), (t[f"{name}_hi"] - t[name]).clip(lower=0)])
                    ax.errorbar(x + dx, 100 * t[name], yerr=100 * err, fmt=marker, color=COLORS[platform],
                                markerfacecolor=fill, markersize=5, markeredgewidth=1.2, elinewidth=1.2,
                                capsize=2, label=label)
            ax.set_xlim(0, 1)
            ax.set_title(f"{LABELS[platform]} · {TAU_LABEL[tau]} before close", loc="left")
            if i == 1:
                ax.set_xlabel("Price (mean of bin)")
            if j == 0:
                ax.set_ylabel("Return of buying YES\n(cents per $1 contract)")
            if j == 0:
                ax.legend(loc="lower left", fontsize=8)
    lim = np.nanpercentile(np.abs(100 * ret[["gross_lo", "gross_hi"]].to_numpy()), 97)
    for ax in axes.ravel():
        ax.set_ylim(-max(lim, 5), max(lim, 5))
    fig.suptitle("Average return of buying YES and holding to resolution, by price bin",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=plotting.INK)
    fig.text(0.01, 0.005, "Filled: before fees. Hollow: after the taker fee. Bars: 95% event-clustered bootstrap intervals. "
             "Kalshi: last trade. Polymarket: quote midpoint. Real fills would also pay the bid-ask spread.", fontsize=8, color=plotting.INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(FIGURES / "p3_returns_by_bin.png")
    plt.close(fig)


def plot_slope(reg: pd.DataFrame) -> None:
    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(TAU_ORDER))
    ax.axhline(1, color=plotting.INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("b = 1: perfectly calibrated", (x[1] + 0.5, 1), xytext=(0, -5), textcoords="offset points", ha="center", va="top",
                fontsize=8, color=plotting.INK_2)
    pooled = reg[reg["group_by"] == "all"]
    for k, platform in enumerate(PLATFORMS):
        s = pooled[pooled["platform"] == platform].set_index("tau").reindex(TAU_ORDER)
        off = (k - 0.5) * 0.08
        ax.errorbar(x + off, s["b"], yerr=1.96 * s["se_b"], fmt="o", color=COLORS[platform], markersize=6,
                    markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.6, capsize=3, label=LABELS[platform])
    ax.set_xticks(x, [TAU_LABEL[t] for t in TAU_ORDER])
    ax.set_xlim(-0.4, len(TAU_ORDER) - 0.6)
    ax.set_xlabel("Time before close")
    ax.set_ylabel("Calibration slope b")
    ax.set_title("Slope above 1 = prices not extreme enough (favourite-longshot bias)", loc="left")
    ax.legend(loc="best")
    fig.savefig(FIGURES / "p3_slope.png")
    plt.close(fig)


def main() -> None:
    panel = pd.read_csv(PANEL_PATH, dtype={"market_id": str, "event_id": str})
    panel = panel[panel["usable"]]
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    reg = regressions(panel)
    ret = returns(panel)
    reg.to_csv(RESULTS / "p3_regression.csv", index=False, float_format="%.6g")
    ret.to_csv(RESULTS / "p3_returns.csv", index=False, float_format="%.6g")
    plot_returns(ret)
    plot_slope(reg)

    def fmt_reg(df):
        return md_table(
            pd.DataFrame(
                {
                    "平台": df["platform"], "τ": df["tau"], "分组": df["group_by"] + "=" + df["group"],
                    "n": df["n"].map("{:,}".format), "事件数": df["n_clusters"].map("{:,}".format),
                    "a (SE)": [f"{a:+.3f} ({s:.3f})" for a, s in zip(df["a"], df["se_a"])],
                    "b (SE)": [f"{b:.3f} ({s:.3f})" for b, s in zip(df["b"], df["se_b"])],
                    "b 的 95% 区间": [f"[{b - 1.96 * s:.2f}, {b + 1.96 * s:.2f}]" for b, s in zip(df["b"], df["se_b"])],
                    "H0: a=0,b=1 的 p 值": df["p_value"].map("{:.3g}".format),
                }
            )
        )

    def fmt_ret(df):
        cents = lambda a, lo, hi: [f"{100 * x:+.2f} [{100 * l:+.2f}, {100 * h:+.2f}]" for x, l, h in zip(a, lo, hi)]  # noqa: E731
        return md_table(
            pd.DataFrame(
                {
                    "平台": df["platform"], "τ": df["tau"],
                    "价格箱": [f"{a:.2f}–{b:.2f}" for a, b in zip(df["bin_lo"], df["bin_hi"])],
                    "n": df["n"], "平均价格": df["p_mean"].map("{:.3f}".format),
                    "买 YES 毛收益": cents(df["gross"], df["gross_lo"], df["gross_hi"]),
                    "买 YES 扣费后": cents(df["net_yes"], df["net_yes_lo"], df["net_yes_hi"]),
                    "买 NO 扣费后": cents(df["net_no"], df["net_no_lo"], df["net_no_hi"]),
                }
            )
        )

    text = [
        "# P3 系统性偏差",
        "",
        "## 校准回归：Pr(y = 1) = σ(a + b · logit(p))",
        "",
        "完美校准是 a = 0、b = 1。b > 1 表示价格不够极端（低价合约实际更少赢，即冷门被高估）。",
        "标准误按事件聚类；估计用抽样权重。",
        f"价格几乎完全区分了结果的格子（|b| > {MAX_B}，例如结算前 1 小时已经接近 0 或 1 的类别）回归会发散，没有列出。",
        "两个平台的价格口径不同：Kalshi 是 T − τ 之前的最后成交价，Polymarket 是买卖报价的中间价。",
        "Polymarket 上还没人交易的市场，中间价常常落在 0.5 附近，这会表现为 a < 0（YES 被高估）；",
        "直接检验见 `p3_midpoint_check.md`，按成交量分组的结果也指向同一件事。",
        "",
        "### 各平台合计",
        "",
        fmt_reg(reg[reg["group_by"] == "all"]),
        "",
        "### 按成交量高低（平台 × τ 内按中位数分）",
        "",
        fmt_reg(reg[reg["group_by"] == "volume"]),
        "",
        f"### 按类别（可用市场 ≥ {MIN_N} 的格子）",
        "",
        fmt_reg(reg[reg["group_by"] == "category"].sort_values(["platform", "group", "tau"])),
        "",
        "## 按价格箱的平均收益（美分 / 每张 1 美元的合约，方括号是 95% 聚类 bootstrap 区间）",
        "",
        fmt_ret(ret),
        "",
        "![收益](../figures/p3_returns_by_bin.png)",
        "",
        "![斜率](../figures/p3_slope.png)",
    ]
    (RESULTS / "p3_summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(fmt_reg(reg[reg["group_by"] == "all"]))


if __name__ == "__main__":
    main()
