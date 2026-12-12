"""P5（可选）：再校准模型的样本外检验。修正后的概率能不能比市场价格本身更准？

用法（在项目根目录，先跑完 05）：
    .venv/bin/python experiments/11_recalibration.py

读：data/raw/panel.csv.gz
写：results/p5_recalibration.csv、results/p5_summary.md、figures/p5_bss.png

做法：
  - 按结算时间 T 把市场分成两半：T 早于 2026-11-16 00:00 UTC 的是训练集，其余是测试集。
    同一个事件的市场 T 基本相同，所以不会有事件横跨两边的严重泄漏；跨界的事件整体归到训练集。
  - 每个平台 × τ 单独拟合，模型只在训练集上估计：
      A：q = σ(a + b·logit p)                       （P3 的校准回归）
      B：q = σ(a_类别 + b·logit p)                  （每个类别一个截距）
  - 在测试集上算 Brier 技能分 BSS = 1 − BS_model / BS_market（按抽样权重加权）。
    BSS > 0 表示修正后的概率比市场价格更准。
  - 置信区间：模型固定不动，对测试集按事件做聚类自助法（1000 次）。
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from pm import bias, calibration, plotting  # noqa: E402
from pm.plotting import COLORS, LABELS, TAU_LABEL, TAU_ORDER, plt  # noqa: E402

PANEL_PATH = ROOT / "data" / "raw" / "panel.csv.gz"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SPLIT_TS = int(pd.Timestamp("2026-11-16T00:00:00Z").timestamp())
PLATFORMS = ["kalshi", "polymarket"]
MIN_TRAIN, MIN_TEST = 300, 300
MIN_CATEGORY = 100  # 训练集里少于这么多市场的类别并入 "other"
N_BOOT = 1000


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def design(g: pd.DataFrame, categories: list[str] | None) -> np.ndarray:
    x = bias.logit(g["price"].to_numpy())
    if categories is None:
        return np.column_stack([np.ones(len(g)), x])
    cat = g["category"].where(g["category"].isin(categories), "other")
    dummies = np.column_stack([(cat == c).to_numpy(float) for c in categories])
    return np.column_stack([dummies, x])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, by_category: bool) -> np.ndarray | None:
    categories = None
    if by_category:
        counts = train["category"].value_counts()
        categories = sorted(set(counts[counts >= MIN_CATEGORY].index) | {"other"})
        if len(categories) < 2:
            return None
    X, Xt = design(train, categories), design(test, categories)
    keep = X.std(axis=0) > 0  # 训练集里全 0 的类别列去掉
    keep[-1] = True
    if categories is None:
        keep[:] = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.GLM(train["y"].to_numpy(float), X[:, keep], family=sm.families.Binomial(),
                         freq_weights=train["weight"].to_numpy(float)).fit(maxiter=200)
    except Exception:  # 完全可分等情况
        return None
    if not np.all(np.isfinite(res.params)) or np.abs(res.params).max() > 30:
        return None
    return 1 / (1 + np.exp(-(Xt[:, keep] @ res.params)))


def bss_with_ci(p, q, y, w, cluster, seed: int = 0) -> dict:
    contrib = np.column_stack([w * (q - y) ** 2, w * (p - y) ** 2, w])
    per = calibration.cluster_totals(contrib, cluster)
    tot = per.sum(axis=0)
    boot = calibration.bootstrap_totals(per, N_BOOT, seed)
    b = 1 - boot[:, 0] / boot[:, 1]
    d = (boot[:, 1] - boot[:, 0]) / boot[:, 2]
    return {
        "bs_market": tot[1] / tot[2], "bs_model": tot[0] / tot[2], "bss": 1 - tot[0] / tot[1],
        "bss_lo": np.quantile(b, 0.025), "bss_hi": np.quantile(b, 0.975),
        "bs_diff": (tot[1] - tot[0]) / tot[2], "bs_diff_lo": np.quantile(d, 0.025), "bs_diff_hi": np.quantile(d, 0.975),
        "p_model_worse": float((b <= 0).mean()),
    }


def main() -> None:
    panel = pd.read_csv(PANEL_PATH, dtype={"market_id": str, "event_id": str})
    panel = panel[panel["usable"]].copy()
    # 事件整体归到一边：只要事件里有一个市场早于分界点，整个事件进训练集
    first_T = panel.groupby("event_id")["T"].transform("min")
    panel["is_train"] = first_T < SPLIT_TS

    rows = []
    for platform in PLATFORMS:
        for tau in TAU_ORDER:
            g = panel[(panel["platform"] == platform) & (panel["tau"] == tau)]
            train, test = g[g["is_train"]], g[~g["is_train"]]
            if len(train) < MIN_TRAIN or len(test) < MIN_TEST or train["y"].nunique() < 2:
                continue
            base = bias.calibration_regression(train["price"], train["y"], train["event_id"], train["weight"])
            for name, by_category in [("A: a + b·logit p", False), ("B: 类别截距 + b·logit p", True)]:
                q = fit_predict(train, test, by_category)
                if q is None:
                    continue
                stats = bss_with_ci(test["price"].to_numpy(), q, test["y"].to_numpy(float),
                                    test["weight"].to_numpy(float), test["event_id"].to_numpy())
                rows.append({
                    "platform": platform, "tau": tau, "model": name,
                    "n_train": len(train), "n_test": len(test),
                    "events_train": train["event_id"].nunique(), "events_test": test["event_id"].nunique(),
                    "train_a": base["a"], "train_b": base["b"], **stats,
                })
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "p5_recalibration.csv", index=False, float_format="%.6g")

    # 图：每个平台 × τ 的 BSS 和置信区间（模型 A）
    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    a = out[out["model"].str.startswith("A")]
    for k, platform in enumerate(PLATFORMS):
        s = a[a["platform"] == platform].set_index("tau").reindex(TAU_ORDER).dropna(subset=["bss"])
        x = np.array([TAU_ORDER.index(t) for t in s.index]) + (k - 0.5) * 0.18
        ax.errorbar(x, 100 * s["bss"], yerr=[100 * (s["bss"] - s["bss_lo"]), 100 * (s["bss_hi"] - s["bss"])],
                    fmt="o", color=COLORS[platform], markersize=7, capsize=3, linewidth=1.6, label=LABELS[platform])
    ax.axhline(0, color=plotting.INK_2, linewidth=1)
    ax.set_xticks(range(len(TAU_ORDER)), [TAU_LABEL[t] for t in TAU_ORDER])
    ax.set_xlabel("Time before close")
    ax.set_ylabel("Out-of-sample Brier skill score (%)")
    ax.set_title("Recalibrated probabilities vs. the market price itself (above 0 = model wins)", loc="left")
    ax.legend(loc="best")
    fig.savefig(FIGURES / "p5_bss.png")
    plt.close(fig)

    fmt = pd.DataFrame({
        "平台": out["platform"], "τ": out["tau"], "模型": out["model"],
        "训练 / 测试市场数": out["n_train"].map("{:,}".format) + " / " + out["n_test"].map("{:,}".format),
        "训练集 b": out["train_b"].map("{:.3f}".format),
        "BS 市场": out["bs_market"].map("{:.4f}".format), "BS 模型": out["bs_model"].map("{:.4f}".format),
        "BSS": out["bss"].map("{:+.2%}".format),
        "95% 区间": "[" + out["bss_lo"].map("{:+.2%}".format) + ", " + out["bss_hi"].map("{:+.2%}".format) + "]",
        "显著为正": np.where(out["bss_lo"] > 0, "是", np.where(out["bss_hi"] < 0, "显著为负", "否")),
    })
    n_pos, n_neg = int((out["bss_lo"] > 0).sum()), int((out["bss_hi"] < 0).sum())
    text = [
        "# P5 再校准模型的样本外检验",
        "",
        "训练集：结算时间早于 2026-11-16 00:00 UTC 的事件；测试集：其余事件。模型只在训练集上估计。",
        "BSS = 1 − BS_model / BS_market，大于 0 表示修正后的概率比市场价格更准；区间是对测试集按事件聚类自助法的 95% 区间。",
        "",
        f"共 {len(out)} 个（平台 × τ × 模型）组合：BSS 显著为正的 {n_pos} 个，显著为负的 {n_neg} 个，其余 {len(out) - n_pos - n_neg} 个与 0 没有显著差别。",
        "",
        md_table(fmt),
        "",
        "![BSS](../figures/p5_bss.png)",
    ]
    (RESULTS / "p5_summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
