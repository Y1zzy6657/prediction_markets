"""校准指标：Brier、对数损失、Murphy 分解、可靠性表，以及按事件聚类的 bootstrap。

记号（固定 τ，N 个市场，权重 w_i，没有权重时 w_i = 1）：
    BS  = Σ w_i (p_i − y_i)² / Σ w_i
    LL  = −Σ w_i [y_i ln p_i + (1 − y_i) ln(1 − p_i)] / Σ w_i
    按价格分箱，箱 k 内的加权均值是 p̄_k、ȳ_k，权重和是 W_k，总均值 ȳ：
    REL = Σ_k (W_k / W)(p̄_k − ȳ_k)²      可靠性（越小越好）
    RES = Σ_k (W_k / W)(ȳ_k − ȳ)²        分辨力（越大越好）
    UNC = ȳ(1 − ȳ)                        不确定性
    BS ≈ REL − RES + UNC（箱内价格不是常数，所以是近似；差值记为 residual）

同一事件下的多个市场高度相关，所以所有置信区间都对"事件"整体重抽样。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 两端分得细一些，方便看冷门（低价）和热门（高价）
EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])


def _weights(w, n: int) -> np.ndarray:
    return np.ones(n) if w is None else np.asarray(w, dtype=float)


def brier(p, y, w=None) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = _weights(w, len(p))
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def log_loss(p, y, w=None, eps: float = 1e-3) -> float:
    """对数损失。价格先截到 [eps, 1 − eps]，否则 p = 0 或 1 猜错时损失是无穷大。"""
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    w = _weights(w, len(p))
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def bin_index(p, edges=EDGES) -> np.ndarray:
    """价格落在第几个箱：[e_k, e_{k+1})，最后一个箱包含右端点 1。"""
    p = np.asarray(p, float)
    return np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)


def _bin_sums(p, y, w, edges) -> np.ndarray:
    """每个市场对各箱 (Σw, Σwp, Σwy) 的贡献，形状 (N, 3K)。"""
    k = bin_index(p, edges)
    n, K = len(p), len(edges) - 1
    out = np.zeros((n, 3 * K))
    rows = np.arange(n)
    out[rows, k] = w
    out[rows, K + k] = w * p
    out[rows, 2 * K + k] = w * y
    return out


def _decompose(totals: np.ndarray, K: int):
    """由各箱的 (Σw, Σwp, Σwy) 算 REL、RES、UNC。totals 形状 (..., 3K)。"""
    W, WP, WY = totals[..., :K], totals[..., K : 2 * K], totals[..., 2 * K :]
    with np.errstate(divide="ignore", invalid="ignore"):
        pbar = np.where(W > 0, WP / W, 0.0)
        ybar = np.where(W > 0, WY / W, 0.0)
    Wtot = W.sum(axis=-1, keepdims=True)
    base = WY.sum(axis=-1, keepdims=True) / Wtot
    rel = (W * (pbar - ybar) ** 2).sum(axis=-1) / Wtot[..., 0]
    res = (W * (ybar - base) ** 2).sum(axis=-1) / Wtot[..., 0]
    unc = (base * (1 - base))[..., 0]
    return rel, res, unc


def murphy(p, y, w=None, edges=EDGES) -> dict:
    """Murphy 分解。返回 BS、REL、RES、UNC 和 residual = BS − (REL − RES + UNC)。"""
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = _weights(w, len(p))
    K = len(edges) - 1
    rel, res, unc = _decompose(_bin_sums(p, y, w, edges).sum(axis=0), K)
    bs = brier(p, y, w)
    return {"BS": bs, "REL": float(rel), "RES": float(res), "UNC": float(unc), "residual": float(bs - (rel - res + unc))}


def cluster_totals(contrib: np.ndarray, cluster) -> np.ndarray:
    """把每个市场的贡献按事件加总，形状 (事件数, 列数)。"""
    codes, _ = pd.factorize(np.asarray(cluster))
    out = np.zeros((codes.max() + 1, contrib.shape[1]))
    np.add.at(out, codes, contrib)
    return out


def bootstrap_totals(per_cluster: np.ndarray, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """聚类 bootstrap：每次有放回地抽 E 个事件，返回各次的列总和，形状 (n_boot, 列数)。

    所有要算的统计量（箱内均值、BS、REL…）都是这些总和的函数，所以只需重抽"总和"。
    """
    rng = np.random.default_rng(seed)
    E = per_cluster.shape[0]
    out = np.empty((n_boot, per_cluster.shape[1]))
    step = 200  # 分批生成，省内存
    for start in range(0, n_boot, step):
        b = min(step, n_boot - start)
        counts = rng.multinomial(E, np.full(E, 1.0 / E), size=b).astype(float)
        out[start : start + b] = counts @ per_cluster
    return out


def reliability_table(p, y, cluster, w=None, edges=EDGES, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """可靠性表：每个价格箱一行。

    列：bin_lo、bin_hi、n（市场数）、n_events、p_mean、y_mean、y_lo、y_hi（ȳ_k 的 95% 区间）、
    gap = ȳ_k − p̄_k（买 YES 的平均毛收益）、gap_lo、gap_hi。
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = _weights(w, len(p))
    K = len(edges) - 1
    k = bin_index(p, edges)
    contrib = _bin_sums(p, y, w, edges)
    total = contrib.sum(axis=0)
    boot = bootstrap_totals(cluster_totals(contrib, cluster), n_boot, seed)

    def means(t):
        W, WP, WY = t[..., :K], t[..., K : 2 * K], t[..., 2 * K :]
        with np.errstate(divide="ignore", invalid="ignore"):
            return WP / W, WY / W

    pm_, ym = means(total)
    bp, by = means(boot)
    cl = pd.Series(np.asarray(cluster))
    rows = []
    for j in range(K):
        mask = k == j
        if not mask.any():
            continue
        y_lo, y_hi = np.nanpercentile(by[:, j], [2.5, 97.5])
        g_lo, g_hi = np.nanpercentile(by[:, j] - bp[:, j], [2.5, 97.5])
        rows.append(
            {
                "bin_lo": edges[j],
                "bin_hi": edges[j + 1],
                "n": int(mask.sum()),
                "n_events": int(cl[mask].nunique()),
                "p_mean": pm_[j],
                "y_mean": ym[j],
                "y_lo": y_lo,
                "y_hi": y_hi,
                "gap": ym[j] - pm_[j],
                "gap_lo": g_lo,
                "gap_hi": g_hi,
            }
        )
    return pd.DataFrame(rows)


def score_table(p, y, cluster, w=None, edges=EDGES, n_boot: int = 1000, seed: int = 0) -> dict:
    """一组市场的全部校准指标，BS 和 REL 带聚类 bootstrap 的 95% 区间。

    n_eff 是 Kish 有效样本量 (Σw)² / Σw²：权重差别越大，它比 n 小得越多。
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = _weights(w, len(p))
    K = len(edges) - 1
    out = murphy(p, y, w, edges)
    out["LL"] = log_loss(p, y, w)
    out["n"] = len(p)
    out["n_events"] = int(pd.Series(np.asarray(cluster)).nunique())
    out["n_eff"] = float(w.sum() ** 2 / (w**2).sum())
    out["y_mean"] = float(np.sum(w * y) / np.sum(w))
    out["p_mean"] = float(np.sum(w * p) / np.sum(w))

    contrib = np.column_stack([_bin_sums(p, y, w, edges), w * (p - y) ** 2, w])
    boot = bootstrap_totals(cluster_totals(contrib, cluster), n_boot, seed)
    bs_boot = boot[:, 3 * K] / boot[:, 3 * K + 1]
    rel_boot, _, _ = _decompose(boot[:, : 3 * K], K)
    out["BS_lo"], out["BS_hi"] = (float(v) for v in np.percentile(bs_boot, [2.5, 97.5]))
    out["REL_lo"], out["REL_hi"] = (float(v) for v in np.percentile(rel_boot, [2.5, 97.5]))
    return out
