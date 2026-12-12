"""系统性偏差：校准回归、手续费、按价格箱的买入收益。

校准回归：Pr(y = 1) = σ(a + b · logit(p))。完美校准是 a = 0、b = 1。
    b > 1：价格不够极端（低价合约实际更少赢、高价合约实际更常赢），即"热门低估、冷门高估"；
    b < 1：价格过于极端。
标准误用按事件聚类的三明治估计；带抽样权重时就是加权伪似然。

手续费（2026-12 查官方文档）：
    Kalshi：taker 费 = 0.07 × fee_multiplier × C × P × (1 − P)。系数 0.07 来自
        docs.kalshi.com 的 Fee Rounding 页的算例（P = 0.055 时模型费 0.00363825 美元）；
        fee_type 和 fee_multiplier 来自 GET /series。直接会员的余额精度是 0.0001 美元，
        取整带来的额外费用每笔订单不超过 0.0001 美元，这里忽略。
    Polymarket：taker 费 = feeRate × C × p × (1 − p)，maker 不收费；feeRate 逐市场给出
        （Gamma 的 feeSchedule.rate，体育 / 金融 / 选举等 0.05，经济 / 文化 / 天气等 0.01，地缘政治 0）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from pm.calibration import EDGES, bin_index, bootstrap_totals, cluster_totals

KALSHI_FEE_COEF = 0.07


def logit(p, eps: float = 0.005) -> np.ndarray:
    """logit(p)，先把 p 截到 [eps, 1 − eps]（Kalshi 最小报价 0.01，Polymarket 0.001）。"""
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_regression(p, y, cluster, w=None, eps: float = 0.005) -> dict:
    """加权 logistic 回归 y ~ 1 + logit(p)，按 cluster 聚类的稳健标准误。

    返回 a、b、se_a、se_b、cov_ab、n、n_clusters、
    wald（检验 H0: a = 0 且 b = 1 的 χ²(2) 统计量）和 p_value。
    """
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), logit(p, eps)])
    w = np.ones(len(y)) if w is None else np.asarray(w, float)

    beta = np.array([0.0, 1.0])
    for _ in range(100):  # 牛顿法
        mu = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        grad = X.T @ (w * (y - mu))
        H = X.T @ (X * (w * mu * (1 - mu))[:, None])
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = 1 / (1 + np.exp(-X @ beta))
    H = X.T @ (X * (w * mu * (1 - mu))[:, None])
    scores = cluster_totals(X * (w * (y - mu))[:, None], cluster)  # 每个事件的得分之和
    G = scores.shape[0]
    meat = scores.T @ scores * (G / (G - 1)) if G > 1 else np.full((2, 2), np.nan)
    Hinv = np.linalg.inv(H)
    V = Hinv @ meat @ Hinv

    diff = beta - np.array([0.0, 1.0])
    try:
        wald = float(diff @ np.linalg.solve(V, diff))
        p_value = float(stats.chi2.sf(wald, df=2))
    except np.linalg.LinAlgError:
        wald, p_value = float("nan"), float("nan")
    return {
        "a": float(beta[0]),
        "b": float(beta[1]),
        "se_a": float(np.sqrt(V[0, 0])),
        "se_b": float(np.sqrt(V[1, 1])),
        "cov_ab": float(V[0, 1]),
        "n": int(len(y)),
        "n_clusters": int(G),
        "wald": wald,
        "p_value": p_value,
    }


def kalshi_taker_fee(p, multiplier=1.0) -> np.ndarray:
    """Kalshi 每张合约的 taker 手续费（美元）。"""
    p = np.asarray(p, float)
    return KALSHI_FEE_COEF * np.asarray(multiplier, float) * p * (1 - p)


def polymarket_taker_fee(p, rate) -> np.ndarray:
    """Polymarket 每份的 taker 手续费（美元）。rate 是该市场的 feeRate，不收费的市场传 0。"""
    p = np.asarray(p, float)
    return np.asarray(rate, float) * p * (1 - p)


def returns_by_bin(p, y, fee, cluster, w=None, edges=EDGES, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """每个价格箱里，以价格 p 买入并持有到结算的平均收益（每张合约，美元）。

    gross       = mean(y − p)              买 YES，不计手续费
    net_yes     = mean(y − p − fee)        买 YES，扣 taker 费
    net_no      = mean(p − y − fee)        买 NO（价格 1 − p，赢了拿 1 − y），扣 taker 费
    每个量都带按事件聚类 bootstrap 的 95% 区间（*_lo、*_hi）。
    """
    p, y, fee = np.asarray(p, float), np.asarray(y, float), np.asarray(fee, float)
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    K = len(edges) - 1
    k = bin_index(p, edges)
    n = len(p)
    rows_idx = np.arange(n)
    contrib = np.zeros((n, 4 * K))
    contrib[rows_idx, k] = w
    contrib[rows_idx, K + k] = w * (y - p)
    contrib[rows_idx, 2 * K + k] = w * (y - p - fee)
    contrib[rows_idx, 3 * K + k] = w * (p - y - fee)
    total = contrib.sum(axis=0)
    boot = bootstrap_totals(cluster_totals(contrib, cluster), n_boot, seed)

    out = []
    for j in range(K):
        mask = k == j
        if not mask.any():
            continue
        row = {"bin_lo": edges[j], "bin_hi": edges[j + 1], "n": int(mask.sum()),
               "p_mean": float(np.sum(w[mask] * p[mask]) / np.sum(w[mask])),
               "fee_mean": float(np.sum(w[mask] * fee[mask]) / np.sum(w[mask]))}
        for i, name in enumerate(["gross", "net_yes", "net_no"], start=1):
            row[name] = total[i * K + j] / total[j]
            with np.errstate(divide="ignore", invalid="ignore"):
                b = boot[:, i * K + j] / boot[:, j]
            row[f"{name}_lo"], row[f"{name}_hi"] = np.nanpercentile(b, [2.5, 97.5])
        out.append(row)
    return pd.DataFrame(out)
