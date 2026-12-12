"""跨平台价差与套利条件。

同一事件在 Kalshi（K）和 Polymarket（P）各有一个 YES 合约。
价差：g_t = p^K_t − p^P_t，其中 p^K 取 Kalshi 买卖报价的中间价，p^P 是 Polymarket 的历史价格（中间价）。

无风险套利要在两边各买一腿，结算时恰好一腿赔付 1 美元：
    方案 1：Kalshi 买 YES（付卖一价 ask^K）+ Polymarket 买 NO（付 1 − p^P）
    方案 2：Polymarket 买 YES（付 p^P）+ Kalshi 买 NO（付 1 − bid^K）
两腿的总成本（含两边的 taker 手续费）小于 1 才有利润，前提是两边的结算规则完全一致。
Polymarket 没有历史买卖报价，只能用中间价，所以另外给一个"每腿多付半个价差 h"的敏感性版本。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pm.bias import KALSHI_FEE_COEF


def align(kalshi_rows: list[dict], polymarket_rows: list[dict], *, bucket_seconds: int = 1800,
          max_gap_hours: int = 3) -> pd.DataFrame:
    """对齐到 Kalshi 的小时网格。

    Kalshi 的 ts 是小时 K 线的结束时刻 t；Polymarket 取 [t − bucket, t) 这个桶，
    缺的话向前找，最多用 max_gap_hours 小时之前的值；Kalshi 的报价也同样最多前向填充这么久。
    返回列：ts、bid_k、ask_k、mid_k、p_p、gap = mid_k − p_p；任一侧缺失的时刻丢掉。
    """
    k = pd.DataFrame(kalshi_rows, columns=["ts", "yes_bid", "yes_ask", "last"])
    p = pd.DataFrame(polymarket_rows, columns=["ts", "price"])
    if k.empty or p.empty:
        return pd.DataFrame(columns=["ts", "bid_k", "ask_k", "mid_k", "p_p", "gap"])
    grid = np.arange(k["ts"].min(), k["ts"].max() + 1, 3600)
    k = k.set_index("ts").reindex(grid)[["yes_bid", "yes_ask"]].ffill(limit=max_gap_hours)
    p = p.assign(ts=p["ts"] + bucket_seconds).sort_values("ts")  # 桶的终点
    p = pd.merge_asof(
        pd.DataFrame({"ts": grid}), p, on="ts", direction="backward", tolerance=max_gap_hours * 3600
    ).set_index("ts")
    out = pd.DataFrame(
        {"bid_k": k["yes_bid"], "ask_k": k["yes_ask"], "p_p": p["price"]}, index=grid
    ).dropna()
    # 报价不正常的时刻不要：买价高于卖价，或一侧已经没有挂单（0 / 1）
    out = out[(out["bid_k"] <= out["ask_k"]) & (out["bid_k"] > 0) & (out["ask_k"] < 1)]
    out["mid_k"] = (out["bid_k"] + out["ask_k"]) / 2
    out["gap"] = out["mid_k"] - out["p_p"]
    return out.rename_axis("ts").reset_index()[["ts", "bid_k", "ask_k", "mid_k", "p_p", "gap"]]


def arb_costs(df: pd.DataFrame, *, kalshi_fee_multiplier: float = 1.0, polymarket_fee_rate: float = 0.0,
              polymarket_half_spread: float = 0.0, with_fees: bool = True) -> pd.DataFrame:
    """每个时刻两种套利方案的总成本，以及较便宜的那个。

    返回列：cost1（Kalshi 买 YES + Polymarket 买 NO）、cost2（Polymarket 买 YES + Kalshi 买 NO）、
    cost = min(cost1, cost2)、profit = 1 − cost（> 0 才是套利）。
    """
    ask, bid, p = df["ask_k"].to_numpy(), df["bid_k"].to_numpy(), df["p_p"].to_numpy()
    h = polymarket_half_spread
    k_yes, k_no = ask, 1 - bid  # Kalshi 两腿的成交价
    p_yes, p_no = np.minimum(p + h, 1.0), np.minimum(1 - p + h, 1.0)  # Polymarket 两腿的成交价
    fee_k = KALSHI_FEE_COEF * kalshi_fee_multiplier if with_fees else 0.0
    fee_p = polymarket_fee_rate if with_fees else 0.0
    cost1 = k_yes + p_no + fee_k * k_yes * (1 - k_yes) + fee_p * p_no * (1 - p_no)
    cost2 = p_yes + k_no + fee_k * k_no * (1 - k_no) + fee_p * p_yes * (1 - p_yes)
    cost = np.minimum(cost1, cost2)
    return pd.DataFrame({"ts": df["ts"].to_numpy(), "cost1": cost1, "cost2": cost2, "cost": cost, "profit": 1 - cost})


def episodes(ts, flag, step: int = 3600) -> list[int]:
    """把连续满足条件的时刻合并成一段，返回每段的长度（小时数）。相邻时刻间隔必须正好是 step。"""
    lengths, run, prev = [], 0, None
    for t, f in zip(ts, flag):
        if f and prev is not None and run > 0 and t - prev == step:
            run += 1
        elif f:
            if run:
                lengths.append(run)
            run = 1
        else:
            if run:
                lengths.append(run)
            run = 0
        prev = t
    if run:
        lengths.append(run)
    return lengths
