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


def align(kalshi_rows: list[dict], polymarket_rows: list[dict], *, max_gap_hours: int = 3) -> pd.DataFrame:
    """对齐到 Kalshi 的小时网格。

    Kalshi 的 ts 是小时 K 线的结束时刻 t，报价是 t 时刻的买一 / 卖一。
    Polymarket 序列里时间戳为 t 的点就是 t 时刻的价格（实测：与 as_of=t 的查询结果、
    与 Kalshi 同一时刻的报价都吻合），所以两边直接按同一个 t 对齐，不做平移。
    某一侧在 t 没有值时向前找，最多用 max_gap_hours 小时之前的值，绝不使用 t 之后的值。
    返回列：ts、bid_k、ask_k、mid_k、p_p、gap = mid_k − p_p；任一侧缺失的时刻丢掉。
    """
    k = pd.DataFrame(kalshi_rows, columns=["ts", "yes_bid", "yes_ask", "last"])
    p = pd.DataFrame(polymarket_rows, columns=["ts", "price"])
    if k.empty or p.empty:
        return pd.DataFrame(columns=["ts", "bid_k", "ask_k", "mid_k", "p_p", "gap"])
    grid = np.arange(k["ts"].min(), k["ts"].max() + 1, 3600)
    k = k.set_index("ts").reindex(grid)[["yes_bid", "yes_ask"]].ffill(limit=max_gap_hours)
    p = p.sort_values("ts")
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


def common_window(kalshi_open_ts: int, kalshi_close_ts: int, pm_start_ts: int, pm_end_ts: int,
                  pm_closed_ts: int, days: int) -> tuple[int, int]:
    """一对市场共同的"最后 days 天"，两端对齐到整点，返回 (start, end)。

    end = min(Kalshi close_time, Polymarket min(endDate, closedTime))；
    start 不早于任何一边的开盘时间。
    """
    end = min(int(kalshi_close_ts), int(pm_end_ts), int(pm_closed_ts))
    end -= end % 3600
    start = max(end - days * 86400, int(kalshi_open_ts), int(pm_start_ts))
    start += -start % 3600
    return start, end


def yes_equivalent(trades: pd.DataFrame) -> pd.DataFrame:
    """把 Polymarket 的 taker 成交换算成 YES 合约的口径。

    taker 买 YES（价 x）或卖 NO（价 q，x = 1 − q）：成交在 YES 的卖一侧，说明当时 YES 能以 x 买到；
    taker 卖 YES（价 x）或买 NO（价 q，x = 1 − q）：成交在 YES 的买一侧，说明当时 NO 能以 1 − x 买到。
    返回列：ts、yes_price、at_ask（True = 卖一侧）、size。
    """
    is_yes = trades["outcome_index"] == 0
    buy = trades["side"] == "BUY"
    return pd.DataFrame(
        {
            "ts": trades["ts"].to_numpy(),
            "yes_price": np.where(is_yes, trades["price"], 1 - trades["price"]),
            "at_ask": np.where(is_yes, buy, ~buy),
            "size": trades["size"].to_numpy(),
        }
    )


def executable_profit(yes_price, at_ask, bid_k, ask_k, *, kalshi_fee_multiplier: float = 1.0,
                      polymarket_fee_rate: float = 0.0, with_fees: bool = True) -> np.ndarray:
    """按 Polymarket 的真实成交价配 Kalshi 当时的买一 / 卖一，两腿套利每份合约的利润。

    成交在 YES 卖一侧（价 x）：Polymarket 买 YES 付 x，Kalshi 买 NO 付 1 − bid_k；
    成交在 YES 买一侧（价 x）：Polymarket 买 NO 付 1 − x，Kalshi 买 YES 付 ask_k。
    """
    x, at_ask = np.asarray(yes_price, float), np.asarray(at_ask, bool)
    p_leg = np.where(at_ask, x, 1 - x)
    k_leg = np.where(at_ask, 1 - np.asarray(bid_k, float), np.asarray(ask_k, float))
    fee_k = KALSHI_FEE_COEF * kalshi_fee_multiplier if with_fees else 0.0
    fee_p = polymarket_fee_rate if with_fees else 0.0
    return 1 - (p_leg + k_leg + fee_k * k_leg * (1 - k_leg) + fee_p * p_leg * (1 - p_leg))
