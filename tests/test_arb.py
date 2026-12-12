"""pm/arb.py 的测试。"""
from __future__ import annotations

import pandas as pd
import pytest

from pm import arb

H = 3600


def test_align_uses_bucket_ending_at_the_hour():
    k = [{"ts": 10 * H, "yes_bid": 0.40, "yes_ask": 0.42, "last": 0.41},
         {"ts": 11 * H, "yes_bid": 0.44, "yes_ask": 0.46, "last": None}]
    p = [{"ts": 10 * H - 1800, "price": 0.50},   # 桶 [9:30, 10:00) → 对应 10:00
         {"ts": 10 * H, "price": 0.60},          # 桶 [10:00, 10:30)
         {"ts": 11 * H - 1800, "price": 0.70}]   # 桶 [10:30, 11:00) → 对应 11:00
    out = arb.align(k, p)
    assert out["ts"].tolist() == [10 * H, 11 * H]
    assert out["p_p"].tolist() == [0.50, 0.70]
    assert out["mid_k"].tolist() == pytest.approx([0.41, 0.45])
    assert out["gap"].tolist() == pytest.approx([-0.09, -0.25])


def test_align_never_looks_ahead_and_limits_forward_fill():
    k = [{"ts": t * H, "yes_bid": 0.40, "yes_ask": 0.42, "last": None} for t in range(10, 20)]
    p = [{"ts": 12 * H - 1800, "price": 0.5}]  # 只有 12:00 这一个点
    out = arb.align(k, p, max_gap_hours=3)
    assert out["ts"].tolist() == [12 * H, 13 * H, 14 * H, 15 * H]  # 10、11 点没有（不能用未来的值），16 点起太旧


def test_align_drops_empty_book():
    k = [{"ts": 10 * H, "yes_bid": 0.0, "yes_ask": 0.42, "last": None},
         {"ts": 11 * H, "yes_bid": 0.99, "yes_ask": 1.0, "last": None},
         {"ts": 12 * H, "yes_bid": 0.5, "yes_ask": 0.52, "last": None}]
    p = [{"ts": t * H - 1800, "price": 0.5} for t in (10, 11, 12)]
    assert arb.align(k, p)["ts"].tolist() == [12 * H]


def frame(bid, ask, p):
    return pd.DataFrame({"ts": [0], "bid_k": [bid], "ask_k": [ask], "p_p": [p]})


def test_costs_without_fees():
    c = arb.arb_costs(frame(0.40, 0.42, 0.50), with_fees=False).iloc[0]
    assert c["cost1"] == pytest.approx(0.42 + 0.50)   # Kalshi 买 YES + Polymarket 买 NO
    assert c["cost2"] == pytest.approx(0.50 + 0.60)   # Polymarket 买 YES + Kalshi 买 NO
    assert c["cost"] == pytest.approx(0.92) and c["profit"] == pytest.approx(0.08)


def test_costs_with_fees_and_spread():
    c = arb.arb_costs(frame(0.40, 0.42, 0.50), polymarket_fee_rate=0.05).iloc[0]
    expected = 0.42 + 0.50 + 0.07 * 0.42 * 0.58 + 0.05 * 0.5 * 0.5
    assert c["cost1"] == pytest.approx(expected)
    wider = arb.arb_costs(frame(0.40, 0.42, 0.50), polymarket_fee_rate=0.05, polymarket_half_spread=0.01).iloc[0]
    assert wider["cost1"] > c["cost1"] + 0.0099


def test_no_arbitrage_when_prices_agree():
    c = arb.arb_costs(frame(0.49, 0.51, 0.50)).iloc[0]
    assert c["profit"] < 0


def test_episodes():
    ts = [0, H, 2 * H, 3 * H, 4 * H, 6 * H, 7 * H]
    flag = [True, True, False, True, True, True, True]
    # 4H → 6H 中间断了一个小时，所以后面是两段
    assert arb.episodes(ts, flag) == [2, 2, 2]
    assert arb.episodes([], []) == []
    assert arb.episodes([0, H], [False, False]) == []
