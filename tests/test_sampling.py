"""pm/sampling.py 和 pm/categories.py 的测试。"""
from __future__ import annotations

import pandas as pd

from pm import categories, sampling


def frame():
    return pd.DataFrame(
        {
            "id": [f"m{i:03d}" for i in range(100)],
            "cat": ["a"] * 70 + ["b"] * 25 + ["c"] * 5,
        }
    )


def test_cap_and_weights():
    s = sampling.stratified_sample(frame(), ["cat"], cap=10, seed=0)
    assert s.groupby("cat").size().to_dict() == {"a": 10, "b": 10, "c": 5}
    # 权重之和还原每层的总体数量
    assert s.groupby("cat")["weight"].sum().round(6).to_dict() == {"a": 70.0, "b": 25.0, "c": 5.0}
    assert s["id"].is_unique


def test_deterministic_and_order_independent():
    a = sampling.stratified_sample(frame(), ["cat"], cap=10, seed=7)
    b = sampling.stratified_sample(frame().sample(frac=1, random_state=3), ["cat"], cap=10, seed=7)
    assert sorted(a["id"]) == sorted(b["id"])
    c = sampling.stratified_sample(frame(), ["cat"], cap=10, seed=8)
    assert sorted(a["id"]) != sorted(c["id"])


def test_life_bucket():
    life = pd.Series([10, 3600, 86399, 86400, 7 * 86400, 30 * 86400, 10**9])
    got = sampling.life_bucket(life).tolist()
    assert pd.isna(got[0])
    assert got[1:] == ["1h-1d", "1h-1d", "1d-7d", "7d-30d", "30d+", "30d+"]


def test_category_mapping():
    assert categories.kalshi_category("Elections") == "politics"
    assert categories.kalshi_category("Commodities") == "finance"
    assert categories.kalshi_category(None) == "other"
    assert categories.polymarket_category("Sports|Games|Soccer") == "sports"
    assert categories.polymarket_category(["Crypto", "Up or Down", "5M"]) == "crypto"
    assert categories.polymarket_category("Politics|Trump") == "politics"
    assert categories.polymarket_category("") == "other"
    assert set(categories.KALSHI_MAP.values()) <= set(categories.UNIFIED)
