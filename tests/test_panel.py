"""pm/panel.py 的测试，以及对真实面板（如果已经生成）的数据检查。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pm import panel as panel_mod

PANEL_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "panel.csv.gz"


def rows(platform, market, taus, price, stale=60, y=1, **extra):
    out = []
    for tau in taus:
        T = 1_800_000_000
        obs = T - panel_mod.TAUS[tau]
        r = {
            "platform": platform, "market_id": market, "event_id": "E1", "series": "KXA", "category": "sports",
            "life_bucket": "30d+", "tau": tau, "T": T, "obs_ts": obs, "price": price,
            "price_ts": None if price is None else obs - stale,
            "stale_seconds": None if price is None else stale,
            "resolution_seconds": 0, "volume": 10.0, "y": y, "weight": 2.0, "stratum_N": 4, "stratum_n": 2,
        }
        r.update(extra)
        out.append(r)
    return out


def make_panel():
    k = pd.DataFrame(rows("kalshi", "KXA-1", ["1h", "1d"], 0.4) + rows("kalshi", "KXA-2", ["1h"], None, y=0))
    p = pd.DataFrame(rows("polymarket", "77", ["1h", "30d"], 0.9, fee_rate=0.05))
    return panel_mod.build_panel(k, p, {"KXA": {"fee_multiplier": 0.5}})


def test_build_panel_columns_and_fees():
    panel = make_panel()
    assert list(panel.columns) == panel_mod.COLUMNS
    assert len(panel) == 5
    k = panel[panel["platform"] == "kalshi"]
    assert k["fee_rate"].tolist() == pytest.approx([0.035] * 3)  # 0.07 × 乘数 0.5
    assert panel[panel["platform"] == "polymarket"]["fee_rate"].tolist() == [0.05, 0.05]
    assert panel["event_id"].str.contains(":").all()  # 两个平台的事件 id 不会撞


def test_missing_price_stays_missing_and_unusable():
    panel = make_panel()
    row = panel[panel["market_id"] == "KXA-2"].iloc[0]
    assert pd.isna(row["price"]) and not row["usable"]


def test_stale_rule():
    assert panel_mod.max_stale("1h") == 3600
    assert panel_mod.max_stale("1d") == 6 * 3600
    assert panel_mod.max_stale("30d") == 7.5 * 86400
    fresh = pd.DataFrame(rows("kalshi", "KXA-1", ["1h"], 0.4, stale=3600))
    old = pd.DataFrame(rows("kalshi", "KXA-3", ["1h"], 0.4, stale=3601))
    empty = pd.DataFrame(columns=fresh.columns)
    assert panel_mod.build_panel(fresh, empty, {})["usable"].all()
    assert not panel_mod.build_panel(old, empty, {})["usable"].any()


def test_validate_passes_on_good_panel():
    assert all(ok for _, ok in panel_mod.validate(make_panel()))


@pytest.mark.parametrize(
    "column, value, failed",
    [
        ("price", 1.2, "价格都在 [0, 1] 内"),
        ("y", 2, "y 只取 0 或 1"),
        ("price_ts", 1_800_000_000 + 5, "没有用到 obs_ts 之后的价格（price_ts ≤ obs_ts）"),
        ("obs_ts", 1_800_000_000, "obs_ts 严格早于基准时刻 T"),
    ],
)
def test_validate_catches_problems(column, value, failed):
    panel = make_panel()
    panel.loc[0, column] = value
    result = dict(panel_mod.validate(panel))
    assert result[failed] is False


def test_validate_catches_conflicting_outcomes():
    panel = make_panel()
    panel.loc[1, "y"] = 0  # 同一个市场的两行结果不同
    assert dict(panel_mod.validate(panel))["每个市场的 y 唯一"] is False


@pytest.mark.skipif(not PANEL_PATH.exists(), reason="还没有生成 data/raw/panel.csv.gz（原始数据不进 git）")
def test_real_panel_passes_all_checks():
    panel = pd.read_csv(PANEL_PATH, dtype={"market_id": str, "event_id": str})
    failed = [name for name, ok in panel_mod.validate(panel) if not ok]
    assert failed == []
    assert set(panel["tau"]) <= set(panel_mod.TAUS)
    assert (panel["weight"] >= 1).all()
