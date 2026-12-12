"""pm/polymarket.py 的测试：用 tests/fixtures/ 里保存的真实 Gamma 市场样本测解析和翻页，不联网。"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pm import polymarket

FIXTURE = Path(__file__).parent / "fixtures" / "polymarket_markets_page.json"


@pytest.fixture
def page() -> dict:
    """真实的 /markets/keyset 响应样本：同一事件下结果为 yes / no / void 的三个市场。"""
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return {"markets": raw["markets"], "next_cursor": raw["next_cursor"]}


def by_id(page, market_id):
    return next(m for m in page["markets"] if m["id"] == market_id)


def test_parse_yes_market(page):
    row = polymarket.parse_market(by_id(page, "7312405"))
    assert row["resolution"] == "yes"
    assert row["market_id"] == "7312405" and row["event_id"] == "1453478"
    assert row["condition_id"].startswith("0x4cc3e6c3")
    assert row["outcome_yes"] == "Victory No Limits" and row["outcome_no"] == "FunPlus Phoenix"
    # YES 一侧取第一个 token
    assert row["yes_token"] == json.loads(by_id(page, "7312405")["clobTokenIds"])[0]
    assert row["start_ts"] == 1795534163                     # startDate 2026-11-24T15:29:23Z
    assert row["end_ts"] == 1795619400                       # endDate 2026-11-25T15:10:00Z
    assert row["closed_ts"] == 1795607969                    # closedTime 写成 '2026-11-25 11:59:29.08496+00'
    assert row["volume"] == pytest.approx(1320.10921)
    assert row["tags"] == "Esports|Valorant|Games|Sports"
    assert (row["fees_enabled"], row["fee_rate"], row["fee_exponent"], row["fee_taker_only"]) == (True, 0.05, 1, True)
    assert row["neg_risk"] is False and row["uma_status"] == "resolved"


def test_parse_no_and_void_markets(page):
    no = polymarket.parse_market(by_id(page, "7312407"))
    void = polymarket.parse_market(by_id(page, "7312413"))
    assert no["resolution"] == "no"
    assert no["volume"] == 0.0                               # 样本里 volumeNum 缺失，记 0
    assert void["resolution"] == "void"                      # outcomePrices 是 ["0.5", "0.5"]


def test_parse_not_binary_and_unknown(page):
    m = copy.deepcopy(by_id(page, "7312405"))
    m["outcomes"] = json.dumps(["A", "B", "C"])
    assert polymarket.parse_market(m)["resolution"] == "not_binary"
    m = copy.deepcopy(by_id(page, "7312405"))
    m["outcomePrices"] = None
    assert polymarket.parse_market(m)["resolution"] == "unknown"
    m = copy.deepcopy(by_id(page, "7312405"))
    m["outcomePrices"] = "不是 JSON"
    assert polymarket.parse_market(m)["resolution"] == "unknown"


def test_parse_market_without_events_or_tags(page):
    m = copy.deepcopy(by_id(page, "7312405"))
    m.pop("events"), m.pop("tags")
    row = polymarket.parse_market(m)
    assert row["event_id"] == "" and row["tags"] == ""


def test_start_ts_falls_back_to_created_at(page):
    m = copy.deepcopy(by_id(page, "7312405"))
    m.pop("startDate")
    assert polymarket.parse_market(m)["start_ts"] == 1795534153   # createdAt 2026-11-24T15:29:13.093815Z


@pytest.mark.parametrize("text,expected", [
    ("2026-11-25T15:10:00Z", 1795619400),
    ("2026-11-25 11:59:29.08496+00", 1795607969),
    ("2026-11-24T15:29:13.093815Z", 1795534153),
    ("", None),
    (None, None),
    ("不是时间", None),
])
def test_to_ts(text, expected):
    assert polymarket.to_ts(text) == expected


def test_iter_closed_markets_follows_cursor(monkeypatch, page, tmp_path):
    second = copy.deepcopy(page)
    first = {"markets": page["markets"][:2], "next_cursor": "abc"}
    second = {"markets": page["markets"][2:], "next_cursor": ""}
    calls = []

    def fake(url, params=None, *, cache_dir):
        calls.append(dict(params))
        return first if "after_cursor" not in params else second

    monkeypatch.setattr(polymarket, "cached_get_json", fake)
    ids = [m["id"] for m in polymarket.iter_closed_markets("2026-11-25T00:00:00Z", "2026-11-26T00:00:00Z",
                                                          cache_dir=tmp_path)]
    assert ids == ["7312405", "7312407", "7312413"]
    assert calls[0] == {"closed": "true", "end_date_min": "2026-11-25T00:00:00Z",
                        "end_date_max": "2026-11-26T00:00:00Z", "include_tag": "true", "limit": 100}
    assert calls[1]["after_cursor"] == "abc"
