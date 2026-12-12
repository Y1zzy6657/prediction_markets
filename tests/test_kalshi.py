"""pm/kalshi.py 的测试。把 cached_get_json 换成假的分页数据，或者用 tests/fixtures/ 里保存的真实样本，不联网。"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from pm import kalshi


def market(ticker, status="finalized"):
    return {"ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0], "status": status}


class FakePages:
    """按 cursor 返回预设的页，并记录每次请求的参数。"""

    def __init__(self, pages):
        self.pages = pages  # {请求里的 cursor（第一页是 ""）: 响应}
        self.calls = []

    def __call__(self, url, params=None, *, cache_dir):
        self.calls.append((url, dict(params)))
        return self.pages[params.get("cursor", "")]


@pytest.fixture
def pages(monkeypatch):
    fake = FakePages(
        {
            "": {"markets": [market("KXA-1"), market("KXMVEFOO-1")], "cursor": "c1"},
            "c1": {"markets": [market("KXB-1", status="determined"), market("KXB-2")], "cursor": "c2"},
            "c2": {"markets": [market("KXC-1")], "cursor": ""},
        }
    )
    monkeypatch.setattr(kalshi, "cached_get_json", fake)
    return fake


def test_follows_cursor_until_empty(pages, tmp_path):
    tickers = [m["ticker"] for m in kalshi.iter_markets_closing_between(100, 200, cache_dir=tmp_path)]
    assert tickers == ["KXA-1", "KXMVEFOO-1", "KXB-1", "KXB-2", "KXC-1"]
    assert [p.get("cursor", "") for _, p in pages.calls] == ["", "c1", "c2"]


def test_request_params(pages, tmp_path):
    list(kalshi.iter_markets_closing_between(100, 200, cache_dir=tmp_path))
    url, params = pages.calls[0]
    assert url == f"{kalshi.BASE}/markets"
    # 默认不让服务端过滤组合市场：原始页要原样保留
    assert params == {"min_close_ts": 100, "max_close_ts": 200, "limit": 1000}
    # 文档：close 时间过滤不能和 status=settled 一起用
    assert all("status" not in p for _, p in pages.calls)
    # 后续页除了 cursor 以外，过滤条件不变
    _, later = pages.calls[1]
    assert {k: v for k, v in later.items() if k != "cursor"} == params


def test_raw_iterator_keeps_combo_markets(pages, tmp_path):
    tickers = [m["ticker"] for m in kalshi.iter_markets_closing_between(100, 200, cache_dir=tmp_path)]
    assert "KXMVEFOO-1" in tickers                           # 原始数据保留组合市场


def test_mve_filter_is_passed_through_when_asked(pages, tmp_path):
    list(kalshi.iter_markets_closing_between(100, 200, mve_filter="exclude", cache_dir=tmp_path))
    assert all(p["mve_filter"] == "exclude" for _, p in pages.calls)


def test_settled_drops_combo_markets(pages, tmp_path):
    tickers = [m["ticker"] for m in kalshi.iter_settled_markets(100, 200, cache_dir=tmp_path)]
    assert not any(t.startswith("KXMVE") for t in tickers)


def test_settled_keeps_only_finalized(pages, tmp_path):
    markets = list(kalshi.iter_settled_markets(100, 200, cache_dir=tmp_path))
    assert [m["ticker"] for m in markets] == ["KXA-1", "KXB-2", "KXC-1"]
    assert all(m["status"] == "finalized" for m in markets)


def test_repeated_cursor_raises(monkeypatch, tmp_path):
    fake = FakePages(
        {
            "": {"markets": [market("KXA-1")], "cursor": "c1"},
            "c1": {"markets": [market("KXA-2")], "cursor": "c1"},
        }
    )
    monkeypatch.setattr(kalshi, "cached_get_json", fake)
    with pytest.raises(RuntimeError):
        list(kalshi.iter_markets_closing_between(100, 200, cache_dir=tmp_path))


def test_to_ts():
    assert kalshi.to_ts("1970-01-01T00:01:00Z") == 60
    assert kalshi.to_ts("2026-11-01T00:00:00Z") == 1793491200


class FakeTrades:
    """按 (端点, max_ts) 返回预设成交，并记录调用顺序。"""

    def __init__(self, live, hist):
        self.live, self.hist, self.calls = live, hist, []

    def __call__(self, url, params=None, *, cache_dir, offline=False):
        kind = "hist" if "/historical/" in url else "live"
        self.calls.append(kind)
        assert params["limit"] == 1 and "max_ts" in params and "ticker" in params
        return {"trades": self.hist if kind == "hist" else self.live}


def test_last_trade_uses_live_when_after_cutoff(monkeypatch, tmp_path):
    fake = FakeTrades(live=[{"yes_price_dollars": "0.4200"}], hist=[])
    monkeypatch.setattr(kalshi, "cached_get_json", fake)
    t = kalshi.last_trade_before("KXA-1", 2000, open_ts=1500, trades_cutoff_ts=1000, cache_dir=tmp_path)
    assert t["yes_price_dollars"] == "0.4200"
    assert fake.calls == ["live"]


def test_last_trade_no_fallback_for_market_opened_after_cutoff(monkeypatch, tmp_path):
    fake = FakeTrades(live=[], hist=[{"yes_price_dollars": "0.9900"}])
    monkeypatch.setattr(kalshi, "cached_get_json", fake)
    assert kalshi.last_trade_before("KXA-1", 2000, open_ts=1500, trades_cutoff_ts=1000, cache_dir=tmp_path) is None
    assert fake.calls == ["live"]


def test_last_trade_falls_back_to_historical(monkeypatch, tmp_path):
    fake = FakeTrades(live=[], hist=[{"yes_price_dollars": "0.1000"}])
    monkeypatch.setattr(kalshi, "cached_get_json", fake)
    t = kalshi.last_trade_before("KXA-1", 2000, open_ts=500, trades_cutoff_ts=1000, cache_dir=tmp_path)
    assert t["yes_price_dollars"] == "0.1000"
    assert fake.calls == ["live", "hist"]


def test_last_trade_before_cutoff_goes_straight_to_historical(monkeypatch, tmp_path):
    fake = FakeTrades(live=[{"yes_price_dollars": "0.5000"}], hist=[{"yes_price_dollars": "0.1000"}])
    monkeypatch.setattr(kalshi, "cached_get_json", fake)
    t = kalshi.last_trade_before("KXA-1", 900, open_ts=500, trades_cutoff_ts=1000, cache_dir=tmp_path)
    assert t["yes_price_dollars"] == "0.1000"
    assert fake.calls == ["hist"]


# ------------------------------------------------------------ 用保存下来的真实样本

FIXTURE = Path(__file__).parent / "fixtures" / "kalshi_markets_page.json"


def sample_page() -> dict:
    """真实的 /markets 响应样本：结果 yes / no / scalar 各一个，外加一个真实的组合市场（KXMVE）。"""
    page = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return {"markets": page["markets"], "cursor": page["cursor"]}


def write_cache(cache_dir: Path, name: str, body: dict, fetched_at: str, url: str = f"{kalshi.BASE}/markets"):
    """按 pm.http.cached_get_json 的格式写一个缓存文件。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_dir / f"{name}.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"url": url, "params": {}, "fetched_at": fetched_at, "body": body}, f)


def test_sample_contains_one_combo_market():
    tickers = [m["ticker"] for m in sample_page()["markets"]]
    assert [kalshi.is_combo(t) for t in tickers] == [False, False, False, True]


def test_sample_through_raw_and_settled_iterators(monkeypatch, tmp_path):
    monkeypatch.setattr(kalshi, "cached_get_json", lambda url, params=None, *, cache_dir: sample_page())
    raw = list(kalshi.iter_markets_closing_between(0, 1, cache_dir=tmp_path))
    settled = list(kalshi.iter_settled_markets(0, 1, cache_dir=tmp_path))
    assert len(raw) == 4                                     # 原始数据里组合市场还在
    assert len(settled) == 3                                 # 组合市场也是 finalized，只靠 ticker 前缀被去掉
    assert not any(kalshi.is_combo(m["ticker"]) for m in settled)


def test_read_cached_markets_filters_combo_at_read_time(tmp_path):
    write_cache(tmp_path, "a", sample_page(), "2026-12-12T00:00:00+00:00")
    df = kalshi.read_cached_markets(tmp_path)
    assert list(df.columns) == kalshi.MARKET_COLUMNS
    assert len(df) == 3 and not df["ticker"].str.startswith("KXMVE").any()
    row = df.set_index("ticker").loc["KXBTC-26NOV0713-T85299.99"]
    assert row["series"] == "KXBTC" and row["event_ticker"] == "KXBTC-26NOV0713"
    assert row["result"] == "no" and row["volume_fp"] == 1.0
    assert row["close_time"] == "2026-11-07T18:00:00Z"
    assert set(df["result"]) == {"yes", "no", "scalar"}      # scalar 不在这里丢，由下游决定

    full = kalshi.read_cached_markets(tmp_path, include_combo=True)
    assert len(full) == 4 and full["ticker"].str.startswith("KXMVE").sum() == 1


def test_read_cached_markets_keeps_latest_copy_and_ignores_other_endpoints(tmp_path):
    old, new = sample_page(), sample_page()
    new["markets"][0] = {**new["markets"][0], "status": "determined"}
    write_cache(tmp_path, "old", old, "2026-12-01T00:00:00+00:00")
    write_cache(tmp_path, "new", new, "2026-12-12T00:00:00+00:00")
    write_cache(tmp_path, "trades", {"trades": []}, "2026-12-12T00:00:00+00:00", url=f"{kalshi.BASE}/markets/trades")
    df = kalshi.read_cached_markets(tmp_path)
    assert len(df) == 3                                      # 同一 ticker 只留一行
    first = new["markets"][0]["ticker"]
    assert df.set_index("ticker").loc[first, "status"] == "determined"
