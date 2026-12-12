"""Kalshi 公开行情接口（不需要 API key）。

文档：https://docs.kalshi.com/api-reference/market/get-markets
本文件目前只有市场列表；成交价和类别在 P1.2 加。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterator

from pm.http import cached_get_json, get_json

BASE = "https://api.elections.kalshi.com/trade-api/v2"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "kalshi"
MVE_PREFIX = "KXMVE"  # 多腿组合市场（parlay）的 ticker 前缀
PAGE_LIMIT = 1000  # /markets 每页上限


def to_ts(iso: str) -> int:
    """ISO 8601 时间字符串（如 2026-11-01T00:00:00Z）转 Unix 秒。"""
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())


def get_cutoff() -> dict:
    """live / historical 的分界时间。

    market_settled_ts 之前结算的市场不在 GET /markets 里，只能从 /historical/markets 拿。
    分界线会随时间前移，所以这个请求不缓存。
    """
    return get_json(f"{BASE}/historical/cutoff")


def iter_markets_closing_between(
    min_close_ts: int,
    max_close_ts: int,
    *,
    cache_dir: str | Path | None = None,
) -> Iterator[dict]:
    """close_time 在 [min_close_ts, max_close_ts]（两端都含）内的全部非组合市场，任何状态。

    按官方文档，min_close_ts / max_close_ts 只能和 status=closed 或空 status 搭配，
    所以这里不传 status，是否已结算由调用方按返回的 status 字段判断。
    沿 cursor 翻页，直到 cursor 为空字符串。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "markets"
    params = {
        "min_close_ts": int(min_close_ts),
        "max_close_ts": int(max_close_ts),
        "mve_filter": "exclude",
        "limit": PAGE_LIMIT,
    }
    seen_cursors: set[str] = set()
    cursor = ""
    while True:
        page_params = dict(params)
        if cursor:
            page_params["cursor"] = cursor
        page = cached_get_json(f"{BASE}/markets", page_params, cache_dir=cache_dir)
        for market in page.get("markets", []):
            # 服务端已经用 mve_filter=exclude 过滤过，这里按前缀再查一遍
            if market["ticker"].startswith(MVE_PREFIX):
                continue
            yield market
        cursor = page.get("cursor") or ""
        if not cursor:
            return
        # 文档说明：/markets 收到无法解码的 cursor 会不报错地返回第一页，
        # 那样循环永远不会结束，所以 cursor 重复出现就报错。
        if cursor in seen_cursors:
            raise RuntimeError(f"cursor 重复出现，翻页进入死循环：{cursor[:40]}…")
        seen_cursors.add(cursor)


def iter_settled_markets(
    min_close_ts: int,
    max_close_ts: int,
    *,
    cache_dir: str | Path | None = None,
) -> Iterator[dict]:
    """close_time 在窗口内、且已经结算（status == 'finalized'）的非组合市场。"""
    for market in iter_markets_closing_between(min_close_ts, max_close_ts, cache_dir=cache_dir):
        if market.get("status") == "finalized":
            yield market


def load_series_categories(*, cache_dir: str | Path | None = None) -> dict[str, dict]:
    """全部 series 的元数据：{series_ticker: {'category', 'fee_type', 'fee_multiplier', 'title'}}。

    市场的 series 就是 event_ticker 第一个 '-' 之前的部分（2026-11 的 314 万个市场 100% 能对上）。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "series"
    body = cached_get_json(f"{BASE}/series", {}, cache_dir=cache_dir)
    return {
        s["ticker"]: {
            "category": s.get("category"),
            "fee_type": s.get("fee_type"),
            "fee_multiplier": s.get("fee_multiplier"),
            "title": s.get("title"),
        }
        for s in body["series"]
    }


def series_of(event_ticker: str) -> str:
    return event_ticker.split("-", 1)[0]


def last_trade_before(
    ticker: str,
    ts: int,
    *,
    open_ts: int,
    trades_cutoff_ts: int,
    cache_dir: str | Path | None = None,
    offline: bool = False,
) -> dict | None:
    """ticker 在 ts 时刻（含）之前的最后一笔成交；没有就返回 None。

    成交按时间从新到旧返回，所以 max_ts=ts、limit=1 一次请求就够。
    live / historical 路由（trades_cutoff_ts 来自 get_cutoff() 的 trades_created_ts）：
      - ts 早于分界线：只可能在 /historical/trades；
      - 否则先查 /markets/trades；查不到、且市场在分界线之前就开盘了，再查 /historical/trades
        （最后一笔成交可能发生在分界线之前）。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "trades"
    params = {"ticker": ticker, "max_ts": int(ts), "limit": 1}
    trades: list = []
    if ts >= trades_cutoff_ts:
        trades = cached_get_json(
            f"{BASE}/markets/trades", params, cache_dir=cache_dir, offline=offline
        ).get("trades", [])
    if not trades and open_ts < trades_cutoff_ts:
        trades = cached_get_json(
            f"{BASE}/historical/trades", params, cache_dir=cache_dir, offline=offline
        ).get("trades", [])
    return trades[0] if trades else None


def candlesticks(
    series: str,
    ticker: str,
    start_ts: int,
    end_ts: int,
    *,
    period_minutes: int = 60,
    cache_dir: str | Path | None = None,
) -> list[dict]:
    """K 线（默认小时线），整理成 [{'ts', 'yes_bid', 'yes_ask', 'last'}]，按时间升序。

    ts 是这根 K 线的结束时刻；yes_bid / yes_ask 是当时的最优买价 / 卖价（收盘值），
    last 是这根 K 线内最后一笔成交价（没有成交时是 None）。
    一次请求最多 5000 根，所以小时线一次最多约 208 天。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "candles"
    body = cached_get_json(
        f"{BASE}/series/{series}/markets/{ticker}/candlesticks",
        {"start_ts": int(start_ts), "end_ts": int(end_ts), "period_interval": period_minutes},
        cache_dir=cache_dir,
    )

    def num(block, key):
        value = (block or {}).get(key)
        return float(value) if value not in (None, "") else None

    rows = [
        {
            "ts": int(c["end_period_ts"]),
            "yes_bid": num(c.get("yes_bid"), "close_dollars"),
            "yes_ask": num(c.get("yes_ask"), "close_dollars"),
            "last": num(c.get("price"), "close_dollars"),
        }
        for c in body.get("candlesticks", [])
    ]
    return sorted(rows, key=lambda r: r["ts"])
