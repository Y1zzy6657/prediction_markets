"""Kalshi 公开行情接口（不需要 API key）。

文档：https://docs.kalshi.com/api-reference/market/get-markets

组合市场（ticker 以 KXMVE 开头的多腿 parlay）的处理：抓取时默认不在服务端过滤，原始页原样缓存，
过滤放在读取的一侧（iter_settled_markets、drop_combo、read_cached_markets）。
注意：2026-11 那批缓存是当时用 mve_filter=exclude 抓的，里面本来就没有组合市场。
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

from pm.http import cached_get_json, get_json

BASE = "https://api.elections.kalshi.com/trade-api/v2"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "kalshi"
MVE_PREFIX = "KXMVE"  # 多腿组合市场（parlay）的 ticker 前缀
PAGE_LIMIT = 1000  # /markets 每页上限


def is_combo(ticker: str) -> bool:
    """是不是多腿组合市场（parlay）。这类市场不是单一事件的二元合约，分析时要排除。"""
    return ticker.startswith(MVE_PREFIX)


def drop_combo(markets: Iterable[dict]) -> Iterator[dict]:
    """读取时的过滤：去掉组合市场，其余原样返回。"""
    return (m for m in markets if not is_combo(m["ticker"]))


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
    mve_filter: str | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[dict]:
    """close_time 在 [min_close_ts, max_close_ts]（两端都含）内的全部市场，任何状态，原样返回。

    mve_filter=None（默认）时不让服务端过滤，组合市场也会抓下来并原样缓存，由读取的一侧去掉；
    传 "exclude" 则请求里带 mve_filter=exclude（2026-11 那批缓存就是这样抓的，复用它时要传）。
    按官方文档，min_close_ts / max_close_ts 只能和 status=closed 或空 status 搭配，
    所以这里不传 status，是否已结算由调用方按返回的 status 字段判断。
    沿 cursor 翻页，直到 cursor 为空字符串。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "markets"
    params = {
        "min_close_ts": int(min_close_ts),
        "max_close_ts": int(max_close_ts),
        "limit": PAGE_LIMIT,
    }
    if mve_filter is not None:
        params["mve_filter"] = mve_filter
    seen_cursors: set[str] = set()
    cursor = ""
    while True:
        page_params = dict(params)
        if cursor:
            page_params["cursor"] = cursor
        page = cached_get_json(f"{BASE}/markets", page_params, cache_dir=cache_dir)
        yield from page.get("markets", [])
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
    mve_filter: str | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[dict]:
    """close_time 在窗口内、且已经结算（status == 'finalized'）的非组合市场。"""
    raw = iter_markets_closing_between(min_close_ts, max_close_ts, mve_filter=mve_filter, cache_dir=cache_dir)
    for market in drop_combo(raw):
        if market.get("status") == "finalized":
            yield market


MARKET_COLUMNS = [
    "ticker", "event_ticker", "series", "market_type", "status", "result",
    "open_time", "close_time", "settlement_ts", "volume_fp", "settlement_value_dollars",
]


def read_cached_markets(cache_dir: str | Path | None = None, *, include_combo: bool = False):
    """读取函数：把缓存里所有 /markets 原始页整理成一张市场表（pandas DataFrame），不联网。

    - 默认去掉组合市场（KXMVE）；include_combo=True 时保留，用来统计它们。
    - 同一个 ticker 出现在多页里时只留一行（取抓取时间最晚的那页）。
    - series 由 event_ticker 推出；类别在 series 上，用 load_series_categories() 再合并。
    列见 MARKET_COLUMNS；时间列保持接口返回的 ISO 字符串，volume_fp 转成浮点数。
    """
    import pandas as pd  # 只有读取时才需要

    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "markets"
    # 一个月有几百万个市场：每个市场只留需要的几列，不留整条原始记录
    latest: dict[str, tuple[str, dict]] = {}
    for path in sorted(cache_dir.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            record = json.load(f)
        if not record.get("url", "").endswith("/markets"):
            continue
        fetched = record.get("fetched_at", "")
        for m in record["body"].get("markets", []):
            ticker = m["ticker"]
            if not include_combo and is_combo(ticker):      # 读取时的过滤
                continue
            old = latest.get(ticker)
            if old is None or fetched >= old[0]:
                row = {c: m.get(c) for c in MARKET_COLUMNS}
                row["series"] = series_of(m.get("event_ticker") or "")
                latest[ticker] = (fetched, row)
    df = pd.DataFrame([row for _, row in latest.values()], columns=MARKET_COLUMNS)
    df["volume_fp"] = pd.to_numeric(df["volume_fp"], errors="coerce")
    return df.sort_values("ticker", ignore_index=True)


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
