"""Polymarket 公开接口（不需要 API key）。

- 市场列表：Gamma API 的 /markets/keyset（游标翻页，每页最多 100）
- 历史价格：Data API 的 /v2/prices-history（旧的 CLOB prices-history 已下线）
文档：https://docs.polymarket.com/api-reference/markets/list-markets-keyset-pagination
      https://docs.polymarket.com/api-reference/markets/get-a-tokens-price-history
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterator

from pm.http import cached_get_json

GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "polymarket"
PAGE_LIMIT = 100  # /markets/keyset 每页上限


def to_ts(text: str | None) -> int | None:
    """Gamma 的时间字符串转 Unix 秒。

    两种写法都会出现：'2026-11-04T04:59:00Z' 和 '2026-11-04 13:06:30.40202+00'。
    """
    if not text:
        return None
    s = text.strip().replace(" ", "T").replace("Z", "+00:00")
    if s.endswith("+00"):
        s += ":00"
    # Python 3.9 的 fromisoformat 要求小数秒正好 3 位或 6 位，这里统一去掉小数部分
    if "." in s:
        head, tail = s.split(".", 1)
        tz = ""
        for sign in ("+", "-"):
            if sign in tail:
                tz = sign + tail.split(sign, 1)[1]
                break
        s = head + tz
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.fromisoformat("1970-01-01T00:00:00+00:00").tzinfo)
    return int(dt.timestamp())


def iter_closed_markets(
    end_date_min: str,
    end_date_max: str,
    *,
    cache_dir: str | Path | None = None,
) -> Iterator[dict]:
    """endDate 在 [end_date_min, end_date_max] 内、已关闭的全部市场（带 tags）。

    沿 next_cursor 翻页，直到它为空。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "markets"
    params = {
        "closed": "true",
        "end_date_min": end_date_min,
        "end_date_max": end_date_max,
        "include_tag": "true",
        "limit": PAGE_LIMIT,
    }
    seen: set[str] = set()
    cursor = ""
    while True:
        page_params = dict(params)
        if cursor:
            page_params["after_cursor"] = cursor
        page = cached_get_json(f"{GAMMA}/markets/keyset", page_params, cache_dir=cache_dir)
        yield from page.get("markets", [])
        cursor = page.get("next_cursor") or ""
        if not cursor:
            return
        if cursor in seen:
            raise RuntimeError(f"cursor 重复出现，翻页进入死循环：{cursor[:40]}…")
        seen.add(cursor)


def price_as_of(
    token_id: str, ts: int, *, cache_dir: str | Path | None = None, offline: bool = False
) -> dict | None:
    """token 在 ts 时刻（含）之前的最后一个价格观测；没有就返回 None。

    返回 {'price', 'timestamp', 'resolution_seconds'}：
    timestamp 是观测自身的时间（不是请求的 ts），resolution_seconds 是它的时间精度。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "as_of"
    page = cached_get_json(
        f"{DATA}/v2/prices-history",
        {"token_id": token_id, "as_of": int(ts)},
        cache_dir=cache_dir,
        offline=offline,
    )
    data = page.get("data") or []
    return data[-1] if data else None


def _json_list(value) -> list:
    """Gamma 把 outcomes / outcomePrices / clobTokenIds 存成 JSON 字符串。"""
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def parse_market(m: dict) -> dict:
    """把 Gamma 的一个市场整理成精简的一行。

    resolution 的取值：
      'yes' / 'no'  二元市场，第一个 outcome 赢 / 输（y = 1 / 0）
      'void'        二元市场，但两边都没拿到 1（作废、五五开等）
      'not_binary'  不是恰好两个 outcome
      'unknown'     outcomePrices 缺失或解析不了
    YES 一侧统一取第一个 outcome 和第一个 token。
    """
    outcomes = _json_list(m.get("outcomes"))
    prices = _json_list(m.get("outcomePrices"))
    tokens = _json_list(m.get("clobTokenIds"))
    try:
        payouts = [float(p) for p in prices]
    except (TypeError, ValueError):
        payouts = []

    if len(outcomes) != 2 or len(tokens) != 2:
        resolution = "not_binary"
    elif len(payouts) != 2:
        resolution = "unknown"
    elif payouts == [1.0, 0.0]:
        resolution = "yes"
    elif payouts == [0.0, 1.0]:
        resolution = "no"
    else:
        resolution = "void"

    events = m.get("events") or []
    tags = [t.get("label", "") for t in (m.get("tags") or [])]
    fee = m.get("feeSchedule") or {}
    return {
        "market_id": str(m.get("id")),
        "condition_id": m.get("conditionId"),
        "event_id": str(events[0].get("id")) if events else "",
        "question": m.get("question", ""),
        "slug": m.get("slug", ""),
        "outcome_yes": outcomes[0] if outcomes else "",
        "outcome_no": outcomes[1] if len(outcomes) > 1 else "",
        "yes_token": tokens[0] if tokens else "",
        "resolution": resolution,
        "start_ts": to_ts(m.get("startDate")) or to_ts(m.get("createdAt")),
        "end_ts": to_ts(m.get("endDate")),
        "closed_ts": to_ts(m.get("closedTime")),
        "volume": float(m.get("volumeNum") or 0.0),
        "neg_risk": bool(m.get("negRisk")),
        "fees_enabled": bool(m.get("feesEnabled")),
        "fee_rate": fee.get("rate"),
        "fee_exponent": fee.get("exponent"),
        "fee_taker_only": fee.get("takerOnly"),
        "uma_status": m.get("umaResolutionStatus") or "",
        "tags": "|".join(tags),
    }


def price_history(
    token_id: str,
    start_ts: int,
    end_ts: int,
    *,
    bucket_seconds: int = 1800,
    cache_dir: str | Path | None = None,
) -> list[dict]:
    """token 在 [start_ts, end_ts) 内的价格序列，[{'ts', 'price'}]，按时间升序。

    时间戳为 t 的点是 t 时刻的价格（实测与 as_of=t 的查询结果一致），不是 [t, t+桶宽) 的收盘价；
    价格是买卖报价的中间价（实测，见 README 的数据说明）。
    接口规定显式时间窗最长 15 天，这里按 14 天一段去取，每段再沿 next_cursor 翻页。
    已结算的市场，序列末尾会多出一个"结算点"（赔付 0 或 1，resolution_seconds = 0），
    它不是市场价格，这里只保留 resolution_seconds 等于桶宽的点。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "history"
    points: dict[int, float] = {}
    lo = int(start_ts)
    while lo < end_ts:
        hi = min(lo + 14 * 86400, int(end_ts))
        params = {"token_id": token_id, "start": lo, "end": hi, "bucket_seconds": bucket_seconds}
        cursor = ""
        while True:
            page_params = dict(params)
            if cursor:
                page_params["cursor"] = cursor
            page = cached_get_json(f"{DATA}/v2/prices-history", page_params, cache_dir=cache_dir)
            for point in page.get("data") or []:
                if int(point["resolution_seconds"]) == bucket_seconds:
                    points[int(point["timestamp"])] = float(point["price"])
            cursor = (page.get("pagination") or {}).get("next_cursor") or ""
            if not cursor:
                break
        lo = hi
    return [{"ts": ts, "price": points[ts]} for ts in sorted(points)]


def trades(
    condition_id: str,
    since_ts: int,
    *,
    max_pages: int = 25,
    cache_dir: str | Path | None = None,
) -> list[dict]:
    """一个市场的逐笔成交（每笔只出现一次，站在 taker 一侧），从新到旧，直到早于 since_ts 或翻满 max_pages 页。

    返回 [{'ts', 'price', 'size', 'side', 'outcome_index'}]，按时间升序。
    side 是 taker 的方向（BUY / SELL），outcome_index 0 是第一个结果（YES）。
    已结算市场的成交记录不会再变，所以可以放心缓存。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_DIR / "trades"
    rows, cursor = [], ""
    for _ in range(max_pages):
        params = {"condition": condition_id, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        page = cached_get_json(f"{DATA}/v2/trades", params, cache_dir=cache_dir)
        data = page.get("data") or []
        rows.extend(
            {
                "ts": int(t["timestamp"]),
                "price": float(t["price"]),
                "size": float(t["size"]),
                "side": t["side"],
                "outcome_index": int(t["outcome_index"]),
            }
            for t in data
        )
        cursor = (page.get("pagination") or {}).get("next_cursor") or ""
        if not cursor or not data or min(int(t["timestamp"]) for t in data) < since_ts:
            break
    return sorted((r for r in rows if r["ts"] >= since_ts), key=lambda r: r["ts"])
