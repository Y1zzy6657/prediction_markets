"""带指数退避重试和本地缓存的 HTTP GET。

所有抓取都走这里：
- get_json：发请求；429 / 5xx / 超时 / 连接错误按指数退避重试，其他 4xx 立刻报错。
- cached_get_json：先查本地缓存，命中就不发网络请求；只缓存成功的响应。
- 运行日志：一个进程只要发过网络请求，退出时就往 data/raw/fetch_log.jsonl 追加一行，
  记下脚本名、起止时间、请求次数、被限流（429）次数、5xx 和连接错误次数（总数和按域名分）。
  被 Ctrl-C 打断也会写；只读缓存、没发请求的运行不写。汇总用 summarize_run_log()。

需要代理时设环境变量 HTTPS_PROXY 即可，requests 会自动读取。
"""
from __future__ import annotations

import atexit
import gzip
import hashlib
import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import requests

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_DELAY = 60.0  # 单次退避等待的上限（秒）
TIMEOUT = 60  # 单次请求超时（秒）
MIN_INTERVAL = 0.25  # 同一个域名相邻两次请求的最小间隔（秒），主动放慢，少触发限流
HOST_INTERVAL: dict[str, float] = {}  # 个别域名单独设间隔，没设的用 MIN_INTERVAL
USER_AGENT = "prediction-markets-research/0.1"

RUN_LOG: Path | None = Path(__file__).resolve().parents[1] / "data" / "raw" / "fetch_log.jsonl"  # None = 不写

# 计数器：脚本用它报告"这次跑发了多少网络请求"
#   requests      实际发出的 HTTP 请求（含重试）
#   retries       因为可重试的错误而再发一次的次数
#   cache_hits    命中本地缓存、没有发请求的次数
#   rate_limited  收到 429（被限流）的次数
#   server_errors 收到 5xx 的次数
#   network_errors 超时、连接错误、200 但不是合法 JSON 的次数
STAT_KEYS = ("requests", "retries", "cache_hits", "rate_limited", "server_errors", "network_errors")
stats = dict.fromkeys(STAT_KEYS, 0)
stats_by_host: dict[str, dict[str, int]] = {}  # 同样的计数，按域名分（不含 cache_hits）
_run = {"started_at": None, "log_registered": False}

_session = requests.Session()
_lock = threading.Lock()  # 多线程抓取时保护下面的时间表和计数器
_next_slot: dict[str, float] = {}  # 每个域名下一次允许发请求的时刻


class HTTPError(RuntimeError):
    """不可重试的 HTTP 错误（429 以外的 4xx）。"""

    def __init__(self, status: int, url: str, body: str = ""):
        super().__init__(f"HTTP {status}：{url} {body[:200]}")
        self.status = status
        self.url = url


class RetriesExhausted(RuntimeError):
    """重试次数用尽。"""


class CacheMiss(LookupError):
    """offline=True 时缓存里没有这个请求。"""


def _throttle(url: str) -> None:
    """保证同一个域名相邻两次请求至少间隔一段时间（多线程下也成立）。"""
    host = urlsplit(url).netloc
    interval = HOST_INTERVAL.get(host, MIN_INTERVAL)
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(host, 0.0))
        _next_slot[host] = slot + interval
    if slot > now:
        time.sleep(slot - now)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _count(key: str, url: str | None = None) -> None:
    with _lock:
        stats[key] += 1
        if url is not None:
            host = stats_by_host.setdefault(urlsplit(url).netloc, dict.fromkeys(STAT_KEYS[:2] + STAT_KEYS[3:], 0))
            host[key] += 1
        if key == "requests" and not _run["log_registered"]:
            # 第一次真正联网时才登记退出时写日志，只读缓存的运行不会留下记录
            _run["started_at"] = _now_iso()
            _run["log_registered"] = True
            atexit.register(write_run_log)


def summary() -> str:
    """一行文字：本次运行到目前为止的请求统计。"""
    return (f"网络请求 {stats['requests']} 次（被限流 429 {stats['rate_limited']} 次、"
            f"5xx {stats['server_errors']} 次、连接/超时 {stats['network_errors']} 次，"
            f"重试 {stats['retries']} 次），缓存命中 {stats['cache_hits']} 次")


def write_run_log(path: str | Path | None = None) -> dict | None:
    """把本次运行的请求统计追加到运行日志（JSON Lines）。没发过请求或 RUN_LOG 为 None 时什么都不做。

    path 不给就用模块变量 RUN_LOG（在退出时读取，所以测试里把它设成 None 就不会写真实文件）。
    """
    path = RUN_LOG if path is None else Path(path)
    if path is None or stats["requests"] == 0:
        return None
    with _lock:
        record = {
            "script": Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "",
            "argv": sys.argv[1:],
            "started_at": _run["started_at"],
            "finished_at": _now_iso(),
            **stats,
            "by_host": {h: dict(c) for h, c in sorted(stats_by_host.items())},
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_run_log(path: str | Path | None = None) -> list[dict]:
    """读出运行日志的全部记录；文件不存在时返回空列表。"""
    path = Path(RUN_LOG if path is None else path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_run_log(path: str | Path | None = None) -> dict[str, dict[str, int]]:
    """按域名把运行日志里所有记录的计数加总：{host: {'runs', 'requests', 'rate_limited', ...}}。"""
    out: dict[str, dict[str, int]] = {}
    for rec in read_run_log(path):
        for host, counts in rec.get("by_host", {}).items():
            agg = out.setdefault(host, {"runs": 0})
            agg["runs"] += 1
            for k, v in counts.items():
                agg[k] = agg.get(k, 0) + int(v)
    return out


def _retry_after_seconds(resp) -> float | None:
    """读 Retry-After 响应头（秒数形式）；没有或解析不了就返回 None。"""
    raw = resp.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def backoff_delay(attempt: int, base_delay: float, retry_after: float | None = None) -> float:
    """第 attempt 次重试（从 0 数）之前要等多久。

    有 Retry-After 就按它等（同样受 MAX_DELAY 限制）；
    否则等 min(base_delay * 2**attempt, MAX_DELAY) 再加一点随机抖动，
    抖动小于 base_delay / 2，所以相邻两次的等待时间严格递增（到上限为止）。
    """
    if retry_after is not None:
        return min(retry_after, MAX_DELAY)
    return min(base_delay * 2**attempt, MAX_DELAY) + random.uniform(0, base_delay / 2)


def get_json(
    url: str,
    params: dict | None = None,
    *,
    max_retries: int = 6,
    base_delay: float = 1.0,
    session=None,
):
    """GET 一个返回 JSON 的接口。

    最多发 max_retries + 1 次请求。可重试的情况：429、5xx、超时、连接错误、
    响应体不是合法 JSON。其他状态码抛 HTTPError；重试用尽抛 RetriesExhausted。
    """
    sess = session if session is not None else _session
    last_problem = ""
    for attempt in range(max_retries + 1):
        _throttle(url)
        _count("requests", url)
        retry_after = None
        try:
            resp = sess.get(
                url,
                params=params,
                timeout=TIMEOUT,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_problem = repr(exc)
            _count("network_errors", url)
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    last_problem = "HTTP 200 但响应体不是合法 JSON"
                    _count("network_errors", url)
            elif resp.status_code in RETRY_STATUS:
                last_problem = f"HTTP {resp.status_code}"
                retry_after = _retry_after_seconds(resp)
                _count("rate_limited" if resp.status_code == 429 else "server_errors", url)
            else:
                raise HTTPError(resp.status_code, url, getattr(resp, "text", ""))
        if attempt < max_retries:
            _count("retries", url)
            time.sleep(backoff_delay(attempt, base_delay, retry_after))
    raise RetriesExhausted(f"重试 {max_retries} 次后仍失败：{url}（最后一次：{last_problem}）")


def cache_path(url: str, params: dict | None, cache_dir: str | Path) -> Path:
    """缓存文件路径：由 URL 和排序后的参数的哈希决定，和参数书写顺序无关。"""
    items = sorted((str(k), str(v)) for k, v in (params or {}).items())
    key = hashlib.sha256(f"{url}?{urlencode(items)}".encode()).hexdigest()[:32]
    return Path(cache_dir) / f"{key}.json.gz"


def cached_get_json(
    url: str, params: dict | None = None, *, cache_dir: str | Path, offline: bool = False, **kwargs
):
    """带本地缓存的 get_json。

    命中缓存直接读盘，不发网络请求。缓存内容：url、params、fetched_at（UTC）、body。
    只有请求成功才写缓存；先写临时文件再改名，中途被打断不会留下半个文件。
    用 gzip 压缩，因为 Kalshi 一页市场列表有 2 MB 多。
    offline=True 时绝不联网：缓存里没有就抛 CacheMiss（用来在抓取中途先用已有数据做分析）。
    """
    path = cache_path(url, params, cache_dir)
    if path.exists():
        _count("cache_hits")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)["body"]
    if offline:
        raise CacheMiss(url)

    body = get_json(url, params, **kwargs)
    record = {
        "url": url,
        "params": params or {},
        "fetched_at": _now_iso(),
        "body": body,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
    os.replace(tmp, path)
    return body
