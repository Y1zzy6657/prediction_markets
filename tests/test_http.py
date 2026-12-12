"""pm/http.py 的测试。全部用假的 session，不联网；time.sleep 也被替换掉。"""
from __future__ import annotations

import gzip
import json

import pytest
import requests

from pm import http

URL = "https://example.test/api"


class FakeResponse:
    def __init__(self, status_code, body=None, headers=None, bad_json=False):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body) if body is not None else ""
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("不是合法 JSON")
        return self._body


class FakeSession:
    """按顺序吐出预设的响应；元素是异常就抛出。最后一个元素会被重复使用。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, dict(params or {})))
        item = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def sleeps(monkeypatch):
    """记录每次退避等待的秒数，并且不真的等待。"""
    recorded = []
    monkeypatch.setattr(http.time, "sleep", recorded.append)
    monkeypatch.setattr(http, "MIN_INTERVAL", 0.0)  # 关掉主动限速，sleep 只剩退避
    return recorded


def test_429_twice_then_ok(sleeps):
    sess = FakeSession([FakeResponse(429), FakeResponse(429), FakeResponse(200, {"ok": 1})])
    assert http.get_json(URL, session=sess) == {"ok": 1}
    assert len(sess.calls) == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] < 1.5  # base_delay * 2**0 + 抖动
    assert 2.0 <= sleeps[1] < 2.5  # base_delay * 2**1 + 抖动
    assert sleeps[1] > sleeps[0]


def test_404_raises_immediately(sleeps):
    sess = FakeSession([FakeResponse(404, {"error": "not found"})])
    with pytest.raises(http.HTTPError) as exc:
        http.get_json(URL, session=sess)
    assert exc.value.status == 404
    assert len(sess.calls) == 1
    assert sleeps == []


def test_always_429_exhausts_retries(sleeps):
    sess = FakeSession([FakeResponse(429)])
    with pytest.raises(http.RetriesExhausted):
        http.get_json(URL, session=sess, max_retries=4)
    assert len(sess.calls) == 5  # 第一次 + 4 次重试
    assert len(sleeps) == 4
    assert sleeps == sorted(sleeps)


def test_delay_is_capped(sleeps):
    sess = FakeSession([FakeResponse(503)])
    with pytest.raises(http.RetriesExhausted):
        http.get_json(URL, session=sess, max_retries=10, base_delay=1.0)
    assert max(sleeps) < http.MAX_DELAY + 0.5


def test_retry_after_header_is_honored(sleeps):
    sess = FakeSession([FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200, [1, 2])])
    assert http.get_json(URL, session=sess) == [1, 2]
    assert sleeps == [7.0]


@pytest.mark.parametrize(
    "first",
    [
        requests.ConnectionError("断了"),
        requests.Timeout("超时"),
        FakeResponse(500),
        FakeResponse(200, bad_json=True),
    ],
)
def test_transient_failures_are_retried(sleeps, first):
    sess = FakeSession([first, FakeResponse(200, {"ok": 1})])
    assert http.get_json(URL, session=sess) == {"ok": 1}
    assert len(sess.calls) == 2
    assert len(sleeps) == 1


def test_cache_hit_makes_no_request(sleeps, tmp_path):
    sess = FakeSession([FakeResponse(200, {"n": 1})])
    first = http.cached_get_json(URL, {"a": 1, "b": 2}, cache_dir=tmp_path, session=sess)
    # 参数顺序不同也应该命中同一个缓存
    second = http.cached_get_json(URL, {"b": 2, "a": 1}, cache_dir=tmp_path, session=sess)
    assert first == second == {"n": 1}
    assert len(sess.calls) == 1


def test_cache_file_content(sleeps, tmp_path):
    sess = FakeSession([FakeResponse(200, {"n": 1})])
    http.cached_get_json(URL, {"a": 1}, cache_dir=tmp_path, session=sess)
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].name.endswith(".json.gz")
    with gzip.open(files[0], "rt", encoding="utf-8") as f:
        record = json.load(f)
    assert record["url"] == URL
    assert record["params"] == {"a": 1}
    assert record["body"] == {"n": 1}
    assert "fetched_at" in record


def test_different_params_use_different_cache_files(sleeps, tmp_path):
    sess = FakeSession([FakeResponse(200, {"n": 1}), FakeResponse(200, {"n": 2})])
    assert http.cached_get_json(URL, {"cursor": "x"}, cache_dir=tmp_path, session=sess) == {"n": 1}
    assert http.cached_get_json(URL, {"cursor": "y"}, cache_dir=tmp_path, session=sess) == {"n": 2}
    assert len(sess.calls) == 2
    assert len(list(tmp_path.iterdir())) == 2


def test_failed_response_is_not_cached(sleeps, tmp_path):
    bad = FakeSession([FakeResponse(404)])
    with pytest.raises(http.HTTPError):
        http.cached_get_json(URL, cache_dir=tmp_path, session=bad)
    assert list(tmp_path.iterdir()) == []
    good = FakeSession([FakeResponse(200, {"n": 1})])
    assert http.cached_get_json(URL, cache_dir=tmp_path, session=good) == {"n": 1}
    assert len(good.calls) == 1


def test_offline_never_hits_network(sleeps, tmp_path):
    sess = FakeSession([FakeResponse(200, {"n": 1})])
    with pytest.raises(http.CacheMiss):
        http.cached_get_json(URL, {"a": 1}, cache_dir=tmp_path, offline=True, session=sess)
    assert sess.calls == []
    http.cached_get_json(URL, {"a": 1}, cache_dir=tmp_path, session=sess)
    assert http.cached_get_json(URL, {"a": 1}, cache_dir=tmp_path, offline=True, session=sess) == {"n": 1}
    assert len(sess.calls) == 1


# ------------------------------------------------------------ 请求统计和运行日志

@pytest.fixture
def fresh_stats(monkeypatch):
    """每个测试从零开始计数，并且不注册退出回调。"""
    monkeypatch.setattr(http, "stats", dict.fromkeys(http.STAT_KEYS, 0))
    monkeypatch.setattr(http, "stats_by_host", {})
    monkeypatch.setattr(http, "_run", {"started_at": None, "log_registered": True})
    return http.stats


def test_counts_429_5xx_and_connection_errors(sleeps, fresh_stats):
    session = FakeSession([
        FakeResponse(429), FakeResponse(503), requests.ConnectionError("断了"),
        FakeResponse(429), FakeResponse(200, {"ok": 1}),
    ])
    http.get_json(URL, session=session)
    assert fresh_stats == {"requests": 5, "retries": 4, "cache_hits": 0,
                           "rate_limited": 2, "server_errors": 1, "network_errors": 1}
    assert http.stats_by_host == {"example.test": {"requests": 5, "retries": 4, "rate_limited": 2,
                                                    "server_errors": 1, "network_errors": 1}}
    assert "被限流 429 2 次" in http.summary()


def test_run_log_appends_one_line_per_run(sleeps, fresh_stats, tmp_path):
    log = tmp_path / "fetch_log.jsonl"
    assert http.write_run_log(log) is None and not log.exists()          # 没发过请求：不写
    http.get_json(URL, session=FakeSession([FakeResponse(429), FakeResponse(200, {})]))
    http.write_run_log(log)
    http.write_run_log(log)
    records = http.read_run_log(log)
    assert len(records) == 2
    assert records[0]["requests"] == 2 and records[0]["rate_limited"] == 1
    assert records[0]["by_host"]["example.test"]["rate_limited"] == 1
    assert http.summarize_run_log(log) == {"example.test": {"runs": 2, "requests": 4, "retries": 2,
                                                             "rate_limited": 2, "server_errors": 0,
                                                             "network_errors": 0}}


def test_cache_hits_do_not_count_as_requests(sleeps, fresh_stats, tmp_path):
    session = FakeSession([FakeResponse(200, {"a": 1})])
    http.cached_get_json(URL, {"x": 1}, cache_dir=tmp_path, session=session)
    http.cached_get_json(URL, {"x": 1}, cache_dir=tmp_path, session=session)
    assert fresh_stats["requests"] == 1 and fresh_stats["cache_hits"] == 1


def test_first_request_registers_exit_hook_once(sleeps, monkeypatch):
    registered = []
    monkeypatch.setattr(http.atexit, "register", registered.append)
    monkeypatch.setattr(http, "stats", dict.fromkeys(http.STAT_KEYS, 0))
    monkeypatch.setattr(http, "stats_by_host", {})
    monkeypatch.setattr(http, "_run", {"started_at": None, "log_registered": False})
    for _ in range(3):
        http.get_json(URL, session=FakeSession([FakeResponse(200, {})]))
    assert registered == [http.write_run_log]
