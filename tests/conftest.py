"""全部测试共用的设置。"""
from pm import http

# 测试里的假请求也会被计数；退出时不要把它们写进真实的运行日志 data/raw/fetch_log.jsonl。
# （直接改模块变量而不用 monkeypatch：退出时的回调在 monkeypatch 还原之后才运行。）
http.RUN_LOG = None

import pytest  # noqa: E402


class _NoNetwork:
    def get(self, *args, **kwargs):
        raise RuntimeError("测试里不许联网：请用假 session 或 tests/fixtures/ 里的样本")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """所有测试都把 pm.http 默认的 requests 会话换掉，万一哪个测试漏了替换，会直接报错而不是联网。"""
    monkeypatch.setattr(http, "_session", _NoNetwork())
