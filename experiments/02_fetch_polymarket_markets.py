"""P1.3（上半）：抓 Polymarket 在一个时间窗口内到期（endDate）的全部已关闭市场。

用法（在项目根目录）：
    .venv/bin/python experiments/02_fetch_polymarket_markets.py
    .venv/bin/python experiments/02_fetch_polymarket_markets.py --start 2026-11-01 --end 2026-12-01

窗口是 endDate ∈ [start, end)（UTC）。一天一条翻页链，多天并行抓。
原始 JSON 缓存在 data/raw/polymarket/markets/（不进 git），第二次运行不发网络请求。
产出：
    data/raw/polymarket/markets_index.csv.gz    每个市场一行的精简表（不进 git）
    data/raw/polymarket/markets_manifest.json   每天的抓取时间（不进 git）
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pm import http, polymarket  # noqa: E402

INDEX_PATH = polymarket.RAW_DIR / "markets_index.csv.gz"
MANIFEST_PATH = polymarket.RAW_DIR / "markets_manifest.json"
WORKERS = 6
# 官方限流：Gamma /markets 300 次 / 10 秒。这里最多约 20 次 / 秒。
http.HOST_INTERVAL["gamma-api.polymarket.com"] = 0.05


def fetch_day(d: date) -> list[dict]:
    """endDate 落在 UTC 这一天内的市场，整理成精简行。"""
    lo = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    hi = lo + timedelta(days=1)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    lo_ts, hi_ts = int(lo.timestamp()), int(hi.timestamp())
    rows = []
    for m in polymarket.iter_closed_markets(lo.strftime(fmt), hi.strftime(fmt)):
        row = polymarket.parse_market(m)
        # 接口的上界是闭区间，这里按 [lo, hi) 再筛一遍，避免相邻两天重复
        if row["end_ts"] is not None and lo_ts <= row["end_ts"] < hi_ts:
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2026-11-01", help="窗口起点（含），UTC 日期")
    parser.add_argument("--end", default="2026-12-01", help="窗口终点（不含），UTC 日期")
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    days = [start + timedelta(days=i) for i in range((end - start).days)]

    manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    polymarket.RAW_DIR.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    n_total = 0
    tmp = INDEX_PATH.with_name(INDEX_PATH.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f, ThreadPoolExecutor(WORKERS) as pool:
        writer = None
        for d, rows in zip(days, pool.map(fetch_day, days)):
            n_day = 0
            for row in rows:
                if row["market_id"] in seen:
                    continue
                seen.add(row["market_id"])
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                n_day += 1
            n_total += n_day
            key = d.isoformat()
            if key not in manifest:
                manifest[key] = {
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "n_markets": n_day,
                }
                MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            print(f"{key}: {n_day:>7,} 个市场   累计网络请求 {http.stats['requests']}", flush=True)
    tmp.replace(INDEX_PATH)

    print(f"\n合计 {n_total:,} 个市场，market_id 唯一：{len(seen) == n_total}")
    print(
        f"本次运行：网络请求 {http.stats['requests']} 次，"
        f"重试 {http.stats['retries']} 次，缓存命中 {http.stats['cache_hits']} 次"
    )


if __name__ == "__main__":
    main()
