"""P1.2：Kalshi 分层抽样 + 抓各 τ 时刻的最后成交价。

用法（在项目根目录）：
    .venv/bin/python experiments/03_fetch_kalshi_prices.py            # 抓取（已缓存的不重复抓）
    .venv/bin/python experiments/03_fetch_kalshi_prices.py --offline  # 不联网，只用已缓存的部分

抽样框：2026-11 收盘、已结算、result 为 yes/no、成交量 > 0、存续 ≥ 1 小时的非组合市场。
分层：统一类别 × 存续时间档，每层最多随机抽 CAP 个，权重 = 层内总数 / 抽中数。
价格：p(i, τ) = close_time − τ 之前最后一笔成交的 YES 价；那之前没有成交就是缺失。
产出（都不进 git，汇总在 P1.4 生成）：
    data/raw/kalshi/frame_strata.csv        每层的总体数量和抽中数量
    data/raw/kalshi/prices_sample.csv.gz    一行一个（市场, τ）
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from pm import categories, http, kalshi, sampling  # noqa: E402

CAP = 300
SEED = 20261211
INDEX_PATH = kalshi.RAW_DIR / "markets_index.csv.gz"
CUTOFF_PATH = kalshi.RAW_DIR / "trades_cutoff.json"
STRATA_PATH = kalshi.RAW_DIR / "frame_strata.csv"
OUT_PATH = kalshi.RAW_DIR / "prices_sample.csv.gz"
# 实测未登录时成交接口大约每秒 4 次，再快只会多出 429 重试
http.HOST_INTERVAL["api.elections.kalshi.com"] = 0.26
WORKERS = 2


def load_frame() -> pd.DataFrame:
    """抽样框：一行一个符合条件的市场。"""
    df = pd.read_csv(
        INDEX_PATH,
        usecols=["ticker", "event_ticker", "status", "result", "open_time", "close_time", "volume_fp"],
        dtype={"status": "category", "result": "category", "volume_fp": "float64"},
    )
    df = df[(df["status"] == "finalized") & df["result"].isin(["yes", "no"]) & (df["volume_fp"] > 0)].copy()
    # 显式转成"秒"再取整数：pandas 3 的时间精度不固定是纳秒，不能直接 // 10**9
    df["T"] = pd.to_datetime(df.pop("close_time"), utc=True, format="ISO8601").dt.as_unit("s").astype("int64")
    df["open_ts"] = pd.to_datetime(df.pop("open_time"), utc=True, format="ISO8601").dt.as_unit("s").astype("int64")
    df["life"] = df["T"] - df["open_ts"]
    df["life_bucket"] = sampling.life_bucket(df["life"])
    df = df[df["life_bucket"].notna()]
    series = kalshi.load_series_categories()
    df["series"] = df["event_ticker"].str.split("-").str[0]
    df["category"] = df["series"].map(lambda s: categories.kalshi_category(series.get(s, {}).get("category")))
    df["y"] = (df["result"] == "yes").astype(int)
    return df.rename(columns={"volume_fp": "volume"}).drop(columns=["status", "result"])


def trades_cutoff_ts() -> int:
    """成交的 live/historical 分界线。第一次抓的时候查一次并存盘；之后复用。
    （如果以后要扩大样本重新抓，先删掉 trades_cutoff.json，让它取最新的分界线。）"""
    if not CUTOFF_PATH.exists():
        CUTOFF_PATH.write_text(json.dumps(kalshi.get_cutoff()))
    return kalshi.to_ts(json.loads(CUTOFF_PATH.read_text())["trades_created_ts"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="不联网，只用已缓存的请求")
    args = parser.parse_args()

    frame = load_frame()
    sample = sampling.stratified_sample(frame, ["category", "life_bucket"], cap=CAP, seed=SEED)
    strata = (
        sample.groupby(["category", "life_bucket"])
        .agg(stratum_N=("stratum_N", "first"), stratum_n=("stratum_n", "first"))
        .reset_index()
    )
    strata.to_csv(STRATA_PATH, index=False)
    print(f"抽样框 {len(frame):,} 个市场，抽中 {len(sample):,} 个，分 {len(strata)} 层")

    cutoff = trades_cutoff_ts()
    tasks = []
    for row in sample.itertuples(index=False):
        for tau, sec in sampling.TAUS.items():
            if row.life >= sec:
                tasks.append((row, tau, row.T - sec))
    random.Random(SEED).shuffle(tasks)  # 打乱顺序：抓到一半时已有的部分也是随机样本
    print(f"共 {len(tasks):,} 个（市场, τ）", flush=True)

    def work(task):
        row, tau, ts = task
        try:
            trade = kalshi.last_trade_before(
                row.ticker, ts, open_ts=row.open_ts, trades_cutoff_ts=cutoff, offline=args.offline
            )
        except http.CacheMiss:
            return None
        price = trade_ts = stale = None
        if trade is not None:
            price = float(trade["yes_price_dollars"])
            trade_ts = kalshi.to_ts(trade["created_time"])
            stale = ts - trade_ts
        return {
            "platform": "kalshi",
            "market_id": row.ticker,
            "event_id": row.event_ticker,
            "series": row.series,
            "category": row.category,
            "life_bucket": row.life_bucket,
            "tau": tau,
            "T": row.T,
            "obs_ts": ts,
            "price": price,
            "price_ts": trade_ts,
            "stale_seconds": stale,
            "resolution_seconds": 0 if trade is not None else None,
            "volume": row.volume,
            "y": row.y,
            "weight": row.weight,
            "stratum_N": row.stratum_N,
            "stratum_n": row.stratum_n,
        }

    rows = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, result in enumerate(pool.map(work, tasks), 1):
            if result is not None:
                rows.append(result)
            if i % 1000 == 0:
                print(f"  {i:,}/{len(tasks):,}   网络请求 {http.stats['requests']}，重试 {http.stats['retries']}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)
    have = out["price"].notna().sum() if len(out) else 0
    print(f"写出 {len(out):,} 行（其中 {have:,} 行有价格）到 {OUT_PATH.relative_to(ROOT)}")
    print(
        f"本次运行：网络请求 {http.stats['requests']} 次，"
        f"重试 {http.stats['retries']} 次，缓存命中 {http.stats['cache_hits']} 次"
    )


if __name__ == "__main__":
    main()
