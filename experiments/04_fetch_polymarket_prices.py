"""P1.3（下半）：Polymarket 分层抽样 + 抓各 τ 时刻的价格。

用法（在项目根目录）：
    .venv/bin/python experiments/04_fetch_polymarket_prices.py            # 抓取（已缓存的不重复抓）
    .venv/bin/python experiments/04_fetch_polymarket_prices.py --offline  # 不联网，只用已缓存的部分

抽样框：endDate 在 2026-11、已关闭、二元且结果明确（一边拿到 1）、成交额 > 0、存续 ≥ 1 小时的市场。
基准时刻：T = min(endDate, closedTime)。Polymarket 在事件结束后还能交易到裁决为止，
    只用 closedTime 的话，τ 很小时拿到的是结果已知之后的价格。
分层：统一类别 × 存续时间档，每层最多随机抽 CAP 个，权重 = 层内总数 / 抽中数。
价格：p(i, τ) = /v2/prices-history 在 as_of = T − τ 时返回的观测（那之前最后一个）；没有就是缺失。
产出（都不进 git）：
    data/raw/polymarket/frame_strata.csv        每层的总体数量和抽中数量
    data/raw/polymarket/frame_resolution.csv    抽样框之前各种结算结果的数量（含作废）
    data/raw/polymarket/prices_sample.csv.gz    一行一个（市场, τ）
"""
from __future__ import annotations

import argparse
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from pm import categories, http, polymarket, sampling  # noqa: E402

CAP = 500
SEED = 20261211
INDEX_PATH = polymarket.RAW_DIR / "markets_index.csv.gz"
STRATA_PATH = polymarket.RAW_DIR / "frame_strata.csv"
RESOLUTION_PATH = polymarket.RAW_DIR / "frame_resolution.csv"
OUT_PATH = polymarket.RAW_DIR / "prices_sample.csv.gz"
# 官方限流：/v2/prices-history 200 次 / 10 秒。这里最多约 16 次 / 秒。
http.HOST_INTERVAL["data-api.polymarket.com"] = 0.06
WORKERS = 8


def load_index() -> pd.DataFrame:
    df = pd.read_csv(
        INDEX_PATH,
        dtype={"market_id": str, "event_id": str, "yes_token": str, "tags": str, "question": str},
        keep_default_na=False,
        na_values={"start_ts": [""], "end_ts": [""], "closed_ts": [""], "fee_rate": [""]},
        low_memory=False,
    )
    df["category"] = df["tags"].map(categories.polymarket_category)
    return df


def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    """抽样框：一行一个符合条件的市场。"""
    df = df[df["resolution"].isin(["yes", "no"]) & (df["volume"] > 0) & (df["yes_token"] != "")].copy()
    df = df[df["end_ts"].notna() & df["start_ts"].notna()]
    closed = df["closed_ts"].fillna(df["end_ts"])
    df["T"] = df["end_ts"].where(df["end_ts"] <= closed, closed).astype("int64")
    df["start_ts"] = df["start_ts"].astype("int64")
    df["life"] = df["T"] - df["start_ts"]
    df["life_bucket"] = sampling.life_bucket(df["life"])
    df = df[df["life_bucket"].notna()]
    df["y"] = (df["resolution"] == "yes").astype(int)
    df["fee_rate_eff"] = df["fee_rate"].where(df["fees_enabled"].astype(str) == "True", 0.0).fillna(0.0)
    # 没有事件 id 的市场各自成一个聚类
    df["event_id"] = df["event_id"].where(df["event_id"] != "", "m" + df["market_id"])
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="不联网，只用已缓存的请求")
    args = parser.parse_args()

    index = load_index()
    resolution = (
        index.assign(has_volume=index["volume"] > 0)
        .groupby(["category", "resolution", "has_volume"])
        .size()
        .rename("n")
        .reset_index()
    )
    resolution.to_csv(RESOLUTION_PATH, index=False)

    frame = build_frame(index)
    sample = sampling.stratified_sample(
        frame[["market_id"] + [c for c in frame.columns if c != "market_id"]],
        ["category", "life_bucket"],
        cap=CAP,
        seed=SEED,
    )
    strata = (
        sample.groupby(["category", "life_bucket"])
        .agg(stratum_N=("stratum_N", "first"), stratum_n=("stratum_n", "first"))
        .reset_index()
    )
    strata.to_csv(STRATA_PATH, index=False)
    print(f"全部市场 {len(index):,} 个，抽样框 {len(frame):,} 个，抽中 {len(sample):,} 个，分 {len(strata)} 层")

    tasks = []
    for row in sample.itertuples(index=False):
        for tau, sec in sampling.TAUS.items():
            if row.life >= sec:
                tasks.append((row, tau, row.T - sec))
    random.Random(SEED).shuffle(tasks)
    print(f"共 {len(tasks):,} 个（市场, τ）", flush=True)

    def work(task):
        row, tau, ts = task
        try:
            obs = polymarket.price_as_of(row.yes_token, ts, offline=args.offline)
        except http.CacheMiss:
            return None
        price = price_ts = stale = res = None
        if obs is not None:
            price = float(obs["price"])
            price_ts = int(obs["timestamp"])
            res = int(obs["resolution_seconds"])
            stale = ts - price_ts
        return {
            "platform": "polymarket",
            "market_id": row.market_id,
            "event_id": row.event_id,
            "series": "",
            "category": row.category,
            "life_bucket": row.life_bucket,
            "tau": tau,
            "T": row.T,
            "obs_ts": ts,
            "price": price,
            "price_ts": price_ts,
            "stale_seconds": stale,
            "resolution_seconds": res,
            "volume": row.volume,
            "y": row.y,
            "weight": row.weight,
            "stratum_N": row.stratum_N,
            "stratum_n": row.stratum_n,
            "fee_rate": row.fee_rate_eff,
            "yes_label": row.outcome_yes,
            "neg_risk": row.neg_risk,
        }

    rows = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, result in enumerate(pool.map(work, tasks), 1):
            if result is not None:
                rows.append(result)
            if i % 2000 == 0:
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
