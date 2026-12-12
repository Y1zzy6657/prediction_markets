"""P1.1：抓 Kalshi 在一个时间窗口内收盘的全部非组合市场，并输出概览。

用法（在项目根目录）：
    .venv/bin/python experiments/01_fetch_kalshi_markets.py
    .venv/bin/python experiments/01_fetch_kalshi_markets.py --start 2026-11-01 --end 2026-12-01

窗口是 [start, end)，按 UTC 的 close_time 划分，一天一天抓。
原始 JSON 缓存在 data/raw/kalshi/markets/（不进 git），第二次运行不发网络请求。

组合市场（KXMVE）：写精简表时在读取一侧过滤（kalshi.drop_combo）。--mve-filter 决定请求里带不带
服务端过滤：
    exclude（默认）  和 2026-11 那批缓存的请求参数一致，直接复用缓存，原始页里没有组合市场
    none            原始页里保留组合市场（新窗口建议用这个）。注意数量很大：2026-11-15 一天
                    就超过 6 万个组合市场，而非组合市场约 11.7 万个
两种参数的缓存文件互不覆盖（缓存键包含请求参数）。
产出：
    data/raw/kalshi/markets_index.csv.gz    每个市场一行的精简表（不进 git）
    data/raw/kalshi/markets_manifest.json   每天的抓取时间和当时的分界线（不进 git）
    results/kalshi_markets_overview.md      概览（进 git）
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from pm import http, kalshi  # noqa: E402

INDEX_PATH = kalshi.RAW_DIR / "markets_index.csv.gz"
MANIFEST_PATH = kalshi.RAW_DIR / "markets_manifest.json"
OVERVIEW_PATH = ROOT / "results" / "kalshi_markets_overview.md"

FIELDS = [
    "ticker",
    "event_ticker",
    "market_type",
    "status",
    "result",
    "open_time",
    "close_time",
    "settlement_ts",
    "volume_fp",
    "settlement_value_dollars",
]


def day_bounds(d: date) -> tuple[int, int]:
    """UTC 这一天的 [起, 止] Unix 秒，两端都含。"""
    lo = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
    return lo, lo + 86400 - 1


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def fetch(start: date, end: date, mve_filter: str | None = "exclude") -> dict:
    """逐天抓取，把精简字段写进 INDEX_PATH。返回更新后的 manifest。"""
    days = [start + timedelta(days=i) for i in range((end - start).days)]
    manifest = load_manifest()

    # 只有还有没抓过的天时才查分界线（这样全部命中缓存时网络请求数为 0）
    cutoff_iso = None
    if any(d.isoformat() not in manifest for d in days):
        cutoff_iso = kalshi.get_cutoff()["market_settled_ts"]
        if day_bounds(start)[0] < kalshi.to_ts(cutoff_iso):
            sys.exit(
                f"窗口起点 {start} 早于 live/historical 分界线 {cutoff_iso}：\n"
                "分界线之前结算的市场不在 GET /markets 里，抓到的会不完整。请把 --start 往后调。"
            )

    kalshi.RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = INDEX_PATH.with_name(INDEX_PATH.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for d in days:
            lo, hi = day_bounds(d)
            n = n_combo = 0
            for market in kalshi.iter_markets_closing_between(lo, hi, mve_filter=mve_filter):
                if kalshi.is_combo(market["ticker"]):      # 原始页保留，精简表里去掉
                    n_combo += 1
                    continue
                writer.writerow(market)
                n += 1
            key = d.isoformat()
            if key not in manifest:
                manifest[key] = {
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "cutoff_market_settled_ts": cutoff_iso,
                    "n_markets": n,
                    "n_combo_dropped": n_combo,
                    "server_mve_filter": mve_filter or "none",
                }
                MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            print(f"{key}: {n:>7,} 个市场（去掉组合市场 {n_combo:,} 个）   累计网络请求 {http.stats['requests']}",
                  flush=True)
    tmp.replace(INDEX_PATH)
    return manifest


def md_table(df: pd.DataFrame) -> str:
    """DataFrame 转 Markdown 表格（不依赖 tabulate）。"""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def counts_table(s: pd.Series, name: str) -> pd.DataFrame:
    vc = s.astype(object).fillna("(空)").value_counts()
    return pd.DataFrame(
        {name: vc.index, "市场数": [f"{v:,}" for v in vc.values], "占比": [f"{v / len(s):.2%}" for v in vc.values]}
    )


def overview(start: date, end: date, manifest: dict) -> tuple[str, list[tuple[str, bool]]]:
    """从精简表算概览，返回 (Markdown 文本, 验收检查列表)。"""
    # 一个月有几百万行：只读用得到的列，取值少的列用 category，省内存
    df = pd.read_csv(
        INDEX_PATH,
        usecols=["ticker", "event_ticker", "market_type", "status", "result", "open_time", "close_time", "volume_fp"],
        dtype={"market_type": "category", "status": "category", "result": "category", "volume_fp": "float64"},
    )
    df["close_ts"] = pd.to_datetime(df.pop("close_time"), utc=True, format="ISO8601")
    df["open_ts"] = pd.to_datetime(df.pop("open_time"), utc=True, format="ISO8601")
    df = df.rename(columns={"volume_fp": "volume"})
    settled = df[df["status"] == "finalized"]

    win_lo = pd.Timestamp(start, tz="UTC")
    win_hi = pd.Timestamp(end, tz="UTC")
    checks = [
        ("ticker 唯一", bool(df["ticker"].is_unique)),
        ("没有 KXMVE 开头的 ticker", not df["ticker"].str.startswith(kalshi.MVE_PREFIX).any()),
        ("close_time 全在窗口内", bool(((df["close_ts"] >= win_lo) & (df["close_ts"] < win_hi)).all())),
        ("已结算子集的 status 全是 finalized", bool((settled["status"] == "finalized").all())),
    ]

    days = [k for k in sorted(manifest) if start.isoformat() <= k < end.isoformat()]
    fetched = sorted(manifest[k]["fetched_at"] for k in days)
    cutoffs = sorted({manifest[k]["cutoff_market_settled_ts"] for k in days if manifest[k]["cutoff_market_settled_ts"]})

    out = [
        "# Kalshi 市场列表概览（P1.1）",
        "",
        f"- 数据来源：`GET {kalshi.BASE}/markets`（`mve_filter=exclude`，按 `close_time` 逐天全量翻页）",
        f"- 窗口：close_time ∈ [{start}, {end})（UTC）",
        f"- 抓取时间（UTC）：{fetched[0]} 至 {fetched[-1]}",
        f"- 抓取时的 live/historical 分界线（market_settled_ts）：{', '.join(cutoffs)}",
        "",
        "## 总量",
        "",
        f"- 窗口内收盘的非组合市场：{len(df):,} 个",
        f"- 其中已结算（status = finalized）：{len(settled):,} 个，属于 {settled['event_ticker'].nunique():,} 个事件",
        f"- 已结算市场中成交量为 0 的占比：{(settled['volume'] == 0).mean():.2%}",
        "",
        "## 全部市场的 status 分布",
        "",
        md_table(counts_table(df["status"], "status")),
        "",
        "## 已结算市场的 result 分布",
        "",
        md_table(counts_table(settled["result"], "result")),
        "",
        "## 已结算市场的 market_type 分布",
        "",
        md_table(counts_table(settled["market_type"], "market_type")),
        "",
        "## 已结算市场的成交量分位数（合约数）",
        "",
    ]
    qs = [0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
    quant = settled["volume"].quantile(qs)
    out.append(md_table(pd.DataFrame({"分位": [f"{q:.0%}" for q in qs], "成交量": [f"{v:,.0f}" for v in quant.values]})))

    # 市场存续时间：决定每个 τ 最多有多少市场能取到价格（P1.2 用）
    life = (settled["close_ts"] - settled["open_ts"]).dt.total_seconds()
    taus = [("1h", 3600), ("1d", 86400), ("7d", 7 * 86400), ("30d", 30 * 86400)]
    out += [
        "",
        "## 已结算市场的存续时间（close_time − open_time）",
        "",
        "存续时间不到 τ 的市场在 τ 时刻还没开盘，取不到价格。",
        "",
        md_table(
            pd.DataFrame(
                {
                    "τ": [name for name, _ in taus],
                    "存续 ≥ τ 的市场数": [f"{int((life >= sec).sum()):,}" for _, sec in taus],
                    "占比": [f"{(life >= sec).mean():.2%}" for _, sec in taus],
                    "其中成交量 > 0": [f"{int(((life >= sec) & (settled['volume'] > 0)).sum()):,}" for _, sec in taus],
                }
            )
        ),
    ]

    prefix = settled["ticker"].str.split("-").str[0]
    top = prefix.value_counts().head(15)
    vol_by_prefix = settled.groupby(prefix)["volume"].sum()
    out += [
        "",
        "## 已结算市场数最多的 15 个 ticker 前缀",
        "",
        "前缀是 ticker 第一个 `-` 之前的部分，大致对应 series；正式的类别在 P1.2 从 series 接口取。",
        "",
        md_table(
            pd.DataFrame(
                {
                    "前缀": top.index,
                    "市场数": [f"{v:,}" for v in top.values],
                    "占比": [f"{v / len(settled):.2%}" for v in top.values],
                    "成交量合计": [f"{vol_by_prefix[p]:,.0f}" for p in top.index],
                }
            )
        ),
        "",
        "## 按天的市场数（按 close_time 的 UTC 日期）",
        "",
    ]
    by_day = pd.DataFrame(
        {
            "全部": df.groupby(df["close_ts"].dt.date).size(),
            "已结算": settled.groupby(settled["close_ts"].dt.date).size(),
        }
    ).fillna(0).astype(int)
    by_day.insert(0, "日期", by_day.index.astype(str))
    out.append(md_table(by_day))

    out += ["", "## 验收检查", ""]
    out += [f"- [{'x' if ok else ' '}] {name}" for name, ok in checks]
    return "\n".join(out) + "\n", checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2026-11-01", help="窗口起点（含），UTC 日期")
    parser.add_argument("--end", default="2026-12-01", help="窗口终点（不含），UTC 日期")
    parser.add_argument("--mve-filter", choices=["exclude", "none"], default="exclude",
                        help="请求里是否让服务端排除组合市场；none 时原始页保留组合市场（见文件开头）")
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)

    manifest = fetch(start, end, None if args.mve_filter == "none" else args.mve_filter)
    text, checks = overview(start, end, manifest)
    OVERVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    OVERVIEW_PATH.write_text(text, encoding="utf-8")
    print()
    print(text)
    print(f"本次运行：{http.summary()}（统计同时追加到 data/raw/fetch_log.jsonl）")
    print(f"概览已写入 {OVERVIEW_PATH.relative_to(ROOT)}")
    if not all(ok for _, ok in checks):
        sys.exit("有验收检查没通过，见上面的清单。")


if __name__ == "__main__":
    main()
