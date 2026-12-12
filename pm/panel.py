"""把两个平台的抽样价格合成一张面板：一行 = (市场 i, 距基准时刻 τ)。

列：
    platform        kalshi / polymarket
    market_id       Kalshi 是 ticker，Polymarket 是 Gamma 的市场 id
    event_id        事件 id（聚类 bootstrap 和聚类标准误用它）
    category        统一类别（见 pm/categories.py）
    tau             1h / 1d / 7d / 30d
    T               基准时刻（Unix 秒）：Kalshi 是 close_time，Polymarket 是 min(endDate, closedTime)
    obs_ts          T − τ
    price           obs_ts 之前最后一个价格（YES 一侧）；那之前没有就是 NaN，不插值
    price_ts        这个价格自己的时间
    stale_seconds   obs_ts − price_ts，价格"旧"了多久
    resolution_seconds  价格的时间精度（Kalshi 是逐笔成交，记 0；Polymarket 是聚合桶的宽度）
    volume          市场最终的总成交量（Kalshi 是合约张数，Polymarket 是美元）。注意它是事后才知道的量
    y               结果，YES 赢 = 1
    weight          抽样权重 = 层内总体数 / 层内抽中数
    fee_rate        taker 费率系数 c，每张合约手续费 = c · p · (1 − p)
    usable          有价格、且价格不算太旧（stale_seconds ≤ max_stale(τ)）
"""
from __future__ import annotations

import pandas as pd

from pm.bias import KALSHI_FEE_COEF
from pm.sampling import TAUS

COLUMNS = [
    "platform", "market_id", "event_id", "category", "life_bucket", "tau", "T", "obs_ts",
    "price", "price_ts", "stale_seconds", "resolution_seconds", "volume", "y",
    "weight", "stratum_N", "stratum_n", "fee_rate", "usable",
]


def max_stale(tau: str) -> float:
    """价格最多允许旧多久：max(1 小时, τ / 4)。1h→1h，1d→6h，7d→42h，30d→7.5d。"""
    return max(3600.0, TAUS[tau] / 4)


def build_panel(kalshi_prices: pd.DataFrame, polymarket_prices: pd.DataFrame, kalshi_series: dict) -> pd.DataFrame:
    """合并两个平台的 prices_sample，补上费率和 usable 标记。"""
    k = kalshi_prices.copy()
    if len(k):
        mult = k["series"].map(lambda s: kalshi_series.get(s, {}).get("fee_multiplier", 1.0)).astype(float)
        k["fee_rate"] = KALSHI_FEE_COEF * mult
    p = polymarket_prices.copy()
    panel = pd.concat([k, p], ignore_index=True)
    limit = panel["tau"].map(max_stale)
    panel["usable"] = panel["price"].notna() & (panel["stale_seconds"] <= limit)
    panel["event_id"] = panel["platform"] + ":" + panel["event_id"].astype(str)
    return panel[COLUMNS]


def validate(panel: pd.DataFrame) -> list[tuple[str, bool]]:
    """README 要求的三条检查，外加两条基本检查。返回 [(名称, 是否通过)]。"""
    priced = panel[panel["price"].notna()]
    return [
        ("价格都在 [0, 1] 内", bool(priced["price"].between(0, 1).all())),
        ("每个市场的 y 唯一", bool((panel.groupby(["platform", "market_id"])["y"].nunique() == 1).all())),
        ("y 只取 0 或 1", bool(panel["y"].isin([0, 1]).all())),
        ("没有用到 obs_ts 之后的价格（price_ts ≤ obs_ts）", bool((priced["price_ts"] <= priced["obs_ts"]).all())),
        ("obs_ts 严格早于基准时刻 T", bool((panel["obs_ts"] < panel["T"]).all())),
        ("(市场, τ) 不重复", not panel.duplicated(["platform", "market_id", "tau"]).any()),
    ]


def usable(panel: pd.DataFrame, tau: str | None = None) -> pd.DataFrame:
    """分析用的子集：有价格且不太旧；可以再限定 τ。"""
    out = panel[panel["usable"]]
    return out if tau is None else out[out["tau"] == tau]
