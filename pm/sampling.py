"""分层随机抽样。

两个平台一个月各有几十万到几百万个市场，价格只能抽样去抓。
做法：按（类别 × 存续时间档）分层，每层最多随机抽 cap 个，记下抽样权重 N_h / n_h，
这样既能保证小类别和长期限市场有足够样本，又能用权重还原总体。
"""
from __future__ import annotations

import pandas as pd

TAUS = {"1h": 3600, "1d": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
LIFE_BINS = [3600, 86400, 7 * 86400, 30 * 86400, float("inf")]
LIFE_LABELS = ["1h-1d", "1d-7d", "7d-30d", "30d+"]


def life_bucket(life_seconds: pd.Series) -> pd.Series:
    """存续时间分档；不到 1 小时的是 NaN（任何 τ 都取不到价格，不进抽样框）。"""
    return pd.cut(life_seconds, bins=LIFE_BINS, labels=LIFE_LABELS, right=False).astype(object)


def stratified_sample(frame: pd.DataFrame, strata: list[str], cap: int, seed: int) -> pd.DataFrame:
    """每层最多抽 cap 行。返回抽中的行，多三列：stratum_N、stratum_n、weight = N / n。

    同样的输入和 seed 得到同样的结果（先排序再抽，和输入行的顺序无关）。
    """
    parts = []
    for i, (_, group) in enumerate(frame.groupby(strata, sort=True, dropna=False)):
        group = group.sort_values(group.columns[0])
        n = min(cap, len(group))
        picked = group.sample(n=n, random_state=seed + i) if n < len(group) else group
        picked = picked.assign(stratum_N=len(group), stratum_n=n, weight=len(group) / n)
        parts.append(picked)
    return pd.concat(parts, ignore_index=True)
