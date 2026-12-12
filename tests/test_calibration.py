"""pm/calibration.py 和 pm/bias.py 的测试（用模拟数据）。"""
from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from pm import bias, calibration


def simulate(n=20000, b=1.0, a=0.0, seed=0):
    """价格 p 均匀分布；真实概率 = σ(a + b·logit p)。a = 0、b = 1 就是完美校准。"""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, n)
    q = 1 / (1 + np.exp(-(a + b * bias.logit(p))))
    y = (rng.uniform(size=n) < q).astype(float)
    cluster = rng.integers(0, n // 4, n)
    return p, y, cluster


def test_brier_and_logloss_by_hand():
    p, y = np.array([0.8, 0.3]), np.array([1.0, 0.0])
    assert calibration.brier(p, y) == pytest.approx((0.04 + 0.09) / 2)
    assert calibration.log_loss(p, y) == pytest.approx(-(np.log(0.8) + np.log(0.7)) / 2)
    # 权重：第二个市场权重 3
    assert calibration.brier(p, y, w=[1, 3]) == pytest.approx((0.04 + 3 * 0.09) / 4)
    # p = 0 猜错不会得到无穷大
    assert np.isfinite(calibration.log_loss([0.0], [1.0]))


def test_bin_index_edges():
    idx = calibration.bin_index([0.0, 0.049, 0.05, 0.5, 0.95, 1.0])
    assert idx.tolist() == [0, 0, 1, 6, 11, 11]


def test_murphy_exact_when_price_constant_within_bin():
    # 每个箱里价格是常数时，分解严格成立
    p = np.array([0.15] * 4 + [0.75] * 4)
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=float)
    m = calibration.murphy(p, y)
    assert m["residual"] == pytest.approx(0.0, abs=1e-12)
    assert m["BS"] == pytest.approx(m["REL"] - m["RES"] + m["UNC"])
    assert m["UNC"] == pytest.approx(0.25)
    assert m["REL"] == pytest.approx(0.5 * (0.15 - 0.25) ** 2 + 0.5 * (0.75 - 0.75) ** 2)


def test_perfect_calibration_has_small_rel_and_covering_ci():
    p, y, cluster = simulate(b=1.0)
    s = calibration.score_table(p, y, cluster, n_boot=300)
    assert s["REL"] < 0.001
    assert s["BS_lo"] < s["BS"] < s["BS_hi"]
    table = calibration.reliability_table(p, y, cluster, n_boot=300)
    covered = ((table["y_lo"] <= table["p_mean"]) & (table["p_mean"] <= table["y_hi"])).mean()
    assert covered >= 0.8  # 12 个箱里绝大多数的区间应包含对角线
    assert table["n"].sum() == len(p)


def test_miscalibration_is_detected():
    p, y, cluster = simulate(b=1.6)  # 价格不够极端
    s = calibration.score_table(p, y, cluster, n_boot=300)
    assert s["REL"] > 0.003
    table = calibration.reliability_table(p, y, cluster, n_boot=300)
    assert table.iloc[0]["gap"] < 0  # 低价合约实际胜率低于价格
    assert table.iloc[-1]["gap"] > 0  # 高价合约实际胜率高于价格


def test_cluster_bootstrap_is_wider_when_clusters_are_perfectly_correlated():
    rng = np.random.default_rng(1)
    base_p = rng.uniform(0.3, 0.7, 500)
    base_y = (rng.uniform(size=500) < base_p).astype(float)
    p, y = np.repeat(base_p, 10), np.repeat(base_y, 10)  # 每个事件 10 个完全相同的市场
    clustered = calibration.score_table(p, y, np.repeat(np.arange(500), 10), n_boot=400)
    naive = calibration.score_table(p, y, np.arange(5000), n_boot=400)
    assert (clustered["BS_hi"] - clustered["BS_lo"]) > 2 * (naive["BS_hi"] - naive["BS_lo"])


def test_regression_recovers_parameters():
    p, y, cluster = simulate(n=40000, a=0.2, b=1.3, seed=3)
    r = bias.calibration_regression(p, y, cluster)
    assert r["a"] == pytest.approx(0.2, abs=4 * r["se_a"])
    assert r["b"] == pytest.approx(1.3, abs=4 * r["se_b"])
    assert r["p_value"] < 1e-6  # 明显拒绝 a = 0、b = 1
    p0, y0, c0 = simulate(n=40000, seed=4)
    assert bias.calibration_regression(p0, y0, c0)["p_value"] > 0.001


def test_regression_matches_statsmodels():
    p, y, cluster = simulate(n=5000, a=-0.1, b=0.8, seed=5)
    w = np.random.default_rng(6).uniform(0.5, 3.0, len(p))
    mine = bias.calibration_regression(p, y, cluster, w=w)
    X = sm.add_constant(bias.logit(p))
    ref = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": cluster, "use_correction": False}
    )
    assert mine["a"] == pytest.approx(ref.params[0], abs=1e-6)
    assert mine["b"] == pytest.approx(ref.params[1], abs=1e-6)
    G = len(np.unique(cluster))
    scale = np.sqrt(G / (G - 1))  # 我多乘了小样本修正 G / (G − 1)
    assert mine["se_a"] == pytest.approx(ref.bse[0] * scale, rel=1e-4)
    assert mine["se_b"] == pytest.approx(ref.bse[1] * scale, rel=1e-4)


def test_fees():
    # Kalshi 文档算例：P = 0.055 时每张合约的模型费是 0.00363825 美元
    assert float(bias.kalshi_taker_fee(0.055)) == pytest.approx(0.00363825)
    assert float(bias.kalshi_taker_fee(0.5, multiplier=0.5)) == pytest.approx(0.00875)
    # Polymarket 文档费率表：0.05 费率、价格 0.50、100 份的费用是 1.25 美元
    assert float(bias.polymarket_taker_fee(0.5, 0.05)) * 100 == pytest.approx(1.25)
    assert float(bias.polymarket_taker_fee(0.3, 0.01)) * 100 == pytest.approx(0.21)
    assert float(bias.polymarket_taker_fee(0.3, 0.0)) == 0.0


def test_returns_by_bin():
    p, y, cluster = simulate(b=1.6, seed=7)
    fee = bias.kalshi_taker_fee(p)
    t = bias.returns_by_bin(p, y, fee, cluster, n_boot=300)
    assert (t["net_yes"] < t["gross"]).all()
    assert np.allclose(t["gross"] - t["net_yes"], t["fee_mean"])
    assert np.allclose(t["net_yes"] + t["net_no"], -2 * t["fee_mean"])
    # 价格不够极端：高价箱买 YES 毛收益为正，低价箱买 NO 才赚钱
    assert t.iloc[-1]["gross"] > 0 and t.iloc[0]["gross"] < 0
