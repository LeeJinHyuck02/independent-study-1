"""Sharpe 차이 부트스트랩: 재표본 인덱스, 지표 정의 일치, 해석 표준오차와의 대조, Holm 보정."""

import numpy as np
import pandas as pd
import pytest

from mfin.backtest import bootstrap as bs
from mfin.backtest.metrics import drawdown, performance_table


def _nav(ret: np.ndarray, start="2021-01-01") -> pd.DataFrame:
    """일간 수익률 (T, k) -> 시작 NAV 1을 포함한 NAV 표."""
    idx = pd.bdate_range(start, periods=len(ret) + 1)
    nav = np.vstack([np.ones(ret.shape[1]), np.cumprod(1 + ret, axis=0)])
    return pd.DataFrame(nav, index=idx, columns=[f"s{i}" for i in range(ret.shape[1])])


def test_stationary_indices_shape_range_and_block_length():
    rng = np.random.default_rng(1)
    idx = bs.stationary_indices(500, 20.0, 200, rng)
    assert idx.shape == (200, 500) and idx.min() >= 0 and idx.max() < 500
    # 블록이 이어지는 비율 = 1 - 1/L (원형 이음 포함)
    cont = np.mean(idx[:, 1:] == (idx[:, :-1] + 1) % 500)
    assert cont == pytest.approx(1 - 1 / 20, abs=0.01)
    # L = 1 은 독립 복원추출: 이어지는 비율이 우연 수준(1/n)
    iid = bs.stationary_indices(500, 1.0, 50, rng)
    assert np.mean(iid[:, 1:] == (iid[:, :-1] + 1) % 500) < 0.01
    with pytest.raises(ValueError):
        bs.stationary_indices(10, 0.5, 1, rng)


def test_sharpe_and_mdd_match_backtest_metrics():
    rng = np.random.default_rng(2)
    nav = _nav(rng.normal(3e-4, 0.01, (300, 2)))
    rf_annual = pd.Series(0.03, index=nav.index)
    ret, ex = bs.returns_from_nav(nav, rf_annual)
    from mfin.backtest.metrics import rf_per_period

    rf_daily = rf_per_period(rf_annual, nav.index)
    for c in nav.columns:
        m = performance_table(nav[c], nav[c], rf_daily, pd.Series(dtype=float), pd.Series(dtype=float))
        assert bs.annual_sharpe(ex[c].to_numpy()) == pytest.approx(m["sharpe"], rel=1e-12)
        assert bs.max_drawdown(ret[c].to_numpy()) == pytest.approx(float(drawdown(nav[c]).min()), abs=1e-12)


def test_bootstrap_se_agrees_with_memmel_for_iid_normal_returns():
    # i.i.d. 정규 수익률이면 L = 1 부트스트랩 SE와 Memmel 해석 SE가 같아야 한다
    rng = np.random.default_rng(3)
    T = 1250
    common = rng.normal(0, 0.01, T)
    ret = np.column_stack([4e-4 + common + rng.normal(0, 0.006, T),
                           2e-4 + 0.5 * common + rng.normal(0, 0.004, T)])
    nav = _nav(ret)
    rf = pd.Series(0.0, index=nav.index)
    pt, _, _ = bs.run_family(nav, rf, [("s0", "s1")], "test", mean_block=1.0, n_boot=4000, seed=0,
                             block_lengths=(1.0,))
    r = pt.iloc[0]
    assert r["se_boot"] == pytest.approx(r["se_memmel"], rel=0.08)
    assert r["ci_low"] < r["diff"] < r["ci_high"]


def test_identical_strategies_are_not_different_and_clear_gaps_are():
    rng = np.random.default_rng(4)
    T = 1000
    x = rng.normal(3e-4, 0.01, T)
    same = _nav(np.column_stack([x, x]))
    rf = pd.Series(0.0, index=same.index)
    pt, _, _ = bs.run_family(same, rf, [("s0", "s1")], "same", 5.0, 500, 0, block_lengths=(5.0,))
    assert pt["diff"].iloc[0] == 0.0 and pt["p_boot"].iloc[0] == 1.0
    # 같은 잡음에 연 25% 가까운 초과수익을 더한 전략: 차이가 뚜렷해야 한다
    gap = _nav(np.column_stack([x + 1e-3, x]))
    pt, _, _ = bs.run_family(gap, rf, [("s0", "s1")], "gap", 5.0, 500, 0, block_lengths=(5.0,))
    assert pt["p_boot"].iloc[0] < 0.01 and pt["ci_low"].iloc[0] > 0


def test_holm_adjustment():
    p = pd.Series([0.01, 0.04, 0.03, 0.5], index=list("abcd"))
    adj = bs.holm(p)
    # 정렬: a 0.01*4, c 0.03*3, b 0.04*2, d 0.5*1 -> 단조 누적 최대
    assert adj.to_dict() == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})


def test_main_pairs_put_later_strategy_first():
    pairs = bs.main_pairs(["x", "y", "z"])
    assert pairs[0] == ("z", "y") and ("y", "x") in pairs and len(pairs) == 3


def test_basic_interval_agrees_with_p_value():
    # 기본 구간이 0을 포함하는 것과 p >= 0.05 는 같은 판정이어야 한다
    rng = np.random.default_rng(5)
    T = 600
    x = rng.standard_t(3, T) * 0.008
    for shift in (0.0, 2e-4, 5e-4, 1e-3):
        nav = _nav(np.column_stack([x + shift + rng.normal(0, 0.003, T), x]))
        rf = pd.Series(0.0, index=nav.index)
        pt, _, _ = bs.run_family(nav, rf, [("s0", "s1")], "t", 5.0, 2000, 0, block_lengths=(5.0,))
        r = pt.iloc[0]
        covers_zero = r["ci_low"] <= 0 <= r["ci_high"]
        assert covers_zero == (r["p_boot"] >= 0.05) or abs(r["p_boot"] - 0.05) < 0.005
