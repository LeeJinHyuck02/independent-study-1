"""최대낙폭 분석(고정 비중, 하락 구간, 회복 기간)의 검사."""

import numpy as np
import pandas as pd
import pytest

from mfin.backtest.drawdowns import (bootstrap_mdd, episode_table, episodes, exposure_and_mix, fixed_mix,
                                     longest_underwater)


def _series(x):
    return pd.Series(np.asarray(x, dtype=float), index=pd.bdate_range("2020-01-01", periods=len(x)))


def test_fixed_mix_limits_and_one_period():
    r, rf = _series([0.0, 0.1, -0.2, 0.05]), _series([0.0, 0.01, 0.01, 0.01])
    dates = r.index[:1]
    assert np.allclose(fixed_mix(r, rf, dates, 1.0), np.cumprod(1 + r))
    assert np.allclose(fixed_mix(r, rf, dates, 0.0), np.cumprod(1 + rf))
    # 매일 맞추면 일별 수익률이 두 수익률의 가중평균이다
    daily = fixed_mix(r, rf, r.index, 0.4)
    assert np.allclose(daily, np.cumprod(1 + 0.4 * r + 0.6 * rf))
    # 한 번만 맞추면 두 자산을 사서 보유한 것과 같다
    assert np.allclose(fixed_mix(r, rf, dates, 0.4), 0.4 * np.cumprod(1 + r) + 0.6 * np.cumprod(1 + rf))


def test_exposure_and_mix_changes_one_factor_at_a_time():
    rng = np.random.default_rng(1)
    spy = _series(0.01 * rng.normal(size=40))
    rf = _series(np.full(40, 1e-4))
    ret = pd.DataFrame({"A": 2.0 * spy, "B": _series(0.01 * rng.normal(size=40))})
    dates = spy.index[[0, 20]]
    # 노출이 일정하면 조절 효과가 없고, 노출이 0인 달이 있어도 계산된다
    flat = exposure_and_mix(ret, spy, rf, pd.DataFrame({"A": [0.1, 0.3], "B": [0.3, 0.1]}, index=dates))
    assert np.allclose(flat["fixed_spy"], flat["timed_spy"]) and np.allclose(flat["fixed_assets"], flat["timed_assets"])
    assert np.allclose(flat["fixed_spy"], fixed_mix(spy, rf, dates, 0.4))
    # 구성이 벤치마크와 같으면 구성 효과가 없다
    same = exposure_and_mix(pd.DataFrame({"A": spy, "B": spy}), spy, rf,
                            pd.DataFrame({"A": [0.5, 0.0], "B": [0.1, 0.0]}, index=dates))
    assert np.allclose(same["timed_spy"], same["timed_assets"])
    assert same["timed_spy"].iloc[-1] == pytest.approx(same["timed_spy"].iloc[20] * (1 + 1e-4) ** 19)


def test_episodes_need_recovery():
    s = _series([100, 110, 95, 105, 90, 112, 111, 120, 100])
    # 110 -> 90은 회복 전 반등(105)이 있어도 한 구간이고, 마지막 120 -> 100은 회복하지 않아도 센다
    got = episodes(s, 0.10)
    assert [(s[a], s[b]) for a, b in got] == [(110, 90), (120, 100)]
    assert episodes(s, 0.25) == []


def test_episode_table_uses_weights_in_force():
    nav = pd.DataFrame({"spy_buyhold": _series([100, 110, 99, 88, 115]), "proposed": _series([1, 1.1, 1.1, 1.045, 1.2])})
    risky = pd.DataFrame({"proposed": [0.6, 0.1]}, index=nav.index[[0, 2]])
    row = episode_table(nav, risky).iloc[0]
    assert row["spy_buyhold"] == pytest.approx(-0.2) and row["proposed"] == pytest.approx(-0.05)
    assert row["risky_start_proposed"] == 0.6 and row["risky_min_proposed"] == 0.1


def test_longest_underwater():
    # 1/2(목)이 고점이고 1/7(화)에 회복한다. 회복 직전 거래일 1/6(월)까지 달력일로 4일이다
    assert longest_underwater(_series([1, 2, 1, 1, 2, 3])) == 4


def test_bootstrap_identical_series_has_zero_difference():
    rng = np.random.default_rng(0)
    x = _series(np.cumprod(1 + 0.01 * rng.normal(size=300)))
    nav = pd.DataFrame({"a": x, "b": x})
    t = bootstrap_mdd(nav, _series(np.zeros(300)), "a", ["b"], blocks=(5,), n_boot=50)
    assert np.allclose(t[["diff", "ci_low", "ci_high"]], 0.0) and t["share_smaller"].iloc[0] == 0.0
