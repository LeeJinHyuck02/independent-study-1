"""국면별 백테스트 (합성 데이터, 네트워크 없음)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mfin.backtest.metrics import cagr
from mfin.backtest.regimes import (
    FULL,
    REGIME_ORDER,
    WINDOWS,
    RegimeWindow,
    classify,
    pivot,
    plot_metrics_by_window,
    plot_nav_grid,
    plot_spy_windows,
    run_regimes,
    select_windows,
    window_table,
)
from mfin.backtest.rolling import run_backtest

from test_backtest import make_cfg, synthetic_data

STRATS = ["spy_buyhold", "equal_weight", "proposed"]
SYN_WINDOWS = [
    RegimeWindow("w_a", "bull", "2021-03-01", "2021-06-30"),
    RegimeWindow("w_b", "bear", "2021-09-01", "2021-12-31"),
]


# --------------------------------------------------------------------------- 구간 정의


def test_windows_are_well_formed():
    ids = [w.id for w in WINDOWS]
    assert len(ids) == len(set(ids))
    for w in WINDOWS:
        assert w.regime in REGIME_ORDER + (FULL,)
        assert pd.Timestamp(w.start) < pd.Timestamp(w.end)
        # 캐시 데이터(2005-01-03~)로 253행을 채울 수 있는 첫 날 이후, 캐시 끝 이전
        assert pd.Timestamp(w.start) >= pd.Timestamp("2006-01-04")
        assert pd.Timestamp(w.end) <= pd.Timestamp("2025-12-31")
    for r in REGIME_ORDER:
        assert sum(w.regime == r for w in WINDOWS) >= 2


def test_window_labels():
    w = RegimeWindow("x", "bear", "2007-11-01", "2009-02-28")
    assert w.years == "2007–09" and w.label == "bear\n2007–09"
    assert RegimeWindow("y", "sideways", "2011-01-01", "2011-12-31").years == "2011"


@pytest.mark.parametrize(
    "g, mdd, expected",
    [
        (0.20, -0.05, "bull"),
        (0.15, -0.0999, "bull"),
        (0.20, -0.10, "unclassified"),  # 상승률은 크지만 낙폭이 커서 '꾸준한 상승'이 아니다
        (-0.30, -0.40, "bear"),
        (-0.15, -0.20, "bear"),
        (-0.10, -0.25, "unclassified"),
        (0.02, -0.15, "sideways"),
        (-0.05, -0.1999, "sideways"),
        (0.02, -0.20, "unclassified"),
        (0.10, -0.08, "unclassified"),
    ],
)
def test_classify(g, mdd, expected):
    assert classify(g, mdd) == expected


def test_select_windows():
    assert select_windows(None) == list(WINDOWS)
    got = select_windows("bear_2022, side_2011")
    assert [w.id for w in got] == ["bear_2022", "side_2011"]
    with pytest.raises(ValueError, match="unknown window"):
        select_windows("bull_1999")


# ------------------------------------------------------------------------------ 실행


@pytest.fixture(scope="module")
def syn_run():
    data = synthetic_data()
    base = make_cfg(strategies=STRATS)
    results, summary = run_regimes(base, data, SYN_WINDOWS, verbose=False)
    return data, base, results, summary


def test_run_regimes_shapes(syn_run):
    data, base, results, summary = syn_run
    assert set(results) == {w.id for w in SYN_WINDOWS}
    assert len(summary) == len(SYN_WINDOWS) * len(STRATS)
    assert list(summary.columns[:5]) == ["window", "regime", "start", "end", "strategy"]
    t = pivot(summary, "sharpe", SYN_WINDOWS)
    assert list(t.index) == ["w_a", "w_b"] and list(t.columns) == STRATS
    assert np.isfinite(t.to_numpy()).all()


def test_each_window_stays_inside_its_dates(syn_run):
    data, base, results, _ = syn_run
    idx = data.prices.index
    for w in SYN_WINDOWS:
        nav = results[w.id]["spy_buyhold"].nav_net
        inside = idx[(idx >= pd.Timestamp(w.start)) & (idx <= pd.Timestamp(w.end))]
        # NAV는 구간 첫 거래일의 전 거래일(전액 현금)에서 시작해 구간 마지막 거래일에 끝난다
        assert nav.index[1:].equals(inside)
        assert nav.index[0] == idx[idx.get_loc(inside[0]) - 1]


def test_run_regimes_equals_direct_backtest(syn_run):
    data, base, results, _ = syn_run
    w = SYN_WINDOWS[1]
    direct = run_backtest(replace(base, start=w.start, end=w.end), data, verbose=False)
    for s in STRATS:
        assert direct[s].nav_net.equals(results[w.id][s].nav_net)


def test_window_table(syn_run):
    data, base, results, _ = syn_run
    wt = window_table(SYN_WINDOWS, data, base.benchmark)
    assert list(wt["window"]) == ["w_a", "w_b"]
    for (_, row), w in zip(wt.iterrows(), SYN_WINDOWS):
        px = data.prices[base.benchmark].loc[w.start:w.end]
        assert row["spy_cagr"] == pytest.approx(cagr(px), rel=1e-12)
        assert row["spy_label"] == classify(row["spy_cagr"], row["spy_mdd"])
        # SPY는 전략과 같은 날(첫 거래일 종가)부터 잰다: 첫 매수(비용 차감) 뒤 spy_buyhold NAV 비율과 같다
        nav = results[w.id]["spy_buyhold"].nav_net
        assert nav.index[1] == px.index[0]
        assert nav.iloc[-1] / nav.iloc[1] == pytest.approx(px.iloc[-1] / px.iloc[0], rel=1e-12)
        assert row["vix_tenors_min"] == row["vix_tenors_max"] == 5  # 합성 VIX는 만기 5개가 모두 있다


def test_plots_render(syn_run, tmp_path):
    data, base, results, summary = syn_run
    plot_spy_windows(data.prices[base.benchmark], SYN_WINDOWS, tmp_path / "spy.png")
    plot_nav_grid(results, SYN_WINDOWS, tmp_path / "grid.png")
    plot_metrics_by_window(summary, SYN_WINDOWS, tmp_path / "metrics.png")
    for name in ("spy.png", "grid.png", "metrics.png"):
        assert (tmp_path / name).stat().st_size > 0
