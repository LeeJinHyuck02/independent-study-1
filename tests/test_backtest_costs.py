"""백테스트 확장: 체결 방식별 충격비용, 주간·임계치 리밸런싱, ablation 시나리오 (합성 데이터)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mfin.backtest.ablation import _key, axis_rows, scenario_overrides
from mfin.backtest.costs import ExecutionCost, ProportionalCost
from mfin.backtest.rolling import BacktestConfig, rebalance_dates, run_backtest, run_strategy
from mfin.backtest.strategies import EqualWeight, RebalanceContext
from mfin.paths import CONFIG_DIR
from mfin.portfolio.execution import ExecutionConfig

from test_backtest import make_cfg, synthetic_data


def _ctx(trade_scale=1.0, nav=1e6):
    data = synthetic_data()
    i = 400
    return RebalanceContext(date=data.prices.index[i], prices=data.prices.iloc[:i], vix_row=data.vix.iloc[i - 1],
                            r=0.02, volume=data.volume.iloc[:i], current_weights=np.zeros(6), nav=nav)


TRADE = np.array([2e5, -1e5, 5e4, 0.0, 1.5e5, -3e4])


# ------------------------------------------------------------------------------- 충격비용


def test_none_mode_equals_proportional_cost():
    ctx = _ctx()
    assert ExecutionCost(5.0, "none")(TRADE, ctx) == pytest.approx(ProportionalCost(5.0)(TRADE, ctx), rel=1e-15)


def test_constant_rate_impact_scales_with_speed_and_size():
    ctx = _ctx()
    twap = ExecutionCost(0.0, "twap").schedule(TRADE, ctx).impact_cost
    imm = ExecutionCost(0.0, "immediate").schedule(TRADE, ctx).impact_cost
    # 선형 일시충격: 일정 속도 비용 = q0^T Lam q0 / T -> 13배 빨리 체결하면 13배
    assert imm == pytest.approx(ExecutionConfig().n_buckets * twap, rel=1e-6)
    # 주문이 10배면 비용은 100배
    assert ExecutionCost(0.0, "twap").schedule(10 * TRADE, ctx).impact_cost == pytest.approx(100 * twap, rel=1e-6)


def test_ac_trades_impact_for_lower_risk_than_twap():
    ctx = _ctx(nav=1e6)
    ac = ExecutionCost(0.0, "ac", gamma=5.0).schedule(TRADE, ctx)
    tw = ExecutionCost(0.0, "twap", gamma=5.0).schedule(TRADE, ctx)
    assert ac.impact_cost >= tw.impact_cost and ac.risk_penalty <= tw.risk_penalty
    # AC는 평균-분산 목적함수(충격 + 위험)의 최적해이므로 TWAP보다 작거나 같다
    assert ac.impact_cost + ac.risk_penalty <= tw.impact_cost + tw.risk_penalty + 1e-9


def test_zero_trade_costs_nothing_and_is_recorded():
    model = ExecutionCost(5.0, "ac")
    assert model(np.zeros(6), _ctx()) == 0.0
    assert model.records[-1]["impact"] == 0.0 and model.records[-1]["traded"] == 0.0


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        ExecutionCost(5.0, "vwap")


def test_backtest_costs_are_proportional_plus_impact():
    data = synthetic_data()
    cfg = make_cfg(strategies=["equal_weight", "proposed"], execution_mode="immediate", initial_nav=1e8)
    res = run_backtest(cfg, data, verbose=False)
    for r in res.values():
        d = r.cost_detail
        assert len(d) == len(r.costs)
        assert r.costs.to_numpy() == pytest.approx((d["proportional"] + d["impact"]).to_numpy(), rel=1e-12)
        assert d["impact"].iloc[0] > 0


# ------------------------------------------------------------------------------- 리밸런싱


def test_weekly_rebalance_dates_are_first_trading_day_of_each_week():
    idx = pd.bdate_range("2021-03-01", "2021-03-31").drop(pd.Timestamp("2021-03-15"))
    d = rebalance_dates(idx, "2021-03-01", "2021-03-31", "weekly")
    assert list(d.strftime("%Y-%m-%d")) == ["2021-03-01", "2021-03-08", "2021-03-16", "2021-03-22", "2021-03-29"]
    with pytest.raises(ValueError):
        rebalance_dates(idx, "2021-03-01", "2021-03-31", "daily")


def test_threshold_band_skips_small_rebalances():
    data = synthetic_data()
    base = make_cfg(rebalance="weekly")
    every = run_strategy(EqualWeight(5), data, base, ProportionalCost(5.0))
    banded = run_strategy(EqualWeight(5), data, dataclasses.replace(base, rebalance_threshold=0.02), ProportionalCost(5.0))
    assert (every.turnover.iloc[1:] > 0).all()
    assert banded.turnover.iloc[0] == pytest.approx(1.0) and (banded.turnover == 0).sum() > 0
    assert banded.turnover.sum() < every.turnover.sum()
    # 거래하지 않은 날에도 기록되는 비중은 실제 보유(표류한) 비중이고 합은 1이다
    assert np.allclose(banded.weights.sum(axis=1), 1.0)
    skipped = banded.turnover[banded.turnover == 0].index
    assert not np.allclose(banded.weights.loc[skipped, banded.weights.columns[:5]].to_numpy(), 0.2)


def test_config_reads_execution_mode_and_threshold():
    cfg = BacktestConfig.from_toml(CONFIG_DIR / "main.toml")
    assert cfg.execution_mode == "ac" and cfg.rebalance_threshold == 0.0 and cfg.rebalance == "monthly"


# ------------------------------------------------------------------------------- ablation


def test_scenarios_are_unique_and_start_from_base():
    base = make_cfg()
    ov = scenario_overrides(base)
    assert ov[0] == {}
    # 기준(1) + γ 2개 + 운용자산 x 체결 방식 12개 중 기준 제외 11개 + 주간 2개
    assert len(ov) == 16
    assert len({_key(dataclasses.replace(base, **o)) for o in ov}) == 16


def test_axis_rows_keeps_one_axis_varied():
    base = make_cfg()
    rows = [dict(gamma=g, initial_nav=1e6, execution_mode="ac", rebalance="monthly", horizon=1 / 12,
                 rebalance_threshold=0.0, strategy="proposed") for g in (2.0, 5.0, 10.0)]
    rows.append(dict(rows[0], gamma=5.0, initial_nav=1e8))
    s = pd.DataFrame(rows)
    assert list(axis_rows(s, base, ("gamma",))["gamma"]) == [2.0, 5.0, 10.0]
    assert list(axis_rows(s, base, ("initial_nav", "execution_mode"))["initial_nav"]) == [1e6, 1e8]
