"""모의운용 사후 비교: 규칙별 시뮬레이션, 비용, 실제 계좌 재구성, 결정 시각 가격 (네트워크 없음)."""

import numpy as np
import pandas as pd
import pytest

from mfin.live import paper_compare as pc

T1 = pd.Timestamp("2026-12-07 10:35:56", tz="America/New_York")
T2 = pd.Timestamp("2026-12-08 10:35:46", tz="America/New_York")
D1, D2 = pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-08")


def _frames(targets, dec_px, close_px, tickers=("A", "B")):
    tg = pd.DataFrame(targets, index=[T1, T2], columns=list(tickers))
    pd_ = pd.DataFrame(dec_px, index=[T1, T2], columns=list(tickers))
    pcl = pd.DataFrame(close_px, index=[D1, D2], columns=list(tickers))
    return tg, pd_, pcl


def test_band_rules_trade_only_when_deviation_exceeds_threshold():
    # 가격 고정, 둘째 날 목표만 1.5%p 이동: 2%p 기준은 그대로, 1%p 기준과 매일 규칙은 거래
    tg, px, cl = _frames([[0.5, 0.3], [0.515, 0.3]], [[100.0, 50.0]] * 2, [[100.0, 50.0]] * 2)
    trades = {th: pc.simulate(tg, px, cl, threshold=th, cost=0.0, nav0=1e6).log["trade"].tolist()
              for th in (0.02, 0.01, 0.0)}
    assert trades == {0.02: [True, False], 0.01: [True, True], 0.0: [True, True]}
    r = pc.simulate(tg, px, cl, threshold=0.0, cost=0.0, nav0=1e6)
    assert r.log["traded_usd"].tolist() == pytest.approx([800_000.0, 15_000.0])
    assert r.nav.tolist() == pytest.approx([1e6, 1e6])  # 가격이 그대로면 비용 0에서 평가액도 그대로


def test_cost_is_charged_on_traded_dollars():
    tg, px, cl = _frames([[0.5, 0.3], [0.515, 0.3]], [[100.0, 50.0]] * 2, [[100.0, 50.0]] * 2)
    c = 5e-4
    r = pc.simulate(tg, px, cl, threshold=0.0, cost=c, nav0=1e6)
    assert r.log["cost_usd"].sum() == pytest.approx(c * r.log["traded_usd"].sum())
    assert r.nav.iloc[-1] == pytest.approx(1e6 - r.log["cost_usd"].sum())


def test_price_drift_alone_can_trigger_the_band():
    # A가 10% 오르면 비중 0.5 -> 0.55/1.05 = 52.4%로 밀려 2%p 기준을 넘는다
    tg, px, cl = _frames([[0.5, 0.0], [0.5, 0.0]], [[100.0, 50.0], [110.0, 50.0]], [[100.0, 50.0], [110.0, 50.0]])
    r = pc.simulate(tg, px, cl, threshold=0.02, cost=0.0, nav0=1e6)
    assert r.log["max_dev"].iloc[1] == pytest.approx(0.55 / 1.05 - 0.5)
    assert r.log["trade"].tolist() == [True, True]
    assert r.nav.iloc[-1] == pytest.approx(1.05e6)


def test_missing_price_is_allowed_only_for_an_unheld_zero_target_asset():
    tg, px, cl = _frames([[0.5, 0.0], [0.5, 0.0]], [[100.0, np.nan]] * 2, [[100.0, np.nan]] * 2)
    assert pc.simulate(tg, px, cl, threshold=0.02, cost=0.0, nav0=1e6).nav.iloc[-1] == pytest.approx(1e6)
    tg.loc[T2, "B"] = 0.1
    with pytest.raises(ValueError, match="missing price"):
        pc.simulate(tg, px, cl, threshold=0.02, cost=0.0, nav0=1e6)


def _logs():
    dec = pd.DataFrame({
        "run_at": [T1.isoformat(), T2.isoformat()], "date": ["2026-12-07", "2026-12-08"], "dry_run": [False, False],
        "equity": [1e6, 1_000_500.0], "cash": [1e6, 400_000.0], "rebalance": [True, False], "threshold": [0.02, 0.02],
        "w_target_A": [0.6, 0.6], "w_target_CASH": [0.4, 0.4],
    })
    orders = pd.DataFrame({
        "date": ["2026-12-07"] * 2, "symbol": ["A", "A"], "side": ["buy", "buy"], "status": ["filled", "filled"],
        "filled_qty": [3000.0, 3000.0], "filled_avg_price": [100.0, 100.0], "slippage_bp": [2.0, -1.0],
    })
    equity = pd.DataFrame({"date": ["2026-12-07"], "cash": [400_000.0]})
    return dec, orders, equity


def test_actual_nav_rebuilds_from_fills_and_logged_cash():
    dec, orders, equity = _logs()
    d = pc.live_decisions(dec)
    close = pd.DataFrame({"A": [101.0, 99.0]}, index=[D1, D2])
    nav = pc.actual_nav(d, orders, equity, close, ["A"])
    assert nav.tolist() == pytest.approx([400_000 + 6000 * 101.0, 400_000 + 6000 * 99.0])


def test_measured_cost_is_dollar_weighted_and_floored_at_zero():
    _, orders, _ = _logs()
    assert pc.measured_cost(orders) == pytest.approx(0.5e-4)  # (2 - 1) / 2 bp
    orders["slippage_bp"] = [-2.0, -1.0]
    assert pc.measured_cost(orders) == 0.0


def test_compare_lists_rules_actual_and_benchmark():
    dec, orders, equity = _logs()
    d = pc.live_decisions(dec)
    px_dec = pd.DataFrame({"A": [100.0, 100.5], "SPY": [700.0, 701.0]}, index=list(dec["run_at"]))
    close = pd.DataFrame({"A": [101.0, 99.0], "SPY": [702.0, 699.0]}, index=[D1, D2])
    res = pc.compare(d, orders, equity, px_dec, close, thresholds=[0.02, 0.0], costs={"0": 0.0, "backtest": 5e-4},
                     benchmark="SPY")
    s = res["summary"]
    assert list(s["rule"]) == ["band 2%p", "band 2%p", "daily", "daily", "actual account", "SPY buy-and-hold"]
    spy = s[s["rule"] == "SPY buy-and-hold"]["final_nav"].iloc[0]
    assert spy == pytest.approx(1e6 * 699.0 / 700.0)
    assert res["nav"].shape == (2, 6)
    # 2%p 규칙, 비용 0: 첫날 60%를 결정 가격 100에 산 포트폴리오
    assert res["nav"]["band 2%p | cost 0"].iloc[-1] == pytest.approx(400_000 + 6000 * 99.0)


def test_price_at_uses_the_open_of_the_bar_containing_t():
    idx = pd.date_range("2026-12-07 10:33", periods=4, freq="1min", tz="America/New_York")
    o = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [10.0, 20.0, np.nan, 40.0]}, index=idx)
    c = o + 0.5
    p = pc.price_at(o, c, pd.Timestamp("2026-12-07 10:35:56", tz="America/New_York"), pd.Timedelta("1min"))
    assert p["A"] == 3.0  # 10:35 봉의 시가
    assert p["B"] == 20.5  # 10:35 봉에 거래가 없어 10:34 봉의 종가
