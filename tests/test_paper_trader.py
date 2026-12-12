"""모의운용 로직: 가짜 브로커로 주문 계획·분할·임계치·중복 실행 방지·기록을 검사한다 (네트워크 없음)."""

import pandas as pd
import pytest

from mfin.live import paper_trader as pt
from mfin.live.alpaca_client import FakeBroker, OrderInfo, wait_for_fills

TICKERS = ["XLK", "XLF", "XLE"]
PRICES = {"XLK": 250.0, "XLF": 50.0, "XLE": 90.0}
NOW = pd.Timestamp("2026-12-07 10:35", tz="America/New_York")


def _cfg(**kw):
    base = dict(tickers=TICKERS, threshold=0.02, n_slices=3, interval=0.0)
    base.update(kw)
    return pt.PaperConfig(**base)


def _target(w):
    s = pd.Series(dict(zip(TICKERS, w)))
    s[pt.CASH] = 1.0 - s.sum()
    return lambda cfg: (s, {"vol_source": "chain", "solver": "analytic", "state_asof": "2026-12-04",
                            "latency_state_s": 1.0, "latency_solve_s": 0.001})


def _run(broker, log_dir, w, **kw):
    return pt.run(broker, _cfg(), log_dir, now=kw.pop("now", NOW), target_fn=_target(w), sleep=lambda s: None, **kw)


def test_first_day_buys_target_weights_from_cash(tmp_path):
    b = FakeBroker(PRICES, cash=100_000.0)
    assert _run(b, tmp_path, [0.2, 0.1, 0.05]) == "rebalanced"
    acct = b.account()
    for t, w in zip(TICKERS, [0.2, 0.1, 0.05]):
        assert acct.value[t] / acct.equity == pytest.approx(w, abs=2e-4)
    orders = pd.read_csv(tmp_path / "orders.csv")
    assert len(orders) == 9 and set(orders["slice"]) == {0, 1, 2} and (orders["status"] == "filled").all()
    assert orders["slippage_bp"].abs().max() == pytest.approx(0.0)
    d = pd.read_csv(tmp_path / "decisions.csv")
    assert d["rebalance"].iloc[0] and d["w_target_XLK"].iloc[0] == 0.2 and d["w_current_CASH"].iloc[0] == 1.0
    assert (tmp_path / "equity.csv").is_file()


def test_hold_inside_threshold_and_sell_to_zero_outside(tmp_path):
    b = FakeBroker(PRICES, cash=70_000.0, qty={"XLK": 80.0, "XLF": 200.0, "XLE": 0.0})  # 20%, 10%, 0% of 100k
    assert _run(b, tmp_path / "a", [0.21, 0.09, 0.0]) == "hold"
    assert not b.orders
    # XLF 목표 0: 전량 매도, XLE는 새로 매수
    assert _run(b, tmp_path / "b", [0.2, 0.0, 0.1]) == "rebalanced"
    assert b.qty["XLF"] == pytest.approx(0.0, abs=1e-9)
    assert b.account().value["XLE"] / b.account().equity == pytest.approx(0.1, abs=2e-4)
    sides = pd.read_csv(tmp_path / "b" / "orders.csv").groupby("slice")["side"].apply(list)
    assert all(s.index("sell") < s.index("buy") for s in sides)  # 조각마다 매도가 먼저


def test_closed_market_and_duplicate_run_do_nothing(tmp_path):
    assert _run(FakeBroker(PRICES, 1e5, open_=False), tmp_path, [0.2, 0.1, 0.05]) == "closed"
    assert not (tmp_path / "decisions.csv").exists()
    b = FakeBroker(PRICES, 1e5)
    assert _run(b, tmp_path, [0.2, 0.1, 0.05]) == "rebalanced"
    n = len(b.orders)
    assert _run(b, tmp_path, [0.3, 0.1, 0.05], now=NOW + pd.Timedelta(hours=1)) == "already-ran"
    assert len(b.orders) == n
    assert _run(b, tmp_path, [0.3, 0.1, 0.05], now=NOW + pd.Timedelta(hours=1), force=True) == "rebalanced"


def test_dry_run_logs_plan_without_orders_and_does_not_block_real_run(tmp_path):
    b = FakeBroker(PRICES, 1e5)
    assert _run(b, tmp_path, [0.2, 0.1, 0.05], dry_run=True) == "dry-run"
    assert not b.orders
    o = pd.read_csv(tmp_path / "orders.csv")
    assert (o["status"] == "dry-run").all() and len(o) == 3
    assert _run(b, tmp_path, [0.2, 0.1, 0.05]) == "rebalanced"


def test_slices_sum_to_the_order():
    q = {"symbol": "X", "side": "sell", "qty": 10.000001, "notional": None}
    a = {"symbol": "X", "side": "buy", "qty": None, "notional": 1000.01}
    assert sum(pt.slice_order(q, k, 3)["qty"] for k in range(3)) == pytest.approx(10.000001, abs=1e-9)
    assert sum(pt.slice_order(a, k, 3)["notional"] for k in range(3)) == pytest.approx(1000.01, abs=1e-9)


@pytest.mark.parametrize("held", [156.335537656, 52.111846656, 17.370615656, 1.000000999, 0.000002])
def test_full_exit_slices_never_exceed_holdings(held):
    """보유 수량이 9자리일 때 전량 매도 조각의 합이 보유량을 넘으면 마지막 조각이 거부된다.

    2026-12-09~11 모의운용에서 XLF 마지막 조각이 "insufficient qty"로 세 번 거부된 경우의 수치다.
    """
    order = {"symbol": "XLF", "side": "sell", "qty": held, "notional": None}
    parts = [pt.slice_order(order, k, 3)["qty"] for k in range(3)]
    sold = 0.0
    for p in parts:
        assert p >= 0 and p == round(p, 6)  # 소수 6자리 이하
        sold += p
        assert sold <= held + 1e-12  # 어느 시점에도 보유량을 넘지 않는다
    assert held - sold < 1e-6  # 남는 것은 1e-6주 미만


def test_buys_are_scaled_to_available_cash(tmp_path):
    # 목표 합 100%: 현금 여유분 때문에 매수 금액이 줄어도 현금이 음수가 되지 않는다
    b = FakeBroker(PRICES, 1e5)
    assert _run(b, tmp_path, [0.5, 0.3, 0.2]) == "rebalanced"
    assert b.cash >= 0 and b.account().value["XLK"] / 1e5 > 0.49


class _SlowBroker(FakeBroker):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.polls = 0

    def order(self, order_id):
        self.polls += 1
        o = self.orders[order_id]
        return o if self.polls > 2 else OrderInfo(o.order_id, o.client_order_id, o.symbol, o.side, "new")


def test_wait_for_fills_polls_until_final():
    b = _SlowBroker(PRICES, 1e5)
    o = b.submit("XLK", "buy", notional=1000.0, client_order_id="c1")
    out = wait_for_fills(b, [o], sleep=lambda s: None)
    assert out[0].status == "filled" and b.polls == 3


def test_dry_run_still_computes_when_market_is_closed(tmp_path):
    b = FakeBroker(PRICES, 1e5, open_=False)
    assert _run(b, tmp_path, [0.2, 0.1, 0.05], dry_run=True) == "dry-run"
    assert not b.orders and len(pd.read_csv(tmp_path / "orders.csv")) == 3
