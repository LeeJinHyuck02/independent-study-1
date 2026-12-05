"""모의운용 브로커 인터페이스와 Alpaca Paper 구현.

운용 로직(paper_trader)은 ``Broker``만 보고, 실제 주문은 ``AlpacaPaperBroker``가 넣는다.
테스트는 ``FakeBroker``로 네트워크 없이 돌린다.

안전장치: ``AlpacaPaperBroker``는 paper 엔드포인트만 쓴다(``paper=True`` 고정, 다른 URL 무시).
키는 환경변수 ALPACA_API_KEY, ALPACA_SECRET_KEY에서 읽고, 없으면 프로젝트 루트의 .env를 본다.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from mfin.paths import ROOT

FINAL_STATUSES = {"filled", "canceled", "expired", "rejected", "done_for_day"}


@dataclass
class AccountState:
    equity: float
    cash: float
    qty: dict[str, float] = field(default_factory=dict)  # 종목 -> 보유 수량
    value: dict[str, float] = field(default_factory=dict)  # 종목 -> 평가액 ($)


@dataclass
class OrderInfo:
    order_id: str
    client_order_id: str
    symbol: str
    side: str  # "buy" | "sell"
    status: str
    qty: float | None = None
    notional: float | None = None
    filled_qty: float = 0.0
    filled_avg_price: float | None = None
    submitted_at: str | None = None
    filled_at: str | None = None


class Broker(Protocol):
    def is_open(self) -> bool: ...
    def account(self) -> AccountState: ...
    def latest_prices(self, symbols: list[str]) -> dict[str, float]: ...
    def submit(self, symbol: str, side: str, *, qty: float | None = None, notional: float | None = None,
               client_order_id: str) -> OrderInfo: ...
    def order(self, order_id: str) -> OrderInfo: ...


def wait_for_fills(broker: Broker, orders: list[OrderInfo], timeout: float = 90.0, poll: float = 2.0,
                   sleep=time.sleep) -> list[OrderInfo]:
    """주문들이 최종 상태가 될 때까지 기다린다. 시간이 넘으면 그때 상태를 돌려준다."""
    pending = {o.order_id: o for o in orders}
    done: dict[str, OrderInfo] = {}
    waited = 0.0
    while pending:
        for oid in list(pending):
            o = broker.order(oid)
            if o.status in FINAL_STATUSES:
                done[oid] = o
                pending.pop(oid)
            else:
                pending[oid] = o
        if not pending or waited >= timeout:
            break
        sleep(poll)
        waited += poll
    done.update(pending)
    return [done[o.order_id] for o in orders]


# ------------------------------------------------------------------------------- Alpaca


def load_env(path: Path = ROOT / ".env") -> None:
    """.env의 KEY=VALUE 줄을 환경변수에 넣는다(이미 있으면 덮지 않는다). 외부 의존성 없이 최소 구현."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _f(x) -> float | None:
    return None if x is None else float(x)


def _s(x) -> str | None:
    return None if x is None else str(x)


class AlpacaPaperBroker:
    """alpaca-py로 Paper 계좌에 주문한다. 시세는 무료 IEX 피드의 최근 체결가."""

    def __init__(self, api_key: str | None = None, secret_key: str | None = None):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        load_env()
        api_key = api_key or os.environ.get("ALPACA_API_KEY")
        secret_key = secret_key or os.environ.get("ALPACA_SECRET_KEY")
        if not api_key or not secret_key:
            raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set (environment or .env)")
        self._trading = TradingClient(api_key, secret_key, paper=True)  # 실계좌 엔드포인트는 쓰지 않는다
        self._data = StockHistoricalDataClient(api_key, secret_key)

    def is_open(self) -> bool:
        return bool(self._trading.get_clock().is_open)

    def account(self) -> AccountState:
        a = self._trading.get_account()
        if a.trading_blocked or a.account_blocked:
            raise RuntimeError(f"Alpaca account is blocked (status {a.status})")
        st = AccountState(float(a.equity), float(a.cash))
        for p in self._trading.get_all_positions():
            st.qty[p.symbol] = float(p.qty)
            st.value[p.symbol] = float(p.market_value)
        return st

    def latest_prices(self, symbols: list[str]) -> dict[str, float]:
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockLatestTradeRequest

        res = self._data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=symbols, feed=DataFeed.IEX))
        return {s: float(res[s].price) for s in symbols if s in res}

    def _info(self, o) -> OrderInfo:
        side = getattr(o.side, "value", o.side)
        status = getattr(o.status, "value", o.status)
        return OrderInfo(str(o.id), str(o.client_order_id), o.symbol, str(side), str(status), _f(o.qty),
                         _f(o.notional), float(o.filled_qty or 0.0), _f(o.filled_avg_price),
                         _s(o.submitted_at), _s(o.filled_at))

    def submit(self, symbol: str, side: str, *, qty: float | None = None, notional: float | None = None,
               client_order_id: str) -> OrderInfo:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        if (qty is None) == (notional is None):
            raise ValueError("give exactly one of qty or notional")
        req = MarketOrderRequest(symbol=symbol, side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                                 qty=qty, notional=notional, time_in_force=TimeInForce.DAY,
                                 client_order_id=client_order_id)
        return self._info(self._trading.submit_order(req))

    def order(self, order_id: str) -> OrderInfo:
        return self._info(self._trading.get_order_by_id(order_id))


# ------------------------------------------------------------------------------- 테스트용


class FakeBroker:
    """즉시 전량 체결되는 가짜 브로커 (가격 고정, 비용 없음)."""

    def __init__(self, prices: dict[str, float], cash: float, qty: dict[str, float] | None = None, open_: bool = True):
        self.prices = dict(prices)
        self.cash = float(cash)
        self.qty = dict(qty or {})
        self.open_ = open_
        self.orders: dict[str, OrderInfo] = {}
        self.client_ids: set[str] = set()

    def is_open(self) -> bool:
        return self.open_

    def account(self) -> AccountState:
        value = {s: q * self.prices[s] for s, q in self.qty.items() if q}
        return AccountState(self.cash + sum(value.values()), self.cash, {s: q for s, q in self.qty.items() if q}, value)

    def latest_prices(self, symbols: list[str]) -> dict[str, float]:
        return {s: self.prices[s] for s in symbols}

    def submit(self, symbol: str, side: str, *, qty: float | None = None, notional: float | None = None,
               client_order_id: str) -> OrderInfo:
        if client_order_id in self.client_ids:
            raise RuntimeError(f"duplicate client_order_id {client_order_id}")
        self.client_ids.add(client_order_id)
        px = self.prices[symbol]
        q = qty if qty is not None else notional / px
        if side == "sell":
            if q > self.qty.get(symbol, 0.0) + 1e-9:
                raise RuntimeError(f"insufficient qty for {symbol}")
            self.qty[symbol] = self.qty.get(symbol, 0.0) - q
            self.cash += q * px
        else:
            if q * px > self.cash + 1e-6:
                raise RuntimeError("insufficient cash")
            self.qty[symbol] = self.qty.get(symbol, 0.0) + q
            self.cash -= q * px
        oid = f"o{len(self.orders) + 1}"
        info = OrderInfo(oid, client_order_id, symbol, side, "filled", qty, notional, q, px)
        self.orders[oid] = info
        return info

    def order(self, order_id: str) -> OrderInfo:
        return self.orders[order_id]
