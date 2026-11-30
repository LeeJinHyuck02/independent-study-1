"""백테스트 거래비용 모형: 비례비용 + 체결 방식별 기대 일시충격비용.

리밸런싱 거래는 t의 종가로 장부에 반영하고, 그 거래를 하루([0, horizon_days]) 안에 나눠 체결할 때의
기대 일시충격비용을 비용으로 더한다. 충격 모형은 다자산 Almgren–Chriss 선형 일시충격이다.

    비용 = bps x sum |거래액|  +  E[ int_0^T nu^T Lam nu dt ]

    Lam_ii = eta sigma_i,d S_i / ADV_i,   Sigma$ = diag(S) Sigma_d diag(S),   phi = gamma / (2 NAV)

집행 중 가격위험(phi 항)은 평균이 0이라 비용에 넣지 않고 기록만 한다. Lam과 Sigma는 전략과
무관하게 t-1까지 ``cov_window``일 표본공분산과 ``adv_window``일 거래량 중앙값으로 정한다
(모든 전략에 같은 비용 모형을 적용하려는 것이다).

체결 방식 (``mode``)
- ``none``: 비례비용만 (1차 백테스트와 같다)
- ``immediate``: 첫 30분 구간 하나(horizon_days / n_buckets) 동안 일정 속도로 전량 체결
- ``twap``: 하루 동안 일정 속도
- ``ac``: Almgren–Chriss 최적 스케줄 (Riccati 닫힌 해)

선형 일시충격에서 일정 속도 체결의 비용은 q0^T Lam q0 / T이므로 immediate는 twap의 n_buckets배다.
ac는 twap보다 충격비용을 조금 더 내고 가격위험을 줄이는 쪽이다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from mfin.backtest.strategies import RebalanceContext
from mfin.portfolio.estimators import simple_returns
from mfin.portfolio.execution import ExecutionConfig, ExecutionSchedule, impact_matrix, plan_execution, twap_schedule

EXECUTION_MODES = ("none", "immediate", "twap", "ac")


class CostModel(Protocol):
    def __call__(self, trade_notional: np.ndarray, ctx: RebalanceContext) -> float: ...


@dataclass
class ProportionalCost:
    """비례비용 bps x sum |거래액|."""

    bps: float

    def __call__(self, trade_notional: np.ndarray, ctx: RebalanceContext) -> float:
        return self.bps * 1e-4 * float(np.abs(trade_notional).sum())


@dataclass
class ExecutionCost:
    """비례비용 + 체결 방식별 기대 일시충격비용. 거래마다 내역을 ``records``에 남긴다."""

    bps: float
    mode: str = "ac"
    gamma: float = 5.0
    exec_cfg: ExecutionConfig = field(default_factory=ExecutionConfig)
    cov_window: int = 63
    adv_window: int = 63
    records: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.mode not in EXECUTION_MODES:
            raise ValueError(f"unknown execution mode {self.mode!r}; choose from {EXECUTION_MODES}")

    def __call__(self, trade_notional: np.ndarray, ctx: RebalanceContext) -> float:
        trade = np.asarray(trade_notional, dtype=float)
        prop = self.bps * 1e-4 * float(np.abs(trade).sum())
        impact = risk = 0.0
        if self.mode != "none" and np.any(trade != 0.0):
            sch = self.schedule(trade, ctx)
            impact, risk = float(sch.impact_cost), float(sch.risk_penalty)
        self.records.append({"date": ctx.date, "traded": float(np.abs(trade).sum()), "nav": ctx.nav,
                             "proportional": prop, "impact": impact, "risk_penalty": risk})
        return prop + impact

    def schedule(self, trade_notional: np.ndarray, ctx: RebalanceContext) -> ExecutionSchedule:
        """거래액(양수 = 매수)을 주문(주, 양수 = 매도)으로 바꿔 체결 스케줄과 비용을 계산한다."""
        if ctx.volume is None:
            raise ValueError("the impact cost model needs trading volume")
        P = ctx.prices.to_numpy(dtype=float)
        S = P[-1]
        R = simple_returns(P[-(self.cov_window + 1):])
        cov_d = np.atleast_2d(np.cov(R, rowvar=False))
        vol = ctx.volume[list(ctx.prices.columns)].to_numpy(dtype=float)[-self.adv_window:]
        adv = np.nanmedian(vol, axis=0)
        Lam = impact_matrix(S, np.sqrt(np.diag(cov_d)), adv, self.exec_cfg.impact_eta)
        Sp = np.outer(S, S) * cov_d
        q0 = -np.asarray(trade_notional, dtype=float) / S
        phi = self.exec_cfg.phi if self.exec_cfg.phi is not None else self.gamma / (2.0 * ctx.nav)
        T, k = self.exec_cfg.horizon_days, self.exec_cfg.n_buckets
        if self.mode == "ac":
            return plan_execution(q0, Lam, Sp, phi, T, k)
        if self.mode == "twap":
            return twap_schedule(q0, Lam, Sp, phi, T, k)
        return twap_schedule(q0, Lam, Sp, phi, T / k, 1)
