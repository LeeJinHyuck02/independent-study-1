"""PI-DeepONet의 입력 함수 u 표본 추출 (모듈 B1 연구).

u = (sigma_fwd(.), s, R, mu0, mu_inf, kappa, r, gamma). 선도변동성은 센서 시점 t_0 < ... < t_9
(:data:`mfin.engine.vol_term.DEFAULT_SENSORS`) 위의 구간상수 함수로 둔다.

    sigma_fwd(t) = sig_k,   t in (t_{k-1}, t_k]  (t_{-1} = 0, 마지막 센서 이후는 sig_9)

이렇게 정하면 branch 입력(센서값)이 함수를 정확히 결정한다. 실제 시장 상태는 VIX 마디의 구간상수
선도분산을 센서 시점에서 읽어 이 형태로 투영한다(:func:`project_to_sensors`). 엔진 기준해도 투영된
계수로 계산하므로 비교는 같은 함수에 대해 이루어진다.

누수 방지: 분포는 2020-12-31까지의 월초 시장 상태(:func:`empirical_states`)로만 정한다.
표본은 두 상태를 섞은 뒤 잡음을 더해 만든다(상관행렬의 볼록결합은 다시 상관행렬이다).

상관 축소: 볼록결합만으로는 관측된 상관보다 낮은 상관을 만들 수 없다. 2021-2025에는 XLK와 다른
섹터의 상관이 2006-2020의 최솟값보다 낮았으므로(XLK-XLE 0.03 대 0.12), 상관행렬을 단위행렬 쪽으로
무작위 축소한다: R <- (1 - e) R + e I, e ~ U(0, shrink_max), 표본의 절반에만 적용한다(나머지 절반이
관측된 높은 상관을 덮어야 원래 상태가 분포 안에 남는다). 이 조정은 2021-2025 상태를 본 뒤에 넣었다
(특정 값을 맞춘 것이 아니라 범위를 일반적으로 넓힌 것이며, 보고서에 밝힌다).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from mfin.engine.merton import MertonCoeffs, _phi1
from mfin.engine.vol_term import DEFAULT_SENSORS

SENSORS = np.asarray(DEFAULT_SENSORS, dtype=float)
KNOTS = np.concatenate([[0.0], SENSORS])  # 센서 구간 마디 [0, t_0, ..., t_9]


@dataclass
class FunctionBatch:
    """입력 함수 B개 (모든 값은 연율, 소수)."""

    sig: np.ndarray  # (B, 10) 센서 구간의 선도변동성
    s: np.ndarray  # (B, n) 변동성 배율
    R: np.ndarray  # (B, n, n) 상관행렬
    mu0: np.ndarray  # (B, n)
    mu_inf: np.ndarray  # (B, n)
    kappa: np.ndarray  # (B,)
    r: np.ndarray  # (B,)
    gamma: np.ndarray  # (B,) (시장 상태만 있을 때는 NaN)

    def __len__(self) -> int:
        return int(self.sig.shape[0])

    @property
    def n(self) -> int:
        return int(self.s.shape[1])

    def take(self, idx) -> "FunctionBatch":
        return FunctionBatch(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    @staticmethod
    def concat(batches: list["FunctionBatch"]) -> "FunctionBatch":
        return FunctionBatch(**{f.name: np.concatenate([getattr(b, f.name) for b in batches])
                                for f in fields(FunctionBatch)})

    def with_gamma(self, gamma) -> "FunctionBatch":
        g = np.broadcast_to(np.asarray(gamma, dtype=float), (len(self),)).copy()
        return FunctionBatch(**{**{f.name: getattr(self, f.name) for f in fields(self)}, "gamma": g})

    def branch(self) -> np.ndarray:
        """branch 입력 (B, 10 + 3n + 1 + n(n-1)/2 + 2). :meth:`MertonCoeffs.branch_vector`와 같은 순서."""
        iu = np.triu_indices(self.n, k=1)
        return np.concatenate([self.sig, self.s, self.mu0, self.mu_inf, self.kappa[:, None],
                               self.R[:, iu[0], iu[1]], self.r[:, None], self.gamma[:, None]], axis=1)

    def coeffs(self, i: int) -> MertonCoeffs:
        """i번째 함수의 엔진 계수 (센서 구간상수 선도분산)."""
        return MertonCoeffs(self.r[i], self.s[i], self.R[i], self.mu0[i], self.mu_inf[i], self.kappa[i],
                            KNOTS, self.sig[i] ** 2)


def branch_dim(n: int) -> int:
    return len(SENSORS) + 3 * n + 1 + n * (n - 1) // 2 + 2


def project_to_sensors(coeffs: MertonCoeffs, gamma: float = np.nan) -> FunctionBatch:
    """엔진 계수 하나를 센서 구간상수 표현(크기 1인 배치)으로 바꾼다."""
    sig = np.sqrt(np.asarray(coeffs.fwd_var_at(SENSORS), dtype=float))
    return FunctionBatch(sig[None], coeffs.s[None], coeffs.R[None], coeffs.mu0[None], coeffs.mu_inf[None],
                         np.array([coeffs.kappa]), np.array([coeffs.r]), np.array([float(gamma)]))


def mean_var_sensors(sig: np.ndarray, horizon: float) -> np.ndarray:
    """센서 구간상수 선도분산의 [0, horizon] 평균 (B,). 총분산은 마디 사이에서 선형이다."""
    cum = np.concatenate([np.zeros((sig.shape[0], 1)), np.cumsum(sig**2 * np.diff(KNOTS), axis=1)], axis=1)
    if horizon <= KNOTS[-1]:
        w = np.array([np.interp(horizon, KNOTS, c) for c in cum])
    else:
        w = cum[:, -1] + sig[:, -1] ** 2 * (horizon - KNOTS[-1])
    return w / horizon


def constant_equivalent(batch: FunctionBatch, horizon: float) -> FunctionBatch:
    """구간 [0, horizon]의 평균 계수를 상수 함수로 둔 입력.

    상수 계수 HJB의 순간 최적 비중은 QP(m_bar, Sigma_bar)이고, 이는 그 구간 동안 비중을 고정할 때의
    정확한 최적(구간 정책, :func:`mfin.engine.merton.period_inputs`)과 같다. 서비스 경로는 이 입력을
    t = 0에서 평가해 엔진의 구간 정책과 같은 양을 근사한다.
    """
    var_bar = mean_var_sensors(batch.sig, horizon)
    m_bar = (batch.mu_inf - batch.r[:, None]) + (batch.mu0 - batch.mu_inf) * _phi1(batch.kappa * horizon)[:, None]
    mu_bar = m_bar + batch.r[:, None]
    sig = np.repeat(np.sqrt(var_bar)[:, None], len(SENSORS), axis=1)
    return FunctionBatch(sig, batch.s.copy(), batch.R.copy(), mu_bar, mu_bar.copy(), batch.kappa.copy(),
                         batch.r.copy(), batch.gamma.copy())


# ------------------------------------------------------------------------------- 실제 시장 상태


def market_states(data, cfg, start: str, end: str) -> tuple[list[MertonCoeffs], pd.DataFrame]:
    """[start, end]의 월초마다 백테스트와 같은 방법으로 추정한 시장 상태(엔진 계수 그대로).

    ``data``는 :class:`mfin.backtest.rolling.BacktestData`, ``cfg``는 ``BacktestConfig``다. 한 날짜에
    두 상태를 만든다: VIX 기간구조 선도변동성(proposed와 같음)과 벤치마크 EWMA 일정 변동성(merton_hist).
    결정에는 t-1까지의 데이터만 쓴다.
    """
    from mfin.backtest.rolling import rebalance_dates
    from mfin.portfolio.estimators import estimate_state, vix_knots

    prices = data.prices
    need = max(cfg.window, cfg.est_cfg.mom_lookback) + 1
    coeffs, rows = [], []
    for d in rebalance_dates(prices.index, start, end):
        i = prices.index.get_loc(d)
        if i < need:
            continue
        r = float(data.rf.iloc[i - 1]) if np.isfinite(data.rf.iloc[i - 1]) else 0.0
        variants = [("ewma", None)]
        try:
            variants.insert(0, ("vix", vix_knots(data.vix.iloc[i - 1])))
        except (ValueError, KeyError):
            pass
        for source, knots in variants:
            coeffs.append(estimate_state(prices.iloc[:i], cfg.benchmark, r, knots, cfg.est_cfg).coeffs)
            rows.append({"date": d, "source": source, "r": r})
    return coeffs, pd.DataFrame(rows)


def empirical_states(data, cfg, start: str = "2006-01-01", end: str = "2020-12-31") -> tuple[FunctionBatch, pd.DataFrame]:
    """:func:`market_states`를 센서 표현으로 모은다 (기본 기간이 학습 분포를 정하는 2020년 이전)."""
    coeffs, info = market_states(data, cfg, start, end)
    return FunctionBatch.concat([project_to_sensors(c) for c in coeffs]), info


# ------------------------------------------------------------------------------- 표본기


@dataclass
class SamplerConfig:
    sig_scale_sd: float = 0.25  # 선도변동성 곡선 전체에 곱하는 로그정규 배율의 표준편차
    sig_jitter_sd: float = 0.05  # 센서별 로그 잡음
    s_sd: float = 0.10  # 변동성 배율의 로그 잡음
    corr_shrink_max: float = 0.5  # 상관행렬을 단위행렬 쪽으로 축소하는 비율의 상한 (균등)
    corr_shrink_prob: float = 0.5  # 축소를 적용하는 표본 비율 (나머지는 관측 범위의 높은 상관을 그대로 덮는다)
    mu_sd: float = 0.015  # 기대수익의 가법 잡음 (연)
    r_sd: float = 0.003  # 금리의 가법 잡음 (연, 0 미만은 0)
    kappa_range: tuple[float, float] = (0.5, 4.0)  # 로그균등 (반감기 0.17-1.4년)
    gamma_range: tuple[float, float] = (1.5, 12.0)  # 로그균등
    p_const: float = 0.25  # 구간 평균 상수 함수(서비스 경로 입력 형태)의 비율
    const_horizons: tuple[float, ...] = (1 / 52, 1 / 12)


class FunctionSampler:
    """경험 상태 두 개의 볼록결합 + 잡음으로 입력 함수를 뽑는다."""

    def __init__(self, empirical: FunctionBatch, cfg: SamplerConfig | None = None):
        self.emp = empirical
        self.cfg = cfg or SamplerConfig()

    @property
    def n(self) -> int:
        return self.emp.n

    def sample(self, size: int, rng: np.random.Generator) -> FunctionBatch:
        c, e = self.cfg, self.emp
        i = rng.integers(len(e), size=size)
        j = rng.integers(len(e), size=size)
        a = rng.uniform(size=size)
        a1, a2, a3 = a[:, None], a[:, None, None], a

        def mix(x, w):
            return w * x[i] + (1 - w) * x[j]

        n = e.n
        sig = np.exp(mix(np.log(e.sig), a1) + c.sig_scale_sd * rng.normal(size=(size, 1))
                     + c.sig_jitter_sd * rng.normal(size=(size, len(SENSORS))))
        s = np.exp(mix(np.log(e.s), a1) + c.s_sd * rng.normal(size=(size, n)))
        shrink = rng.uniform(0.0, c.corr_shrink_max, size=size) * (rng.uniform(size=size) < c.corr_shrink_prob)
        R = (1.0 - shrink[:, None, None]) * mix(e.R, a2) + shrink[:, None, None] * np.eye(n)
        mu0 = mix(e.mu0, a1) + c.mu_sd * rng.normal(size=(size, n))
        mu_inf = mix(e.mu_inf, a1) + c.mu_sd * rng.normal(size=(size, n))
        r = np.maximum(mix(e.r, a3) + c.r_sd * rng.normal(size=size), 0.0)
        lo, hi = np.log(c.kappa_range)
        kappa = np.exp(rng.uniform(lo, hi, size=size))
        lo, hi = np.log(c.gamma_range)
        gamma = np.exp(rng.uniform(lo, hi, size=size))
        out = FunctionBatch(sig, s, R, mu0, mu_inf, kappa, r, gamma)

        k = rng.uniform(size=size) < c.p_const
        if k.any():
            horizons = rng.choice(np.asarray(c.const_horizons, dtype=float), size=int(k.sum()))
            idx = np.flatnonzero(k)
            for h in np.unique(horizons):
                sel = idx[horizons == h]
                const = constant_equivalent(out.take(sel), float(h))
                for f in fields(FunctionBatch):
                    getattr(out, f.name)[sel] = getattr(const, f.name)
        return out

    def feature_bounds(self, size: int = 200_000, seed: int = 12345) -> tuple[np.ndarray, np.ndarray]:
        """branch 입력의 원 단위 최솟값·최댓값 (추론 시 분포 밖 판정에 쓴다). γ는 표본 범위 그대로."""
        b = self.sample(size, np.random.default_rng(seed)).branch()
        lo, hi = b.min(axis=0), b.max(axis=0)
        lo[-1], hi[-1] = self.cfg.gamma_range
        return lo, hi
