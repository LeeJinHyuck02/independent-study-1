"""Physics-informed DeepONet으로 푸는 Merton HJB (모듈 B1 연구 경로).

HJB와 CRRA 분리
---------------
로그부 x의 HJB (:mod:`mfin.engine.merton`)

    V_t + sup_{pi in A} { (r + pi^T m(t)) V_x + 1/2 pi^T Sigma(t) pi (V_xx - V_x) } = 0,
    V(T, x) = e^{(1-gamma) x} / (1-gamma)

에 V = e^{(1-gamma) x} / (1-gamma) * exp((1-gamma) phi(t))를 넣으면
V_t = e^{(1-gamma)x} e^{(1-gamma)phi} phi_t, V_x = e^{(1-gamma)x} e^{(1-gamma)phi},
V_xx - V_x = -gamma e^{(1-gamma)x} e^{(1-gamma)phi}이므로 공통 인수 e^{(1-gamma)(x+phi)} > 0을 나누면

    phi_t + r + sup_{pi in A} H(pi; t) = 0,   phi(T) = 0,   H(pi; t) = pi^T m(t) - gamma/2 pi^T Sigma(t) pi

가 된다. x가 사라지므로 trunk 입력은 t 하나다.

학습 (라벨 없음, 잔차만)
------------------------
- actor:  L_pi = -mean[ H(pi_theta(u, t); t) / (gamma sigma_fwd^2(t) mean(s^2)) ]
  분모는 해밀토니안의 곡률 크기로, 표본마다 오차 ||pi - pi*||^2의 가중치를 비슷하게 맞춘다.
- critic: L_phi = mean[ ((phi_t + r + H(stopgrad(pi_theta); t)) / c)^2 ]
  H를 최적 정책에서 평가하는 꼴이라 phi의 오차는 정책 오차의 2차로만 커진다(포락선 정리).
두 손실은 서로 다른 신경망만 움직인다. 매 단계 새 입력 함수와 시점을 뽑는다(무한 표본).

서비스 경로 (:class:`NeuralMertonSolver`)
-----------------------------------------
엔진의 구간 정책 QP(m_bar, Sigma_bar)는 계수가 m_bar, Sigma_bar로 일정한 HJB의 순간 최적 비중과
같다. 그래서 구간 평균 계수를 상수 함수로 넣고 t = 0에서 평가한다. 입력이 학습 분포 밖이면
엔진 QP로 대체한다.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from mfin.deeponet.function_sampler import (
    SENSORS,
    FunctionBatch,
    FunctionSampler,
    SamplerConfig,
    constant_equivalent,
)
from mfin.deeponet.model import MertonDeepONet, ModelConfig
from mfin.engine.merton import MertonCoeffs, integrated_hamiltonian, solve_mv_qp
from mfin.paths import RESULTS_DIR
from mfin.pinn.core import DTYPE, grad, set_seed

DEFAULT_MODEL_PATH = RESULTS_DIR / "module_b" / "deeponet_model.pt"
_SENSORS_T = torch.as_tensor(SENSORS, dtype=DTYPE)


# ------------------------------------------------------------------------------- 계수와 해밀토니안


def to_torch(batch: FunctionBatch) -> dict[str, torch.Tensor]:
    out = {k: torch.as_tensor(np.asarray(getattr(batch, k)), dtype=DTYPE)
           for k in ("sig", "s", "R", "mu0", "mu_inf", "kappa", "r", "gamma")}
    out["raw"] = torch.as_tensor(batch.branch(), dtype=DTYPE)
    return out


def coefficients(tb: dict[str, torch.Tensor], t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """시점 t (B,)의 m(t) (B, n), sigma_fwd^2(t) (B,), C = diag(s) R diag(s) (B, n, n).

    구간 (t_{k-1}, t_k]는 센서 k의 값이다 (torch.searchsorted의 left = MertonCoeffs.fwd_var_at 규약).
    """
    idx = torch.clamp(torch.searchsorted(_SENSORS_T, t.contiguous(), right=False), max=len(SENSORS) - 1)
    var = tb["sig"].gather(1, idx[:, None])[:, 0] ** 2
    r = tb["r"][:, None]
    m = (tb["mu_inf"] - r) + (tb["mu0"] - tb["mu_inf"]) * torch.exp(-tb["kappa"][:, None] * t[:, None])
    C = tb["s"][:, :, None] * tb["s"][:, None, :] * tb["R"]
    return m, var, C


def hamiltonian(pi: torch.Tensor, m: torch.Tensor, var: torch.Tensor, C: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """H(pi; t) = pi^T m - gamma/2 sigma^2 pi^T C pi  (B,)."""
    quad = torch.einsum("bi,bij,bj->b", pi, C, pi)
    return (pi * m).sum(1) - 0.5 * gamma * var * quad


def losses(model: MertonDeepONet, tb: dict[str, torch.Tensor], t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """actor 손실, critic 손실, 진단값. t: (B,) 시점(년)."""
    raw, gamma = tb["raw"], tb["gamma"]
    m, var, C = coefficients(tb, t)
    pi = model.policy(raw, t[:, None])
    H = hamiltonian(pi, m, var, C, gamma)
    curv = gamma * var * (tb["s"] ** 2).mean(1)
    actor = -(H / curv).mean()

    tt = t[:, None].clone().requires_grad_(True)
    phi = model.phi(raw, tt)
    phi_t = grad(phi, tt)[:, 0]
    H_hat = hamiltonian(pi.detach(), m, var, C, gamma)
    res = (phi_t + tb["r"] + H_hat) / model.cfg.value_scale
    critic = (res**2).mean()
    return actor, critic, {"actor": float(actor.detach()), "critic_rms": float(critic.detach().sqrt())}


# ------------------------------------------------------------------------------- 엔진 기준해


def qp_policies(batch: FunctionBatch, t) -> np.ndarray:
    """엔진(정확한 QP)의 순간 최적 비중 (B, n). t는 스칼라 또는 (B,)."""
    t = np.broadcast_to(np.asarray(t, dtype=float), (len(batch),)).copy()
    out = np.empty((len(batch), batch.n))
    for i in range(len(batch)):
        c = batch.coeffs(i)
        out[i] = solve_mv_qp(c.excess_mu(t[i]), c.cov(t[i]), batch.gamma[i]).pi
    return out


def exact_phi0(batch: FunctionBatch, T: float = 1.0) -> np.ndarray:
    """phi(0) = r T + int_0^T Q*(s) ds (제약 QP 값을 구간별 Gauss–Legendre로 적분)."""
    return np.array([batch.r[i] * T + integrated_hamiltonian(batch.coeffs(i), 0.0, T, batch.gamma[i], constrained=True)
                     for i in range(len(batch))])


def network_policies(model: MertonDeepONet, batch: FunctionBatch, t) -> np.ndarray:
    t = np.broadcast_to(np.asarray(t, dtype=float), (len(batch),)).copy()
    with torch.no_grad():
        pi = model.policy(torch.as_tensor(batch.branch(), dtype=DTYPE), torch.as_tensor(t, dtype=DTYPE)[:, None])
    return pi.numpy()


def utility_loss_bp(batch: FunctionBatch, t, pi_hat: np.ndarray, pi_star: np.ndarray) -> np.ndarray:
    """효용 손실 H(pi*) - H(pi_hat) (연 bp, >= 0). 확실성등가 수익률로 본 비중 오차의 비용이다."""
    t = np.broadcast_to(np.asarray(t, dtype=float), (len(batch),)).copy()
    tb = to_torch(batch)
    m, var, C = coefficients(tb, torch.as_tensor(t, dtype=DTYPE))
    g = tb["gamma"]
    H = lambda p: hamiltonian(torch.as_tensor(p, dtype=DTYPE), m, var, C, g).numpy()  # noqa: E731
    return 1e4 * (H(pi_star) - H(pi_hat))


def network_phi0(model: MertonDeepONet, batch: FunctionBatch) -> np.ndarray:
    with torch.no_grad():
        phi = model.phi(torch.as_tensor(batch.branch(), dtype=DTYPE), torch.zeros(len(batch), 1, dtype=DTYPE))
    return phi.numpy()


# ------------------------------------------------------------------------------- 학습


@dataclass
class TrainSettings:
    steps: int = 20_000
    batch: int = 1024
    lr: float = 1e-3
    lr_final: float = 1e-5
    critic_weight: float = 1.0
    p_t0: float = 0.25  # t = 0 (서비스 경로 시점)에 두는 표본 비율. 나머지는 [0, T] 균등
    lbfgs_iters: int = 0  # Adam 뒤 고정 표본에서의 L-BFGS 미세조정 (해밀토니안의 나쁜 조건수 대응)
    lbfgs_batch: int = 16_384
    val_size: int = 512
    log_every: int = 500
    seed: int = 0
    verbose: bool = True


def sample_times(size: int, T: float, p_t0: float, rng: np.random.Generator) -> np.ndarray:
    t = rng.uniform(0.0, T, size=size)
    t[rng.uniform(size=size) < p_t0] = 0.0
    return t


def train_deeponet(
    sampler: FunctionSampler,
    model_cfg: ModelConfig | None = None,
    settings: TrainSettings | None = None,
) -> tuple[MertonDeepONet, list[dict]]:
    """입력 함수 표본기로 PI-DeepONet을 학습한다. 검증 L1은 고정된 검증 집합에서 엔진 QP와 비교한다."""
    st = settings or TrainSettings()
    cfg = model_cfg or ModelConfig(n=sampler.n)
    set_seed(st.seed)
    rng = np.random.default_rng(st.seed)
    model = MertonDeepONet(cfg)
    model.fit_scaler(sampler.sample(50_000, np.random.default_rng(st.seed + 1)).branch())

    vrng = np.random.default_rng(st.seed + 2)
    val = sampler.sample(st.val_size, vrng)
    val_t = sample_times(st.val_size, cfg.T, st.p_t0, vrng)
    val_qp = qp_policies(val, val_t)

    history: list[dict] = []
    t0 = time.perf_counter()

    def log(phase: str, it: int, parts: dict) -> None:
        pi_hat = network_policies(model, val, val_t)
        l1 = np.abs(pi_hat - val_qp).sum(1)
        ul = utility_loss_bp(val, val_t, pi_hat, val_qp)
        rec = {"phase": phase, "step": it, **parts, "val_l1_mean": float(l1.mean()),
               "val_l1_p95": float(np.quantile(l1, 0.95)), "val_util_loss_bp": float(ul.mean()),
               "seconds": time.perf_counter() - t0}
        history.append(rec)
        if st.verbose:
            print(f"[{phase:5s} {it:6d}] actor={rec['actor']:+.4e} critic_rms={rec['critic_rms']:.3e} "
                  f"val L1 mean={rec['val_l1_mean']:.4f} p95={rec['val_l1_p95']:.4f} "
                  f"utility loss={rec['val_util_loss_bp']:.3f} bp ({rec['seconds']:.0f} s)", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=st.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(st.lr_final / st.lr) ** (1.0 / max(st.steps, 1)))
    parts: dict = {"actor": float("nan"), "critic_rms": float("nan")}
    for it in range(st.steps + 1):
        if it < st.steps:
            batch = sampler.sample(st.batch, rng)
            tb = to_torch(batch)
            t = torch.as_tensor(sample_times(st.batch, cfg.T, st.p_t0, rng), dtype=DTYPE)
            actor, critic, parts = losses(model, tb, t)
            opt.zero_grad(set_to_none=True)
            (actor + st.critic_weight * critic).backward()
            opt.step()
            sched.step()
        if it % st.log_every == 0 or it == st.steps:
            log("adam", it, parts)

    if st.lbfgs_iters > 0:
        # L-BFGS는 결정적 목적함수가 필요하므로 큰 고정 표본에서 한다
        tb = to_torch(sampler.sample(st.lbfgs_batch, rng))
        t = torch.as_tensor(sample_times(st.lbfgs_batch, cfg.T, st.p_t0, rng), dtype=DTYPE)
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=st.lbfgs_iters,
                                  max_eval=int(1.25 * st.lbfgs_iters), history_size=50, tolerance_grad=1e-12,
                                  tolerance_change=1e-16, line_search_fn="strong_wolfe")
        n_eval, last = [0], [parts]

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            actor, critic, p = losses(model, tb, t)
            loss = actor + st.critic_weight * critic
            loss.backward()
            last[0] = p
            if n_eval[0] % st.log_every == 0:
                log("lbfgs", n_eval[0], p)
            n_eval[0] += 1
            return loss

        lbfgs.step(closure)
        log("lbfgs", n_eval[0], last[0])
    model.eval()
    return model, history


def save_model(model: MertonDeepONet, sampler: FunctionSampler, settings: TrainSettings, path=DEFAULT_MODEL_PATH,
               **extra) -> Path:
    """가중치와 함께 분포 밖 판정 경계, 표본기·학습 설정을 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lo, hi = sampler.feature_bounds()
    sc = asdict(sampler.cfg)
    model.save(path, lo=lo, hi=hi, sampler={k: (list(v) if isinstance(v, tuple) else v) for k, v in sc.items()},
               train=asdict(settings), **extra)
    return path


# ------------------------------------------------------------------------------- 서비스 경로


def interval_input(coeffs: MertonCoeffs, gamma: float, horizon: float) -> FunctionBatch:
    """엔진 구간 정책과 같은 계수(m_bar, Sigma_bar)를 상수 함수로 둔 입력 (크기 1).

    센서 투영을 거치지 않고 엔진의 정확한 구간 평균을 쓰므로, 목표값이 엔진의 구간 QP와 정확히 같다.
    """
    var_bar = coeffs.mean_var(0.0, horizon)
    mu_bar = coeffs.mean_excess_mu(0.0, horizon) + coeffs.r
    sig = np.full((1, len(SENSORS)), np.sqrt(var_bar))
    return FunctionBatch(sig, coeffs.s[None], coeffs.R[None], mu_bar[None], mu_bar[None].copy(),
                         np.array([coeffs.kappa]), np.array([coeffs.r]), np.array([float(gamma)]))


class NeuralMertonSolver:
    """학습된 PI-DeepONet으로 구간 정책을 계산한다. 분포 밖 입력은 None을 돌려준다(호출자가 QP로 대체)."""

    def __init__(self, model: MertonDeepONet, lo: np.ndarray, hi: np.ndarray, margin: float = 0.0):
        self.model = model
        span = hi - lo
        self.lo, self.hi = lo - margin * span, hi + margin * span

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH) -> "NeuralMertonSolver":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"no trained DeepONet at {path}; run: python -m mfin.experiments.module_b --deeponet")
        model, meta = MertonDeepONet.load(path)
        return cls(model, np.asarray(meta["lo"]), np.asarray(meta["hi"]))

    def out_of_distribution(self, raw: np.ndarray) -> np.ndarray:
        """branch 입력 (B, d) 중 학습 표본 범위를 벗어난 성분이 있는 행."""
        return np.any((raw < self.lo) | (raw > self.hi), axis=1)

    def interval_policy(self, coeffs: MertonCoeffs, gamma: float, horizon: float) -> np.ndarray | None:
        if coeffs.n != self.model.cfg.n:
            return None
        fb = interval_input(coeffs, gamma, horizon)
        if self.out_of_distribution(fb.branch())[0]:
            return None
        return network_policies(self.model, fb, 0.0)[0]


_CACHED: dict[str, NeuralMertonSolver] = {}


def load_solver(path=DEFAULT_MODEL_PATH) -> NeuralMertonSolver:
    """학습된 모델을 한 번만 읽는다 (추천 엔진의 solver="neural" 경로)."""
    key = str(Path(path).resolve())
    if key not in _CACHED:
        _CACHED[key] = NeuralMertonSolver.load(path)
    return _CACHED[key]


__all__ = [
    "DEFAULT_MODEL_PATH",
    "FunctionBatch",
    "FunctionSampler",
    "NeuralMertonSolver",
    "SamplerConfig",
    "TrainSettings",
    "coefficients",
    "constant_equivalent",
    "exact_phi0",
    "hamiltonian",
    "interval_input",
    "load_solver",
    "losses",
    "network_phi0",
    "network_policies",
    "qp_policies",
    "save_model",
    "train_deeponet",
]
