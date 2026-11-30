"""Merton HJB용 DeepONet (Lu et al. 2021).

출력 k개짜리 DeepONet:  G_k(u)(t) = (1/sqrt(p)) sum_j b_kj(u) tau_j(t) + c_k.
branch는 입력 함수의 센서 표현 u(:meth:`FunctionBatch.branch`), trunk는 시점 t 하나다.

CRRA 동차성으로 로그부 x 의존성을 해석적으로 분리한다 (:mod:`mfin.deeponet.merton_hjb` 참고).

    V(t, x; u) = e^{(1-gamma) x} / (1-gamma) * exp((1-gamma) phi(t; u))

- 정책망: n+1개 logit -> softmax. 마지막 원소가 현금이라 제약 {pi >= 0, 1^T pi <= 1}이 자동으로 성립한다.
- 가치망: phi(t; u) = (T - t) (r + c N(t; u)). 종단조건 phi(T) = 0이 정확히 성립하고, c는 해밀토니안의
  전형적 크기(연 0.05)로 출력 스케일을 맞춘다.
두 헤드는 서로 다른 DeepONet으로 둔다(actor 손실과 critic 손실의 기울기가 몸통을 두고 다투지 않게).

branch 인코더 (``derived_features``)
------------------------------------
섹터 간 상관이 높아 C = diag(s) R diag(s)의 조건수가 나쁘고, 최적 비중이 기대수익에 매우 민감하다
(무제약 해 pi_u = (gamma Sigma)^{-1} m). 신경망이 C^{-1}을 스스로 근사하지 않도록 u에서 닫힌 형태로
계산되는 특성을 branch 입력에 더한다.

    p_inf = C^{-1}(mu_inf - r) / gamma,  p_0 = C^{-1}(mu0 - mu_inf) / gamma,  1 / sig_k^2

그러면 무제약 해가 pi_u(t) = (p_inf + p_0 e^{-kappa t}) / sigma_fwd^2(t)로 branch 특성과 t의 간단한 함수의
곱이 되고, 신경망은 제약(pi >= 0, 1^T pi <= 1)의 효과를 주로 배운다. 입력 함수 u 자체는 그대로이므로
연산자 학습이라는 성격은 바뀌지 않는다(인코더만 고정된 비선형 변환이다).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from mfin.deeponet.function_sampler import SENSORS, branch_dim
from mfin.pinn.core import DTYPE, MLP


@dataclass
class ModelConfig:
    n: int = 5
    T: float = 1.0  # HJB 기간 (년). 센서가 [0, 1]을 덮는다
    value_scale: float = 0.05
    latent: int = 64
    branch_width: int = 128
    branch_depth: int = 4
    trunk_width: int = 64
    trunk_depth: int = 3
    derived_features: bool = True  # branch 인코더에 p_inf, p_0, 1/sig^2를 더한다


class DeepONet(nn.Module):
    def __init__(self, branch_in: int, n_out: int, latent: int, branch_width: int, branch_depth: int,
                 trunk_width: int, trunk_depth: int):
        super().__init__()
        self.n_out, self.latent = n_out, latent
        self.branch = MLP(branch_in, n_out * latent, branch_width, branch_depth)
        self.trunk = MLP(1, latent, trunk_width, trunk_depth)
        self.bias = nn.Parameter(torch.zeros(n_out, dtype=DTYPE))

    def forward(self, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """b: (B, d) 정규화된 branch 입력, t: (B, 1) [-1, 1]로 옮긴 시점 -> (B, n_out)."""
        B = self.branch(b).view(-1, self.n_out, self.latent)
        tau = torch.tanh(self.trunk(t))
        return torch.einsum("bkp,bp->bk", B, tau) / np.sqrt(self.latent) + self.bias


def log_feature_mask(n: int) -> np.ndarray:
    """로그를 취해 정규화할 branch 성분: 선도변동성, 변동성 배율, kappa, gamma (모두 양수, 배율형)."""
    k = len(SENSORS)
    mask = np.zeros(branch_dim(n), dtype=bool)
    mask[:k + n] = True  # sig, s
    mask[k + 3 * n] = True  # kappa
    mask[-1] = True  # gamma
    return mask


class MertonDeepONet(nn.Module):
    """정책 헤드와 가치 헤드를 가진 PI-DeepONet. 입력은 원 단위 branch 벡터와 시점 t(년)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = branch_dim(cfg.n)
        k = len(SENSORS)
        d_feat = d + (2 * cfg.n + k if cfg.derived_features else 0)
        self.register_buffer("log_mask", torch.as_tensor(log_feature_mask(cfg.n)))
        self.register_buffer("mean", torch.zeros(d_feat, dtype=DTYPE))
        self.register_buffer("std", torch.ones(d_feat, dtype=DTYPE))
        net = dict(latent=cfg.latent, branch_width=cfg.branch_width, branch_depth=cfg.branch_depth,
                   trunk_width=cfg.trunk_width, trunk_depth=cfg.trunk_depth)
        self.policy_net = DeepONet(d_feat, cfg.n + 1, **net)
        self.value_net = DeepONet(d_feat, 1, **net)
        self.r_index = d - 2  # branch 끝의 [r, gamma]
        iu = np.triu_indices(cfg.n, k=1)
        self.register_buffer("iu0", torch.as_tensor(iu[0]))
        self.register_buffer("iu1", torch.as_tensor(iu[1]))

    # 입력 ------------------------------------------------------------------------------------
    def _derived(self, raw: torch.Tensor) -> torch.Tensor:
        """닫힌 형태 특성 [p_inf, p_0, 1/sig^2] (B, 2n + 10)."""
        n, k = self.cfg.n, len(SENSORS)
        sig, s = raw[:, :k], raw[:, k:k + n]
        mu0, mu_inf = raw[:, k + n:k + 2 * n], raw[:, k + 2 * n:k + 3 * n]
        tri = raw[:, k + 3 * n + 1:self.r_index]
        r, gamma = raw[:, self.r_index], raw[:, -1]
        R = torch.eye(n, dtype=raw.dtype).repeat(raw.shape[0], 1, 1)
        R[:, self.iu0, self.iu1] = tri
        R[:, self.iu1, self.iu0] = tri
        C = s[:, :, None] * s[:, None, :] * R
        rhs = torch.stack([mu_inf - r[:, None], mu0 - mu_inf], dim=2)  # (B, n, 2)
        sol = torch.cholesky_solve(rhs, torch.linalg.cholesky(C)) / gamma[:, None, None]
        return torch.cat([sol[:, :, 0], sol[:, :, 1], sig ** -2], dim=1)

    def _transform(self, raw: torch.Tensor) -> torch.Tensor:
        z = torch.where(self.log_mask, torch.log(torch.clamp(raw, min=1e-300)), raw)
        return torch.cat([z, self._derived(raw)], dim=1) if self.cfg.derived_features else z

    def fit_scaler(self, raw: np.ndarray) -> None:
        """branch 입력 표본으로 정규화 평균·표준편차를 정한다 (학습 전에 한 번)."""
        z = self._transform(torch.as_tensor(raw, dtype=DTYPE))
        self.mean.copy_(z.mean(0))
        self.std.copy_(torch.clamp(z.std(0), min=1e-8))

    def features(self, raw: torch.Tensor) -> torch.Tensor:
        return (self._transform(raw) - self.mean) / self.std

    def _t_in(self, t: torch.Tensor) -> torch.Tensor:
        return 2.0 * t / self.cfg.T - 1.0

    # 출력 ------------------------------------------------------------------------------------
    def policy_full(self, raw: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(B, n+1) 비중 (마지막 = 현금)."""
        return torch.softmax(self.policy_net(self.features(raw), self._t_in(t)), dim=1)

    def policy(self, raw: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(B, n) 위험자산 비중."""
        return self.policy_full(raw, t)[:, : self.cfg.n]

    def phi(self, raw: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(B,) phi(t; u) = (T - t)(r + c N). V = U(e^x) exp((1-gamma) phi)."""
        N = self.value_net(self.features(raw), self._t_in(t))[:, 0]
        r = raw[:, self.r_index]
        return (self.cfg.T - t[:, 0]) * (r + self.cfg.value_scale * N)

    # 저장 ------------------------------------------------------------------------------------
    def save(self, path, **meta) -> None:
        """torch.load(weights_only=True)로 읽을 수 있게 텐서와 기본 자료형만 저장한다."""
        clean = {k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v) for k, v in meta.items()}
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict(), "meta": clean}, path)

    @classmethod
    def load(cls, path) -> tuple["MertonDeepONet", dict]:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(ModelConfig(**blob["config"]))
        model.load_state_dict(blob["state_dict"])
        model.eval()
        return model, blob["meta"]
