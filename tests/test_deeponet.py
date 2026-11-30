"""PI-DeepONet (모듈 B1 연구): 입력 표현, 계수·해밀토니안의 엔진 일치, 짧은 학습, 저장·추론 경로."""

import numpy as np
import pytest
import torch

from mfin.deeponet import (
    DEFAULT_MODEL_PATH,
    FunctionBatch,
    FunctionSampler,
    MertonDeepONet,
    ModelConfig,
    NeuralMertonSolver,
    TrainSettings,
    constant_equivalent,
    interval_input,
    network_policies,
    project_to_sensors,
    qp_policies,
    save_model,
    train_deeponet,
)
from mfin.deeponet.function_sampler import SENSORS, branch_dim
from mfin.deeponet.merton_hjb import coefficients, hamiltonian, to_torch, utility_loss_bp
from mfin.engine.merton import MertonCoeffs, period_inputs
from mfin.pinn.core import DTYPE

N = 3


def coeffs_example(seed=0, n=N, vix_knots=True) -> MertonCoeffs:
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, 1))
    cov = 0.6 * F @ F.T + np.diag(rng.uniform(0.3, 0.6, n))
    d = np.sqrt(np.diag(cov))
    R = cov / np.outer(d, d)
    s = rng.uniform(0.8, 1.4, n)
    mu_inf = 0.03 + 0.05 * rng.uniform(size=n)
    mu0 = mu_inf + 0.03 * rng.normal(size=n)
    if vix_knots:
        return MertonCoeffs.from_vol_term(0.03, s, R, mu0, mu_inf, np.log(2) / 0.5,
                                          [9 / 365, 30 / 365, 0.25, 0.5], [0.15, 0.17, 0.19, 0.2])
    return MertonCoeffs.flat(0.03, s, R, mu0, mu_inf, np.log(2) / 0.5, 0.18)


def empirical_example(k=12) -> FunctionBatch:
    return FunctionBatch.concat([project_to_sensors(coeffs_example(i, vix_knots=i % 2 == 0)) for i in range(k)])


# ------------------------------------------------------------------------------- 입력 표현


def test_branch_vector_matches_engine_and_projection_keeps_sensor_values():
    c = coeffs_example(1)
    fb = project_to_sensors(c, gamma=4.0)
    assert fb.branch().shape == (1, branch_dim(N))
    assert np.allclose(fb.branch()[0], c.branch_vector(4.0))
    # 센서 구간상수 계수는 센서 시점에서 원래 계수와 같은 선도분산을 준다
    assert np.allclose(fb.coeffs(0).fwd_var_at(SENSORS), c.fwd_var_at(SENSORS))


def test_torch_coefficients_match_engine():
    sp = FunctionSampler(empirical_example())
    b = sp.sample(40, np.random.default_rng(0))
    t = np.r_[0.0, SENSORS, np.random.default_rng(1).uniform(0, 1, 40 - 1 - len(SENSORS))]
    m, var, C = coefficients(to_torch(b), torch.as_tensor(t, dtype=DTYPE))
    for i in range(len(b)):
        c = b.coeffs(i)
        assert np.allclose(m[i].numpy(), c.excess_mu(t[i]), atol=1e-14)
        assert np.allclose(var[i].item() * C[i].numpy(), c.cov(t[i]), atol=1e-14)


def test_sampler_outputs_valid_functions():
    b = FunctionSampler(empirical_example()).sample(500, np.random.default_rng(3))
    assert np.all(b.sig > 0) and np.all(b.s > 0) and np.all(b.r >= 0)
    assert np.allclose(np.diagonal(b.R, axis1=1, axis2=2), 1.0)
    assert np.all(np.linalg.eigvalsh(b.R) > 0)
    assert np.all((b.gamma >= 1.5) & (b.gamma <= 12.0))


def test_constant_inputs_reproduce_the_interval_policy_inputs():
    c = coeffs_example(2)
    for h in (1 / 52, 1 / 12):
        m_bar, S_bar = period_inputs(c, 0.0, h)
        # 서비스 경로: 엔진의 정확한 구간 평균을 상수 함수로
        fb = interval_input(c, 5.0, h)
        m, var, C = coefficients(to_torch(fb), torch.zeros(1, dtype=DTYPE))
        assert np.allclose(m[0].numpy(), m_bar, atol=1e-14) and np.allclose(var[0].item() * C[0].numpy(), S_bar)
        # 표본기 경로: 센서 투영 계수의 구간 평균 (센서 계수의 period_inputs와 같다)
        p = project_to_sensors(c, 5.0)
        m2, S2 = period_inputs(p.coeffs(0), 0.0, h)
        ce = constant_equivalent(p, h)
        m3, var3, C3 = coefficients(to_torch(ce), torch.as_tensor([0.37], dtype=DTYPE))  # 상수라 t와 무관
        assert np.allclose(m3[0].numpy(), m2, atol=1e-14) and np.allclose(var3[0].item() * C3[0].numpy(), S2)


def test_hamiltonian_is_maximized_by_the_engine_qp():
    b = FunctionSampler(empirical_example()).sample(30, np.random.default_rng(4))
    t = np.random.default_rng(5).uniform(0, 1, 30)
    pi_star = qp_policies(b, t)
    rng = np.random.default_rng(6)
    for _ in range(5):
        w = rng.dirichlet(np.ones(N + 1), size=30)[:, :N]
        assert np.all(utility_loss_bp(b, t, w, pi_star) >= -1e-9)
    assert np.allclose(utility_loss_bp(b, t, pi_star, pi_star), 0.0)


# ------------------------------------------------------------------------------- 신경망


def small_model_cfg():
    return ModelConfig(n=N, latent=16, branch_width=32, branch_depth=2, trunk_width=16, trunk_depth=2)


def test_derived_branch_features_reproduce_the_unconstrained_merton_solution():
    from mfin.engine.merton import merton_unconstrained

    b = FunctionSampler(empirical_example()).sample(25, np.random.default_rng(8))
    f = MertonDeepONet(small_model_cfg())._derived(torch.as_tensor(b.branch(), dtype=DTYPE)).numpy()
    assert f.shape == (25, 2 * N + len(SENSORS))
    for i, t in enumerate(np.linspace(0.0, 1.0, 25)):
        c = b.coeffs(i)
        pu = merton_unconstrained(c.excess_mu(t), c.cov(t), b.gamma[i])
        est = (f[i, :N] + f[i, N:2 * N] * np.exp(-c.kappa * t)) / c.fwd_var_at(t)
        assert np.allclose(est, pu, rtol=1e-10, atol=1e-12)
        assert np.allclose(f[i, 2 * N:], b.sig[i] ** -2)


def test_network_outputs_are_feasible_and_terminal_condition_holds():
    sp = FunctionSampler(empirical_example())
    model = MertonDeepONet(small_model_cfg())
    b = sp.sample(64, np.random.default_rng(7))
    model.fit_scaler(b.branch())
    raw = torch.as_tensor(b.branch(), dtype=DTYPE)
    pi = model.policy(raw, torch.rand(64, 1, dtype=DTYPE))
    assert torch.all(pi > 0) and torch.all(pi.sum(1) < 1)
    phi_T = model.phi(raw, torch.full((64, 1), model.cfg.T, dtype=DTYPE))
    assert torch.all(phi_T == 0)


def test_short_training_learns_the_qp_policy():
    sp = FunctionSampler(empirical_example())
    settings = TrainSettings(steps=600, batch=256, lr=3e-3, lr_final=3e-4, val_size=128, log_every=600, verbose=False)
    model, hist = train_deeponet(sp, small_model_cfg(), settings)
    first, last = hist[0], hist[-1]
    assert last["val_l1_mean"] < 0.5 * first["val_l1_mean"]
    assert last["val_util_loss_bp"] < 0.2 * first["val_util_loss_bp"]


def test_save_load_and_out_of_distribution_fallback(tmp_path):
    sp = FunctionSampler(empirical_example())
    settings = TrainSettings(steps=50, batch=128, val_size=32, log_every=50, verbose=False)
    model, _ = train_deeponet(sp, small_model_cfg(), settings)
    path = save_model(model, sp, settings, tmp_path / "m.pt")
    solver = NeuralMertonSolver.load(path)
    c = coeffs_example(3)
    pi = solver.interval_policy(c, 5.0, 1 / 12)
    assert pi is not None and pi.shape == (N,) and np.all(pi >= 0) and pi.sum() <= 1
    # 다시 읽은 모델이 같은 값을 낸다
    fb = interval_input(c, 5.0, 1 / 12)
    assert np.allclose(pi, network_policies(model, fb, 0.0)[0], rtol=0, atol=1e-14)
    # 학습 범위 밖 γ, 다른 자산 수는 None (호출자가 엔진 QP로 대체)
    assert solver.interval_policy(c, 50.0, 1 / 12) is None
    assert solver.interval_policy(coeffs_example(3, n=4), 5.0, 1 / 12) is None


def test_missing_model_file_has_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="--deeponet"):
        NeuralMertonSolver.load(tmp_path / "none.pt")


@pytest.mark.slow
def test_deeponet_vs_qp():
    """학습된 모델(results/module_b/deeponet_model.pt)을 2021-2025 실제 상태에서 엔진 구간 QP와 비교한다.

    기준은 2026-11-30 학습 결과(분포 안 L1 평균 0.076, 현금 오차 2.1%p, 효용 손실 연 3.2bp, 분포 밖 6.7%)를
    지키는 회귀 검사다.
    계획서의 목표(L1 < 1e-2)는 라벨 없는 해밀토니안 최대화로는 달성하지 못했다(구현방안 3.3절).
    """
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("no trained model; run python -m mfin.experiments.module_b --deeponet")
    from mfin.experiments.module_b import deeponet_real_states

    rows = deeponet_real_states(NeuralMertonSolver.load())
    assert rows["ood"].mean() < 0.10
    ind = rows[rows["ood"] == 0]
    assert ind["l1"].mean() < 0.10 and ind["cash_err"].mean() < 0.03
    assert ind["util_loss_bp"].mean() < 5.0 and ind["util_loss_bp"].min() >= -1e-9
