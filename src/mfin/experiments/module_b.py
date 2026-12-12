"""모듈 B 실험: Riccati 차원 확장, FDM 수렴, Merton 위험회피 비교, 실제 상태의 QP 검증, 추천 예시,
PINN 차원 확장, PI-DeepONet.

    python -m mfin.experiments.module_b --riccati      # n = 1..10, ODE vs 닫힌 해 (오차, 시간)
    python -m mfin.experiments.module_b --fdm          # n = 1, 2 격자 수렴표 + Richardson
    python -m mfin.experiments.module_b --merton       # 실데이터 한 시점, gamma in {2, 5, 10} (캐시/네트워크)
    python -m mfin.experiments.module_b --riccati --fdm --merton
    python -m mfin.experiments.module_b --qp-real      # 실제 상태 360개에서 QP의 KKT 잔차와 풀이 시간
    python -m mfin.experiments.module_b --example      # 한 시점의 추천 전체 (비중, 위험 보고, 체결 계획 vs TWAP)
    python -m mfin.experiments.module_b --pinn         # n = 1, 2, 3, 5, 10 PINN vs Riccati (CPU 약 1시간)
    python -m mfin.experiments.module_b --pinn --fast  # 반복 수를 줄인 빠른 확인
    python -m mfin.experiments.module_b --pinn --gate linear --seeds 1   # 기준해 없는 형태 (ablation)
    python -m mfin.experiments.module_b --deeponet     # B1 PI-DeepONet 학습(없으면)·평가·백테스트 비교
    python -m mfin.experiments.module_b --deeponet --retrain   # 저장된 모델이 있어도 다시 학습

결과: results/module_b/ 에 CSV와 PNG. DeepONet 가중치는 deeponet_model.pt (추천 엔진 solver="neural"이 읽는다).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.engine.fdm_hjb import FDMConfig, richardson, solve_ac_fdm
from mfin.engine.merton import period_inputs, solve_mv_qp
from mfin.engine.riccati_ac import (
    ACProblem,
    rate_closed_form,
    riccati_closed_form,
    solve_riccati,
    trajectory_closed_form,
)
from mfin.experiments import _plot
from mfin.paths import RESULTS_DIR

DIMS = [1, 2, 3, 5, 10]
GRID_PER_AXIS = 50  # 구현방안 3.4: FDM 격자 50^n


def ac_problem(n: int, seed: int = 0, alpha: float | None = None) -> ACProblem:
    """차원 확장 실험의 표준 문제 (대각 Lam, 요인 구조 Sigma, phi = 1, T = 1)."""
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, 2))
    Sigma = 0.5 * F @ F.T + np.diag(rng.uniform(0.5, 1.5, n))
    Lam = np.diag(rng.uniform(0.5, 2.0, n))
    return ACProblem(Lam, Sigma, 1.0, 1.0, alpha)


# ------------------------------------------------------------------------------- Riccati


def run_riccati(out: Path) -> pd.DataFrame:
    rows = []
    t = np.linspace(0.0, 1.0, 201)
    for n in DIMS:
        p = ac_problem(n)
        t0 = time.perf_counter()
        A_cf = riccati_closed_form(p, t[:-1])
        cf_s = time.perf_counter() - t0
        sol = solve_riccati(p, t)
        A_ode = sol.A[:-1]
        err = np.max(np.abs(A_ode - A_cf) / np.abs(A_cf).max(axis=(1, 2), keepdims=True))
        rows.append(
            {
                "n": n,
                "state_dim": 1 + n,
                "rel_err_ode_vs_closed": err,
                "ode_seconds": sol.seconds,
                "ode_nfev": sol.nfev,
                "closed_form_seconds": cf_s,
                "fdm_grid_points_50": float(GRID_PER_AXIS) ** n,
                "fdm_memory_bytes_50": 8.0 * float(GRID_PER_AXIS) ** n,
            }
        )
        print(f"n={n:2d}  rel err {err:.2e}  ode {sol.seconds * 1e3:.1f} ms  closed {cf_s * 1e3:.2f} ms", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "riccati_scaling.csv", index=False)

    # n = 1 궤적: 위험회피가 커질수록 sinh 곡선이 앞쪽으로 휜다 (phi -> 0이면 TWAP)
    _plot.setup()
    import matplotlib.pyplot as plt

    tt = np.linspace(0, 1, 201)
    traj = {}
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, kT in enumerate([1e-6, 1.0, 3.0, 8.0]):
        p = ACProblem([[1.0]], [[1.0]], kT**2, 1.0)
        q = trajectory_closed_form(p, [1.0], tt)[:, 0]
        traj[f"kappaT={kT:g}"] = q
        label = "TWAP (kappa T -> 0)" if kT < 1e-3 else f"kappa T = {kT:g}"
        ax.plot(tt, q, color=_plot.SERIES[i], marker=_plot.MARKERS[i], markevery=25, label=label)
    ax.set_xlabel("t / T")
    ax.set_ylabel("remaining order q(t) / q0")
    ax.set_title("Almgren-Chriss optimal liquidation (n = 1)")
    ax.legend()
    _plot.save(fig, out / "riccati_trajectories.png")
    pd.DataFrame(traj, index=pd.Index(tt, name="t")).to_csv(out / "riccati_trajectories.csv")
    return df


# ----------------------------------------------------------------------------------- FDM


def run_fdm(out: Path) -> pd.DataFrame:
    cases = {
        1: (np.array([[1.0]]), np.array([[4.0]]), np.array([1.0]), [101, 201, 401]),
        2: (np.diag([1.0, 2.0]), np.array([[4.0, 1.2], [1.2, 1.0]]), np.array([1.0, -0.6]), [51, 101, 201]),
    }
    alpha = 10.0
    rows = []
    for n, (Lam, Sigma, q0, Ns) in cases.items():
        p = ACProblem(Lam, Sigma, 1.0, 1.0, alpha)
        h_ex = -q0 @ riccati_closed_form(p, [0.0])[0] @ q0
        nu_ex = rate_closed_form(p, q0, [0.0])[0]
        prev = None
        for N in Ns:
            r = solve_ac_fdm(Lam, Sigma, 1.0, 1.0, alpha * Lam, FDMConfig(n_points=N))
            h = float(r.value(0.0, q0))
            nu = r.rate(0.0, q0)
            row = {
                "n": n,
                "N_per_axis": N,
                "dq": float(r.grids[0][1] - r.grids[0][0]),
                "grid_points": N**n,
                "time_steps": r.n_steps,
                "seconds": r.seconds,
                "rel_err_h": abs(h / h_ex - 1),
                "rel_err_nu": float(np.linalg.norm(nu - nu_ex) / np.linalg.norm(nu_ex)),
                "rel_err_richardson": abs(richardson(prev, h) / h_ex - 1) if prev is not None else np.nan,
            }
            rows.append(row)
            prev = h
            print(f"n={n} N={N:4d}  h err {row['rel_err_h']:.3%}  nu err {row['rel_err_nu']:.3%}  "
                  f"richardson {row['rel_err_richardson']:.3%}  {r.seconds:.2f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "fdm_convergence.csv", index=False)

    _plot.setup()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (n, g) in enumerate(df.groupby("n")):
        ax.loglog(g["dq"], g["rel_err_h"], color=_plot.SERIES[2 * i], marker=_plot.MARKERS[2 * i],
                  label=f"n = {n}, raw FDM")
        rich = g.dropna(subset=["rel_err_richardson"])
        ax.loglog(rich["dq"], rich["rel_err_richardson"], color=_plot.SERIES[2 * i + 1],
                  marker=_plot.MARKERS[2 * i + 1], label=f"n = {n}, Richardson")
    ref = df[df.n == 1]
    ax.loglog(ref["dq"], ref["rel_err_h"].iloc[0] * ref["dq"] / ref["dq"].iloc[0], color=_plot.TEXT_2,
              linestyle="--", linewidth=1, label="first order")
    ax.set_xlabel("grid spacing dq")
    ax.set_ylabel("relative error of h(0, q0)")
    ax.set_title("Upwind FDM vs Riccati closed form")
    ax.legend()
    _plot.save(fig, out / "fdm_convergence.png")
    return df


# ---------------------------------------------------------------------------------- PINN

PINN_ALPHA = 10.0  # 종단 벌점 A_T = alpha Lam (FDM과 같은 유한값)


def _pinn_row(method: str, n: int, err: dict, tm: dict, **extra) -> dict:
    row = {"method": method, "n": n, "state_dim": n + 1, **extra, **err, **tm}
    if "rel_err_nu" in err:
        row["pass_1pct"] = bool(err["rel_err_nu"] < 0.01 and err["rel_err_h0"] < 0.01)
    return row


def run_pinn(out: Path, dims=DIMS, seeds: int = 3, fast: bool = False, gate: str = "ref") -> pd.DataFrame:
    """PINN을 n = 1..10에서 학습해 Riccati 닫힌 해와 비교한다. n <= 2는 FDM도 같은 지표로 잰다.

    문제 seed는 0으로 고정하고(ac_problem), seeds는 신경망 초기화·샘플링 seed만 바꾼다.
    """
    from mfin.pinn.ac_multi import (
        ACPinn,
        ACPinnConfig,
        eval_points,
        evaluate,
        integrate_feedback,
        memory_estimate,
        trajectory_metrics,
    )
    from mfin.pinn.core import TrainConfig

    if fast:
        tcfg = TrainConfig(adam_iters=800, lbfgs_iters=300, resample_every=200, log_every=400)
        n_pde = 2048
    else:
        tcfg = TrainConfig(adam_iters=5000, lbfgs_iters=1500, resample_every=500, log_every=1000)
        n_pde = 4096
    suffix = "" if gate == "ref" else f"_{gate}"
    rows, hists, traj = [], [], None

    def save() -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df.to_csv(out / f"pinn_scaling{suffix}.csv", index=False)
        if hists:
            pd.concat(hists, ignore_index=True).to_csv(out / f"pinn_history{suffix}.csv", index=False)
        return df

    for n in dims:
        p = ac_problem(n, seed=0, alpha=PINN_ALPHA)
        q0s, pts = eval_points(p)

        # 격자법: n <= 2만 가능. 같은 시험점·지표로 N = 101, 201과 Richardson 외삽을 잰다.
        if n <= 2 and gate == "ref":
            h0_prev = None
            h0_ex = -np.einsum("bi,ij,bj->b", pts[0.0], riccati_closed_form(p, [0.0])[0], pts[0.0])
            for N in (101, 201):
                r = solve_ac_fdm(p.Lam, p.Sigma, p.phi, p.T, PINN_ALPHA * p.Lam, FDMConfig(n_points=N, q_max=1.0))
                err = evaluate(r.value, r.rate, p, pts)
                tm = trajectory_metrics(r.rate, p, q0s)
                h0 = r.value(0.0, pts[0.0])
                if h0_prev is not None:
                    err["rel_err_h0_richardson"] = float(
                        np.linalg.norm(richardson(h0_prev, h0) - h0_ex) / np.linalg.norm(h0_ex))
                h0_prev = h0
                rows.append(_pinn_row(f"fdm_N{N}", n, err, tm, seconds=r.seconds, grid_points=float(N) ** n,
                                      memory_est_bytes=8.0 * float(N) ** n))
                print(f"n={n:2d} FDM N={N}  nu err {err['rel_err_nu']:.2%}  h(0) err {err['rel_err_h0']:.2%}  "
                      f"{r.seconds:.2f}s", flush=True)
        elif gate == "ref":
            rows.append(_pinn_row("fdm_N50_estimate", n, {}, {}, grid_points=float(GRID_PER_AXIS) ** n,
                                  memory_est_bytes=8.0 * float(GRID_PER_AXIS) ** n))

        for s in range(seeds):
            cfg = ACPinnConfig(n_pde=n_pde, gate=gate, seed=s, train=tcfg)
            m = ACPinn(p, cfg)
            print(f"\n--- PINN n={n} seed={s} gate={gate} ({m.n_params()} parameters) ---", flush=True)
            res = m.fit()
            err = evaluate(m.value, m.rate, p, pts)
            tm = trajectory_metrics(m.rate, p, q0s)
            mem = memory_estimate(m.n_params(), n_pde, n + 1, cfg.width, cfg.depth)
            rows.append(_pinn_row(f"pinn_{gate}", n, err, tm, seed=s, seconds=res.train_seconds,
                                  n_params=m.n_params(), n_colloc=n_pde, memory_est_bytes=mem,
                                  final_loss=float(res.history["loss"].iloc[-1])))
            hists.append(res.history.assign(n=n, seed=s, gate=gate))
            print(f"n={n:2d} PINN seed={s}  nu err {err['rel_err_nu']:.2%}  h(0) err {err['rel_err_h0']:.2%}  "
                  f"traj err {tm['traj_err']:.2%}  excess cost {tm['excess_cost']:.1e}  "
                  f"{res.train_seconds:.0f}s", flush=True)
            if n == 5 and s == 0:
                t, q, _ = integrate_feedback(m.rate, q0s[:1], p.T)
                traj = (t, q[:, 0], trajectory_closed_form(p, q0s[0], t))
            save()

    df = save()
    _plot_pinn(df, out, suffix, gate)
    if traj is not None:
        _plot_pinn_trajectory(*traj, out / f"pinn_trajectory{suffix}.png")
    return df


def _plot_pinn(df: pd.DataFrame, out: Path, suffix: str, gate: str) -> None:
    _plot.setup()
    import matplotlib.pyplot as plt

    pinn = df[df.method == f"pinn_{gate}"]
    med = pinn.groupby("n")[["rel_err_nu", "rel_err_h0", "seconds", "memory_est_bytes"]].median()
    fdm = df[df.method == "fdm_N201"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    ax = axes[0]
    for i, (col, label) in enumerate([("rel_err_nu", "PINN, rate nu"), ("rel_err_h0", "PINN, cost h(0)")]):
        ax.scatter(pinn["n"], pinn[col], color=_plot.SERIES[i], marker=_plot.MARKERS[i], alpha=0.35, s=18)
        ax.plot(med.index, med[col], color=_plot.SERIES[i], marker=_plot.MARKERS[i], label=label + " (median)")
    if len(fdm):
        ax.plot(fdm["n"], fdm["rel_err_nu"], color=_plot.SERIES[2], marker=_plot.MARKERS[2], linestyle="none",
                markersize=8, label="FDM N=201, rate nu")
        ax.plot(fdm["n"], fdm["rel_err_h0"], color=_plot.SERIES[3], marker=_plot.MARKERS[3], linestyle="none",
                markersize=8, label="FDM N=201, cost h(0)")
    ax.axhline(0.01, color=_plot.TEXT_2, linestyle="--", linewidth=1, label="1% target")
    ax.set_yscale("log")
    ax.set_xlabel("number of assets n (state dimension n + 1)")
    ax.set_ylabel("relative L2 error vs Riccati")
    ax.set_title("Accuracy")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(med.index, med["seconds"], color=_plot.SERIES[0], marker=_plot.MARKERS[0], label="PINN training")
    if len(fdm):
        ax.plot(fdm["n"], fdm["seconds"], color=_plot.SERIES[2], marker=_plot.MARKERS[2], linestyle="none",
                markersize=8, label="FDM N=201")
    ax.set_yscale("log")
    ax.set_xlabel("number of assets n")
    ax.set_ylabel("seconds (CPU)")
    ax.set_title("Compute time")
    ax.legend(fontsize=8)

    ax = axes[2]
    ns = np.array(sorted(df["n"].unique()))
    ax.plot(ns, 8.0 * float(GRID_PER_AXIS) ** ns, color=_plot.SERIES[1], marker=_plot.MARKERS[1], linestyle="--",
            label="FDM, 50 points per axis")
    ax.plot(med.index, med["memory_est_bytes"], color=_plot.SERIES[0], marker=_plot.MARKERS[0],
            label="PINN (estimate)")
    ax.axhline(16e9, color=_plot.TEXT_2, linestyle=":", linewidth=1, label="16 GB laptop RAM")
    ax.set_yscale("log")
    ax.set_xlabel("number of assets n")
    ax.set_ylabel("memory (bytes)")
    ax.set_title("Memory")
    ax.legend(fontsize=8)
    for a in axes:
        a.set_xticks(ns)
    fig.suptitle("Multi-asset Almgren-Chriss HJB: PINN vs grid (exact Riccati reference)", fontsize=11)
    _plot.save(fig, out / f"pinn_scaling{suffix}.png")


def _plot_pinn_trajectory(t: np.ndarray, q_pinn: np.ndarray, q_exact: np.ndarray, path: Path) -> None:
    _plot.setup()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(6, 4))
    scale = np.abs(q_exact[0]).max()
    every = max(1, len(t) // 12)
    for i in range(q_pinn.shape[1]):
        c = _plot.SERIES[i % len(_plot.SERIES)]
        ax.plot(t, q_exact[:, i] / scale, color=c, linewidth=1.5)
        ax.plot(t, q_pinn[:, i] / scale, color=c, linestyle="none", marker=_plot.MARKERS[i % len(_plot.MARKERS)],
                markevery=every)
    ax.axhline(0, color=_plot.GRID, linewidth=1)
    ax.set_xlabel("t / T")
    ax.set_ylabel("remaining order q_i(t) / max |q0|")
    ax.set_title("Optimal execution, n = 5 (one color per asset)")
    ax.legend(handles=[Line2D([], [], color=_plot.TEXT_2, linewidth=1.5, label="Riccati (exact)"),
                       Line2D([], [], color=_plot.TEXT_2, marker="o", linestyle="none", label="PINN")], fontsize=8)
    _plot.save(fig, path)


# -------------------------------------------------------------------------------- Merton


def _state_at(cfg, data, asof: str, with_volume: bool = False):
    """asof 날짜 종가까지의 데이터로 추정한 시장 상태 (VIX 기간구조 입력, 백테스트와 같은 추정)."""
    from mfin.portfolio.estimators import estimate_state, vix_knots

    i = int(np.searchsorted(data.prices.index, pd.Timestamp(asof), side="right"))
    volume = data.volume.iloc[:i] if with_volume else None
    return estimate_state(data.prices.iloc[:i], cfg.benchmark, float(data.rf.iloc[i - 1]),
                          vix_knots(data.vix.iloc[i - 1]), cfg.est_cfg, volume=volume, vol_source="vix")


def run_merton(out: Path, asof: str = "2025-12-31") -> pd.DataFrame:
    from mfin.engine.merton import merton_unconstrained, period_inputs, solve_mv_qp

    cfg, data = _backtest_setup()
    state = _state_at(cfg, data, asof)
    m, S = period_inputs(state.coeffs, 0.0, cfg.horizon)
    rows = []
    for gamma in [2.0, 5.0, 10.0]:
        t0 = time.perf_counter()
        res = solve_mv_qp(m, S, gamma)
        secs = time.perf_counter() - t0
        pu = merton_unconstrained(m, S, gamma)
        for k, tk in enumerate(state.tickers):
            rows.append({"gamma": gamma, "asset": tk, "qp": res.pi[k], "unconstrained": pu[k]})
        rows.append({"gamma": gamma, "asset": "CASH", "qp": 1 - res.pi.sum(), "unconstrained": 1 - pu.sum()})
        print(f"gamma={gamma:g}  cash {1 - res.pi.sum():.1%}  budget active {res.budget_active}  "
              f"kkt {max(res.kkt.values()):.1e}  {secs * 1e3:.2f} ms", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "merton_gamma.csv", index=False)
    print(f"state as of {state.asof.date()}: sigma_fwd(1m) {state.diagnostics['sigma_fwd_1m']:.1%}", flush=True)
    return df


# ----------------------------------------------------------- 엔진 검증: 실제 상태의 QP

QP_GAMMAS = (2.0, 5.0, 10.0)


def run_qp_real(out: Path, reps: int = 20, start: str = "2021-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    """실제 시장 상태에서 엔진 구간 QP의 KKT 잔차와 풀이 시간을 잰다.

    [start, end]의 월초마다 백테스트와 같은 방법으로 상태 두 개(VIX 기간구조, EWMA)를 추정하고
    gamma 세 개로 QP를 만든다 (2021-2025이면 60 x 2 x 3 = 360개). 시간은 문제마다 reps회 반복의 평균이다.
    """
    from mfin.deeponet.function_sampler import market_states

    cfg, data = _backtest_setup()
    coeffs, info = market_states(data, cfg, start, end)
    rows = []
    for c, (_, row) in zip(coeffs, info.iterrows()):
        m, S = period_inputs(c, 0.0, cfg.horizon)
        for g in QP_GAMMAS:
            solve_mv_qp(m, S, g)  # 첫 호출의 준비 시간을 빼려고 한 번 먼저 푼다
            t0 = time.perf_counter()
            for _ in range(reps):
                res = solve_mv_qp(m, S, g)
            rows.append({"date": row["date"], "source": row["source"], "gamma": g,
                         "ms": 1e3 * (time.perf_counter() - t0) / reps, "kkt_max": max(res.kkt.values()),
                         "budget_active": bool(res.budget_active), "n_held": int((res.pi > 0).sum()),
                         "cash": float(1.0 - res.pi.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "qp_real_states.csv", index=False)

    summary = {"problems": len(df), "kkt_max": df["kkt_max"].max(), "ms_median": df["ms"].median(),
               "ms_p95": df["ms"].quantile(0.95), "ms_max": df["ms"].max(),
               "budget_active_share": df["budget_active"].mean(),
               **{f"n_held_{k}": int(v) for k, v in df["n_held"].value_counts().sort_index().items()}}
    pd.Series(summary).to_csv(out / "qp_real_summary.csv", header=["value"], index_label="metric")
    print(f"{len(df)} QPs: max KKT residual {summary['kkt_max']:.1e}, time median {summary['ms_median']:.3f} ms "
          f"(p95 {summary['ms_p95']:.3f}, max {summary['ms_max']:.3f}), budget active {summary['budget_active_share']:.1%}",
          flush=True)
    print("assets held: " + ", ".join(f"{k}: {v}" for k, v in summary.items() if k.startswith("n_held_")), flush=True)
    return df


# ------------------------------------------------------- 한 시점의 추천 전체 (보고서 예시)


def run_example(out: Path, asof: str = "2025-12-31", gamma: float = 5.0, aum: float = 1e6) -> pd.Series:
    """한 시점의 추천(비중, 위험 보고, 체결 계획)을 실제 데이터로 계산한다.

    run_merton과 같은 상태(VIX 입력)에 거래량을 더해, 전액 현금에서 목표 비중으로 옮기는 주문의
    Almgren-Chriss 체결 계획을 만든다. 같은 주문을 13구간에 균등 분할(TWAP)한 비용도 같은 모형으로 잰다.
    """
    from mfin.portfolio.engine import recommend
    from mfin.portfolio.execution import ExecutionConfig, impact_matrix, price_cov_daily, twap_schedule

    cfg, data = _backtest_setup()
    state = _state_at(cfg, data, asof, with_volume=True)
    ec = ExecutionConfig()
    t0 = time.perf_counter()
    rec = recommend(state, gamma, horizon=cfg.horizon, aum=aum, exec_cfg=ec, put_hedge=True)
    rec_ms = 1e3 * (time.perf_counter() - t0)
    s, rk, tk = rec.schedule, rec.risk, state.tickers

    cov = state.coeffs.mean_cov(0.0, cfg.horizon)
    lam = impact_matrix(state.prices, np.sqrt(np.diag(cov) / ec.periods_per_year), state.adv_shares, ec.impact_eta)
    tw = twap_schedule(s.q0, lam, price_cov_daily(state.prices, cov, ec.periods_per_year), s.phi,
                       ec.horizon_days, ec.n_buckets)

    # 구간 끝마다 남은 주문 (주, 그리고 전체 주문 대비 비율)
    sched = pd.DataFrame(s.holdings, columns=tk)
    traded = [t for k, t in enumerate(tk) if s.q0[k] != 0]
    for k, t in enumerate(tk):
        if s.q0[k] != 0:
            sched[f"{t}_frac"] = s.holdings[:, k] / s.q0[k]
    sched.insert(0, "t_day", s.times)
    sched.to_csv(out / "example_schedule.csv", index=False)

    notional = float(np.abs(s.q0 * state.prices).sum())
    summary = {
        "asof": str(state.asof.date()), "gamma": gamma, "aum": aum, "vol_source": state.vol_source,
        **{f"weight_{t}": w for t, w in rec.weights.items()},
        **{f"order_shares_{t}": q for t, q in zip(tk, s.q0)},
        **{f"impact_lambda_{t}": lam[k, k] for k, t in enumerate(tk)},
        **{f"kappa_{k + 1}": v for k, v in enumerate(np.sort(s.kappa))},
        **{f"remaining_after_bucket1_{t}": sched[f"{t}_frac"].iloc[1] for t in traded},
        "phi": s.phi, "order_notional": notional,
        "ac_impact_cost": s.impact_cost, "ac_risk_penalty": s.risk_penalty, "ac_objective": s.expected_cost,
        "ac_impact_bp": 1e4 * s.impact_cost / notional,
        "twap_impact_cost": tw.impact_cost, "twap_risk_penalty": tw.risk_penalty, "twap_objective": tw.expected_cost,
        "vol_ann": rk.vol_ann, "excess_ret_ann": rk.excess_ret_ann, "var95_1d": rk.var95_1d, "cvar95_1d": rk.cvar95_1d,
        "beta_p": rk.beta_p, **{f"risk_contrib_{t}": v for t, v in zip(tk, rk.risk_contrib)},
        "put_cost_nav": rk.put_hedge["cost"] if rk.put_hedge else np.nan, "recommend_ms": rec_ms,
    }
    out_s = pd.Series(summary)
    out_s.to_csv(out / "example_summary.csv", header=["value"], index_label="metric")
    print(f"as of {summary['asof']}, gamma={gamma:g}, AUM ${aum:,.0f}: weights "
          + ", ".join(f"{t} {w:.1%}" for t, w in rec.weights.items() if w > 0), flush=True)
    print(f"order ${notional:,.0f}; kappa {np.round(np.sort(s.kappa), 2).tolist()} per day; "
          f"AC impact ${s.impact_cost:.2f} ({summary['ac_impact_bp']:.3f} bp), risk ${s.risk_penalty:.2f}; "
          f"TWAP impact ${tw.impact_cost:.2f}, risk ${tw.risk_penalty:.2f}", flush=True)
    print(f"risk: vol {rk.vol_ann:.2%}, 1-day VaR95 {rk.var95_1d:.2%}, CVaR95 {rk.cvar95_1d:.2%}, beta {rk.beta_p:.2f}",
          flush=True)
    return out_s


# ------------------------------------------------------------------------------- PI-DeepONet (B1)

DEEPONET_GAMMAS = (2.0, 5.0, 10.0)
DEEPONET_TIMES = (0.0, 1 / 12, 0.5)
DEEPONET_STEPS = 20_000  # Adam (매 단계 새 표본 1024개)
# L-BFGS 미세조정(고정 표본 16,384개)은 학습 표본에 과적합해 검증 오차가 오히려 커졌다(0.094 -> 0.098). 쓰지 않는다
DEEPONET_LBFGS = 0


def _backtest_setup():
    from mfin.backtest.rolling import BacktestConfig, load_data
    from mfin.paths import CONFIG_DIR

    cfg = BacktestConfig.from_toml(CONFIG_DIR / "main.toml")
    return cfg, load_data(cfg)


def deeponet_real_states(solver, cfg=None, data=None, gammas=DEEPONET_GAMMAS, horizon: float = 1 / 12,
                         start: str = "2021-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    """표본외(2021-2025) 월초 실제 상태에서 서비스 경로(구간 정책)를 엔진 구간 QP와 비교한다.

    효용 손실은 구간 목적함수 m_bar^T pi - gamma/2 pi^T Sigma_bar pi의 차이(연 bp)다.
    """
    from mfin.deeponet.function_sampler import market_states

    if cfg is None or data is None:
        cfg, data = _backtest_setup()
    coeffs, info = market_states(data, cfg, start, end)
    rows = []
    for c, (_, row) in zip(coeffs, info.iterrows()):
        m, S = period_inputs(c, 0.0, horizon)
        for g in gammas:
            t0 = time.perf_counter()
            qp = solve_mv_qp(m, S, g)
            t_qp = time.perf_counter() - t0
            t0 = time.perf_counter()
            pi = solver.interval_policy(c, g, horizon)
            t_nn = time.perf_counter() - t0
            ood = pi is None
            pi = qp.pi if ood else pi
            obj = lambda p: float(m @ p - 0.5 * g * p @ S @ p)  # noqa: E731
            vol = lambda p: float(np.sqrt(p @ S @ p))  # noqa: E731
            rows.append({"date": row["date"], "source": row["source"], "gamma": g,
                         "l1": float(np.abs(pi - qp.pi).sum()), "util_loss_bp": 1e4 * (obj(qp.pi) - obj(pi)),
                         "cash_qp": 1 - qp.pi.sum(), "cash_nn": 1 - pi.sum(),
                         "cash_err": abs(qp.pi.sum() - pi.sum()), "vol_err": abs(vol(qp.pi) - vol(pi)),
                         "ood": int(ood), "qp_ms": 1e3 * t_qp, "nn_ms": 1e3 * t_nn})
    return pd.DataFrame(rows)


def deeponet_operator_real(model, cfg, data, gammas=DEEPONET_GAMMAS, times=DEEPONET_TIMES) -> pd.DataFrame:
    """2021-2025 실제 상태(센서 투영)에서 연산자 G(u)(t)를 여러 시점에 엔진 순간 정책과 비교한다."""
    from mfin.deeponet import network_policies, qp_policies
    from mfin.deeponet.function_sampler import FunctionBatch, project_to_sensors, market_states
    from mfin.deeponet.merton_hjb import utility_loss_bp

    coeffs, info = market_states(data, cfg, "2021-01-01", "2025-12-31")
    base = FunctionBatch.concat([project_to_sensors(c) for c in coeffs])
    rows = []
    for g in gammas:
        b = base.with_gamma(g)
        for t in times:
            pi_hat, pi_star = network_policies(model, b, t), qp_policies(b, t)
            l1 = np.abs(pi_hat - pi_star).sum(1)
            ul = utility_loss_bp(b, t, pi_hat, pi_star)
            rows.append({"gamma": g, "t": t, "n": len(b), "l1_mean": l1.mean(), "l1_p95": np.quantile(l1, 0.95),
                         "l1_max": l1.max(), "util_loss_bp_mean": ul.mean(), "util_loss_bp_max": ul.max()})
    return pd.DataFrame(rows)


def _deeponet_synthetic(model, sampler, size: int = 2000, n_value: int = 300, seed: int = 999) -> dict:
    """학습 분포에서 새로 뽑은 함수(같은 분포, 다른 난수)로 정책·가치 오차."""
    from mfin.deeponet import exact_phi0, network_phi0, network_policies, qp_policies
    from mfin.deeponet.merton_hjb import sample_times, utility_loss_bp

    rng = np.random.default_rng(seed)
    b = sampler.sample(size, rng)
    t = sample_times(size, model.cfg.T, 0.25, rng)
    pi_hat, pi_star = network_policies(model, b, t), qp_policies(b, t)
    l1 = np.abs(pi_hat - pi_star).sum(1)
    ul = utility_loss_bp(b, t, pi_hat, pi_star)
    cash_err = np.abs(pi_hat.sum(1) - pi_star.sum(1))
    v = b.take(np.arange(n_value))
    phi_err = np.abs(network_phi0(model, v) - exact_phi0(v, model.cfg.T))
    return {"n": size, "l1_mean": l1.mean(), "l1_median": np.median(l1), "l1_p95": np.quantile(l1, 0.95),
            "l1_max": l1.max(), "share_l1_below_1e-2": float((l1 < 1e-2).mean()),
            "cash_err_mean": cash_err.mean(), "cash_err_p95": np.quantile(cash_err, 0.95),
            "util_loss_bp_mean": ul.mean(), "util_loss_bp_p95": np.quantile(ul, 0.95),
            "phi0_abs_err_mean": phi_err.mean(), "phi0_abs_err_max": phi_err.max()}


def _deeponet_timing(solver, coeffs, gamma: float = 5.0, horizon: float = 1 / 12, batch: int = 1000) -> dict:
    """한 건씩 계산한 시간(QP, DeepONet)과 DeepONet 배치 추론의 건당 시간."""
    import torch

    from mfin.deeponet import interval_input
    from mfin.deeponet.function_sampler import FunctionBatch
    from mfin.pinn.core import DTYPE

    cs = (coeffs * (batch // len(coeffs) + 1))[:batch]
    t0 = time.perf_counter()
    for c in cs:
        m, S = period_inputs(c, 0.0, horizon)
        solve_mv_qp(m, S, gamma)
    qp = (time.perf_counter() - t0) / batch
    t0 = time.perf_counter()
    for c in cs[:200]:
        solver.interval_policy(c, gamma, horizon)
    single = (time.perf_counter() - t0) / 200
    fb = FunctionBatch.concat([interval_input(c, gamma, horizon) for c in cs])
    raw = torch.as_tensor(fb.branch(), dtype=DTYPE)
    tt = torch.zeros(batch, 1, dtype=DTYPE)
    with torch.no_grad():
        solver.model.policy(raw, tt)
        t0 = time.perf_counter()
        solver.model.policy(raw, tt)
        batched = (time.perf_counter() - t0) / batch
    return {"qp_ms": 1e3 * qp, "deeponet_single_ms": 1e3 * single, "deeponet_batched_ms": 1e3 * batched}


def _deeponet_backtest(cfg, data, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """엔진 대 DeepONet: 같은 상태 추정에 비중 계산만 바꾼 백테스트."""
    from dataclasses import replace

    from mfin.backtest.rolling import metrics_table, run_backtest

    pairs = [("merton_hist", "merton_hist_neural"), ("proposed", "proposed_neural")]
    bcfg = replace(cfg, strategies=[s for p in pairs for s in p])
    res = run_backtest(bcfg, data, verbose=False)
    table = metrics_table(res, data)
    rows = []
    for eng, nn in pairs:
        we, wn = res[eng].weights, res[nn].weights
        l1 = (we - wn).abs().drop(columns=["CASH"]).sum(axis=1)
        solver = res[nn].diagnostics["solver"]
        rows.append({"pair": f"{eng} vs {nn}", "rebalances": len(l1), "weight_l1_mean": l1.mean(),
                     "weight_l1_max": l1.max(), "fallbacks": int((solver != "neural").sum()),
                     "sharpe_engine": table.loc[eng, "sharpe"], "sharpe_neural": table.loc[nn, "sharpe"],
                     "cagr_engine": table.loc[eng, "cagr"], "cagr_neural": table.loc[nn, "cagr"]})
    navs = pd.DataFrame({k: v.nav_net for k, v in res.items()})
    navs.to_csv(out / "deeponet_backtest_nav.csv", index_label="date")
    table.to_csv(out / "deeponet_backtest_metrics.csv", index_label="strategy")

    _plot.setup()
    import matplotlib.pyplot as plt

    # 색은 메인 백테스트와 같은 전략 색(merton_hist 4번째, proposed 5번째), DeepONet은 같은 색 점선
    colors = {"merton_hist": (_plot.SERIES[3], _plot.MARKERS[3]), "proposed": (_plot.SERIES[4], _plot.MARKERS[4])}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    every = max(1, len(navs) // 20)
    for eng, nn in pairs:
        c, mk = colors[eng]
        ax.plot(navs.index, navs[eng] / navs[eng].iloc[0], color=c, marker=mk, markevery=every, label=f"{eng} (QP)")
        ax.plot(navs.index, navs[nn] / navs[nn].iloc[0], color=c, linestyle="--", linewidth=1.5,
                label=f"{eng} (DeepONet)")
    ax.set_ylabel("growth of $1")
    ax.set_title("Engine QP vs PI-DeepONet weights (same estimates, monthly, AC costs)")
    ax.legend()
    _plot.save(fig, out / "deeponet_backtest.png")
    return table, pd.DataFrame(rows)


def _plot_deeponet_training(hist: pd.DataFrame, path: Path) -> None:
    _plot.setup()
    import matplotlib.pyplot as plt

    h = hist.reset_index(drop=True)
    adam = h["phase"] == "adam"
    last = float(h.loc[adam, "step"].max())
    # L-BFGS 기록은 마지막 Adam 단계 뒤에 평가 횟수만큼 이어 붙인다
    x = np.where(adam, h["step"], last + h["step"]).astype(float)
    has_lbfgs = bool((~adam).any())
    every = max(1, len(h) // 6)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot(x, h["val_l1_mean"], color=_plot.SERIES[0], marker=_plot.MARKERS[0], markevery=every, label="mean")
    ax.plot(x, h["val_l1_p95"], color=_plot.SERIES[1], marker=_plot.MARKERS[1], markevery=every,
            label="95th percentile")
    ax.set_yscale("log")
    ax.set_ylabel("weight error  sum |pi - pi*|")
    ax.set_title("Validation weight L1 error")
    ax.legend()
    ax = axes[1]
    ax.plot(x, h["val_util_loss_bp"], color=_plot.SERIES[0], marker=_plot.MARKERS[0], markevery=every)
    ax.set_yscale("log")
    ax.set_ylabel("bp per year")
    ax.set_title("Validation utility loss  H(pi*) - H(pi)")
    for a in axes:
        if has_lbfgs:
            a.axvline(last, color=_plot.TEXT_2, linewidth=1, linestyle=":")
        a.set_xlabel("Adam step" + (" (L-BFGS evaluations after the dotted line)" if has_lbfgs else ""))
    _plot.save(fig, path)


def run_deeponet(out: Path, retrain: bool = False, fast: bool = False) -> dict:
    from mfin.deeponet import (
        DEFAULT_MODEL_PATH,
        FunctionSampler,
        NeuralMertonSolver,
        TrainSettings,
        empirical_states,
        save_model,
        train_deeponet,
    )
    from mfin.deeponet.function_sampler import market_states

    cfg, data = _backtest_setup()
    emp, info = empirical_states(data, cfg)  # 2006-2020 (누수 방지)
    sampler = FunctionSampler(emp)
    print(f"training distribution: {len(emp)} market states {info['date'].min():%Y-%m} to {info['date'].max():%Y-%m}",
          flush=True)
    model_path = DEFAULT_MODEL_PATH if out == DEFAULT_MODEL_PATH.parent else out / DEFAULT_MODEL_PATH.name
    if retrain or not model_path.exists():
        settings = (TrainSettings(steps=2000, lbfgs_iters=0, log_every=250) if fast
                    else TrainSettings(steps=DEEPONET_STEPS, lbfgs_iters=DEEPONET_LBFGS, log_every=1000))
        model, hist = train_deeponet(sampler, settings=settings)
        save_model(model, sampler, settings, model_path, n_states=len(emp))
        pd.DataFrame(hist).to_csv(out / "deeponet_history.csv", index=False)
    solver = NeuralMertonSolver.load(model_path)
    if (out / "deeponet_history.csv").exists():
        _plot_deeponet_training(pd.read_csv(out / "deeponet_history.csv"), out / "deeponet_training.png")

    print("\n--- synthetic test functions (training distribution, new draws) ---", flush=True)
    syn = _deeponet_synthetic(solver.model, sampler)
    print("  ".join(f"{k}={v:.4g}" for k, v in syn.items()), flush=True)

    print("\n--- 2021-2025 market states: operator G(u)(t) vs instantaneous QP ---", flush=True)
    op = deeponet_operator_real(solver.model, cfg, data)
    op.to_csv(out / "deeponet_operator_real.csv", index=False)
    print(op.round(4).to_string(index=False), flush=True)

    print("\n--- 2021-2025 market states: service path (1-month interval policy) vs engine QP ---", flush=True)
    real = deeponet_real_states(solver, cfg, data)
    real.to_csv(out / "deeponet_real.csv", index=False)
    by = real.groupby("gamma").agg(l1_mean=("l1", "mean"), l1_max=("l1", "max"),
                                   cash_err_mean=("cash_err", "mean"), vol_err_mean=("vol_err", "mean"),
                                   util_loss_bp_mean=("util_loss_bp", "mean"), util_loss_bp_max=("util_loss_bp", "max"),
                                   ood=("ood", "sum"))
    print(by.round(4).to_string(), flush=True)

    coeffs, _ = market_states(data, cfg, "2021-01-01", "2025-12-31")
    timing = _deeponet_timing(solver, coeffs)
    print("\ntiming per solve: " + "  ".join(f"{k}={v:.4f}" for k, v in timing.items()), flush=True)

    print("\n--- backtest: engine QP vs DeepONet weights ---", flush=True)
    _, bt = _deeponet_backtest(cfg, data, out)
    print(bt.round(4).to_string(index=False), flush=True)

    summary = {**{f"synthetic_{k}": v for k, v in syn.items()},
               "real_l1_mean": real["l1"].mean(), "real_l1_max": real["l1"].max(),
               "real_cash_err_mean": real["cash_err"].mean(), "real_vol_err_mean": real["vol_err"].mean(),
               "real_util_loss_bp_mean": real["util_loss_bp"].mean(), "real_ood": int(real["ood"].sum()),
               **timing}
    pd.Series(summary).to_csv(out / "deeponet_summary.csv", header=["value"], index_label="metric")
    bt.to_csv(out / "deeponet_backtest_pairs.csv", index=False)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--riccati", action="store_true")
    ap.add_argument("--fdm", action="store_true")
    ap.add_argument("--merton", action="store_true")
    ap.add_argument("--qp-real", action="store_true", help="engine QP accuracy and speed on 2021-2025 market states")
    ap.add_argument("--example", action="store_true", help="full recommendation at one date (risk report, schedule)")
    ap.add_argument("--pinn", action="store_true", help="PINN dimension-scaling experiment (slow)")
    ap.add_argument("--dims", default=",".join(map(str, DIMS)), help="comma-separated n for --pinn")
    ap.add_argument("--seeds", type=int, default=3, help="network seeds per n for --pinn")
    ap.add_argument("--fast", action="store_true", help="fewer training iterations for --pinn")
    ap.add_argument("--gate", choices=["ref", "linear"], default="ref",
                    help="PINN terminal form: reference solution + correction (ref) or linear gate only")
    ap.add_argument("--deeponet", action="store_true", help="B1 PI-DeepONet: train if needed, evaluate, backtest")
    ap.add_argument("--retrain", action="store_true", help="retrain the DeepONet even if a saved model exists")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "module_b")
    args = ap.parse_args()
    if not (args.riccati or args.fdm or args.merton or args.qp_real or args.example or args.pinn or args.deeponet):
        ap.error("choose at least one of --riccati, --fdm, --merton, --qp-real, --example, --pinn, --deeponet")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.riccati:
        print("\n=== Riccati: ODE vs closed form ===", flush=True)
        run_riccati(args.out)
    if args.fdm:
        print("\n=== FDM convergence ===", flush=True)
        run_fdm(args.out)
    if args.merton:
        print("\n=== Merton: risk aversion ===", flush=True)
        run_merton(args.out)
    if args.qp_real:
        print("\n=== Engine QP on real market states ===", flush=True)
        run_qp_real(args.out)
    if args.example:
        print("\n=== Full recommendation example ===", flush=True)
        run_example(args.out)
    if args.pinn:
        print("\n=== PINN dimension scaling ===", flush=True)
        dims = [int(d) for d in args.dims.split(",") if d.strip()]
        run_pinn(args.out, dims, args.seeds, args.fast, args.gate)
    if args.deeponet:
        print("\n=== B1 PI-DeepONet ===", flush=True)
        run_deeponet(args.out, args.retrain, args.fast)
    print(f"\nsaved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
