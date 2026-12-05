"""전략 간 Sharpe 차이의 부트스트랩 검정 (14주차).

    python -m mfin.backtest.bootstrap --config configs/main.toml

백테스트(2021-2025, 일간 약 1,255개)의 Sharpe 차이가 표본 변동으로 설명되는지 본다.

방법
----
- 일간 초과수익 e_{t,i} = r_{t,i} - rf_t 를 전략 열 전체에 대해 **같은 날짜 묶음으로** 다시 뽑는다
  (전략 간 상관을 보존). 날짜는 정상 부트스트랩(Politis & Romano, 1994)으로 뽑는다: 평균 길이 L의
  기하분포 블록을 원형으로 이어 붙여 수익률의 자기상관·변동성 군집을 보존한다.
- 각 재표본에서 연율 Sharpe SR = mean(e) / sd(e) * sqrt(252) (sd는 ddof=1, metrics.py와 같은 정의)와
  차이 Δ* = SR_a - SR_b 를 계산한다.
- p값은 H0: Δ = 0 에 대한 기본(basic) 부트스트랩 검정 p = (1 + #{|Δ* - Δ̂| >= |Δ̂|}) / (1 + B),
  신뢰구간은 같은 검정을 뒤집은 기본 구간 [2Δ̂ - q_{1-α/2}, 2Δ̂ - q_{α/2}] (q는 Δ*의 분위수)이다.
  백분위수 구간 [q_{α/2}, q_{1-α/2}]를 쓰면 Δ*의 분포가 치우친 경우 "구간은 0을 빼는데 p > α"처럼
  둘이 어긋날 수 있다 (proposed - merton_hist에서 실제로 그랬다).
- 대조용으로 Memmel(2003)이 고친 Jobson-Korkie 해석 표준오차도 함께 낸다. 이는 수익률이 서로 독립인
  정규분포라고 가정하므로, 부트스트랩 결과와 크게 다르면 자기상관·두꺼운 꼬리 효과다.
- 한 전략 집합 안의 여러 쌍은 Holm 방법으로 다중비교를 보정한다.
- 전략별 Sharpe 구간도 기본 구간이다. MDD는 경로에 의존해 관측값에 대한 신뢰구간으로 읽기 어렵다.
  그래서 같은 재표본으로 다시 만든 경로의 MDD 분포(2.5-97.5% 범위)를 "같은 수익률 동학에서 나올 수
  있는 MDD 범위"로만 보고한다.

결과 (results/backtest/bootstrap/)
- pairs.csv: 쌍별 Sharpe 차이, 부트스트랩 SE·CI·p값(Holm 보정 포함), 해석 SE·p값
- strategies.csv: 전략별 Sharpe와 CI, MDD와 재표본 MDD 범위
- block_sensitivity.csv: 평균 블록 길이 L에 따른 SE·p값
- sharpe_diff.png: 쌍별 Sharpe 차이와 신뢰구간
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.backtest.metrics import rf_per_period
from mfin.paths import CONFIG_DIR, ROOT

PERIODS_PER_YEAR = 252
BLOCK_LENGTHS = (1, 5, 21, 63)  # 민감도 분석용 평균 블록 길이 (일, 21 ≈ 1개월)
# 메인 백테스트의 전략 순서 (그림 색·행 순서 고정)
MAIN_ORDER = ["spy_buyhold", "equal_weight", "markowitz", "merton_hist", "proposed"]
NEURAL_PAIRS = [("proposed_neural", "proposed"), ("merton_hist_neural", "merton_hist")]


# ------------------------------------------------------------------------------- 재표본


def stationary_indices(n: int, mean_block: float, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """정상 부트스트랩 날짜 인덱스 (n_boot, n).

    매 시점 확률 p = 1/L 로 새 블록을 임의 위치에서 시작하고, 아니면 직전 인덱스 + 1 (원형)을 잇는다.
    L = 1 이면 독립 복원추출과 같다.
    """
    if mean_block < 1:
        raise ValueError("mean_block must be at least 1")
    p = 1.0 / mean_block
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_boot)
    restart = rng.random((n_boot, n)) < p
    fresh = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def annual_sharpe(ex: np.ndarray, axis: int = 0) -> np.ndarray:
    """연율 Sharpe (sd는 ddof=1). metrics.performance_table과 같은 정의다."""
    return ex.mean(axis=axis) / ex.std(axis=axis, ddof=1) * np.sqrt(PERIODS_PER_YEAR)


def max_drawdown(ret: np.ndarray, axis: int = 0) -> np.ndarray:
    """총수익률 경로의 MDD (0 이하). 시작 NAV 1을 고점 후보에 넣는다."""
    ret = np.moveaxis(ret, axis, -1)
    nav = np.cumprod(1.0 + ret, axis=-1)
    peak = np.maximum(np.maximum.accumulate(nav, axis=-1), 1.0)
    return (nav / peak - 1.0).min(axis=-1)


# ------------------------------------------------------------------------------- 해석 기준


def memmel_se(ex_a: np.ndarray, ex_b: np.ndarray) -> float:
    """Memmel(2003) 보정 Jobson-Korkie: 연율 Sharpe 차이의 표준오차 (i.i.d. 정규 가정).

    기간 Sharpe s_a, s_b, 상관 ρ, 표본 수 T에 대해
    Var(ŝ_a - ŝ_b) = [2 - 2ρ + (s_a² + s_b² - 2 s_a s_b ρ²) / 2] / T 이고, 연율화는 sqrt(252)배다.
    """
    T = len(ex_a)
    s_a = ex_a.mean() / ex_a.std(ddof=1)
    s_b = ex_b.mean() / ex_b.std(ddof=1)
    rho = float(np.corrcoef(ex_a, ex_b)[0, 1])
    var = (2.0 - 2.0 * rho + 0.5 * (s_a**2 + s_b**2 - 2.0 * s_a * s_b * rho**2)) / T
    return float(np.sqrt(max(var, 0.0) * PERIODS_PER_YEAR))


def normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def holm(p: pd.Series) -> pd.Series:
    """Holm(1979) 단계적 보정 p값 (단조성 유지, 1에서 자름)."""
    order = p.sort_values().index
    m = len(p)
    adj = pd.Series(np.nan, index=p.index)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------------------- 검정


@dataclass
class BootstrapDraws:
    sharpe: np.ndarray  # (B, k) 재표본 Sharpe
    mdd: np.ndarray  # (B, k) 재표본 경로 MDD


def draw(ret: pd.DataFrame, ex: pd.DataFrame, mean_block: float, n_boot: int, seed: int,
         chunk: int = 500) -> BootstrapDraws:
    """같은 날짜 재표본으로 전략 열 전체의 Sharpe·MDD 분포를 만든다 (메모리 때문에 묶음 단위)."""
    rng = np.random.default_rng(seed)
    R, E = ret.to_numpy(float), ex.to_numpy(float)
    n, k = E.shape
    sr, mdd = np.empty((n_boot, k)), np.empty((n_boot, k))
    for s in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s)
        idx = stationary_indices(n, mean_block, b, rng)
        sr[s:s + b] = annual_sharpe(E[idx], axis=1)
        mdd[s:s + b] = max_drawdown(R[idx], axis=1)
    return BootstrapDraws(sr, mdd)


def pair_table(ex: pd.DataFrame, draws: BootstrapDraws, pairs: list[tuple[str, str]],
               level: float = 0.95) -> pd.DataFrame:
    """쌍 (a, b)마다 Δ = SR_a - SR_b 의 부트스트랩·해석 추론."""
    cols = list(ex.columns)
    obs = annual_sharpe(ex.to_numpy(float))
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for a, b in pairs:
        i, j = cols.index(a), cols.index(b)
        d_hat = float(obs[i] - obs[j])
        d_star = draws.sharpe[:, i] - draws.sharpe[:, j]
        B = len(d_star)
        p_boot = (1 + int(np.sum(np.abs(d_star - d_hat) >= abs(d_hat)))) / (1 + B)
        se_an = memmel_se(ex[a].to_numpy(float), ex[b].to_numpy(float))
        rows.append({
            "a": a, "b": b, "sharpe_a": float(obs[i]), "sharpe_b": float(obs[j]), "diff": d_hat,
            "se_boot": float(d_star.std(ddof=1)),
            # 기본 구간: p값과 같은 검정을 뒤집은 것
            "ci_low": 2 * d_hat - float(np.quantile(d_star, hi_q)),
            "ci_high": 2 * d_hat - float(np.quantile(d_star, lo_q)),
            "p_boot": p_boot,
            "corr": float(np.corrcoef(ex[a], ex[b])[0, 1]),
            "se_memmel": se_an, "p_memmel": normal_two_sided_p(d_hat / se_an) if se_an > 0 else float("nan"),
        })
    out = pd.DataFrame(rows)
    out["p_boot_holm"] = holm(out["p_boot"])
    return out


def strategy_table(ret: pd.DataFrame, ex: pd.DataFrame, draws: BootstrapDraws, level: float = 0.95) -> pd.DataFrame:
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    sr = annual_sharpe(ex.to_numpy(float))
    mdd = max_drawdown(ret.to_numpy(float))
    return pd.DataFrame({
        "strategy": ex.columns,
        "sharpe": sr,
        "sharpe_ci_low": 2 * sr - np.quantile(draws.sharpe, hi_q, axis=0),
        "sharpe_ci_high": 2 * sr - np.quantile(draws.sharpe, lo_q, axis=0),
        "mdd": mdd,
        "mdd_boot_median": np.median(draws.mdd, axis=0),
        "mdd_range_low": np.quantile(draws.mdd, lo_q, axis=0),
        "mdd_range_high": np.quantile(draws.mdd, hi_q, axis=0),
    })


def returns_from_nav(nav: pd.DataFrame, rf_annual: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """NAV 표 -> (일간 총수익률, 일간 초과수익률). 첫 행(시작 NAV)은 버린다."""
    ret = (nav / nav.shift(1) - 1.0).iloc[1:]
    rf = rf_per_period(rf_annual, nav.index).reindex(ret.index)
    ex = ret.sub(rf, axis=0)
    return ret, ex


def run_family(nav: pd.DataFrame, rf_annual: pd.Series, pairs: list[tuple[str, str]], family: str,
               mean_block: float, n_boot: int, seed: int, level: float = 0.95,
               block_lengths: tuple[float, ...] = BLOCK_LENGTHS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """전략 집합 하나: 기준 L의 쌍·전략 표와 L 민감도 표."""
    ret, ex = returns_from_nav(nav, rf_annual)
    draws = draw(ret, ex, mean_block, n_boot, seed)
    pt = pair_table(ex, draws, pairs, level).assign(family=family, mean_block=mean_block, n_boot=n_boot)
    st = strategy_table(ret, ex, draws, level).assign(family=family)
    sens = []
    for L in block_lengths:
        d = draws if L == mean_block else draw(ret, ex, L, n_boot, seed)
        t = pair_table(ex, d, pairs, level)
        sens.append(t[["a", "b", "diff", "se_boot", "ci_low", "ci_high", "p_boot", "p_boot_holm"]]
                    .assign(family=family, mean_block=L))
    return pt, st, pd.concat(sens, ignore_index=True)


def main_pairs(order: list[str]) -> list[tuple[str, str]]:
    """순서상 뒤 전략을 a로: proposed - (나머지 넷), merton_hist - (앞의 셋), ..."""
    n = len(order)
    return [(order[j], order[i]) for j in range(n - 1, 0, -1) for i in range(j - 1, -1, -1)]


# ------------------------------------------------------------------------------- 그림


def plot_pairs(pairs: pd.DataFrame, path: Path) -> None:
    from mfin.experiments import _plot
    import matplotlib.pyplot as plt

    _plot.setup()
    fams = list(dict.fromkeys(pairs["family"]))
    heights = [max(1, (pairs["family"] == f).sum()) for f in fams]
    fig, axes = plt.subplots(len(fams), 1, figsize=(8, 0.42 * sum(heights) + 1.6), sharex=True,
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    L = pairs["mean_block"].iloc[0]
    for ax, fam in zip(axes[:, 0], fams):
        t = pairs[pairs["family"] == fam].reset_index(drop=True)
        y = np.arange(len(t))[::-1]
        ax.axvline(0.0, color=_plot.TEXT_2, linewidth=1.0, zorder=1)
        ax.hlines(y, t["ci_low"], t["ci_high"], color=_plot.SERIES[0], linewidth=2.0, zorder=2)
        ax.plot(t["diff"], y, "o", color=_plot.SERIES[0], markersize=8,
                markeredgecolor=_plot.SURFACE, markeredgewidth=2, zorder=3)
        ax.set_yticks(y, [f"{a} − {b}" for a, b in zip(t["a"], t["b"])])
        ax.set_ylim(-0.6, len(t) - 0.4)
        ax.grid(axis="y", visible=False)
        for yi, (_, r) in zip(y, t.iterrows()):
            ax.annotate(f"p={r['p_boot']:.2f} (Holm {r['p_boot_holm']:.2f})", xy=(1.0, yi),
                        xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=_plot.TEXT_2)
        ax.set_title(f"{fam} strategies", loc="left", fontsize=10)
    axes[-1, 0].set_xlabel("difference in annualized Sharpe ratio (a − b)")
    fig.suptitle(f"Sharpe ratio differences, 2021–2025: point estimate and 95% CI\n"
                 f"(stationary bootstrap, mean block {L:g} days, {int(pairs['n_boot'].iloc[0]):,} resamples)",
                 fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(right=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------- 실행


def main() -> None:
    from mfin.backtest.rolling import BacktestConfig, load_data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "main.toml")
    ap.add_argument("--nav", type=Path, default=ROOT / "results" / "backtest" / "main" / "nav.csv")
    ap.add_argument("--neural-nav", type=Path, default=ROOT / "results" / "module_b" / "deeponet_backtest_nav.csv",
                    help="engine vs DeepONet NAV table (skipped if missing)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "backtest" / "bootstrap")
    ap.add_argument("--block", type=float, default=21.0, help="mean block length in trading days")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = BacktestConfig.from_toml(args.config)
    rf = load_data(cfg).rf
    families = []
    nav = pd.read_csv(args.nav, index_col="date", parse_dates=True)
    order = [s for s in MAIN_ORDER if s in nav.columns] + [s for s in nav.columns if s not in MAIN_ORDER]
    families.append(("main", nav[order], main_pairs(order)))
    if args.neural_nav.exists():
        nn = pd.read_csv(args.neural_nav, index_col="date", parse_dates=True)
        families.append(("engine vs DeepONet", nn, [p for p in NEURAL_PAIRS if set(p) <= set(nn.columns)]))

    pts, sts, sens = [], [], []
    for fam, nav_f, pairs in families:
        print(f"== {fam}: {len(nav_f) - 1} daily returns, {len(pairs)} pairs ==", flush=True)
        pt, st, se = run_family(nav_f, rf, pairs, fam, args.block, args.n_boot, args.seed)
        pts.append(pt), sts.append(st), sens.append(se)
    pairs_t, strat_t, sens_t = (pd.concat(x, ignore_index=True) for x in (pts, sts, sens))

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    pairs_t.to_csv(out / "pairs.csv", index=False)
    strat_t.to_csv(out / "strategies.csv", index=False)
    sens_t.to_csv(out / "block_sensitivity.csv", index=False)
    plot_pairs(pairs_t, out / "sharpe_diff.png")

    pd.set_option("display.width", 180)
    print("\n== Sharpe differences (a - b) ==")
    print(pairs_t[["family", "a", "b", "diff", "se_boot", "ci_low", "ci_high", "p_boot", "p_boot_holm",
                   "se_memmel", "p_memmel"]].round(3).to_string(index=False))
    print("\n== per strategy (mdd in percent) ==")
    fmt = strat_t.copy()
    for c in ["mdd", "mdd_boot_median", "mdd_range_low", "mdd_range_high"]:
        fmt[c] = 100 * fmt[c]
    print(fmt.round(3).to_string(index=False))
    print("\n== block length sensitivity: bootstrap p-value ==")
    print(sens_t.assign(pair=sens_t["a"] + " - " + sens_t["b"])
          .pivot_table(index=["family", "pair"], columns="mean_block", values="p_boot", sort=False)
          .round(3).to_string())
    print(f"\nsaved to {out}", flush=True)


if __name__ == "__main__":
    main()
