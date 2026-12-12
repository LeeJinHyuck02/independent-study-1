"""변동성 입력(VIX vs EWMA)이 Merton 비중과 성과에 주는 효과를 저장된 백테스트 결과로 분석한다.

proposed와 merton_hist는 기대수익과 상관 구조가 같고 시장 분산의 크기만 다르다. 공분산이
Σ_prop = Σ_hist / c_t 꼴이면 QP의 KKT 조건에서 예산 제약이 걸리지 않는 한 해가 정확히 c_t배가 된다.

    π_prop = c_t π_hist,   c_t = (σ_EWMA / σ_VIX)^2   (σ는 보유 기간 평균 선도변동성)

비중을 한 달 동안 고정(월중 매수 후 보유)하면 그 달의 초과수익 x = Σ π_i (R_i - R_f)는 비중에 선형이다.
따라서 비용 전 월 초과수익은 y_t = c_t x_t이고, c_t가 상수면 두 전략의 (월 수익률) Sharpe는 같다.
Sharpe 차이는 c_t의 시간 변화에서만 생기며, 이를 두 부분으로 나눈다.

1) 산포 효과: c_t를 달 사이에 무작위로 섞으면(수익률과의 관계를 끊으면) Sharpe는 평균적으로
   SR(x) * E[c] / sqrt(E[c^2]) 근처로 떨어진다. c가 출렁이는 것 자체가 잡음 레버리지이기 때문이다.
2) 타이밍 효과: 실제 Sharpe와 섞은 c_t의 평균 Sharpe의 차이. c_t와 수익률의 관계에서 나온다.
   섞은 분포에서 실제 값 이하가 나올 비율을 한쪽 p값으로 낸다(순열 검정).

가격·금리는 캐시에서 읽고(백테스트를 다시 돌리지 않는다), 비중·진단값은 <dir>의 저장된 결과를 읽는다.

    python -m mfin.backtest.vol_input
    python -m mfin.backtest.vol_input --dir results/backtest/regimes/full_2006_25

결과: <dir>/vol_input.csv (리밸런싱별), <dir>/vol_input_summary.csv (metric, value)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.paths import CONFIG_DIR, RESULTS_DIR

ASSETS = ["XLK", "XLF", "XLV", "XLE", "XLU"]
N_PERM = 20_000


def monthly_excess(w: pd.DataFrame, prices: pd.DataFrame, rf: pd.Series, end: pd.Timestamp) -> np.ndarray:
    """리밸런싱일 a의 종가에 비중 w로 사서 다음 리밸런싱일 b의 종가까지 보유한 초과수익 (비용 전).

    R_f는 백테스트와 같은 방식(전날 연속복리 금리 x 달력일 / 365)으로 구간 동안 쌓은 값이다.
    """
    idx, dates = prices.index, list(w.index)
    out = []
    for k, a in enumerate(dates):
        b = dates[k + 1] if k + 1 < len(dates) else end
        ia, ib = idx.get_loc(a), idx.get_loc(b)
        R = prices.iloc[ib][w.columns] / prices.iloc[ia][w.columns] - 1
        dt = np.diff(idx[ia : ib + 1].values).astype("timedelta64[D]").astype(float)
        Rf = np.expm1((rf.iloc[ia:ib].to_numpy() * dt / 365.0).sum())
        out.append(float((w.loc[a] * (R - Rf)).sum()))
    return np.array(out)


def sharpe_m(r: np.ndarray) -> float:
    """월 수익률의 연율 Sharpe (sqrt(12))."""
    return float(r.mean() / r.std(ddof=1) * np.sqrt(12))


def decompose(c: np.ndarray, x: np.ndarray, y: np.ndarray, n_perm: int = N_PERM, seed: int = 0) -> dict[str, float]:
    """SR(y) - SR(x)를 산포 효과와 타이밍 효과로 나눈다 (c를 섞는 순열로)."""
    rng = np.random.default_rng(seed)
    sr_cx = sharpe_m(c * x)
    perm = np.array([sharpe_m(rng.permutation(c) * x) for _ in range(n_perm)])
    return {
        "sr_m_hist": sharpe_m(x),
        "sr_m_prop": sharpe_m(y),
        "sr_m_c_times_x": sr_cx,
        "max_abs_y_minus_cx": float(np.abs(y - c * x).max()),
        "c_mean": float(c.mean()),
        "c_cv": float(c.std(ddof=1) / c.mean()),
        "dispersion_factor_theory": float(c.mean() / np.sqrt((c**2).mean())),  # E[c]/sqrt(E[c^2])
        "sr_m_perm_mean": float(perm.mean()),
        "sr_m_perm_q025": float(np.quantile(perm, 0.025)),
        "sr_m_perm_q975": float(np.quantile(perm, 0.975)),
        "dispersion_effect": float(perm.mean() - sharpe_m(x)),
        "timing_effect": float(sr_cx - perm.mean()),
        "timing_p_one_sided": float((perm <= sr_cx).mean()),
        "corr_c_x": float(np.corrcoef(c, x)[0, 1]),
        "corr_c_x2": float(np.corrcoef(c, x**2)[0, 1]),
        "x_mean_low_c": float(x[c < np.median(c)].mean()),
        "x_mean_high_c": float(x[c >= np.median(c)].mean()),
    }


def analyze(d: Path, prices: pd.DataFrame, rf: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``d``(백테스트 결과 폴더)에서 proposed와 merton_hist를 비교한 표 두 개를 만든다."""
    dp = pd.read_csv(d / "diagnostics_proposed.csv", parse_dates=["date"]).set_index("date")
    dh = pd.read_csv(d / "diagnostics_merton_hist.csv", parse_dates=["date"]).set_index("date")
    wp = pd.read_csv(d / "weights_proposed.csv", parse_dates=["date"]).set_index("date")[ASSETS]
    wh = pd.read_csv(d / "weights_merton_hist.csv", parse_dates=["date"]).set_index("date")[ASSETS]
    nav = pd.read_csv(d / "nav.csv", parse_dates=[0], index_col=0)

    dates = dp.index
    ratio_var = (dh["sigma_fwd_1m"] / dp["sigma_fwd_1m"]) ** 2  # 이론상 비중 비율 c_t
    ratio_risky = (1 - dp["cash"]) / (1 - dh["cash"])  # 실제 위험자산 비중 비율
    # 예산 제약이 걸리지 않은 날짜에서 자산별 비례 관계의 최대 이탈
    free = ~(dp["budget_active"].astype(bool) | dh["budget_active"].astype(bool))
    dev = (wp.loc[dates] - wh.loc[dates].mul(ratio_var, axis=0)).abs().max(axis=1)

    end = nav.index[-1]
    x = monthly_excess(wh.loc[dates], prices, rf, end)  # Merton-EWMA 월 초과수익 (비용 전)
    y = monthly_excess(wp.loc[dates], prices, rf, end)  # 제안
    c = ratio_risky.to_numpy()  # 실제 비중 비율 (예산 제약이 걸린 달도 실제 값)

    rows = pd.DataFrame(
        {
            "sigma_vix": dp["sigma_fwd_1m"],
            "sigma_ewma": dh["sigma_fwd_1m"],
            "c_theory": ratio_var,
            "c_risky": ratio_risky,
            "max_weight_dev": dev,
            "budget_free": free,
            "excess_hist": x,
            "excess_prop": y,
        },
        index=dates,
    )
    summary = {
        "n_rebalances": len(rows),
        "sigma_vix_mean": rows["sigma_vix"].mean(),
        "sigma_ewma_mean": rows["sigma_ewma"].mean(),
        "share_vix_above_ewma": float((rows["sigma_vix"] > rows["sigma_ewma"]).mean()),
        "cash_prop_mean": dp["cash"].mean(),
        "cash_hist_mean": dh["cash"].mean(),
        "c_median": float(np.median(c)),
        "c_min": float(c.min()),
        "c_max": float(c.max()),
        "max_weight_dev_budget_free": float(dev[free].max()),
        "n_budget_free": int(free.sum()),
        **decompose(c, x, y),
    }
    return rows, pd.DataFrame({"metric": list(summary), "value": list(summary.values())})


def main() -> None:
    from mfin.backtest.rolling import BacktestConfig, load_data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=RESULTS_DIR / "backtest" / "main",
                    help="folder with diagnostics_*, weights_*, nav.csv of a backtest run")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "main.toml", help="config for prices and rates")
    args = ap.parse_args()
    data = load_data(BacktestConfig.from_toml(args.config))
    rf = data.rf.reindex(data.prices.index).fillna(0.0)
    rows, summary = analyze(args.dir, data.prices, rf)
    rows.to_csv(args.dir / "vol_input.csv", index_label="date")
    summary.to_csv(args.dir / "vol_input_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"saved -> {args.dir / 'vol_input.csv'}, {args.dir / 'vol_input_summary.csv'}")


if __name__ == "__main__":
    main()
