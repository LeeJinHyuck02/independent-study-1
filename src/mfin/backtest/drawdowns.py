"""최대낙폭 분석: 하락 구간별 손실, 고정 비중과의 비교, MDD 차이의 부트스트랩.

    python -m mfin.backtest.drawdowns

저장된 2006–2025년 백테스트(results/backtest/regimes/full_2006_25/)를 읽고 백테스트를 다시 돌리지 않는다.

현금이 많은 전략은 낙폭이 작은 것이 당연하다. 그래서 제안 전략의 MDD를 두 부분으로 나눈다.

    SPY -> 고정 비중      : 평균 노출이 낮은 효과
    고정 비중 -> 제안     : 노출을 시장 상태에 따라 바꾼 효과

고정 비중은 SPY를 일정한 비율(제안의 평균 노출 또는 제안과 변동성이 같아지는 비율)로, 나머지를 현금으로 두고
제안과 같은 날 리밸런싱하는 전략이다. 비율은 사후에 정한 값이고 거래비용은 0으로 둔다(비교 대상에 유리하다).

결과: results/backtest/drawdowns/
- summary.csv     전략별 CAGR, 변동성, Sharpe, MDD, MDD/변동성, Calmar, 최장 회복 기간
- episodes.csv    SPY가 고점 대비 10% 이상 하락한 구간마다 고점 -> 저점 수익률과 노출
- yearly.csv      연도별 MDD
- bootstrap.csv   같은 날짜로 재표본한 경로에서 제안과 비교 대상의 MDD 차이
- fixed_mix.csv   평균 노출이 같은 고정 비중의 순자산 (그림용)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.backtest.bootstrap import draw
from mfin.backtest.metrics import cagr, drawdown, rf_per_period
from mfin.backtest.rolling import BacktestConfig, load_data
from mfin.paths import CONFIG_DIR, RESULTS_DIR

SRC = RESULTS_DIR / "backtest" / "regimes" / "full_2006_25"
OUT = RESULTS_DIR / "backtest" / "drawdowns"
BENCH = "spy_buyhold"
MIX, MIX_VOL = "fixed_exposure", "fixed_vol"


def fixed_mix(bench_ret: pd.Series, rf_ret: pd.Series, dates: pd.DatetimeIndex, weight: float) -> pd.Series:
    """벤치마크 ``weight``, 나머지 현금. ``dates``의 종가에 비율을 맞추고 그 사이에는 거래하지 않는다 (비용 0)."""
    days = set(dates)
    risky, cash, out = 0.0, 1.0, []
    for t, rb, rf in zip(bench_ret.index, bench_ret.to_numpy(), rf_ret.to_numpy()):
        risky, cash = risky * (1.0 + rb), cash * (1.0 + rf)
        v = risky + cash
        if t in days:
            risky, cash = weight * v, (1.0 - weight) * v
        out.append(v)
    return pd.Series(out, index=bench_ret.index)


def episodes(nav: pd.Series, threshold: float = 0.10) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """고점에서 ``threshold`` 이상 떨어진 구간의 (고점, 저점). 고점을 회복해야 다음 구간이 시작된다."""
    peaks = nav.index[nav >= nav.cummax()]
    out = []
    for a, b in zip(peaks, list(peaks[1:]) + [nav.index[-1]]):
        seg = nav[a:b]
        if seg.min() / nav[a] - 1.0 <= -threshold:
            out.append((a, seg.idxmin()))
    return out


def longest_underwater(nav: pd.Series) -> int:
    """직전 고점부터 회복 직전 거래일까지의 가장 긴 기간 (달력일)."""
    day = nav.index.to_series()
    peak = day.where(nav >= nav.cummax()).ffill()
    return int((day - peak).dt.days.max())


def summary_table(nav: pd.DataFrame, rf_ret: pd.Series) -> pd.DataFrame:
    rows = {}
    for s in nav:
        r = (nav[s] / nav[s].shift(1) - 1.0).iloc[1:]
        ex = r - rf_ret.reindex(r.index)
        vol, mdd, g = float(r.std() * np.sqrt(252)), float(drawdown(nav[s]).min()), cagr(nav[s])
        rows[s] = {"cagr": g, "ann_vol": vol, "sharpe": float(ex.mean() / ex.std() * np.sqrt(252)), "mdd": mdd,
                   "mdd_per_vol": -mdd / vol, "calmar": -g / mdd, "underwater_days": longest_underwater(nav[s])}
    return pd.DataFrame(rows).T


def episode_table(nav: pd.DataFrame, risky: pd.DataFrame, threshold: float = 0.10) -> pd.DataFrame:
    """구간마다 전략별 고점 -> 저점 수익률. 노출은 고점 시점에 적용 중이던 값, 구간 중 최솟값과 일평균이다."""
    daily = risky.reindex(nav.index).ffill()
    rows = []
    for a, b in episodes(nav[BENCH], threshold):
        row = {"peak": a.date(), "trough": b.date(), **(nav.loc[b] / nav.loc[a] - 1.0).to_dict()}
        for s in risky:
            w = daily.loc[a:b, s]
            row |= {f"risky_start_{s}": w.iloc[0], f"risky_min_{s}": w.min(), f"risky_mean_{s}": w.mean()}
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mdd(nav: pd.DataFrame, rf_ret: pd.Series, target: str, others: list[str], blocks=(21, 63, 126),
                  n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """MDD(target) - MDD(other)의 95% 구간과 target의 낙폭이 더 작은 경로의 비율 (양수 = target이 낫다)."""
    ret = (nav / nav.shift(1) - 1.0).iloc[1:]
    ex = ret.sub(rf_ret.reindex(ret.index), axis=0)
    rows = []
    for L in blocks:
        mdd = pd.DataFrame(draw(ret, ex, L, n_boot, seed).mdd, columns=ret.columns)
        for o in others:
            d = mdd[target] - mdd[o]
            lo, med, hi = np.quantile(d, [0.025, 0.5, 0.975])
            rows.append({"mean_block": L, "other": o, "diff": float(drawdown(nav[target]).min() - drawdown(nav[o]).min()),
                         "ci_low": lo, "median": med, "ci_high": hi, "share_smaller": float((d > 0).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=SRC, help="saved backtest folder")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    nav = pd.read_csv(args.src / "nav.csv", parse_dates=["date"], index_col="date")
    nav = nav / nav.iloc[0]
    weights = pd.DataFrame({s: 1.0 - pd.read_csv(args.src / f"weights_{s}.csv", parse_dates=["date"], index_col="date")["CASH"]
                            for s in nav})
    risky = weights[["merton_hist", "proposed"]]
    data = load_data(BacktestConfig.from_toml(CONFIG_DIR / "main.toml"))
    rf_ret = rf_per_period(data.rf, nav.index)
    spy = data.prices["SPY"].reindex(nav.index).pct_change().fillna(0.0)

    w_exp = float(risky["proposed"].mean())
    vol = (nav / nav.shift(1) - 1.0).std()
    w_vol = float(vol["proposed"] / vol[BENCH])
    nav[MIX] = fixed_mix(spy, rf_ret, risky.index, w_exp)
    nav[MIX_VOL] = fixed_mix(spy, rf_ret, risky.index, w_vol)
    nav[[MIX, MIX_VOL]].to_csv(args.out / "fixed_mix.csv", index_label="date")

    tab = summary_table(nav, rf_ret)
    tab["mean_risky"] = pd.Series({**weights.mean().to_dict(), MIX: w_exp, MIX_VOL: w_vol})
    tab.to_csv(args.out / "summary.csv", index_label="strategy")
    ep = episode_table(nav, risky)
    ep.to_csv(args.out / "episodes.csv", index=False)
    yr = nav.groupby(nav.index.year).apply(lambda g: drawdown(g).min())
    yr.to_csv(args.out / "yearly.csv", index_label="year")
    bs = bootstrap_mdd(nav, rf_ret, "proposed", [BENCH, MIX, MIX_VOL, "merton_hist"], n_boot=args.n_boot)
    bs.to_csv(args.out / "bootstrap.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(tab.round(3).to_string())
        print((100 * ep.drop(columns=["peak", "trough"])).round(1).assign(peak=ep["peak"], trough=ep["trough"]).to_string())
        print(bs.round(3).to_string())
    deep = yr[BENCH] <= -0.15
    for name, sel in (("SPY yearly MDD >= 15%", deep), ("other years", ~deep)):
        y = yr[sel]
        print(f"{name}: {len(y)} years, proposed smaller than fixed exposure in {(y['proposed'] > y[MIX]).sum()}, "
              f"than SPY in {(y['proposed'] > y[BENCH]).sum()}")


if __name__ == "__main__":
    main()
