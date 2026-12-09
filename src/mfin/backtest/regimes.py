"""국면별 백테스트: 상승·횡보·하락장에서 사후적으로 고른 구간마다 같은 설정으로 다시 돌린다.

    python -m mfin.backtest.regimes --config configs/main.toml
    python -m mfin.backtest.regimes --config configs/main.toml --windows bear_2008,bear_2022

기준 설정(main.toml: γ=5, $1M, AC 체결, 월간)에서 백테스트 기간만 바꾼다. 구간마다 $1M 현금에서
새로 시작한다. 구간은 SPY의 사후 성과로 골랐지만, 전략은 리밸런싱 시점에 t-1까지의 데이터만 쓰므로
구간 선택이 전략의 결정에 미래 정보를 주지는 않는다 (구간 선택은 평가 표본을 고르는 일일 뿐이다).

판정 규칙 (SPY 매수 후 보유의 CAGR과 MDD, :func:`classify`)
- bull:     CAGR >= +15% 이고 MDD > -10%
- bear:     CAGR <= -15% 이고 MDD <= -20%
- sideways: |CAGR| <= 5% 이고 MDD > -20%
- 그 밖:    unclassified (전체 구간 full_2006_25가 여기에 속한다)

한계
- 캐시 데이터가 2005-01-03부터라 첫 리밸런싱 전 253행(추정 창 252일 + 1)을 채우면 2006-01-04 이후만
  시작할 수 있다. 그래서 전체 구간은 2006-02-01(월초 첫 거래일)부터다.
- VIX 기간구조는 ^VIX3M 2006-07, ^VIX6M 2008-01, ^VIX9D 2011-01부터 있고 ^VIX1Y는 비어 있다.
  proposed의 선도변동성 마디는 2008년 이전 1~2개, 2008~2010년 3개, 2011년부터 4개다
  (windows.csv의 vix_tenors_min/max).
- 구간이 12~24개월로 짧아 구간별 Sharpe의 표본 오차가 크다. 순위가 아니라 국면에 따른 경향으로 읽는다.

결과 (results/backtest/regimes/)
- <구간 id>/: :func:`mfin.backtest.rolling.save_results`와 같은 형식 (metrics, nav, weights, costs, 그림)
- windows.csv: 구간 정의, SPY의 CAGR·MDD·연변동성, 판정 라벨, 쓸 수 있던 VIX 만기 수
- summary.csv: 구간 x 전략 성과표
- pivot_cagr.csv, pivot_sharpe.csv, pivot_mdd.csv: 구간(행) x 전략(열)
- spy_windows.png, nav_grid.png, metrics_by_window.png
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.backtest.ablation import STRATEGY_ORDER, _color
from mfin.backtest.metrics import cagr, drawdown
from mfin.backtest.rolling import (
    BacktestConfig,
    BacktestData,
    StrategyResult,
    load_data,
    metrics_table,
    run_backtest,
    save_results,
)
from mfin.paths import CONFIG_DIR, ROOT

REGIME_ORDER = ("bull", "sideways", "bear")
FULL = "full"  # 모든 국면을 섞은 기준 구간의 regime 값


@dataclass(frozen=True)
class RegimeWindow:
    id: str
    regime: str  # "bull" | "sideways" | "bear" | "full"
    start: str
    end: str
    note: str = ""

    @property
    def years(self) -> str:
        """그림 라벨용 연도 표기: 2011, 2013–14, 2007–09."""
        a, b = self.start[:4], self.end[:4]
        return a if a == b else f"{a}–{b[2:]}"

    @property
    def label(self) -> str:
        return f"{self.regime}\n{self.years}"


# 국면마다 성격이 다른 두 구간. SPY 실측치(CAGR, MDD, 연변동성)는 windows.csv에 다시 계산해 남긴다
WINDOWS: tuple[RegimeWindow, ...] = (
    RegimeWindow("bull_2013_14", "bull", "2013-01-01", "2014-12-31", "steady low-volatility rally"),
    RegimeWindow("bull_2020_21", "bull", "2020-04-01", "2021-12-31", "recovery rally right after the COVID crash"),
    RegimeWindow("side_2011", "sideways", "2011-01-01", "2011-12-31", "volatile range (Aug 2011 sell-off and rebound)"),
    RegimeWindow("side_2015_16", "sideways", "2015-01-01", "2016-06-30", "range-bound (Aug 2015, Jan 2016 corrections)"),
    RegimeWindow("bear_2008", "bear", "2007-11-01", "2009-02-28", "global financial crisis"),
    RegimeWindow("bear_2022", "bear", "2022-01-01", "2022-12-31", "rate-hike bear market"),
    RegimeWindow("full_2006_25", FULL, "2006-02-01", "2025-12-31", "full sample, all regimes"),
)


def classify(cagr_: float, mdd: float) -> str:
    """SPY의 CAGR과 MDD(0 이하)로 국면을 판정한다 (모듈 docstring의 규칙)."""
    if cagr_ >= 0.15 and mdd > -0.10:
        return "bull"
    if cagr_ <= -0.15 and mdd <= -0.20:
        return "bear"
    if abs(cagr_) <= 0.05 and mdd > -0.20:
        return "sideways"
    return "unclassified"


def select_windows(ids: str | None, windows: tuple[RegimeWindow, ...] = WINDOWS) -> list[RegimeWindow]:
    """쉼표로 구분한 id 목록으로 구간을 고른다 (None이면 전부)."""
    if not ids:
        return list(windows)
    by_id = {w.id: w for w in windows}
    out = []
    for i in (s.strip() for s in ids.split(",")):
        if i not in by_id:
            raise ValueError(f"unknown window {i!r}; choose from {list(by_id)}")
        out.append(by_id[i])
    return out


def window_table(windows: list[RegimeWindow], data: BacktestData, bench: str) -> pd.DataFrame:
    """구간 정의 + SPY 가격으로 다시 계산한 CAGR·MDD·연변동성과 판정 라벨, VIX 만기 수.

    SPY는 구간 첫 거래일 종가부터 잰다. 전략이 첫 리밸런싱일 종가에 처음 매수하므로, 전략이 실제로
    노출된 기간과 같다 (spy_buyhold와는 첫 매수 비용 5bp 정도만 다르다).
    """
    px = data.prices[bench]
    rows = []
    for w in windows:
        s = px.loc[w.start:w.end]
        g, mdd = cagr(s), float(drawdown(s).min())
        vol = float(s.pct_change().std(ddof=1) * np.sqrt(252))
        row = {"window": w.id, "regime": w.regime, "start": w.start, "end": w.end, "note": w.note,
               "trading_days": len(s), "spy_cagr": g, "spy_mdd": mdd, "spy_vol": vol,
               "spy_label": classify(g, mdd)}
        if data.vix is not None:
            n = data.vix.loc[s.index].notna().sum(axis=1)
            row["vix_tenors_min"], row["vix_tenors_max"] = int(n.min()), int(n.max())
        rows.append(row)
    return pd.DataFrame(rows)


def run_regimes(base: BacktestConfig, data: BacktestData, windows: list[RegimeWindow],
                verbose: bool = True) -> tuple[dict[str, dict[str, StrategyResult]], pd.DataFrame]:
    """구간마다 기간만 바꿔 전략을 모두 돌린다. (구간별 결과, 구간 x 전략 긴 성과표)를 돌려준다."""
    results, frames = {}, []
    for k, w in enumerate(windows):
        cfg = replace(base, start=w.start, end=w.end)
        t0 = time.perf_counter()
        res = run_backtest(cfg, data, verbose=False)
        tab = metrics_table(res, data).reset_index(names="strategy")
        for j, (col, val) in enumerate([("window", w.id), ("regime", w.regime), ("start", w.start), ("end", w.end)]):
            tab.insert(j, col, val)
        results[w.id] = res
        frames.append(tab)
        if verbose:
            print(f"[{k + 1}/{len(windows)}] {w.id}: {w.start} to {w.end}  "
                  f"({time.perf_counter() - t0:.1f} s)", flush=True)
    return results, pd.concat(frames, ignore_index=True)


def pivot(summary: pd.DataFrame, value: str, windows: list[RegimeWindow]) -> pd.DataFrame:
    """구간(행, WINDOWS 순서) x 전략(열, 메인 백테스트 순서) 표."""
    t = summary.pivot(index="window", columns="strategy", values=value)
    cols = [s for s in STRATEGY_ORDER if s in t.columns] + [s for s in t.columns if s not in STRATEGY_ORDER]
    return t.reindex(index=[w.id for w in windows], columns=cols)


# ------------------------------------------------------------------------------- 그림


def plot_spy_windows(px: pd.Series, windows: list[RegimeWindow], path: Path) -> None:
    """SPY 가격(로그 축) 위에 국면 구간을 음영으로 표시한다. 국면은 색이 아니라 직접 라벨로 구분한다."""
    from mfin.experiments import _plot
    import matplotlib.pyplot as plt

    _plot.setup()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(px.index, px.to_numpy(), color=_plot.SERIES[0], linewidth=1.5)
    ax.set_yscale("log")
    from matplotlib.ticker import FormatStrFormatter, NullFormatter

    ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    trans = ax.get_xaxis_transform()  # x는 날짜, y는 축 비율
    for w in windows:
        if w.regime == FULL:
            continue
        a, b = pd.Timestamp(w.start), pd.Timestamp(w.end)
        ax.axvspan(a, b, color=_plot.CASH, alpha=0.35, linewidth=0)
        ax.text(a + (b - a) / 2, 0.97, w.label, transform=trans, ha="center", va="top", fontsize=8,
                color=_plot.TEXT_2)
    ax.set_xlim(px.index[0], px.index[-1])
    ax.set_ylabel("SPY adjusted close (log scale)")
    ax.set_title("Backtest windows by market regime (shaded)")
    _plot.save(fig, path)


def plot_nav_grid(results: dict[str, dict[str, StrategyResult]], windows: list[RegimeWindow], path: Path) -> None:
    """국면별 소형 다중 그림: 열 = 국면(bull, sideways, bear), 행 = 그 국면의 구간. 전략마다 $1 성장."""
    from mfin.experiments import _plot
    import matplotlib.pyplot as plt

    groups = {r: [w for w in windows if w.regime == r] for r in REGIME_ORDER}
    groups = {r: ws for r, ws in groups.items() if ws}
    if not groups:
        return
    _plot.setup()
    ncol, nrow = len(groups), max(len(ws) for ws in groups.values())
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow + 0.6), squeeze=False)
    handles = {}
    for c, (regime, ws) in enumerate(groups.items()):
        for r in range(nrow):
            ax = axes[r, c]
            if r >= len(ws):
                ax.axis("off")
                continue
            w = ws[r]
            res = results[w.id]
            for s in [s for s in STRATEGY_ORDER if s in res]:
                nav = res[s].nav_net
                color, marker = _color(s)
                (h,) = ax.plot(nav.index, nav / nav.iloc[0], color=color, marker=marker,
                               markevery=max(1, len(nav) // 8), markersize=5, linewidth=1.5, label=s)
                handles[s] = h
            ax.axhline(1.0, color=_plot.TEXT_2, linewidth=0.8, linestyle="--")
            ax.set_title(f"{regime}: {w.start[:7]} to {w.end[:7]}", fontsize=10)
            if c == 0:
                ax.set_ylabel("growth of $1")
            ax.tick_params(axis="x", labelsize=8)
            for lab in ax.get_xticklabels():
                lab.set_rotation(30)
                lab.set_ha("right")
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Net asset value in each regime window (each window starts from cash)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metrics_by_window(summary: pd.DataFrame, windows: list[RegimeWindow], path: Path) -> None:
    """구간별 Sharpe(위)와 MDD(아래). 전략은 색 + 마커, 같은 구간 안에서 옆으로 조금씩 비켜 놓는다."""
    from mfin.experiments import _plot
    import matplotlib.pyplot as plt

    _plot.setup()
    sharpe, mdd = pivot(summary, "sharpe", windows), pivot(summary, "mdd", windows)
    strategies = list(sharpe.columns)
    x = np.arange(len(windows))
    offsets = np.linspace(-0.28, 0.28, len(strategies)) if len(strategies) > 1 else np.zeros(1)
    fig, axes = plt.subplots(2, 1, figsize=(max(7.0, 1.3 * len(windows) + 1.5), 6.4), sharex=True)
    for ax, (tab, scale, label) in zip(axes, [(sharpe, 1.0, "Sharpe ratio"), (mdd, 100.0, "max drawdown (%)")]):
        for s, dx in zip(strategies, offsets):
            color, marker = _color(s)
            ax.plot(x + dx, scale * tab[s].to_numpy(), linestyle="none", color=color, marker=marker,
                    markersize=7, label=s)
        ax.axhline(0.0, color=_plot.TEXT_2, linewidth=0.8)
        # 국면이 바뀌는 곳에 옅은 세로선
        for i in range(1, len(windows)):
            if windows[i].regime != windows[i - 1].regime:
                ax.axvline(i - 0.5, color=_plot.GRID, linewidth=1.2)
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(x, [w.label for w in windows])
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    axes[0].set_title("Risk-adjusted return and drawdown by regime window")
    _plot.save(fig, path)


# ------------------------------------------------------------------------------- 실행


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "main.toml")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "backtest" / "regimes")
    ap.add_argument("--windows", type=str, default=None, help="comma-separated window ids (default: all)")
    args = ap.parse_args()
    base = BacktestConfig.from_toml(args.config)
    windows = select_windows(args.windows)
    data = load_data(base)

    wt = window_table(windows, data, base.benchmark)
    for _, row in wt.iterrows():
        if row["regime"] != FULL and row["spy_label"] != row["regime"]:
            warnings.warn(f"{row['window']}: SPY says {row['spy_label']!r}, window is tagged {row['regime']!r}",
                          stacklevel=1)

    results, summary = run_regimes(base, data, windows)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    wt.to_csv(out / "windows.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    tables = {v: pivot(summary, v, windows) for v in ("cagr", "sharpe", "mdd")}
    for v, t in tables.items():
        t.to_csv(out / f"pivot_{v}.csv", index_label="window")
    for w in windows:
        save_results(results[w.id], summary[summary["window"] == w.id].set_index("strategy")
                     .drop(columns=["window", "regime", "start", "end"]), out / w.id, base.rebalance)
    plot_spy_windows(data.prices[base.benchmark], windows, out / "spy_windows.png")
    plot_nav_grid(results, windows, out / "nav_grid.png")
    plot_metrics_by_window(summary, windows, out / "metrics_by_window.png")

    pd.set_option("display.width", 180)
    show = wt[["window", "regime", "start", "end", "spy_cagr", "spy_mdd", "spy_vol", "spy_label"]].copy()
    for c in ["spy_cagr", "spy_mdd", "spy_vol"]:
        show[c] = (100 * show[c]).round(1)
    print(f"\nbase: gamma={base.gamma:g}, AUM=${base.initial_nav:,.0f}, execution={base.execution_mode}, "
          f"{base.rebalance} rebalancing")
    print("\n== windows (percent: spy_cagr, spy_mdd, spy_vol) ==")
    print(show.to_string(index=False))
    print("\n== CAGR (%) ==")
    print((100 * tables["cagr"]).round(2).to_string())
    if "spy_buyhold" in tables["cagr"]:
        print("\n== CAGR minus SPY buy-and-hold (%p) ==")
        print((100 * tables["cagr"].sub(tables["cagr"]["spy_buyhold"], axis=0))
              .drop(columns="spy_buyhold").round(2).to_string())
    print("\n== Sharpe ratio ==")
    print(tables["sharpe"].round(3).to_string())
    print("\n== max drawdown (%) ==")
    print((100 * tables["mdd"]).round(2).to_string())
    for w in windows:
        d = results[w.id].get("proposed")
        if d is not None and "vol_source" in d.diagnostics:
            print(f"{w.id}: proposed vol source counts {d.diagnostics['vol_source'].value_counts().to_dict()}")
    print(f"\nsaved to {out}", flush=True)


if __name__ == "__main__":
    main()
