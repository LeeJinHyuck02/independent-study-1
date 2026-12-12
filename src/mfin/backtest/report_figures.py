"""최종 보고서 4절(백테스트)에 넣는 그림과 표를 저장된 결과로 만든다.

백테스트를 다시 돌리지 않고 results/backtest/ 아래 CSV만 읽는다. 그림은 본문 폭(6.3in)에 맞는
실제 크기로 그려 PDF(벡터)로 저장하므로, LaTeX에서 줄이지 않고 그대로 넣는다.

    python -m mfin.backtest.report_figures

결과: results/backtest/report/
- nav_main.pdf       2021–2025 순자산 (main/nav.csv)
- vol_weights.pdf    변동성 입력(VIX vs EWMA)과 위험자산 비중, 데이터는 vol_weights.csv
- regime_nav.pdf     국면별 여섯 구간의 순자산 (regimes/<구간>/nav.csv)
- regime_table.csv   구간 × 전략의 Sharpe와 MDD (보고서 표의 출처)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.backtest.ablation import STRATEGY_ORDER, _color
from mfin.backtest.regimes import FULL, REGIME_ORDER, WINDOWS, pivot
from mfin.paths import RESULTS_DIR

WIDTH = 6.3  # 본문 폭 (inch)
WHITE = "#ffffff"
# 그림 범례에 쓰는 이름 (보고서 본문: SPY, 1/N, Markowitz, Merton-EWMA, 제안)
NAMES = {
    "spy_buyhold": "SPY",
    "equal_weight": "1/N",
    "markowitz": "Markowitz",
    "merton_hist": "Merton (EWMA)",
    "proposed": "Proposed (VIX)",
}


def _setup():
    from mfin.experiments import _plot
    import matplotlib.pyplot as plt

    _plot.setup(surface=WHITE)
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "lines.linewidth": 1.3,
            "lines.solid_joinstyle": "round",
            "lines.solid_capstyle": "round",
            "axes.edgecolor": _plot.GRID,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,  # 글꼴을 TrueType으로 넣는다 (PDF 안에서 글자 선택·검색 가능)
        }
    )
    return _plot, plt


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _read_nav(path: Path) -> pd.DataFrame:
    nav = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return nav / nav.iloc[0]


def _strategies(cols) -> list[str]:
    return [s for s in STRATEGY_ORDER if s in cols]


def _top_legend(fig, axes_with_lines, ncol: int, y: float = 1.0) -> None:
    """그림 위쪽 한 줄 범례 (모든 칸이 같은 전략을 그리므로 하나만 둔다)."""
    h, lab = axes_with_lines.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
               handlelength=1.8, columnspacing=1.4)


def _nav_lines(ax, nav: pd.DataFrame, end_dots: bool = True) -> None:
    for s in _strategies(nav.columns):
        color, _ = _color(s)
        z = 3 if s == "proposed" else 2
        ax.plot(nav.index, nav[s], color=color, label=NAMES[s], zorder=z)
        if end_dots:
            ax.plot(nav.index[-1], nav[s].iloc[-1], "o", color=color, markersize=3.5,
                    markeredgecolor=WHITE, markeredgewidth=0.8, zorder=z + 1)


def plot_nav_main(src: Path, out: Path) -> None:
    """그림 A: 2021–2025 순자산 (로그 축, 1달러에서 시작)."""
    _plot, plt = _setup()
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    nav = _read_nav(src / "main" / "nav.csv")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.2))
    _nav_lines(ax, nav)
    ax.axhline(1.0, color=_plot.TEXT_2, linewidth=0.6, zorder=1)
    ax.set_yscale("log")
    ticks = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_ylabel("growth of $1 (log scale)")
    ax.grid(axis="x", visible=False)
    ax.margins(x=0.01)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.8, columnspacing=1.4)
    _save(fig, out / "nav_main.pdf")


def vol_weights_table(src: Path) -> pd.DataFrame:
    """그림 B 데이터: 리밸런싱별 1개월 변동성 두 가지와 두 Merton 전략의 위험자산 비중."""
    d = src / "main"
    vi = pd.read_csv(d / "vol_input.csv", parse_dates=["date"], index_col="date")
    cash_p = pd.read_csv(d / "diagnostics_proposed.csv", parse_dates=["date"], index_col="date")["cash"]
    cash_h = pd.read_csv(d / "diagnostics_merton_hist.csv", parse_dates=["date"], index_col="date")["cash"]
    return pd.DataFrame(
        {
            "sigma_vix": vi["sigma_vix"],
            "sigma_ewma": vi["sigma_ewma"],
            "risky_proposed": 1 - cash_p,
            "risky_merton_hist": 1 - cash_h,
            "c_t": vi["c_theory"],
        }
    )


def plot_vol_weights(src: Path, out: Path) -> pd.DataFrame:
    """그림 B: 위는 두 변동성 입력, 아래는 그 결과인 위험자산 비중 (매월 고정 → 계단)."""
    _plot, plt = _setup()
    import matplotlib.dates as mdates

    t = vol_weights_table(src)
    end = pd.Timestamp("2025-12-31")
    x = list(t.index) + [end]  # 마지막 달이 끝날 때까지 계단을 잇는다

    def step(ax, col, strategy, label):
        y = 100 * t[col].to_numpy()
        color, _ = _color(strategy)
        ax.step(x, np.append(y, y[-1]), where="post", color=color, linewidth=1.4)
        ax.annotate(label, xy=(end, y[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", color=_plot.TEXT, fontsize=8)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 3.2), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.12})
    step(a1, "sigma_vix", "proposed", "VIX")
    step(a1, "sigma_ewma", "merton_hist", "EWMA")
    a1.set_ylabel("1-month vol (%)")
    a1.set_ylim(0, None)
    step(a2, "risky_proposed", "proposed", "Proposed (VIX)")
    step(a2, "risky_merton_hist", "merton_hist", "Merton (EWMA)")
    a2.set_ylabel("risky weight (%)")
    a2.set_ylim(0, 100)
    for ax in (a1, a2):
        ax.grid(axis="x", visible=False)
        ax.set_xlim(pd.Timestamp("2021-01-01"), end)
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.align_ylabels((a1, a2))
    _save(fig, out / "vol_weights.pdf")
    return t


def regime_table(src: Path) -> pd.DataFrame:
    """표 6: 구간 × 전략의 Sharpe와 MDD (긴 형식, regimes/summary.csv에서).

    mdd_per_vol = -MDD / 연변동성. 현금이 많아 변동성이 작은 전략은 MDD도 작으므로,
    낙폭을 위험 한 단위당으로 비교하려고 함께 둔다.
    """
    summary = pd.read_csv(src / "regimes" / "summary.csv")
    tabs = {v: pivot(summary, v, list(WINDOWS)) for v in ("sharpe", "mdd", "ann_vol")}
    rows = []
    for w in WINDOWS:
        for s in _strategies(tabs["sharpe"].columns):
            sh, dd, vol = (tabs[v].loc[w.id, s] for v in ("sharpe", "mdd", "ann_vol"))
            rows.append({"window": w.id, "regime": w.regime, "years": w.years, "strategy": s,
                         "sharpe": sh, "mdd": dd, "ann_vol": vol, "mdd_per_vol": -dd / vol})
    return pd.DataFrame(rows)


def plot_regime_nav(src: Path, out: Path) -> None:
    """그림 C: 2×3 격자. 열은 상승·횡보·하락, 행은 국면마다 두 구간. 구간마다 1달러에서 시작."""
    _plot, plt = _setup()
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.35))
    for j, regime in enumerate(REGIME_ORDER):
        wins = [w for w in WINDOWS if w.regime == regime and w.regime != FULL]
        for i, w in enumerate(wins[:2]):
            ax = axes[i, j]
            nav = _read_nav(src / "regimes" / w.id / "nav.csv")
            _nav_lines(ax, nav, end_dots=False)
            ax.axhline(1.0, color=_plot.TEXT_2, linewidth=0.6, zorder=1)
            ax.set_title(f"{regime.capitalize()} {w.years}", loc="left", color=_plot.TEXT)
            ax.grid(axis="x", visible=False)
            ax.margins(x=0.02)
            # 1년 남짓한 구간은 분기, 그보다 긴 구간은 반기 눈금 (1월에는 연도, 나머지는 월 약자)
            months = (nav.index[-1] - nav.index[0]).days / 30.4
            loc = mdates.MonthLocator(bymonth=[1, 4, 7, 10] if months <= 13 else [1, 7])
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
            if j == 0:
                ax.set_ylabel("growth of $1")
    _top_legend(fig, axes[0, 0], ncol=5, y=1.0)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    _save(fig, out / "regime_nav.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=RESULTS_DIR / "backtest", help="backtest results folder")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "backtest" / "report")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    plot_nav_main(args.src, args.out)
    plot_vol_weights(args.src, args.out).to_csv(args.out / "vol_weights.csv", index_label="date")
    plot_regime_nav(args.src, args.out)
    tab = regime_table(args.src)
    tab.to_csv(args.out / "regime_table.csv", index=False)

    show = tab.assign(cell=lambda d: d["sharpe"].map("{:.2f}".format) + " / " + (100 * d["mdd"]).map("{:.1f}".format))
    print(show.pivot(index="window", columns="strategy", values="cell")
          .reindex([w.id for w in WINDOWS])[_strategies(tab["strategy"].unique())].to_string())
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
