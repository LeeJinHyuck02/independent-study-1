"""최종 보고서에 넣는 그림과 표를 저장된 결과로 만든다.

백테스트나 학습을 다시 돌리지 않고 results/ 아래 파일만 읽는다. 그림은 본문에 들어가는 실제 크기로
그려 PDF(벡터)로 저장하므로, LaTeX에서 크기를 바꾸지 않고 그대로 넣는다.

    python -m mfin.backtest.report_figures

결과: results/backtest/report/
- ac_trajectories.pdf  단일자산 Almgren–Chriss 최적 궤적 (results/module_b/riccati_trajectories.csv)
- vol_surface.pdf      2026-12-02 스마일과 ATM 기간구조 (results/module_a/live_20261202/, vix_term_20261202.csv)
- pinn_scaling.pdf     다자산 AC에서 PINN과 격자법의 오차·메모리 (results/module_b/pinn_scaling*.csv)
- nav_main.pdf         2021–2025 순자산 (main/nav.csv)
- vol_weights.pdf      변동성 입력(VIX vs EWMA)과 위험자산 비중, 데이터는 vol_weights.csv
- drawdown.pdf         2006–2025 낙폭과 제안 전략의 노출 (regimes/full_2006_25/, drawdowns/fixed_mix.csv)
- regime_nav.pdf       국면별 여섯 구간의 순자산 (regimes/<구간>/nav.csv)
- regime_table.csv     구간 × 전략의 Sharpe와 MDD (보고서 표의 출처)

공통 양식
---------
- 그림 안에 제목을 두지 않는다. 여러 칸이면 (a), (b)와 짧은 이름만 붙이고 설명은 LaTeX 캡션에 쓴다.
- 파랑은 이 시스템의 결과(제안 전략, 옵션체인 역산, 기준해를 쓴 PINN), 주황은 비교 대상 하나
  (Merton-EWMA, 기준해가 없는 PINN), 회색은 나머지 기준이다.
- 순서가 있는 계열(kappa T, 만기)은 파랑 한 색의 농담으로 구분한다.
- 격자는 옅은 가로선만 두고, 촘촘한 곡선에는 마커를 쓰지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.backtest.ablation import STRATEGY_ORDER
from mfin.backtest.regimes import FULL, REGIME_ORDER, WINDOWS, pivot
from mfin.paths import RESULTS_DIR

WIDTH = 6.3  # 본문 폭 (inch)
WHITE = "#ffffff"
INK, INK_2, GRID = "#1a1a19", "#52514e", "#e6e5e1"  # 글자, 축·보조 글자, 격자
BLUE, ORANGE = "#1f5cb0", "#eb6834"  # 흑백으로 인쇄해도 명도로 구분된다
GRAY_D, GRAY_L = "#2f2e2c", "#a3a19b"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#104281"]  # 순서가 있는 계열용 (옅음 -> 짙음)

# 그림 범례에 쓰는 이름 (보고서 본문: SPY, 1/N, Markowitz, Merton-EWMA, 제안)
NAMES = {
    "spy_buyhold": "SPY",
    "equal_weight": "1/N",
    "markowitz": "Markowitz",
    "merton_hist": "Merton (EWMA)",
    "proposed": "Proposed (VIX)",
}
# 전략별 선 모양. 비교의 중심인 두 Merton 전략만 유채색이다
LINES = {
    "spy_buyhold": dict(color=GRAY_D, linewidth=1.1, zorder=3),
    "equal_weight": dict(color=GRAY_L, linewidth=1.1, zorder=2),
    "markowitz": dict(color=GRAY_L, linewidth=1.0, linestyle=(0, (3, 1.5)), zorder=2),
    "merton_hist": dict(color=ORANGE, linewidth=1.6, zorder=4),
    "proposed": dict(color=BLUE, linewidth=1.6, zorder=5),
}


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            # STIX는 matplotlib에 들어 있는 세리프 글꼴이라 어느 컴퓨터에서나 같은 결과가 나온다
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.titlelocation": "left",
            "axes.titlepad": 5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "legend.columnspacing": 1.5,
            "legend.labelcolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": INK_2,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.5,
            "lines.markersize": 4.5,
            "lines.solid_joinstyle": "round",
            "lines.solid_capstyle": "round",
            "pdf.fonttype": 42,  # 글꼴을 TrueType으로 넣는다 (PDF 안에서 글자 선택·검색 가능)
        }
    )
    return plt


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _strategies(cols) -> list[str]:
    return [s for s in STRATEGY_ORDER if s in cols]


def _read_nav(path: Path) -> pd.DataFrame:
    """순자산을 1달러에서 시작하게 맞추고 매주 마지막 거래일 값만 남긴다 (첫날과 마지막 날은 포함)."""
    nav = pd.read_csv(path, parse_dates=["date"], index_col="date")
    nav = nav / nav.iloc[0]
    last = nav.index.to_series().groupby(nav.index.to_period("W-FRI")).max()
    return nav.loc[sorted({nav.index[0], *last})]


def _nav_lines(ax, nav: pd.DataFrame, skip: tuple[str, ...] = ()) -> None:
    for s in _strategies(nav.columns):
        if s not in skip:
            ax.plot(nav.index, nav[s], label=NAMES[s], **LINES[s])
    ax.axhline(1.0, color=INK_2, linewidth=0.5, zorder=1)


def _top_legend(fig, ax, y: float = 1.0) -> None:
    """그림 위쪽 한 줄 범례 (모든 칸이 같은 전략을 그리므로 하나만 둔다)."""
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(lab))


def plot_trajectories(csv: Path, out: Path) -> None:
    """단일자산 최적 청산 궤적. 긴급도 kappa T가 클수록 짙은 파랑."""
    plt = _setup()
    t = pd.read_csv(csv)
    labels = {"kappaT=1e-06": r"$\kappa T\to 0$ (TWAP)", "kappaT=1": r"$\kappa T=1$", "kappaT=3": r"$\kappa T=3$",
              "kappaT=8": r"$\kappa T=8$"}
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for (col, lab), c in zip(labels.items(), RAMP):
        ax.plot(t["t"], t[col], color=c, label=lab)
    ax.set(xlabel="$t/T$", ylabel="$q^*(t)/q_0$", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right", borderaxespad=0.1)
    _save(fig, out / "ac_trajectories.pdf")


def _vix_term(out: Path, day: str) -> pd.Series:
    """그날의 VIX 기간구조 (만기(년) -> 변동성). 한 번 받은 값은 CSV로 남겨 다음부터 그것을 읽는다."""
    path = out / f"vix_term_{day.replace('-', '')}.csv"
    if not path.exists():
        from mfin.data.vix_term import latest_vix_term

        row = latest_vix_term(asof=day)
        if str(row.name.date()) != day:
            raise ValueError(f"VIX term structure is from {row.name.date()}, not {day}")
        row.rename("vol").rename_axis("T").to_csv(path)
    return pd.read_csv(path, index_col="T")["vol"]


def plot_vol_surface(live: Path, out: Path, day: str = "2026-12-02") -> None:
    """(a) 만기 세 개의 내재변동성 스마일, (b) ATM 기간구조와 같은 날의 VIX 지수."""
    plt = _setup()
    sm = pd.read_csv(live / "smile.csv")
    ts = pd.read_csv(live / "term_structure.csv")
    pinn = pd.read_csv(live / "pinn_vs_brent.csv")
    vix = _vix_term(out, day)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    expiries = list(ts["expiry"])
    for exp, c in zip([expiries[0], expiries[4], expiries[-1]], [RAMP[0], RAMP[2], RAMP[3]]):
        g = sm[(sm["expiry"] == exp) & sm["k"].between(-0.25, 0.25)].sort_values("k")
        a1.plot(g["k"], 100 * g["iv"], color=c, label=f"{365 * g['T'].iloc[0]:.0f} days")
    a1.set(xlabel=r"log-moneyness $\ln(K/F)$", ylabel="implied volatility (%)", xlim=(-0.25, 0.25), ylim=(0, 65))
    a1.set_title("(a) Smile by maturity")
    a1.legend(loc="upper right", borderaxespad=0.1)

    a2.plot(vix.index, 100 * vix, color=GRAY_L, linestyle=(0, (3, 1.5)), marker="s", markersize=3.5, label="VIX indices")
    a2.plot(ts["T"], 100 * ts["atm_iv"], color=BLUE, marker="o", markersize=3.5, label="Option chain (Brent)")
    a2.plot(pinn["T"], 100 * pinn["sigma_pinn"], color=INK, linestyle="none", marker="o", markersize=6.5,
            markerfacecolor="none", markeredgewidth=0.9, label="Option chain (PINN)")
    a2.set(xlabel="maturity (years)", ylabel="volatility (%)", xlim=(0, 1.03), ylim=(10, 30), yticks=[10, 15, 20, 25, 30])
    a2.set_title("(b) At-the-money term structure")
    h, lab = a2.get_legend_handles_labels()
    a2.legend(h, lab, loc="upper left", borderaxespad=0.1, labelspacing=0.25)
    fig.tight_layout(w_pad=2.0)
    _save(fig, out / "vol_surface.pdf")


def plot_pinn_scaling(csv: Path, csv_linear: Path, out: Path) -> None:
    """다자산 AC HJB에서 (a) 정책 nu의 상대 L2 오차, (b) 메모리 추정치.

    (a) PINN은 기준해가 있는 형태(시드 3개의 중앙값)와 없는 형태(시드 1개), 격자법은 축당 201점 실측(n <= 2).
    (b) PINN은 파라미터와 활성값 수로 계산한 추정치, 격자법은 축당 50점일 때 격자 하나의 크기(8 * 50^n byte)다.
    """
    plt = _setup()
    from matplotlib.ticker import FixedLocator, NullLocator

    df = pd.read_csv(csv)
    fdm = df[df["method"] == "fdm_N201"]
    med = df[df["method"] == "pinn_ref"].groupby("n")[["rel_err_nu", "memory_est_bytes"]].median()
    lin = pd.read_csv(csv_linear)
    lin = lin[lin["method"] == "pinn_linear"].sort_values("n")
    ns = np.array(med.index)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.0))
    a1.plot(fdm["n"], 100 * fdm["rel_err_nu"], color=GRAY_D, marker="s", markersize=4, label="Finite difference")
    a1.plot(lin["n"], 100 * lin["rel_err_nu"], color=ORANGE, marker="^", label="PINN, no reference")
    a1.plot(ns, 100 * med["rel_err_nu"], color=BLUE, marker="o", label="PINN, with reference")
    a1.set(yscale="log", ylabel="policy error (%)", ylim=(0.01, 100))
    a1.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    a1.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    a1.set_title("(a) Relative $L^2$ error")
    a1.legend(loc="upper left", borderaxespad=0.1, labelspacing=0.25)

    a2.plot(ns, 8.0 * 50.0**ns, color=GRAY_D, marker="s", markersize=4, label="Finite difference grid")
    a2.plot(ns, med["memory_est_bytes"], color=BLUE, marker="o", label="PINN")
    a2.axhline(16e9, color=INK_2, linestyle=(0, (5, 3)), linewidth=0.7, zorder=1)
    a2.text(10.5, 3e10, "16 GB", ha="right", va="bottom", color=INK_2, fontsize=8.5)
    a2.set(yscale="log", ylabel="memory (bytes)", ylim=(1e2, 1e20))
    a2.yaxis.set_major_locator(FixedLocator([1e2, 1e6, 1e10, 1e14, 1e18]))
    a2.set_title("(b) Estimated memory")
    a2.legend(loc="upper left", borderaxespad=0.1, labelspacing=0.25)
    for ax in (a1, a2):
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks(ns)
        ax.set(xlim=(0.6, 10.5), xlabel="number of assets $n$")
    fig.tight_layout(w_pad=2.0)
    _save(fig, out / "pinn_scaling.pdf")


def plot_nav_main(src: Path, out: Path) -> None:
    """2021–2025 순자산 (주별 값, 로그 축, 1달러에서 시작)."""
    plt = _setup()
    from matplotlib.ticker import FixedLocator, NullLocator

    nav = _read_nav(src / "main" / "nav.csv")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    _nav_lines(ax, nav)
    ax.set_yscale("log")
    ticks = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:.2f}" for t in ticks])
    ax.set_ylabel(r"growth of \$1 (log scale)")
    ax.set_xlim(nav.index[0], nav.index[-1])
    fig.tight_layout()
    _top_legend(fig, ax, y=0.97)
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
    """(a) 두 변동성 입력, (b) 그 결과인 위험자산 비중 (매월 고정이므로 계단)."""
    plt = _setup()
    import matplotlib.dates as mdates

    t = vol_weights_table(src)
    end = pd.Timestamp("2025-12-31")
    x = list(t.index) + [end]  # 마지막 달이 끝날 때까지 계단을 잇는다

    def step(ax, col, color, label):
        y = 100 * t[col].to_numpy()
        ax.step(x, np.append(y, y[-1]), where="post", color=color, linewidth=1.3, label=label)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 2.8), sharex=True)
    step(a1, "sigma_vix", BLUE, NAMES["proposed"])
    step(a1, "sigma_ewma", ORANGE, NAMES["merton_hist"])
    a1.set_title("(a) One-month volatility input")
    a1.set(ylabel="volatility (%)", ylim=(0, 40))
    step(a2, "risky_proposed", BLUE, NAMES["proposed"])
    step(a2, "risky_merton_hist", ORANGE, NAMES["merton_hist"])
    a2.set_title("(b) Total weight in risky assets")
    a2.set(ylabel="weight (%)", ylim=(0, 102), yticks=[0, 25, 50, 75, 100])
    a2.set_xlim(pd.Timestamp("2021-01-01"), end)
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.align_ylabels((a1, a2))
    fig.tight_layout(h_pad=1.2)
    _top_legend(fig, a1, y=0.98)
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


def plot_drawdown(src: Path, out: Path) -> None:
    """(a) 2006–2025 낙폭 (주별 최저값), (b) 제안 전략의 위험자산 비중. 띠는 SPY가 10% 이상 하락한 구간이다."""
    plt = _setup()
    import matplotlib.dates as mdates

    full, dd_dir = src / "regimes" / "full_2006_25", src / "drawdowns"
    nav = pd.read_csv(full / "nav.csv", parse_dates=["date"], index_col="date")
    nav["fixed"] = pd.read_csv(dd_dir / "fixed_mix.csv", parse_dates=["date"], index_col="date")["fixed_exposure"]
    dd = 100 * (nav / nav.cummax() - 1.0).resample("W-FRI").min()
    risky = 100 * (1 - pd.read_csv(full / "weights_proposed.csv", parse_dates=["date"], index_col="date")["CASH"])
    ep = pd.read_csv(dd_dir / "episodes.csv", parse_dates=["peak", "trough"])
    end = nav.index[-1]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, gridspec_kw={"height_ratios": [1.45, 1]})
    for ax in (a1, a2):
        for a, b in zip(ep["peak"], ep["trough"]):
            ax.axvspan(a, b, color="#efede8", linewidth=0, zorder=0)
    a1.plot(dd.index, dd["spy_buyhold"], label="SPY", **LINES["spy_buyhold"])
    a1.plot(dd.index, dd["fixed"], color=GRAY_L, linewidth=1.3, zorder=2, label=f"Fixed {risky.mean():.0f}% SPY + cash")
    a1.plot(dd.index, dd["proposed"], label=NAMES["proposed"], **LINES["proposed"])
    a1.set_title("(a) Drawdown")
    a1.set(ylabel="drawdown (%)", ylim=(-60, 0), yticks=[-60, -40, -20, 0])
    a1.legend(loc="lower right", borderaxespad=0.2, labelspacing=0.25)
    a2.step(list(risky.index) + [end], np.append(risky, risky.iloc[-1]), where="post", color=BLUE, linewidth=1.1)
    a2.axhline(risky.mean(), color=INK_2, linestyle=(0, (5, 3)), linewidth=0.7, zorder=1)
    a2.set_title("(b) Weight in risky assets, Proposed (VIX)")
    a2.set(ylabel="weight (%)", ylim=(0, 102), yticks=[0, 25, 50, 75, 100])
    a2.set_xlim(nav.index[0], end)
    a2.xaxis.set_major_locator(mdates.YearLocator(2))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.align_ylabels((a1, a2))
    fig.tight_layout(h_pad=1.0)
    _save(fig, out / "drawdown.pdf")


def plot_regime_nav(src: Path, out: Path) -> None:
    """2×3 격자. 열은 상승·횡보·하락, 행은 국면마다 두 구간. 구간마다 1달러에서 시작하는 주별 값.

    선이 겹쳐 읽기 어려워 Markowitz는 뺐다(수치는 regime_table.csv). 같은 국면의 두 칸은 세로축이 같다.
    """
    plt = _setup()
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.1), sharey="col")
    for j, regime in enumerate(REGIME_ORDER):
        wins = [w for w in WINDOWS if w.regime == regime and w.regime != FULL]
        for i, w in enumerate(wins[:2]):
            ax = axes[i, j]
            nav = _read_nav(src / "regimes" / w.id / "nav.csv")
            _nav_lines(ax, nav, skip=("markowitz",))
            ax.set_title(f"({'abcdef'[3 * i + j]}) {regime.capitalize()} {w.years}")
            ax.set_xlim(nav.index[0], nav.index[-1])
            # 1년 남짓한 구간은 분기, 그보다 긴 구간은 반기 눈금 (1월에는 연도, 나머지는 월 약자)
            months = (nav.index[-1] - nav.index[0]).days / 30.4
            loc = mdates.MonthLocator(bymonth=[1, 4, 7, 10] if months <= 13 else [1, 7])
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
            ax.tick_params(labelleft=True)
            if j == 0:
                ax.set_ylabel(r"growth of \$1")
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    _top_legend(fig, axes[0, 0], y=0.99)
    _save(fig, out / "regime_nav.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=RESULTS_DIR / "backtest", help="backtest results folder")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "backtest" / "report")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    mod_a, mod_b = RESULTS_DIR / "module_a", RESULTS_DIR / "module_b"
    plot_trajectories(mod_b / "riccati_trajectories.csv", args.out)
    plot_vol_surface(mod_a / "live_20261202", args.out)
    plot_pinn_scaling(mod_b / "pinn_scaling.csv", mod_b / "pinn_scaling_linear.csv", args.out)
    plot_nav_main(args.src, args.out)
    plot_vol_weights(args.src, args.out).to_csv(args.out / "vol_weights.csv", index_label="date")
    plot_drawdown(args.src, args.out)
    plot_regime_nav(args.src, args.out)
    tab = regime_table(args.src)
    tab.to_csv(args.out / "regime_table.csv", index=False)

    show = tab.assign(cell=lambda d: d["sharpe"].map("{:.2f}".format) + " / " + (100 * d["mdd"]).map("{:.1f}".format))
    print(show.pivot(index="window", columns="strategy", values="cell")
          .reindex([w.id for w in WINDOWS])[_strategies(tab["strategy"].unique())].to_string())
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
