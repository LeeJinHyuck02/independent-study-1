"""백테스트 ablation (14주차): 위험회피계수 γ, 운용자산 x 체결 방식, 리밸런싱 주기.

    python -m mfin.backtest.ablation --config configs/main.toml

기준 설정(main.toml: γ=5, $1M, AC 체결, 월간)에서 한 축씩 바꿔 전략 다섯 개를 모두 다시 돌린다.
변동성 입력(내재 대 과거)은 각 실행 안의 proposed 대 merton_hist 쌍으로 비교한다.

결과 (results/backtest/ablation/)
- summary.csv: 시나리오 x 전략 성과표 (설정값 열 포함)
- gamma.csv, gamma.png: γ에 따른 CAGR·연변동성·Sharpe
- cost_aum.csv, cost_aum.png: 운용자산·체결 방식에 따른 연간 비용손실
- rebalance.csv: 리밸런싱 주기·임계치에 따른 Sharpe·회전율·비용손실
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.backtest.costs import EXECUTION_MODES
from mfin.backtest.rolling import BacktestConfig, BacktestData, load_data, metrics_table, run_backtest
from mfin.paths import CONFIG_DIR, ROOT

GAMMAS = (2.0, 5.0, 10.0)
AUMS = (1e6, 1e7, 1e8)
REBALANCE_POLICIES = {
    "monthly": {"rebalance": "monthly"},
    "weekly": {"rebalance": "weekly", "horizon": 1 / 52},
    "weekly, 2%p band": {"rebalance": "weekly", "horizon": 1 / 52, "rebalance_threshold": 0.02},
}
# 시나리오를 구분하는 설정값. 기준 설정과 이 값들이 모두 같으면 같은 시나리오다
PARAMS = ("gamma", "initial_nav", "execution_mode", "rebalance", "horizon", "rebalance_threshold")
# 전략 색은 메인 백테스트 그림과 같은 순서로 고정한다 (전략 = 실체, 순위가 아님)
STRATEGY_ORDER = ["spy_buyhold", "equal_weight", "markowitz", "merton_hist", "proposed"]


def _key(cfg: BacktestConfig) -> tuple:
    return tuple(round(v, 12) if isinstance(v, float) else v for v in (getattr(cfg, p) for p in PARAMS))


def scenario_overrides(base: BacktestConfig) -> list[dict]:
    """기준 설정에서 바꿀 값들 (실제 설정이 같으면 한 번만). 기준 설정 자체가 첫 항목이다."""
    raw = [{}]
    raw += [{"gamma": g} for g in GAMMAS]
    raw += [{"initial_nav": w, "execution_mode": m} for w in AUMS for m in EXECUTION_MODES]
    raw += list(REBALANCE_POLICIES.values())
    seen, out = set(), []
    for o in raw:
        k = _key(replace(base, **o))
        if k not in seen:
            seen.add(k)
            out.append(o)
    return out


def describe(cfg: BacktestConfig) -> str:
    band = f", band {cfg.rebalance_threshold:.0%}" if cfg.rebalance_threshold > 0 else ""
    return (f"gamma={cfg.gamma:g}, AUM=${cfg.initial_nav:,.0f}, execution={cfg.execution_mode}, "
            f"{cfg.rebalance}{band}")


def run_ablation(base: BacktestConfig, data: BacktestData, verbose: bool = True) -> pd.DataFrame:
    """모든 시나리오를 돌려 (시나리오, 전략)별 성과를 긴 표로 돌려준다."""
    overrides = scenario_overrides(base)
    frames = []
    for k, o in enumerate(overrides):
        cfg = replace(base, **o)
        t0 = time.perf_counter()
        tab = metrics_table(run_backtest(cfg, data, verbose=False), data)
        for p in PARAMS:
            tab[p] = getattr(cfg, p)
        tab.insert(0, "scenario", k)
        frames.append(tab.reset_index(names="strategy"))
        if verbose:
            print(f"[{k + 1}/{len(overrides)}] {describe(cfg)}  ({time.perf_counter() - t0:.1f} s)", flush=True)
    return pd.concat(frames, ignore_index=True)


def axis_rows(summary: pd.DataFrame, base: BacktestConfig, vary: tuple[str, ...]) -> pd.DataFrame:
    """``vary`` 밖의 설정값이 모두 기준 설정과 같은 행 (한 축만 바꾼 실행)."""
    mask = pd.Series(True, index=summary.index)
    for p in PARAMS:
        if p in vary:
            continue
        v = getattr(base, p)
        mask &= np.isclose(summary[p].astype(float), v) if isinstance(v, float) else summary[p] == v
    return summary[mask]


def gamma_table(summary, base) -> pd.DataFrame:
    t = axis_rows(summary, base, ("gamma",))
    cols = ["gamma", "strategy", "cagr", "ann_vol", "sharpe", "mdd", "ann_turnover", "cost_drag"]
    return t[cols].sort_values(["strategy", "gamma"]).reset_index(drop=True)


def cost_table(summary, base) -> pd.DataFrame:
    t = axis_rows(summary, base, ("initial_nav", "execution_mode")).copy()
    t["cost_drag_bp"] = 1e4 * t["cost_drag"]
    t["impact_share"] = t["impact_cost"] / t["total_cost"].where(t["total_cost"] > 0)
    cols = ["initial_nav", "execution_mode", "strategy", "cost_drag_bp", "total_cost", "impact_cost",
            "impact_share", "risk_penalty", "sharpe"]
    order = {m: i for i, m in enumerate(EXECUTION_MODES)}
    t = t.sort_values(["strategy", "initial_nav", "execution_mode"], key=lambda s: s.map(order) if s.name == "execution_mode" else s)
    return t[cols].reset_index(drop=True)


def rebalance_table(summary, base) -> pd.DataFrame:
    t = axis_rows(summary, base, ("rebalance", "horizon", "rebalance_threshold")).copy()
    labels = {(v.get("rebalance"), v.get("rebalance_threshold", 0.0)): k for k, v in REBALANCE_POLICIES.items()}
    t.insert(0, "policy", [labels.get((r, th), f"{r}, {th:g}") for r, th in zip(t["rebalance"], t["rebalance_threshold"])])
    t["cost_drag_bp"] = 1e4 * t["cost_drag"]
    cols = ["policy", "strategy", "cagr", "ann_vol", "sharpe", "mdd", "ann_turnover", "cost_drag_bp"]
    pol = {k: i for i, k in enumerate(REBALANCE_POLICIES)}
    return t[cols].sort_values(["strategy", "policy"], key=lambda s: s.map(pol) if s.name == "policy" else s).reset_index(drop=True)


# ------------------------------------------------------------------------------- 그림


def _color(strategy: str) -> tuple[str, str]:
    from mfin.experiments import _plot

    i = STRATEGY_ORDER.index(strategy) if strategy in STRATEGY_ORDER else len(STRATEGY_ORDER) - 1
    return _plot.SERIES[i % 5], _plot.MARKERS[i % 5]


def plot_gamma(gt: pd.DataFrame, path: Path) -> None:
    """γ 축: 세 지표를 작은 그림 세 개로 (지표마다 축 하나). γ와 무관한 두 전략은 점선 기준선."""
    from mfin.experiments import _plot
    import matplotlib.pyplot as plt

    _plot.setup()
    panels = [("cagr", "CAGR (%)", 100.0), ("ann_vol", "annualized volatility (%)", 100.0), ("sharpe", "Sharpe ratio", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    gammas = sorted(gt["gamma"].unique())
    for ax, (col, label, scale) in zip(axes, panels):
        for s in [s for s in STRATEGY_ORDER if s in set(gt["strategy"])]:
            g = gt[gt["strategy"] == s].sort_values("gamma")
            c, m = _color(s)
            if s in ("spy_buyhold", "equal_weight"):
                ax.axhline(scale * g[col].mean(), color=c, linestyle="--", linewidth=1.5, label=s)
            else:
                ax.plot(g["gamma"], scale * g[col], color=c, marker=m, label=s)
        ax.set_xscale("log")
        ax.set_xticks(gammas, [f"{x:g}" for x in gammas])
        ax.minorticks_off()
        ax.set_xlabel("risk aversion γ")
        ax.set_title(label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Risk aversion sweep (AUM, execution and rebalancing at the base setting)", fontsize=11)
    _plot.save(fig, path)


def plot_cost(ct: pd.DataFrame, path: Path, strategies=("proposed", "markowitz")) -> None:
    """운용자산(로그 축)에 따른 연간 비용손실. 전략마다 그림 하나, 체결 방식마다 선 하나."""
    from mfin.experiments import _plot
    import matplotlib.pyplot as plt

    _plot.setup()
    fig, axes = plt.subplots(1, len(strategies), figsize=(5.2 * len(strategies), 3.8))
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, strategies):
        t = ct[ct["strategy"] == s]
        for i, mode in enumerate(EXECUTION_MODES):
            g = t[t["execution_mode"] == mode].sort_values("initial_nav")
            ax.plot(g["initial_nav"], g["cost_drag_bp"], color=_plot.SERIES[i], marker=_plot.MARKERS[i], label=mode)
        # twap과 ac는 값이 거의 같아 선이 겹친다 (정확한 값은 cost_aum.csv)
        last = t[(t["execution_mode"] == "ac") & (t["initial_nav"] == max(AUMS))]["cost_drag_bp"]
        if len(last):
            ax.annotate("twap ≈ ac", (max(AUMS), float(last.iloc[0])), xytext=(-10, 7), textcoords="offset points",
                        ha="right", fontsize=8, color=_plot.TEXT_2)
        ax.set_xscale("log")
        ax.set_xticks(list(AUMS), [f"${w / 1e6:g}M" for w in AUMS])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_xlabel("assets under management")
        ax.set_ylabel("cost drag (bp per year)")
        ax.set_title(s)
    axes[0].legend(title="execution", fontsize=8, title_fontsize=8)
    fig.suptitle("Trading cost: 5 bp proportional + expected temporary impact", fontsize=11)
    _plot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "main.toml")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "backtest" / "ablation")
    args = ap.parse_args()
    base = BacktestConfig.from_toml(args.config)
    data = load_data(base)
    print(f"base: {describe(base)}", flush=True)
    summary = run_ablation(base, data)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    gt, ct, rt = gamma_table(summary, base), cost_table(summary, base), rebalance_table(summary, base)
    gt.to_csv(out / "gamma.csv", index=False)
    ct.to_csv(out / "cost_aum.csv", index=False)
    rt.to_csv(out / "rebalance.csv", index=False)
    plot_gamma(gt, out / "gamma.png")
    plot_cost(ct, out / "cost_aum.png")

    pd.set_option("display.width", 180)
    pct = lambda df, cols: df.assign(**{c: (100 * df[c]).round(2) for c in cols})  # noqa: E731
    print("\n== risk aversion (percent: cagr, ann_vol, mdd) ==")
    print(pct(gt, ["cagr", "ann_vol", "mdd"]).round(3).to_string(index=False))
    print("\n== AUM x execution: cost drag (bp per year) ==")
    print(ct.pivot_table(index=["strategy", "initial_nav"], columns="execution_mode", values="cost_drag_bp")
          [list(EXECUTION_MODES)].round(2).to_string())
    print("\n== rebalancing policy (percent: cagr, ann_vol, mdd) ==")
    print(pct(rt, ["cagr", "ann_vol", "mdd"]).round(3).to_string(index=False))
    print(f"\nsaved to {out}", flush=True)


if __name__ == "__main__":
    main()
