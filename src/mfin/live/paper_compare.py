"""모의운용 사후 비교: 같은 날의 목표 비중에 리밸런싱 규칙만 바꿔 적용했다면 어땠을지 다시 계산한다.

    python -m mfin.live.paper_compare --ref origin/paper-trading    (paper-trading 브랜치의 로그를 git으로 읽음)
    python -m mfin.live.paper_compare --log-dir results/paper        (로그 폴더를 직접 지정)

배경
----
모의운용(paper_trader)은 거래일마다 10:35 ET에 목표 비중 π*를 계산해 decisions.csv에 남기고,
max_i |π*_i − π_i| 가 기준(2%p)을 넘을 때만 리밸런싱한다. π*는 그날의 시장 상태로만 정해지고 현재 보유와는
무관하다. 따라서 같은 π* 경로에 다른 리밸런싱 규칙을 적용한 포트폴리오를 사후에 그대로 다시 만들 수 있다.

시뮬레이션
----------
- 첫 결정 시점의 계좌 평가액 V_0 (전액 현금)에서 출발한다.
- 결정 시각 t마다 그 시각 가격 p_t로 현재 비중 π_t를 구하고, max_i |π*_i − π_{t,i}| > δ 이면 모든 자산을 π*로
  맞춘다. δ = 0은 "매일 리밸런싱"이다.
- 거래 금액 |ΔV_i|에 비례비용 c를 물린다: 현금에서 c Σ_i |ΔV_i| 를 뺀다. c는 0, 실측 슬리피지
  (orders.csv의 금액 가중 평균, 음수면 0), 백테스트 비용(configs의 cost_bps) 세 가지로 계산한다.
- 매일 정규장 종가로 평가한다. 배당은 넣지 않는다 (운용 기간에 배당락이 끼면 실제 계좌와 그만큼 차이가 난다).

실제 계좌
---------
orders.csv의 체결 수량과 decisions.csv·equity.csv의 현금으로 날짜별 종가 평가액을 다시 만든다.
실제 − (δ = 2%p, c = 0 시뮬레이션) = 실행 차이: 분할 체결 동안의 가격 변화 + 체결가 차이 + 가격 출처 차이.

가격
----
결정 시각 가격 = yfinance 1분봉(최근 30일만 제공, 실패하면 5분봉)에서 그 시각이 들어 있는 봉의 시가.
받은 값은 <out>/prices.csv에 저장하고 다음 실행부터 다시 쓴다 (yfinance 제공 기간이 지나도 재현되게).
종가 = 일봉(수정 전 가격). 매번 새로 받고, 실패하면 저장본을 쓴다. 아직 마감 전인 오늘 종가는 쓰지 않는다.

출력 (<out>/)
- summary.csv: 규칙 × 비용별 거래일 수, 거래 금액, 비용, 최종 평가액, 수익률 (+ 실제 계좌, 벤치마크)
- nav.csv: 날짜별 종가 평가액 (규칙 × 비용별 시뮬레이션, 실제 계좌, 벤치마크)
- decisions.csv: 규칙별 결정 시각의 최대 비중 차이, 거래 여부, 거래 금액
- execution.csv: 날짜별 주문·체결 수, 체결 지연, 도착가 대비 실행 손실 = 분할 대기(delay) + 체결(fill)
- prices.csv: 결정 시각 가격과 종가
"""

from __future__ import annotations

import argparse
import io
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.paths import CONFIG_DIR, RESULTS_DIR, ROOT

NY = "America/New_York"
CASH = "CASH"
LOGS = ("decisions", "orders", "equity")
INTRADAY = ("1m", "5m")  # 결정 시각 가격을 찾을 봉 간격 (앞의 것부터 시도)


# ------------------------------------------------------------------------------- 로그


def read_logs(log_dir: Path | None = None, ref: str | None = None) -> dict[str, pd.DataFrame]:
    """모의운용 로그 세 개. ref가 있으면 git(<ref>:paper/*.csv)에서, 없으면 log_dir에서 읽는다."""
    out: dict[str, pd.DataFrame] = {}
    for name in LOGS:
        if ref:
            r = subprocess.run(["git", "show", f"{ref}:paper/{name}.csv"], cwd=ROOT, capture_output=True)
            ok = r.returncode == 0 and r.stdout.strip()
            out[name] = pd.read_csv(io.BytesIO(r.stdout)) if ok else pd.DataFrame()
        else:
            p = Path(log_dir) / f"{name}.csv"
            out[name] = pd.read_csv(p) if p.is_file() else pd.DataFrame()
    if out["decisions"].empty:
        raise SystemExit(f"no decisions.csv found in {'ref ' + ref if ref else log_dir}")
    return out


def _is_true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def live_decisions(dec: pd.DataFrame) -> pd.DataFrame:
    """실제 주문 단계까지 간 실행(dry-run 제외)을 결정 시각 순으로. index = 결정 시각 (뉴욕)."""
    d = dec[~_is_true(dec["dry_run"])].copy()
    d.index = pd.DatetimeIndex([pd.Timestamp(x).tz_convert(NY) for x in d["run_at"]], name="time")
    return d.sort_index()


def tickers_of(dec: pd.DataFrame) -> list[str]:
    return [c.removeprefix("w_target_") for c in dec.columns
            if c.startswith("w_target_") and c != f"w_target_{CASH}"]


def targets_of(d: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    return d[[f"w_target_{t}" for t in tickers]].set_axis(tickers, axis=1).astype(float)


def fills_of(orders: pd.DataFrame) -> pd.DataFrame:
    """체결된 주문만, 부호 있는 수량(매수 +, 매도 −)과 체결 금액을 붙여서."""
    if orders.empty or "status" not in orders:
        return pd.DataFrame(columns=["date", "symbol", "side", "signed", "filled_usd", "slippage_bp"])
    f = orders[orders["status"] == "filled"].copy()
    qty = f["filled_qty"].astype(float)
    f["signed"] = np.where(f["side"] == "buy", 1.0, -1.0) * qty
    f["filled_usd"] = qty * f["filled_avg_price"].astype(float)
    return f


def measured_cost(orders: pd.DataFrame) -> float:
    """슬리피지(체결가 vs 그 조각의 주문 시점 가격)의 체결 금액 가중 평균 (소수). 유리했으면 0으로 둔다."""
    f = fills_of(orders)
    f = f[f["slippage_bp"].notna()]
    if f.empty:
        return 0.0
    w = f["filled_usd"]
    return max(float((w * f["slippage_bp"].astype(float)).sum() / w.sum()) * 1e-4, 0.0)


def execution_summary(orders: pd.DataFrame) -> pd.DataFrame:
    """날짜별(+ 마지막 행 total) 주문·체결 수, 체결 지연, 실행 손실(implementation shortfall)의 분해.

    기준가는 그날 그 종목의 첫 조각을 넣을 때의 가격(도착가 p_0)이다. 체결 i(부호 s_i: 매수 +1, 매도 −1,
    수량 q_i, 체결가 f_i, 그 조각을 넣을 때의 가격 p_k)의 손실(+ = 불리)은
        s_i q_i (f_i − p_0) = s_i q_i (p_k − p_0)   [delay: 분할 대기 동안의 가격 변화]
                            + s_i q_i (f_i − p_k)   [fill: 주문 시점 가격 대비 체결가, orders.csv의 slippage_bp]
    bp 값은 그날 체결 금액으로 나눈 것이다. 체결되지 않은 주문(거부·오류)은 not_filled로만 센다.
    """
    cols = ["date", "orders", "filled", "not_filled", "traded_usd", "delay_usd", "fill_usd", "shortfall_usd",
            "delay_bp", "fill_bp", "shortfall_bp", "fill_latency_median_s", "fill_latency_max_s"]
    if orders.empty or "status" not in orders:
        return pd.DataFrame(columns=cols)
    live = orders[orders["status"].astype(str) != "dry-run"]
    if "slice" in live:
        live = live[live["slice"] >= 0]
    p0 = (live.sort_values("slice").groupby(["date", "symbol"])["decision_price"].first()
          if "slice" in live else live.groupby(["date", "symbol"])["decision_price"].first())
    f = fills_of(live)
    sgn_q = f["signed"]
    pk = f["decision_price"].astype(float)
    arrival = pd.Series([p0[(d, s)] for d, s in zip(f["date"], f["symbol"])], index=f.index, dtype=float)
    f = f.assign(delay_usd=sgn_q * (pk - arrival), fill_usd=sgn_q * (f["filled_avg_price"].astype(float) - pk))
    lat = (pd.to_datetime(f["filled_at"], format="ISO8601", utc=True)
           - pd.to_datetime(f["submitted_at"], format="ISO8601", utc=True)).dt.total_seconds()
    f = f.assign(latency=lat)

    def row(key: str, o: pd.DataFrame, g: pd.DataFrame) -> dict:
        usd = float(g["filled_usd"].sum())
        delay, fill = float(g["delay_usd"].sum()), float(g["fill_usd"].sum())
        bp = (lambda x: x / usd * 1e4) if usd > 0 else (lambda x: np.nan)
        return {"date": key, "orders": len(o), "filled": len(g), "not_filled": len(o) - len(g), "traded_usd": usd,
                "delay_usd": delay, "fill_usd": fill, "shortfall_usd": delay + fill, "delay_bp": bp(delay),
                "fill_bp": bp(fill), "shortfall_bp": bp(delay + fill),
                "fill_latency_median_s": float(g["latency"].median()) if len(g) else np.nan,
                "fill_latency_max_s": float(g["latency"].max()) if len(g) else np.nan}

    rows = [row(day, o, f[f["date"] == day]) for day, o in live.groupby("date", sort=True)]
    rows.append(row("total", live, f))
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------------------- 시뮬레이션


def _usable(p: pd.Series, held: pd.Series, target: pd.Series | None, what: str) -> pd.Series:
    """가격이 없는 종목은 보유도 목표도 0일 때만 허용한다 (그때 가격은 결과에 영향을 주지 않는다)."""
    p = p.astype(float)
    need = held.abs() > 0
    if target is not None:
        need |= target > 0
    miss = p.isna() & need
    if miss.any():
        raise ValueError(f"missing price for {list(p.index[miss])} at {what}")
    return p.fillna(1.0)


def _day(t: pd.Timestamp) -> pd.Timestamp:
    return t.tz_convert(NY).normalize().tz_localize(None)


@dataclass
class SimResult:
    nav: pd.Series  # 날짜별 종가 평가액
    log: pd.DataFrame  # 결정별 기록


def simulate(targets: pd.DataFrame, px_dec: pd.DataFrame, px_close: pd.DataFrame, *, threshold: float,
             cost: float, nav0: float, min_notional: float = 1.0) -> SimResult:
    """같은 목표 비중 경로에 리밸런싱 기준 threshold와 비례비용 cost를 적용한 포트폴리오.

    targets  : index = 결정 시각 (tz 있음), columns = 종목, 값 = 목표 비중 (나머지는 현금)
    px_dec   : targets와 같은 index의 결정 시각 가격
    px_close : index = 날짜 (tz 없음), 종가
    threshold: max_i |목표 − 현재| 가 이 값을 넘을 때만 거래한다 (0 = 매일)
    cost     : 거래 금액에 대한 비례비용 (5bp = 5e-4)
    """
    tickers = list(targets.columns)
    sh = pd.Series(0.0, index=tickers)
    cash = float(nav0)
    days = pd.DatetimeIndex([_day(t) for t in targets.index])
    rows, nav = [], {}
    # 하루 안의 순서: 결정(장중) -> 종가 평가
    for day in sorted(set(days) | set(px_close.index)):
        for t in targets.index[days == day]:
            tgt = targets.loc[t]
            p = _usable(px_dec.loc[t, tickers], sh, tgt, f"decision {t}")
            value = cash + float((sh * p).sum())
            dev = float((tgt - sh * p / value).abs().max())
            dv = pd.Series(0.0, index=tickers)
            if dev > threshold:
                dv = tgt * value - sh * p
                dv[dv.abs() < min_notional] = 0.0
                sh = sh + dv / p
            traded = float(dv.abs().sum())
            cash -= float(dv.sum()) + cost * traded
            rows.append({"time": t, "date": day, "nav_before": value, "max_dev": dev, "trade": traded > 0,
                         "traded_usd": traded, "cost_usd": cost * traded})
        if day in px_close.index:
            p = _usable(px_close.loc[day, tickers], sh, None, f"close {day:%Y-%m-%d}")
            nav[day] = cash + float((sh * p).sum())
    return SimResult(pd.Series(nav, name="nav", dtype=float).sort_index(), pd.DataFrame(rows))


def actual_nav(d: pd.DataFrame, orders: pd.DataFrame, equity: pd.DataFrame, px_close: pd.DataFrame,
               tickers: list[str]) -> pd.Series:
    """실제 계좌의 날짜별 종가 평가액 = 그날까지 체결 수량 누적 × 종가 + 그날 거래가 끝난 뒤의 현금.

    거래 후 현금: equity.csv (거래한 날) -> 그날 첫 결정 기록의 현금 (거래 없는 날, 장 시작 후 변화 없음)
    -> 다음 결정 기록의 현금 (거래했는데 equity.csv가 없는 날). 결정이 없는 날은 전날 값을 이어 쓴다.
    """
    fills = fills_of(orders)
    traded_days = set(fills["date"])
    eq = (equity.drop_duplicates("date", keep="last").set_index("date")["cash"].astype(float)
          if not equity.empty else pd.Series(dtype=float))
    start_cash = d.drop_duplicates("date", keep="first").set_index("date")["cash"].astype(float)
    cash, out = float(start_cash.iloc[0]), {}
    for day in sorted(px_close.index):
        key = f"{day:%Y-%m-%d}"
        if key in eq.index:
            cash = float(eq[key])
        elif key in traded_days:
            later = start_cash[start_cash.index > key]
            cash = float(later.iloc[0]) if len(later) else np.nan
        elif key in start_cash.index:
            cash = float(start_cash[key])
        pos = fills[fills["date"] <= key].groupby("symbol")["signed"].sum().reindex(tickers).fillna(0.0)
        p = _usable(px_close.loc[day, tickers], pos, None, f"close {key}")
        out[day] = cash + float((pos * p).sum())
    return pd.Series(out, name="actual", dtype=float)


# ------------------------------------------------------------------------------- 가격


def price_at(bars_open: pd.DataFrame, bars_close: pd.DataFrame, t: pd.Timestamp, step: pd.Timedelta) -> pd.Series:
    """t가 들어 있는 봉의 시가. 그 봉에 거래가 없던 종목은 t 전에 끝난 마지막 봉의 종가."""
    cur = bars_open.loc[(bars_open.index <= t) & (bars_open.index > t - step)]
    p = cur.iloc[-1].copy() if len(cur) else pd.Series(np.nan, index=bars_open.columns)
    prev = bars_close.loc[bars_close.index + step <= t].ffill()
    if len(prev):
        p = p.fillna(prev.iloc[-1])
    return p


def _download(symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, interval: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(symbols, start=f"{start:%Y-%m-%d}", end=f"{end:%Y-%m-%d}", interval=interval,
                     auto_adjust=False, prepost=False, progress=False, threads=False, group_by="column")
    if df is None or df.empty:
        raise ValueError(f"no {interval} bars for {symbols} {start:%Y-%m-%d}..{end:%Y-%m-%d}")
    return df


def _field(df: pd.DataFrame, field: str, symbols: list[str]) -> pd.DataFrame:
    out = df[field] if isinstance(df.columns, pd.MultiIndex) else df[[field]].set_axis(symbols[:1], axis=1)
    return out.reindex(columns=symbols).astype(float)


def fetch_decision_prices(times: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    """결정 시각마다 종목별 가격 (+ source 열 = 쓴 봉 간격). 날짜별로 한 번씩 받는다."""
    rows = []
    for day in sorted({_day(t) for t in times}):
        ts = [t for t in times if _day(t) == day]
        err = None
        for interval in INTRADAY:
            try:
                df = _download(symbols, day, day + pd.Timedelta(days=1), interval)
            except Exception as e:  # noqa: BLE001 - yfinance는 여러 종류의 예외를 낸다
                err = e
                continue
            idx = pd.DatetimeIndex(df.index)
            idx = (idx.tz_localize("UTC") if idx.tz is None else idx).tz_convert(NY)
            o, c = _field(df, "Open", symbols), _field(df, "Close", symbols)
            o.index = c.index = idx
            step = pd.Timedelta(interval.replace("m", "min"))
            for t in ts:
                rows.append({"key": t, "source": interval, **price_at(o, c, t, step).to_dict()})
            break
        else:
            raise RuntimeError(f"no intraday prices for {day:%Y-%m-%d} (yfinance keeps 1m bars ~30 days, "
                               f"5m bars ~60 days): {err!r}")
    return pd.DataFrame(rows).set_index("key")


def fetch_closes(symbols: list[str], first: pd.Timestamp, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """first부터 마감된 날까지의 정규장 종가 (수정 전 가격). 마감 전인 오늘은 뺀다."""
    now = pd.Timestamp.now(tz=NY) if now is None else now.tz_convert(NY)
    today = now.normalize().tz_localize(None)
    df = _download(symbols, first, today + pd.Timedelta(days=1), "1d")
    close = _field(df, "Close", symbols)
    idx = pd.DatetimeIndex(close.index)
    close.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    if now.hour * 60 + now.minute < 16 * 60 + 10:
        close = close[close.index < today]
    return close.dropna(how="all")


def load_prices(d: pd.DataFrame, symbols: list[str], cache: Path, refresh: bool = False
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(결정 시각 가격 [index = run_at 문자열], 종가 [index = 날짜]). 저장본을 쓰고 빠진 것만 받는다."""
    dec_c, close_c = pd.DataFrame(), pd.DataFrame()
    if cache.is_file() and not refresh:
        raw = pd.read_csv(cache)
        dec_c = raw[raw["kind"] == "decision"].drop(columns="kind").set_index("key")
        close_c = raw[raw["kind"] == "close"].drop(columns=["kind", "source"]).set_index("key")
        close_c.index = pd.to_datetime(close_c.index)
        dec_c = dec_c.reindex(columns=["source", *symbols])
    keys = list(d["run_at"])
    missing = [k for k in keys if k not in dec_c.index or dec_c.loc[k, symbols].isna().all()]
    if missing:
        new = fetch_decision_prices(pd.DatetimeIndex([pd.Timestamp(k).tz_convert(NY) for k in missing]), symbols)
        new.index = missing
        dec_c = pd.concat([dec_c.drop(index=missing, errors="ignore"), new])
    try:
        close = fetch_closes(symbols, _day(d.index[0]))
        close = close.combine_first(close_c.reindex(columns=symbols)) if not close_c.empty else close
    except Exception as e:  # noqa: BLE001
        if close_c.empty:
            raise
        warnings.warn(f"close download failed ({e!r}); using cached closes", stacklevel=2)
        close = close_c
    close = close.reindex(columns=symbols).sort_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([dec_c.reset_index(names="key").assign(kind="decision"),
               close.reset_index(names="key").assign(kind="close", key=lambda x: x["key"].dt.strftime("%Y-%m-%d"))],
              ignore_index=True)[["kind", "key", "source", *symbols]].to_csv(cache, index=False)
    return dec_c.loc[keys, symbols], close


# ------------------------------------------------------------------------------- 비교


def rule_name(threshold: float) -> str:
    return "daily" if threshold <= 0 else f"band {threshold * 100:g}%p"


def compare(d: pd.DataFrame, orders: pd.DataFrame, equity: pd.DataFrame, px_dec: pd.DataFrame,
            px_close: pd.DataFrame, *, thresholds: list[float], costs: dict[str, float], benchmark: str,
            min_notional: float = 1.0) -> dict[str, pd.DataFrame]:
    """규칙 × 비용별 시뮬레이션과 실제 계좌·벤치마크. 반환: summary, nav, decisions 표."""
    tickers = tickers_of(d)
    first = _day(d.index[0])
    px_close = px_close[px_close.index >= first]
    targets = targets_of(d, tickers)
    pdx = px_dec.set_axis(d.index)
    nav0 = float(d["equity"].iloc[0])
    summary, navs, logs = [], {}, []
    for th in thresholds:
        for label, c in costs.items():
            r = simulate(targets, pdx[tickers], px_close[tickers], threshold=th, cost=c, nav0=nav0,
                         min_notional=min_notional)
            later = r.log.iloc[1:]
            col = f"{rule_name(th)} | cost {label}"
            navs[col] = r.nav
            summary.append({"rule": rule_name(th), "threshold": th, "cost": label, "cost_bp": c * 1e4,
                            "trade_days": int(r.log["trade"].sum()), "trade_days_after_first": int(later["trade"].sum()),
                            "traded_usd": r.log["traded_usd"].sum(), "traded_after_first_usd": later["traded_usd"].sum(),
                            "cost_usd": r.log["cost_usd"].sum(), "final_nav": r.nav.iloc[-1],
                            "return": r.nav.iloc[-1] / nav0 - 1.0})
            if c == 0.0:
                logs.append(r.log.assign(rule=rule_name(th)))
    act = actual_nav(d, orders, equity, px_close, tickers)
    fills = fills_of(orders)
    rebal = _is_true(d["rebalance"])
    summary.append({"rule": "actual account", "threshold": float(d["threshold"].iloc[-1]), "cost": "actual",
                    "trade_days": int(rebal.sum()), "trade_days_after_first": int(rebal.iloc[1:].sum()),
                    "traded_usd": fills["filled_usd"].sum(),
                    "traded_after_first_usd": fills.loc[fills["date"] > d["date"].iloc[0], "filled_usd"].sum(),
                    "final_nav": act.iloc[-1], "return": act.iloc[-1] / nav0 - 1.0})
    navs["actual account"] = act
    if benchmark in px_dec.columns and benchmark in px_close.columns:
        b = nav0 * px_close[benchmark] / float(pdx[benchmark].iloc[0])
        navs[f"{benchmark} buy-and-hold"] = b
        summary.append({"rule": f"{benchmark} buy-and-hold", "cost": "none", "final_nav": b.iloc[-1],
                        "return": b.iloc[-1] / nav0 - 1.0})
    return {"summary": pd.DataFrame(summary), "nav": pd.DataFrame(navs).rename_axis("date"),
            "decisions": pd.concat(logs, ignore_index=True)}


def _report(res: dict[str, pd.DataFrame], d: pd.DataFrame, costs: dict[str, float]) -> None:
    s, nav = res["summary"], res["nav"]
    sims = s[s["cost"].isin(list(costs))]
    print(f"paper trading counterfactual: {len(d)} decisions ({d['date'].iloc[0]} .. {d['date'].iloc[-1]}), "
          f"closes through {nav.index[-1]:%Y-%m-%d}", flush=True)
    print("costs per traded dollar: " + ", ".join(f"{k} {v * 1e4:.2f} bp" for k, v in costs.items()), flush=True)
    base = sims[sims["cost"] == next(iter(costs))].set_index("rule")
    table = pd.DataFrame({"trade days after first": base["trade_days_after_first"].astype(int),
                          "traded after first ($)": base["traded_after_first_usd"].round(0)})
    for k in costs:
        table[f"return, cost {k} (%)"] = (sims[sims["cost"] == k].set_index("rule")["return"] * 100).round(3)
    print(table.to_string(), flush=True)
    for _, r in s[~s["cost"].isin(list(costs))].iterrows():
        print(f"{r['rule']}: final ${r['final_nav']:,.2f} ({r['return']:+.3%})", flush=True)
    act = s[s["rule"] == "actual account"]
    ref = sims[(sims["threshold"] == act["threshold"].iloc[0]) & (sims["cost_bp"] == 0)]
    if len(act) and len(ref):
        gap = act["final_nav"].iloc[0] - ref["final_nav"].iloc[0]
        print(f"implementation gap (actual - {ref['rule'].iloc[0]} at zero cost): ${gap:+,.2f}", flush=True)
        logs = res["decisions"]
        sim_trade = logs[logs["rule"] == ref["rule"].iloc[0]]["trade"].to_numpy()
        live_trade = _is_true(d["rebalance"]).to_numpy()
        print(f"simulated {ref['rule'].iloc[0]} trades on the same days as the live account: "
              f"{int((sim_trade == live_trade).sum())}/{len(live_trade)} decisions", flush=True)
    ex = res.get("execution")
    if ex is not None and len(ex):
        t = ex.iloc[-1]
        print(f"execution: {int(t['filled'])}/{int(t['orders'])} orders filled, ${t['traded_usd']:,.0f} traded; "
              f"shortfall vs arrival ${t['shortfall_usd']:+,.2f} ({t['shortfall_bp']:+.2f} bp) = "
              f"delay ${t['delay_usd']:+,.2f} ({t['delay_bp']:+.2f} bp) + fill ${t['fill_usd']:+,.2f} "
              f"({t['fill_bp']:+.2f} bp); fill latency median {t['fill_latency_median_s']:.1f} s", flush=True)


def main() -> int:
    from mfin.backtest.rolling import BacktestConfig

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", help="git ref holding the logs under paper/, e.g. origin/paper-trading")
    ap.add_argument("--log-dir", type=Path, default=RESULTS_DIR / "paper")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "paper_compare")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "main.toml")
    ap.add_argument("--thresholds", default="0.02,0.01,0.005,0", help="comma-separated bands; 0 = every day")
    ap.add_argument("--refresh-prices", action="store_true", help="ignore the cached prices.csv")
    args = ap.parse_args()

    cfg = BacktestConfig.from_toml(args.config)
    logs = read_logs(args.log_dir, args.ref)
    d = live_decisions(logs["decisions"])
    symbols = tickers_of(d) + [cfg.benchmark]
    px_dec, px_close = load_prices(d, symbols, args.out / "prices.csv", refresh=args.refresh_prices)
    costs = {"0": 0.0, "measured": measured_cost(logs["orders"]), "backtest": cfg.cost_bps * 1e-4}
    res = compare(d, logs["orders"], logs["equity"], px_dec, px_close,
                  thresholds=[float(x) for x in args.thresholds.split(",")], costs=costs, benchmark=cfg.benchmark)
    res["execution"] = execution_summary(logs["orders"])
    for name, df in res.items():
        df.to_csv(args.out / f"{name}.csv", index=name == "nav")
    _report(res, d, costs)
    out = args.out.resolve()
    print(f"saved to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
