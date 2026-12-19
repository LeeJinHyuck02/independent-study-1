"""모의운용 (15주차): 추천 엔진의 목표 비중을 Alpaca Paper 계좌에 하루 한 번 반영한다.

    python -m mfin.live.paper_trader --log-dir results/paper --dry-run   (주문 없이 계산·기록만)
    python -m mfin.live.paper_trader --log-dir results/paper             (실제 Paper 주문)

기본 실행 경로는 GitHub Actions(.github/workflows/paper_trade.yml)이고, 외부 스케줄러가 장중 10:35 ET에
workflow_dispatch로 깨운다. 로그는 paper-trading 브랜치에 쌓인다.

하루 절차
---------
1. 장이 열려 있지 않거나 오늘 이미 (dry-run이 아닌) 실행 기록이 있으면 아무것도 하지 않는다.
   dry-run은 장외에도 끝까지 계산한다 (주문이 없으므로 파이프라인 점검용).
2. 계좌 평가액과 보유에서 현재 비중 π_cur를 구한다.
3. 오늘 시장 상태(SPX 옵션체인 -> VIX -> EWMA 순 변동성)로 엔진(구간 QP)의 목표 비중 π*를 구한다.
   백테스트의 proposed(VIX 기간구조)가 냈을 비중도 그림자 값으로 함께 기록한다.
4. max_i |π*_i - π_cur,i| > 임계치(기본 2%p)이면 모든 자산을 목표로 맞춘다 (백테스트의 임계치 규칙과 같다).
5. 주문은 매도(수량) -> 매수(금액) 순으로, 같은 크기의 조각 n개로 나눠 간격을 두고 넣는다. 조각마다
   계좌 현금을 다시 읽어 매수 금액이 현금을 넘지 않게 줄인다. AC 최적 스케줄(모듈 B2)을 쓰지 않는
   이유: 이 계좌 규모에서는 체결 일정이 비용에 영향을 주지 않는다 (백테스트에서 AC 충격비용이 모든
   전략에서 연 0.3bp 미만). 일정의 모양은 다르다 (κT ≫ 1이라 AC는 첫 30분에 대부분을 체결한다).
   또 Alpaca Paper는 시장충격을 흉내 내지 않으므로 AC의 효과를 모의계좌에서 잴 수도 없다.
6. 결정은 주문 전에, 주문·체결은 조각마다 CSV에 덧붙인다 (중간에 실패해도 기록이 남는다).

기록 (<log-dir>/)
- decisions.csv: 실행별 계좌·변동성 출처·목표/현재/그림자 비중·리밸런싱 여부·계산 지연
- orders.csv: 주문별 결정 시점 가격, 체결가, 체결 상태, 슬리피지(bp, + = 불리)
- equity.csv: 실행 후 계좌 평가액과 종목별 평가액
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from mfin.live.alpaca_client import Broker, OrderInfo, wait_for_fills
from mfin.paths import CONFIG_DIR, ROOT

NY = "America/New_York"
CASH = "CASH"


@dataclass
class PaperConfig:
    tickers: list[str]
    benchmark: str = "SPY"
    gamma: float = 5.0
    horizon: float = 1 / 12
    threshold: float = 0.02
    n_slices: int = 3
    interval: float = 600.0  # 조각 사이 간격 (초)
    min_notional: float = 1.0  # 이보다 작은 주문은 넣지 않는다 ($)
    cash_buffer: float = 0.005  # 매수 가능 현금의 여유분 (가격 변동 대비)
    use_chain: bool = True
    est_cfg: object = None

    @classmethod
    def from_toml(cls, path, **overrides) -> "PaperConfig":
        from mfin.backtest.rolling import BacktestConfig

        bt = BacktestConfig.from_toml(path)
        return cls(tickers=list(bt.tickers), benchmark=bt.benchmark, gamma=bt.gamma, horizon=bt.horizon,
                   est_cfg=bt.est_cfg, **overrides)


# ------------------------------------------------------------------------------- 결정


def decide(cfg: PaperConfig) -> tuple[pd.Series, dict]:
    """오늘 목표 비중(종목 + CASH)과 기록용 메타데이터. 네트워크가 필요하다."""
    from mfin.portfolio.engine import live_state, recommend

    t0 = time.perf_counter()
    state = live_state(cfg.tickers, cfg.benchmark, use_chain=cfg.use_chain, cfg=cfg.est_cfg)
    t1 = time.perf_counter()
    rec = recommend(state, cfg.gamma, horizon=cfg.horizon)
    t2 = time.perf_counter()
    meta = {"vol_source": state.vol_source, "solver": rec.solver, "state_asof": f"{state.asof:%Y-%m-%d}",
            "latency_state_s": t1 - t0, "latency_solve_s": t2 - t1}
    if state.vol_source != "vix":
        # 백테스트 proposed(VIX 기간구조)가 냈을 비중: 운용에는 쓰지 않고 비교용으로만 남긴다
        try:
            sv = live_state(cfg.tickers, cfg.benchmark, use_chain=False, cfg=cfg.est_cfg)
            meta["shadow_vix"] = recommend(sv, cfg.gamma, horizon=cfg.horizon).weights
        except Exception as e:  # noqa: BLE001
            print(f"shadow VIX recommendation failed: {e!r}", flush=True)
    return rec.weights, meta


def current_weights(equity: float, value: dict[str, float], tickers: list[str]) -> pd.Series:
    w = pd.Series({t: value.get(t, 0.0) / equity for t in tickers})
    w[CASH] = 1.0 - w.sum()
    return w


def needs_rebalance(target: pd.Series, current: pd.Series, tickers: list[str], threshold: float) -> tuple[bool, float]:
    dev = float((target[tickers] - current[tickers]).abs().max())
    return dev > threshold, dev


def _floor(x: float, nd: int) -> float:
    m = 10**nd
    return math.floor(x * m + 1e-9) / m


def plan_orders(target: pd.Series, equity: float, qty: dict[str, float], value: dict[str, float],
                prices: dict[str, float], tickers: list[str], min_notional: float = 1.0) -> list[dict]:
    """목표 비중으로 가는 주문. 매도는 수량(목표 0이면 전량), 매수는 금액. 매도가 먼저 온다."""
    sells, buys = [], []
    for t in tickers:
        delta = float(target[t]) * equity - value.get(t, 0.0)
        held = qty.get(t, 0.0)
        if delta < -min_notional and held > 0:
            q = held if target[t] <= 1e-9 else min(held, _floor(-delta / prices[t], 6))
            if q > 0:
                sells.append({"symbol": t, "side": "sell", "qty": q, "notional": None})
        elif delta > min_notional:
            buys.append({"symbol": t, "side": "buy", "qty": None, "notional": _floor(delta, 2)})
    return sells + buys


def slice_order(order: dict, k: int, n: int) -> dict:
    """주문을 n등분한 k번째 조각.

    수량은 10^-6주, 금액은 1센트를 정수 단위로 삼아 나눈다. 전체를 먼저 그 단위로 내림한 뒤(U)
    k번째 조각을 floor(U(k+1)/n) - floor(Uk/n)로 정하므로, 조각의 합은 정확히 U이고 원래 주문을 넘지 않는다.
    (예전에는 마지막 조각을 소수 6자리에서 반올림해서, 보유 수량이 9자리일 때 1e-6주를 더 팔려다 거부됐다.)
    """
    out = dict(order)
    key, nd = ("qty", 6) if order["qty"] is not None else ("notional", 2)
    m = 10**nd
    units = math.floor(order[key] * m + 1e-6)  # 1e-6 단위는 부동소수 오차만 흡수한다 (실제 자릿수보다 훨씬 작다)
    out[key] = (units * (k + 1) // n - units * k // n) / m
    return out


# ------------------------------------------------------------------------------- 기록


def append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.is_file():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def already_ran(log_dir: Path, day: str) -> bool:
    p = log_dir / "decisions.csv"
    if not p.is_file():
        return False
    d = pd.read_csv(p)
    return bool(((d["date"] == day) & (~d["dry_run"].astype(bool))).any())


def _slippage_bp(o: OrderInfo, decision_price: float | None) -> float:
    if not o.filled_avg_price or not decision_price:
        return float("nan")
    sign = 1.0 if o.side == "buy" else -1.0
    return sign * (o.filled_avg_price / decision_price - 1.0) * 1e4


# ------------------------------------------------------------------------------- 실행


def run(broker: Broker, cfg: PaperConfig, log_dir: Path, *, dry_run: bool = False, force: bool = False,
        now: pd.Timestamp | None = None, target_fn: Callable[[PaperConfig], tuple[pd.Series, dict]] = decide,
        sleep: Callable[[float], None] = time.sleep) -> str:
    """하루 한 번의 모의운용. 반환값: "closed" | "already-ran" | "hold" | "rebalanced" | "dry-run"."""
    now = pd.Timestamp.now(tz=NY) if now is None else pd.Timestamp(now).tz_convert(NY)
    day, run_at = f"{now:%Y-%m-%d}", now.isoformat(timespec="seconds")
    tickers = cfg.tickers
    if not broker.is_open():
        if not dry_run:
            print(f"market is closed ({now:%a %Y-%m-%d %H:%M} ET); nothing to do", flush=True)
            return "closed"
        # dry-run은 주문을 넣지 않으므로 장외에도 끝까지 계산해 파이프라인을 점검한다 (시세는 마지막 체결가)
        print(f"market is closed ({now:%a %Y-%m-%d %H:%M} ET); dry run continues with the last prices", flush=True)
    if not dry_run and not force and already_ran(log_dir, day):
        print(f"already ran on {day}; nothing to do (use --force to run again)", flush=True)
        return "already-ran"

    acct = broker.account()
    cur = current_weights(acct.equity, acct.value, tickers)
    target, meta = target_fn(cfg)
    rebalance, dev = needs_rebalance(target, cur, tickers, cfg.threshold)
    prices = broker.latest_prices(tickers)
    orders = plan_orders(target, acct.equity, acct.qty, acct.value, prices, tickers, cfg.min_notional) if rebalance else []

    row = {"run_at": run_at, "date": day, "dry_run": dry_run, "equity": acct.equity, "cash": acct.cash,
           "vol_source": meta.get("vol_source"), "solver": meta.get("solver"), "state_asof": meta.get("state_asof"),
           "rebalance": rebalance, "max_dev": dev, "threshold": cfg.threshold, "n_orders": len(orders),
           "latency_state_s": meta.get("latency_state_s"), "latency_solve_s": meta.get("latency_solve_s")}
    shadow = meta.get("shadow_vix")
    for t in tickers + [CASH]:
        row[f"w_target_{t}"] = float(target[t])
        row[f"w_current_{t}"] = float(cur[t])
        row[f"w_vix_{t}"] = float(shadow[t]) if shadow is not None else (float(target[t]) if meta.get("vol_source") == "vix" else np.nan)
    append_csv(log_dir / "decisions.csv", [row])

    print(f"equity ${acct.equity:,.2f}, vol source {meta.get('vol_source')}, max |target - current| {dev:.2%} "
          f"(threshold {cfg.threshold:.0%}) -> {'rebalance' if rebalance else 'hold'}", flush=True)
    print(pd.DataFrame({"current": cur, "target": target}).mul(100).round(2).to_string(), flush=True)
    if dry_run or not orders:
        for o in orders:
            print(f"  planned {o['side']:4s} {o['symbol']}: "
                  + (f"{o['qty']:.6f} sh" if o["qty"] is not None else f"${o['notional']:,.2f}"), flush=True)
        if dry_run:
            append_csv(log_dir / "orders.csv", [{"run_at": run_at, "date": day, "slice": -1, **o,
                                                 "decision_price": prices.get(o["symbol"]), "status": "dry-run"}
                                                for o in orders])
        return "dry-run" if dry_run else "hold"

    stamp = f"{now:%Y%m%d%H%M}"
    n = max(1, cfg.n_slices)
    for k in range(n):
        if k:
            sleep(cfg.interval)
        px = broker.latest_prices(tickers)
        done: list[tuple[dict, OrderInfo, float | None]] = []
        # 매도 먼저, 체결을 기다린 뒤 남은 현금 안에서 매수
        for side in ("sell", "buy"):
            part = [slice_order(o, k, n) for o in orders if o["side"] == side]
            part = [p for p in part if (p["qty"] or 0) > 0 or (p["notional"] or 0) >= cfg.min_notional]
            if side == "buy" and part:
                avail = broker.account().cash * (1.0 - cfg.cash_buffer)
                total = sum(p["notional"] for p in part)
                if total > avail:
                    scale = max(avail, 0.0) / total
                    for p in part:
                        p["notional"] = _floor(p["notional"] * scale, 2)
                    part = [p for p in part if p["notional"] >= cfg.min_notional]
            submitted = []
            for p in part:
                cid = f"mfin-{stamp}-{k}-{p['symbol']}-{side}"
                try:
                    info = broker.submit(p["symbol"], side, qty=p["qty"], notional=p["notional"], client_order_id=cid)
                except Exception as e:  # noqa: BLE001
                    print(f"  order {cid} failed: {e!r}", flush=True)
                    info = OrderInfo("", cid, p["symbol"], side, f"error: {e}", p["qty"], p["notional"])
                    done.append((p, info, px.get(p["symbol"])))
                    continue
                submitted.append((p, info))
            filled = wait_for_fills(broker, [i for _, i in submitted], sleep=sleep) if submitted else []
            done += [(p, f, px.get(p["symbol"])) for (p, _), f in zip(submitted, filled)]
        rows = []
        for p, o, dp in done:
            rows.append({"run_at": run_at, "date": day, "slice": k, "symbol": o.symbol, "side": o.side,
                         "qty": p["qty"], "notional": p["notional"], "decision_price": dp,
                         "client_order_id": o.client_order_id, "order_id": o.order_id, "status": o.status,
                         "filled_qty": o.filled_qty, "filled_avg_price": o.filled_avg_price,
                         "submitted_at": o.submitted_at, "filled_at": o.filled_at,
                         "slippage_bp": _slippage_bp(o, dp)})
            print(f"  slice {k}: {o.side:4s} {o.symbol} {o.status} {o.filled_qty:.6f} @ {o.filled_avg_price}", flush=True)
        append_csv(log_dir / "orders.csv", rows)

    after = broker.account()
    eq = {"run_at": run_at, "date": day, "equity": after.equity, "cash": after.cash}
    eq.update({f"value_{t}": after.value.get(t, 0.0) for t in tickers})
    append_csv(log_dir / "equity.csv", [eq])
    print(f"after trading: equity ${after.equity:,.2f}, cash ${after.cash:,.2f}", flush=True)
    return "rebalanced"


def main() -> int:
    from mfin.live.alpaca_client import AlpacaPaperBroker

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "main.toml")
    ap.add_argument("--log-dir", type=Path, default=ROOT / "results" / "paper")
    ap.add_argument("--threshold", type=float, default=0.02, help="rebalance when max |target - current| exceeds this")
    ap.add_argument("--slices", type=int, default=3)
    ap.add_argument("--interval", type=float, default=600.0, help="seconds between slices")
    ap.add_argument("--no-chain", action="store_true", help="use the VIX term structure instead of SPX options")
    ap.add_argument("--dry-run", action="store_true", help="compute and log the decision without placing orders")
    ap.add_argument("--force", action="store_true", help="run even if today already has a (non-dry) run")
    args = ap.parse_args()
    cfg = PaperConfig.from_toml(args.config, threshold=args.threshold, n_slices=args.slices,
                                interval=args.interval, use_chain=not args.no_chain)
    status = run(AlpacaPaperBroker(), cfg, args.log_dir, dry_run=args.dry_run, force=args.force)
    print(f"status: {status}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
