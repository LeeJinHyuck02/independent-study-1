"""SPX 옵션체인 전체의 하루치 스냅샷을 저장한다.

거래일마다 반드시 미국 정규장 중에 실행한다. 장이 끝나면 Yahoo가 매수·매도 호가를 지우는 것으로
보이며, 종목마다 체결 시각이 다른 마지막 체결가만 남는다. 기본 실행 경로는 GitHub Actions
예약 실행(.github/workflows/snapshot.yml)이고, 받은 파일은 data-snapshots 브랜치에 쌓인다.

    python -m mfin.data.snapshot_collector
    python -m mfin.data.snapshot_collector --out-dir store/snapshots --require-last-session

yfinance는 과거 옵션체인을 제공하지 않으므로 놓친 날은 나중에 받을 수 없다.
파일은 <out-dir>/<종목>_<YYYYMMDD>.parquet에 시세 날짜(뉴욕)로 저장된다.

저장 판정 (모두 만족해야 저장)
-------------------------------
- 정규장 창: 뉴욕 평일 10:00-16:15 (SPX 옵션 정규 거래 09:30-16:15). 개장(09:30) 직후 30분은
  지연 호가가 덜 채워져 있고 (2026-11-20 09:46 ET 실행에서 ATM 양방향 호가 15%), 창 밖은 GTH·장외
  시간이다. 16:00-16:15에는 지수 현물가가 16:00 종가로 멈춘 채 옵션만 거래되므로, 선도가는
  현물가 대신 풋-콜 패리티로 구한다 (모듈 A가 이미 그렇게 한다).
- 신선도: 지금 - 시세 시각 < 45분. 휴장일(시세 시각이 전 거래일)과 반일장 마감 후를 걸러낸다.
- 호가 하한: ATM 근방(|K/S - 1| < 10%, 만기 7-180일) 계약 중 매수·매도 호가가 모두 있는 비율이
  하한(기본 5%) 이상. 장 마감 후 Yahoo가 호가를 지운 체인(관측값 1-2%)을 걸러낸다.

품질과 같은 날 교체
-------------------
- 위 ATM 양방향 호가 비율이 기준(기본 80%) 이상이면 good이다. 전체 체인 비율은 0DTE·deep OTM
  때문에 장중에도 낮을 수 있어 로그로만 남긴다.
- 같은 날짜 파일이 있으면 그날 가장 좋은 스냅샷을 남긴다. 기존 파일이 good이거나 비율이
  새 것 이상이면 그대로 두고, 아니면 새 것으로 바꾼다. 얇은 스냅샷이라도 놓친 날보다는 낫다.

실행 모드와 종료코드
--------------------
- 일반 실행: 정규장 창 밖이거나 오늘 파일이 이미 good이면 다운로드하지 않고 0. 판정 미달로
  건너뛰어도 0이고, 다운로드 실패도 경고만 남기고 0 (매시 예약 실행이라 실패 메일이 쏟아지지 않게).
- ``--require-last-session`` (마감 후 점검 회차): 항상 다운로드해 마지막 세션 날짜 D(시세 시각의
  뉴욕 날짜)를 구하고, D 16:15 ET가 지났는데 D 파일이 없으면 1. 다운로드 실패도 1.
  실행 시각과 무관하게 동작하며, Yahoo의 체결 시각에 GTH 체결이 반영되지 않는다고 가정한다
  (2026-11-24 22:00 ET 실행에서 마지막 체결이 16:14 ET였다).
- ``--force``: 판정과 무관하게 저장한다 (장외 시험용).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from mfin.data.cache import DataUnavailableError
from mfin.data.option_chain import NY, fetch_chain
from mfin.paths import SNAPSHOT_DIR

DAYS_PER_YEAR = 365.0  # option_chain의 T 규약 (달력일 / 365)
SESSION_OPEN = time(10, 0)  # 정규장 개장은 09:30이지만 첫 30분은 지연 호가가 덜 채워진다
# SPX 옵션 정규 거래는 16:15 ET에 끝난다 (Cboe SPX 규격; 지수 자체는 16:00 마감).
# 16:00에 창을 닫으면 예약 실행이 16:00-16:15에 걸린 날을 통째로 놓친다 (2026-12-03 16:09 ET 실행).
SESSION_CLOSE = time(16, 15)
ATM_BAND = 0.10
ATM_DAYS = (7.0, 180.0)


@dataclass
class Assessment:
    quote_time: pd.Timestamp
    now: pd.Timestamp
    stale_minutes: float
    two_sided_atm: float
    two_sided_all: float
    n_atm: int
    in_session: bool
    valid: bool  # 저장 가능: 정규장 창, 신선도, 호가 하한을 모두 만족
    good: bool  # ATM 양방향 호가 비율이 기준 이상 (그날은 더 받을 필요 없음)
    reasons: list[str] = field(default_factory=list)


@dataclass
class CollectResult:
    status: str  # "saved" | "kept" (같은 날 같거나 더 좋은 파일이 이미 있음) | "skipped"
    name: str  # 파일 이름의 종목 부분 (예: "SPX")
    path: Path
    assessment: Assessment
    previous: float | None = None  # 같은 날 기존 파일의 ATM 양방향 호가 비율 (없으면 None)


def _now() -> pd.Timestamp:
    """현재 뉴욕 시각 (테스트에서 바꿔 끼운다)."""
    return pd.Timestamp.now(tz=NY)


def in_session(now: pd.Timestamp) -> bool:
    """뉴욕 평일 정규장 창(10:00-16:15) 안인가. 휴장일은 시세 신선도 판정이 걸러낸다."""
    now = pd.Timestamp(now).tz_convert(NY)
    return now.weekday() < 5 and SESSION_OPEN <= now.time() < SESSION_CLOSE


def _two_sided(df: pd.DataFrame) -> float:
    if len(df) == 0:
        return float("nan")
    return float(((df["bid"].fillna(0) > 0) & (df["ask"].fillna(0) > 0)).mean())


def _atm_mask(chain: pd.DataFrame, atm_band: float = ATM_BAND, atm_days: tuple[float, float] = ATM_DAYS) -> pd.Series:
    spot = float(chain["spot"].iloc[0])
    days = chain["T"] * DAYS_PER_YEAR
    return (np.abs(chain["K"] / spot - 1.0) < atm_band) & days.between(*atm_days)


def atm_two_sided(
    chain: pd.DataFrame, atm_band: float = ATM_BAND, atm_days: tuple[float, float] = ATM_DAYS
) -> tuple[float, int]:
    """ATM 근방 계약 중 매수·매도 호가가 모두 있는 비율과 그 계약 수."""
    atm = chain[_atm_mask(chain, atm_band, atm_days)]
    return _two_sided(atm), int(len(atm))


def _breakdown(chain: pd.DataFrame) -> str:
    """ATM 근방 양방향 호가 비율을 |K/S-1| 구간·계약 root별로 나눈 진단 문자열 (기준 조정용)."""
    atm = chain[_atm_mask(chain)]
    if len(atm) == 0:
        return "n/a"
    m = np.abs(atm["K"] / float(chain["spot"].iloc[0]) - 1.0)
    parts = [f"|K/S-1|<2% {_two_sided(atm[m < 0.02]):.0%}",
             f"2-5% {_two_sided(atm[(m >= 0.02) & (m < 0.05)]):.0%}",
             f"5-10% {_two_sided(atm[m >= 0.05]):.0%}"]
    if "root" in atm.columns:
        parts += [f"{root or '?'} {_two_sided(g):.0%} (n={len(g)})" for root, g in atm.groupby("root")]
    return ", ".join(parts)


def assess(
    chain: pd.DataFrame,
    now: pd.Timestamp | None = None,
    min_two_sided: float = 0.8,
    floor_two_sided: float = 0.05,
    max_stale_min: float = 45.0,
    atm_band: float = ATM_BAND,
    atm_days: tuple[float, float] = ATM_DAYS,
) -> Assessment:
    """체인이 정규장 중의 살아 있는 호가인지 판정한다 (저장 여부 결정용, 부수효과 없음)."""
    now = _now() if now is None else pd.Timestamp(now).tz_convert(NY)
    quote_time = pd.Timestamp(chain["quote_time"].iloc[0]).tz_convert(NY)
    stale = (now - quote_time).total_seconds() / 60.0
    frac_atm, n_atm = atm_two_sided(chain, atm_band, atm_days)
    frac_all = _two_sided(chain)
    session = in_session(now)

    reasons = []
    if not session:
        reasons.append(f"outside regular session ({now:%a %H:%M} ET, window "
                       f"{SESSION_OPEN:%H:%M}-{SESSION_CLOSE:%H:%M} on weekdays)")
    if n_atm == 0:
        reasons.append("no near-the-money contracts")
    elif not frac_atm >= floor_two_sided:
        reasons.append(f"near-the-money two-sided quotes {frac_atm:.0%} < {floor_two_sided:.0%}; quotes cleared?")
    if stale > max_stale_min:
        reasons.append(f"quotes are {stale:.0f} min old (> {max_stale_min:g}); market closed?")
    good = n_atm > 0 and frac_atm >= min_two_sided
    return Assessment(quote_time, now, stale, frac_atm, frac_all, n_atm, session, not reasons, good, reasons)


def snapshot_path(out_dir: Path, name: str, day: pd.Timestamp) -> Path:
    return Path(out_dir) / f"{name}_{day.strftime('%Y%m%d')}.parquet"


def _existing_two_sided(path: Path) -> float | None:
    """저장된 스냅샷의 ATM 양방향 호가 비율. 파일이 없거나 손상됐으면 None."""
    if not path.exists():
        return None
    try:
        frac, n = atm_two_sided(pd.read_parquet(path, columns=["K", "T", "spot", "bid", "ask"]))
    except Exception:  # noqa: BLE001 - 손상된 파일이면 새 스냅샷으로 교체한다
        return None
    return frac if n > 0 else 0.0


def collect(
    ticker: str = "^SPX",
    max_days: float = 400,
    fallback: str | None = None,
    out_dir: Path | str = SNAPSHOT_DIR,
    min_two_sided: float = 0.8,
    max_stale_min: float = 45.0,
    force: bool = False,
    now: pd.Timestamp | None = None,
    floor_two_sided: float = 0.05,
) -> CollectResult:
    """체인을 받아 판정하고, 저장할 만하면(또는 ``force``) 그날의 가장 좋은 스냅샷으로 남긴다."""
    chain = fetch_chain(ticker, min_days=0, max_days=max_days, fallback=fallback, refresh=True)
    a = assess(chain, now=now, min_two_sided=min_two_sided, floor_two_sided=floor_two_sided,
               max_stale_min=max_stale_min)
    name = str(chain["underlying"].iloc[0]).replace("^", "")
    path = snapshot_path(Path(out_dir), name, a.quote_time)

    print(f"{len(chain)} contracts, {chain['expiry'].nunique()} expiries, spot {chain['spot'].iloc[0]:.2f}, "
          f"quote time {a.quote_time:%Y-%m-%d %H:%M} ET ({a.stale_minutes:.0f} min old), "
          f"two-sided quotes: near-the-money {a.two_sided_atm:.0%} (n={a.n_atm}), all {a.two_sided_all:.0%}",
          flush=True)
    print(f"near-the-money two-sided by bucket: {_breakdown(chain)}", flush=True)

    if not (a.valid or force):
        return CollectResult("skipped", name, path, a)
    prev = _existing_two_sided(path)
    if prev is not None and not force and (prev >= min_two_sided or prev >= a.two_sided_atm):
        return CollectResult("kept", name, path, a, prev)
    path.parent.mkdir(parents=True, exist_ok=True)
    chain.to_parquet(path)
    return CollectResult("saved", name, path, a, prev)


def _warn(msg: str) -> None:
    # GitHub Actions에서는 실행 요약에 경고(annotation)로 표시된다
    prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "WARNING: "
    print(prefix + msg, flush=True)


def _check_last_session(a: Assessment, out_dir: Path, name: str) -> int:
    """마지막 세션(시세 날짜 D)이 끝났는데 D 스냅샷이 없으면 1."""
    close = a.quote_time.replace(hour=SESSION_CLOSE.hour, minute=SESSION_CLOSE.minute, second=0, microsecond=0)
    day = f"{a.quote_time:%Y-%m-%d}"
    if a.now < close:
        print(f"last session {day} has not closed yet; nothing to check", flush=True)
        return 0
    path = snapshot_path(out_dir, name, a.quote_time)
    frac = _existing_two_sided(path)
    if frac is None:
        print(f"ERROR: no snapshot was saved for the last session {day} ({path.name} missing)", flush=True)
        return 1
    print(f"last session {day}: {path.name} present, near-the-money two-sided quotes {frac:.0%}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default="^SPX")
    ap.add_argument("--max-days", type=float, default=400)
    ap.add_argument("--fallback", default=None, help="ticker to use if the main one fails (e.g. SPY)")
    ap.add_argument("--out-dir", type=Path, default=SNAPSHOT_DIR)
    ap.add_argument("--min-two-sided", type=float, default=0.8,
                    help="share of near-the-money contracts with live bid and ask that counts as good")
    ap.add_argument("--floor-two-sided", type=float, default=0.05,
                    help="minimum share of near-the-money two-sided quotes to save at all")
    ap.add_argument("--max-stale-min", type=float, default=45.0, help="maximum age of the quotes in minutes")
    ap.add_argument("--force", action="store_true", help="save even if the quotes look stale")
    ap.add_argument("--require-last-session", action="store_true",
                    help="always download; exit 1 if the last session has closed without a snapshot")
    args = ap.parse_args(argv)
    check = args.require_last_session

    # 일반 실행: 받을 필요가 없으면 Yahoo를 부르지 않는다 (매시 실행, 요청 제한 대비)
    if not (args.force or check):
        now = _now()
        if not in_session(now):
            print(f"outside the regular session ({now:%a %Y-%m-%d %H:%M} ET, window "
                  f"{SESSION_OPEN:%H:%M}-{SESSION_CLOSE:%H:%M} on weekdays); nothing to do", flush=True)
            return 0
        today = snapshot_path(args.out_dir, args.ticker.replace("^", ""), now)
        frac = _existing_two_sided(today)
        if frac is not None and frac >= args.min_two_sided:
            print(f"{today.name} already has good quotes ({frac:.0%}); nothing to do", flush=True)
            return 0

    try:
        res = collect(ticker=args.ticker, max_days=args.max_days, fallback=args.fallback, out_dir=args.out_dir,
                      min_two_sided=args.min_two_sided, floor_two_sided=args.floor_two_sided,
                      max_stale_min=args.max_stale_min, force=args.force)
    except DataUnavailableError as e:
        if check:
            print(f"ERROR: {e}", flush=True)
            return 1
        _warn(f"download failed: {e}")
        return 0

    a = res.assessment
    if res.status == "saved":
        replaced = "" if res.previous is None else f" (replaced a snapshot with {res.previous:.0%} two-sided quotes)"
        print(f"saved -> {res.path}{replaced}", flush=True)
        if not a.valid:
            _warn("saved with --force although: " + "; ".join(a.reasons))
        elif not a.good:
            _warn(f"saved a thin snapshot: near-the-money two-sided quotes {a.two_sided_atm:.0%} "
                  f"< {args.min_two_sided:.0%}; a later run today replaces it if quotes improve")
    elif res.status == "kept":
        print(f"kept {res.path.name}: its two-sided quotes {res.previous:.0%} are good or at least "
              f"this run's {a.two_sided_atm:.0%}", flush=True)
    else:
        _warn("skipped: " + "; ".join(a.reasons))

    if check:
        return _check_last_session(a, Path(args.out_dir), res.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
