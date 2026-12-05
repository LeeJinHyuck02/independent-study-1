"""옵션체인 스냅샷 수집기의 저장 판정·같은 날 교체·점검 회차 (네트워크 없이 가짜 체인으로)."""

import numpy as np
import pandas as pd
import pytest

import mfin.data.snapshot_collector as sc
from mfin.data.option_chain import NY

S = 6000.0
OPEN_DAY = pd.Timestamp("2026-11-20 14:00", tz=NY)  # 금요일 장중


def fake_chain(quote_time, atm_quoted=1.0, far_quoted=0.0):
    """ATM 근방(|K/S-1| < 10%, 7-180일) 계약 중 ``atm_quoted`` 비율에만 호가가 있는 체인."""
    rows = []
    for days in (0.5, 30.0, 90.0, 300.0):
        for K in np.linspace(0.5 * S, 1.5 * S, 41):
            rows.append({"K": K, "T": days / 365.0, "expiry": quote_time + pd.Timedelta(days=days)})
    c = pd.DataFrame(rows)
    near = (np.abs(c["K"] / S - 1) < 0.10) & (c["T"] * 365).between(7, 180)
    rank = near.cumsum().where(near, 0)
    quoted = np.where(near, rank <= round(atm_quoted * near.sum()), np.arange(len(c)) % 10 < far_quoted * 10)
    c["bid"] = np.where(quoted, 1.0, 0.0)
    c["ask"] = np.where(quoted, 1.2, 0.0)
    c["underlying"], c["spot"], c["quote_time"] = "^SPX", S, quote_time
    return c


@pytest.fixture
def market(monkeypatch):
    """fetch_chain과 현재 시각을 바꿔 끼운다. state['chain'], state['now']를 테스트가 정한다."""
    state = {"now": OPEN_DAY, "chain": fake_chain(OPEN_DAY - pd.Timedelta(minutes=2)), "calls": 0}

    def fetch(*a, **k):
        state["calls"] += 1
        return state["chain"]

    monkeypatch.setattr(sc, "fetch_chain", fetch)
    monkeypatch.setattr(sc, "_now", lambda: state["now"])
    return state


def _set(market, quote_time, atm_quoted=1.0, lag_min=1):
    market["chain"] = fake_chain(quote_time, atm_quoted)
    market["now"] = quote_time + pd.Timedelta(minutes=lag_min)


# ------------------------------------------------------------------------------- 판정


def test_assess_live_quotes_valid_even_if_far_strikes_unquoted():
    a = sc.assess(fake_chain(OPEN_DAY, atm_quoted=0.9, far_quoted=0.0), now=OPEN_DAY + pd.Timedelta(minutes=5))
    assert a.valid and a.good and a.in_session
    assert a.two_sided_atm == pytest.approx(0.9, abs=0.05) and a.two_sided_all < 0.5


def test_assess_thin_quotes_are_savable_but_not_good():
    a = sc.assess(fake_chain(OPEN_DAY, atm_quoted=0.15), now=OPEN_DAY)
    assert a.valid and not a.good


def test_assess_rejects_cleared_and_stale_quotes():
    cleared = sc.assess(fake_chain(OPEN_DAY, atm_quoted=0.02), now=OPEN_DAY)
    assert not cleared.valid and "two-sided" in cleared.reasons[0]
    stale = sc.assess(fake_chain(OPEN_DAY - pd.Timedelta(hours=3)), now=OPEN_DAY)
    assert not stale.valid and stale.in_session and "min old" in stale.reasons[0]


@pytest.mark.parametrize("hhmm", ["09:45", "16:15", "20:30"])
def test_assess_rejects_fresh_quotes_outside_regular_session(hhmm):
    # 개장 직후(지연 호가가 덜 참)와 GTH 시간대는 호가가 신선해도 저장하지 않는다
    t = pd.Timestamp(f"2026-11-20 {hhmm}", tz=NY)
    a = sc.assess(fake_chain(t - pd.Timedelta(minutes=1)), now=t)
    assert not a.valid and not a.in_session and "outside regular session" in a.reasons[0]


def test_session_runs_until_spx_options_close():
    # SPX 옵션 정규 거래는 16:15 ET까지. 16:00-16:15 실행도 장중으로 본다
    assert sc.in_session(pd.Timestamp("2026-12-03 16:09", tz=NY))
    assert not sc.in_session(pd.Timestamp("2026-12-03 16:15", tz=NY))


def test_weekend_is_outside_session():
    assert not sc.in_session(pd.Timestamp("2026-11-21 12:00", tz=NY))
    assert sc.in_session(pd.Timestamp("2026-11-20 12:00", tz=NY))


# ------------------------------------------------------------------------------- 저장·교체


def test_skip_does_not_write_unless_forced(market, tmp_path):
    market["chain"] = fake_chain(OPEN_DAY, atm_quoted=0.0)
    res = sc.collect(out_dir=tmp_path)
    assert res.status == "skipped" and not res.path.exists()
    res = sc.collect(out_dir=tmp_path, force=True)
    assert res.status == "saved" and res.path.exists() and res.path.parent == tmp_path
    assert res.path.name == "SPX_20261120.parquet"


def test_best_snapshot_of_the_day_is_kept(market, tmp_path):
    steps = [  # (시세 시각, ATM 호가 비율, 기대 결과)
        ("10:30", 0.3, "saved"),  # 첫 저장: 얇아도 남긴다
        ("11:30", 0.2, "kept"),  # 더 얇으면 그대로
        ("12:30", 0.6, "saved"),  # 나아지면 교체
        ("13:30", 0.9, "saved"),  # good
        ("14:30", 1.0, "kept"),  # good이 생긴 뒤에는 바꾸지 않는다
    ]
    kept_quote = None
    for hhmm, frac, expected in steps:
        _set(market, pd.Timestamp(f"2026-11-20 {hhmm}", tz=NY), frac)
        res = sc.collect(out_dir=tmp_path)
        assert res.status == expected, hhmm
        if expected == "saved":
            kept_quote = market["chain"]["quote_time"].iloc[0]
        assert pd.read_parquet(res.path)["quote_time"].iloc[0] == kept_quote
    assert sc._existing_two_sided(res.path) == pytest.approx(0.9, abs=0.05)


def test_corrupt_existing_file_is_replaced(market, tmp_path):
    _set(market, OPEN_DAY, 0.5)
    path = sc.snapshot_path(tmp_path, "SPX", OPEN_DAY)
    path.write_bytes(b"not a parquet file")
    assert sc.collect(out_dir=tmp_path).status == "saved"


# ------------------------------------------------------------------------------- main: 일반 실행


def test_main_does_not_download_outside_session(market, tmp_path):
    market["now"] = pd.Timestamp("2026-11-30 05:30", tz=NY)
    assert sc.main(["--out-dir", str(tmp_path)]) == 0
    assert market["calls"] == 0


def test_main_does_not_download_when_today_is_already_good(market, tmp_path):
    _set(market, OPEN_DAY, 0.9)
    assert sc.main(["--out-dir", str(tmp_path)]) == 0 and market["calls"] == 1
    market["now"] = OPEN_DAY + pd.Timedelta(hours=1)
    assert sc.main(["--out-dir", str(tmp_path)]) == 0 and market["calls"] == 1
    # 얇은 파일만 있으면 다시 받는다
    other = tmp_path / "thin"
    _set(market, OPEN_DAY, 0.3)
    sc.main(["--out-dir", str(other)])
    market["now"] = OPEN_DAY + pd.Timedelta(hours=1)
    sc.main(["--out-dir", str(other)])
    assert market["calls"] == 3


def test_download_failure_warns_in_regular_runs_and_fails_the_check(market, monkeypatch, tmp_path):
    def boom(*a, **k):
        raise sc.DataUnavailableError("blocked")

    monkeypatch.setattr(sc, "fetch_chain", boom)
    assert sc.main(["--out-dir", str(tmp_path)]) == 0
    assert sc.main(["--out-dir", str(tmp_path), "--require-last-session"]) == 1


# ------------------------------------------------------------------------------- main: 마감 후 점검


def test_require_last_session_fails_only_when_that_session_is_missing(market, tmp_path):
    args = ["--out-dir", str(tmp_path), "--require-last-session"]
    # 금요일 마감 후(예약 실행이 늦어져 토요일 새벽에 돌아도 같다): 금요일 파일이 없으면 실패
    market["chain"] = fake_chain(pd.Timestamp("2026-11-20 16:14", tz=NY))
    for now in ("2026-11-20 16:41", "2026-11-21 02:30"):
        market["now"] = pd.Timestamp(now, tz=NY)
        assert sc.main(args) == 1
    # 장중에 저장해 두었으면 성공 (점검 회차는 판정 미달이라 새로 저장하지 않는다)
    _set(market, OPEN_DAY, 0.4)
    assert sc.main(["--out-dir", str(tmp_path)]) == 0
    market["chain"] = fake_chain(pd.Timestamp("2026-11-20 16:14", tz=NY))
    market["now"] = pd.Timestamp("2026-11-21 02:30", tz=NY)
    assert sc.main(args) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["SPX_20261120.parquet"]


def test_check_run_between_index_and_options_close_saves(market, tmp_path):
    # 2026-12-03 회귀: 늦어진 예약 실행이 16:09 ET에 돌았다. 호가가 살아 있으면 저장하고 실패하지 않는다
    _set(market, pd.Timestamp("2026-12-03 15:58", tz=NY), 0.9, lag_min=11)
    assert sc.main(["--out-dir", str(tmp_path), "--require-last-session"]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["SPX_20261203.parquet"]


def test_require_last_session_before_the_close_does_not_fail(market, tmp_path):
    # 예약 실행이 다음 날 장중까지 밀린 경우: 오늘 세션이 아직 끝나지 않았으므로 판단하지 않는다
    _set(market, OPEN_DAY, 0.0)
    assert sc.main(["--out-dir", str(tmp_path), "--require-last-session"]) == 0


def test_require_last_session_on_holiday_checks_the_previous_session(market, tmp_path):
    # 추수감사절 11/26 밤: 시세 시각이 11/25 마감이므로 11/25 파일을 본다
    args = ["--out-dir", str(tmp_path), "--require-last-session"]
    market["chain"] = fake_chain(pd.Timestamp("2026-11-25 16:15", tz=NY))
    market["now"] = pd.Timestamp("2026-11-26 21:00", tz=NY)
    assert sc.main(args) == 1
    fake_chain(pd.Timestamp("2026-11-25 14:00", tz=NY)).to_parquet(tmp_path / "SPX_20261125.parquet")
    assert sc.main(args) == 0
