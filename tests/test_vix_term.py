"""VIX 기간구조의 최신 행 선택 (네트워크 없이 가짜 표로)."""

import numpy as np
import pandas as pd
import pytest

import mfin.data.vix_term as vt

TENORS = [9 / 365, 30 / 365, 0.25, 0.5]


def _patch(monkeypatch, term: pd.DataFrame) -> None:
    monkeypatch.setattr(vt, "get_vix_term", lambda **kw: term)


def test_premarket_partial_row_is_skipped(monkeypatch):
    # 월요일 장 전: 오늘 행에는 ^VIX(GTH 값)만 있다 -> 금요일 종가 행을 써야 한다
    idx = pd.to_datetime(["2026-11-26", "2026-11-27", "2026-11-30"])
    term = pd.DataFrame(
        [[0.15, 0.17, 0.19, 0.20], [0.14, 0.16, 0.18, 0.20], [np.nan, 0.236, np.nan, np.nan]],
        index=idx, columns=TENORS,
    )
    _patch(monkeypatch, term)
    row = vt.latest_vix_term()
    assert row.name == pd.Timestamp("2026-11-27")
    assert list(row.index) == TENORS and row.iloc[1] == pytest.approx(0.16)


def test_complete_last_row_is_used(monkeypatch):
    idx = pd.to_datetime(["2026-11-27", "2026-11-30"])
    term = pd.DataFrame([[0.14, 0.16, 0.18, 0.20], [0.21, 0.22, 0.23, 0.24]], index=idx, columns=TENORS)
    _patch(monkeypatch, term)
    row = vt.latest_vix_term()
    assert row.name == pd.Timestamp("2026-11-30") and len(row) == 4


def test_empty_term_structure_raises(monkeypatch):
    _patch(monkeypatch, pd.DataFrame(columns=TENORS, dtype=float))
    with pytest.raises(vt.DataUnavailableError):
        vt.latest_vix_term()
