"""Tab AH History harus menampilkan riwayat match yang dipasang (per match),
seperti tab BTTS/1X2 — bukan hanya metrik agregat.

Laporan Ery 2026-12-05: tab AH hanya menampilkan Profit Akumulasi, Total
Profit 7 hari, jumlah taruhan dan ROI — tidak ada daftar match-nya, padahal
tab BTTS menampilkan "Riwayat BTTS (7 Hari)" per match.
"""
from datetime import datetime, timedelta

import pandas as pd
import pytest


class _Expander:
    def __init__(self, recorder, label):
        self._recorder = recorder
        self._label = label

    def __enter__(self):
        self._recorder.append(f"EXPANDER: {self._label}")
        return self

    def __exit__(self, *exc):
        return False


class _FakeSt:
    """Pengganti st untuk render_ah_history (tanpa reload modul app)."""

    def __init__(self):
        self.calls = []

    def subheader(self, text):
        self.calls.append(f"SUBHEADER: {text}")

    def caption(self, text):
        self.calls.append(f"CAPTION: {text}")

    def metric(self, label, value):
        self.calls.append(f"METRIC: {label} = {value}")

    def info(self, text):
        self.calls.append(f"INFO: {text}")

    def markdown(self, text, unsafe_allow_html=False):
        self.calls.append(f"MARKDOWN: {text}")

    def expander(self, label):
        return _Expander(self.calls, label)

    def columns(self, n):
        raise NotImplementedError("columns tidak dipakai di render_ah_history")


@pytest.fixture()
def fake_st(monkeypatch):
    # Import app di sini (lazy), BUKAN di level modul: test_match_summary
    # mengimpor app dengan streamlit yang di-mock — impor app di level modul
    # di file ini akan mengubah urutan impor itu dan merusak tes tersebut.
    import app as app_module
    st = _FakeSt()
    monkeypatch.setattr(app_module, "st", st)
    return st, app_module


class _FakeStorage:
    def __init__(self, df):
        self._df = df

    def load_dataframe(self, resource):
        return self._df


def _history_df():
    today = datetime.now()
    rows = [
        # FULL WIN: Bayern AWAY +2.25, FT 1-0.
        dict(match_uid="Bayern|Paderborn", home_team="Bayern", away_team="Paderborn",
             league_name="Bundesliga", prediction_ah="AWAY", ah_line=2.25,
             ah_home_odds=1.90, ah_away_odds=1.90, stake_ah=105263,
             profit_ah=94737, result_ah="FULL WIN",
             home_goals=1, away_goals=0,
             settlement_time=(today - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")),
        # HALF WIN: Syunik AWAY +0.25, FT 1-1.
        dict(match_uid="Syunik|Sardarapat", home_team="Syunik", away_team="Sardarapat",
             league_name="Armenia", prediction_ah="AWAY", ah_line=0.25,
             ah_home_odds=1.85, ah_away_odds=1.85, stake_ah=136986,
             profit_ah=50000, result_ah="HALF WIN",
             home_goals=1, away_goals=1,
             settlement_time=(today - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S")),
        # FULL LOSE: Bologna AWAY -0.75, FT 1-0.
        dict(match_uid="Bologna|Roma", home_team="Bologna", away_team="Roma",
             league_name="Serie A", prediction_ah="AWAY", ah_line=-0.75,
             ah_home_odds=1.95, ah_away_odds=1.95, stake_ah=100000,
             profit_ah=-100000, result_ah="FULL LOSE",
             home_goals=1, away_goals=0,
             settlement_time=(today - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")),
        # NO BET: Zira.
        dict(match_uid="Zira|Sabah", home_team="Zira", away_team="Sabah",
             league_name="Azerbaijan", prediction_ah="NO BET", ah_line=0.0,
             ah_home_odds=None, ah_away_odds=None, stake_ah=0,
             profit_ah=None, result_ah=None,
             home_goals=0, away_goals=1,
             settlement_time=(today - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")),
    ]
    return pd.DataFrame(rows)


def test_ah_history_renders_match_list(fake_st):
    st, app_module = fake_st
    storage = _FakeStorage(_history_df())
    app_module.render_ah_history(None, storage)
    text = "\n".join(st.calls)
    # Accordion riwayat 7 hari harus ada.
    assert "Riwayat AH (7 Hari)" in text
    # Tiap match yang dipasang tampil dengan nama tim + hasil + profit.
    assert "Bayern vs Paderborn" in text
    assert "Syunik vs Sardarapat" in text
    assert "Bologna vs Roma" in text
    # NO BET juga tampil (seperti tab BTTS).
    assert "Zira vs Sabah" in text
    # Hasil + profit tampil.
    assert "FULL WIN" in text
    assert "HALF WIN" in text
    assert "FULL LOSE" in text
    # Line tampil konvensi bandar: AWAY +2.25 (bukan -2.25 internal).
    assert "+2.25" in text
    assert "AWAY +0.25" in text


def test_ah_history_metrics_still_present(fake_st):
    st, app_module = fake_st
    storage = _FakeStorage(_history_df())
    app_module.render_ah_history(None, storage)
    text = "\n".join(st.calls)
    assert "Profit Akumulasi AH (baseline + dataset seragam)" in text
    assert "Total Profit AH (7 Hari)" in text
    assert "Taruhan AH (7 Hari)" in text
    assert "ROI AH (7 Hari)" in text
