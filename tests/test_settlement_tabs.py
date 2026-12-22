"""Tab Settlement: total akumulasi AH + OU; tab MATCH P&L dihapus (2026-12-06).

Permintaan Ery: tab MATCH P&L dihapus; tab Settlement berisi total akumulasi
profit AH + OU (dua pasar yang dipertaruhkan); tab 1X2/AH/OU/BTTS berisi
history + akumulasi profit tiap pasar (NO BET benar/salah masuk history).
"""
import sys
from unittest.mock import MagicMock

sys.modules['streamlit'] = MagicMock()

import pytest
import pandas as pd

from app import compute_settlement_totals


def _history():
    # 3 match settle: 1 AH menang, 1 OU menang, 1 OU NO BET.
    return pd.DataFrame([
        {
            'match_uid': 'm1', 'settlement_time': '2026-12-06 10:00:00',
            'home_team': 'A', 'away_team': 'B', 'home_goals': 2, 'away_goals': 0,
            'prediction_ah': 'HOME', 'stake_ah': 100000.0, 'ah_line': -0.5,
            'ah_home_odds': 1.90, 'ah_away_odds': 1.90,
            'recommendation': 'NO BET', 'stake': 0.0,
            'prediction': 'OVER 2.5', 'current_ou': 2.5,
            'current_over_odds': 1.90, 'current_under_odds': 1.90,
        },
        {
            'match_uid': 'm2', 'settlement_time': '2026-12-06 12:00:00',
            'home_team': 'C', 'away_team': 'D', 'home_goals': 2, 'away_goals': 1,
            'prediction_ah': 'NO BET', 'stake_ah': 0.0, 'ah_line': 0.0,
            'ah_home_odds': 1.90, 'ah_away_odds': 1.90,
            'recommendation': 'TARUHAN', 'stake': 100000.0,
            'prediction': 'OVER 2.5', 'current_ou': 2.5,
            'current_over_odds': 1.90, 'current_under_odds': 1.90,
        },
        {
            'match_uid': 'm3', 'settlement_time': '2026-12-06 14:00:00',
            'home_team': 'E', 'away_team': 'F', 'home_goals': 0, 'away_goals': 0,
            'prediction_ah': 'NO BET', 'stake_ah': 0.0, 'ah_line': 0.0,
            'ah_home_odds': 1.90, 'ah_away_odds': 1.90,
            'recommendation': 'NO BET', 'stake': 0.0,
            'prediction': 'UNDER 2.5', 'current_ou': 2.5,
            'current_over_odds': 1.90, 'current_under_odds': 1.90,
        },
    ])


def test_settlement_totals_ah_plus_ou():
    t = compute_settlement_totals(_history())
    assert t['n_matches'] == 3
    # AH HOME -0.5, FT 2-0 -> menang penuh: 100000 x (1.90-1) = 90000
    assert t['n_ah_bets'] == 1
    assert t['ah_profit'] == pytest.approx(90000.0)
    # OU OVER 2.5, FT 2-1 (3 gol) -> menang penuh: 90000
    assert t['n_ou_bets'] == 1
    assert t['ou_profit'] == pytest.approx(90000.0)
    assert t['total_profit'] == pytest.approx(180000.0)


def test_settlement_totals_empty():
    t = compute_settlement_totals(pd.DataFrame())
    assert t['n_matches'] == 0
    assert t['total_profit'] == 0.0


def test_settlement_totals_exclude_uids():
    """Match baseline (uid m1, m2) dilewati — tidak double-counting."""
    t = compute_settlement_totals(_history(), exclude_uids={'m1', 'm2'})
    # Tinggal m3 (OU NO BET) -> 0 taruhan, total 0.
    assert t['n_matches'] == 1
    assert t['n_ah_bets'] == 0
    assert t['n_ou_bets'] == 0
    assert t['total_profit'] == 0.0


def test_settlement_skips_rows_without_bet_record():
    """Baris tanpa recommendation/stake (NaN) BUKAN taruhan: dilewati.

    Regresi 2026-12-06: 887 baris Mar–Jul 2026 tanpa catatan terhitung
    sebagai taruhan Rp100.000 dan memalsukan akumulasi OU +Rp31,1jt.
    """
    import numpy as np
    df = pd.DataFrame([
        # Baris tanpa catatan (NaN): harus dilewati, profit 0.
        {'match_uid': 'nan1', 'settlement_time': '2026-05-01 10:00:00',
         'recommendation': np.nan, 'stake': np.nan, 'prediction': 'OVER 2.5',
         'current_ou': 2.5, 'current_over_odds': 1.95, 'current_under_odds': 1.85,
         'home_goals': 2, 'away_goals': 1},
        # Baris taruhan tercatat: OVER 2.5, FT 2-1 = 3 gol -> WIN +95.000.
        {'match_uid': 'bet1', 'settlement_time': '2026-08-01 10:00:00',
         'recommendation': 'TARUHAN', 'stake': 100000.0, 'prediction': 'OVER 2.5',
         'current_ou': 2.5, 'current_over_odds': 1.95, 'current_under_odds': 1.85,
         'home_goals': 2, 'away_goals': 1},
    ])
    t = compute_settlement_totals(df)
    assert t['n_ou_bets'] == 1
    assert t['ou_profit'] == pytest.approx(95000.0)
    assert t['total_profit'] == pytest.approx(95000.0)


def test_settlement_engine_nan_row_is_no_bet():
    """SettlementEngine: baris tanpa recommendation/stake -> NO BET, profit 0."""
    import numpy as np
    from services.settlement import SettlementEngine
    row = {'recommendation': np.nan, 'stake': np.nan, 'prediction': 'OVER 2.5',
           'current_ou': 2.5, 'current_over_odds': 1.95, 'current_under_odds': 1.85}
    res = SettlementEngine.evaluate(row, 2, 1)
    assert res['profit'] == 0.0
    assert res['result'] == 'NO BET'


def test_load_settlement_baseline():
    """baseline_109.json termuat: 109 match, total -312.495."""
    from app import load_settlement_baseline
    b = load_settlement_baseline()
    assert b is not None
    assert b['n_matches'] == 109
    assert len(b['match_uids']) == 109
    assert b['total_profit'] == pytest.approx(-312495.0)
    assert b['ah']['n_bets'] == 100
    assert b['ou']['n_bets'] == 91


def test_no_match_pnl_tab():
    """Tab MATCH P&L sudah dihapus dari daftar tab utama."""
    src = open('app.py', encoding='utf-8').read()
    assert 'MATCH P&L' not in src
    assert 'render_match_pnl' not in src
    assert 'render_ou_history' in src


# --- Jam kickoff (WIB) di Pending Manager (2026-12-06) ---

def test_format_kickoff_wib_today():
    from app import format_kickoff_wib
    from datetime import datetime, timedelta, timezone
    now_wib = datetime.now(timezone(timedelta(hours=7)))
    ko = now_wib.strftime('%Y-%m-%d 20:00')
    assert format_kickoff_wib(ko) == now_wib.strftime('%d %b %Y 20:00 WIB')


def test_format_kickoff_wib_other_day():
    from app import format_kickoff_wib
    assert format_kickoff_wib('2026-12-07 18:30') == '07 Dec 2026 18:30 WIB'


def test_format_kickoff_wib_invalid():
    from app import format_kickoff_wib
    assert format_kickoff_wib(None) is None
    assert format_kickoff_wib('bukan tanggal') is None


def test_is_likely_live():
    from app import is_likely_live
    from datetime import datetime, timedelta, timezone
    now_wib = datetime.now(timezone(timedelta(hours=7)))
    # Kickoff 30 menit lalu -> live.
    assert is_likely_live((now_wib - timedelta(minutes=30)).strftime('%Y-%m-%d %H:%M')) is True
    # Kickoff 3 jam lalu -> sudah selesai.
    assert is_likely_live((now_wib - timedelta(hours=3)).strftime('%Y-%m-%d %H:%M')) is False
    # Kickoff 1 jam lagi -> belum live.
    assert is_likely_live((now_wib + timedelta(hours=1)).strftime('%Y-%m-%d %H:%M')) is False


# --- Akumulasi tab AH/OU = Settlement; total match 7 hari satu definisi ---

def test_market_accumulated_profit_uses_baseline_not_stored_rows():
    """Regresi 2026-12-09: tab OU menjumlah profit tersimpan lama milik
    match baseline (-Rp16.000) sehingga selisih dari Settlement, dan tab
    AH tidak memuat baseline. Akumulasi per pasar harus baseline backtest
    + live di luar uid baseline, persis tab Settlement."""
    from app import market_accumulated_profit
    baseline = {
        'match_uids': ['m1', 'm2'],
        'ah': {'profit': -217495.0},
        'ou': {'profit': -95000.0},
    }
    # _history(): m1 AH menang +90.000, m2 OU menang +90.000, m3 NO BET.
    # Sejak 22 Des 2026 baseline backtest terpisah: m1/m2 baseline
    # dikecualikan dan profit baseline TIDAK masuk akumulasi nyata.
    assert market_accumulated_profit(_history(), 'ah', baseline) == pytest.approx(0.0)
    assert market_accumulated_profit(_history(), 'ou', baseline) == pytest.approx(0.0)
    # Tanpa baseline: akumulasi = live apa adanya.
    assert market_accumulated_profit(_history(), 'ah', {}) == pytest.approx(90000.0)
    assert market_accumulated_profit(_history(), 'ou', {}) == pytest.approx(90000.0)


def test_settled_match_count_7d_includes_rows_without_prediction_ah():
    """Regresi 2026-12-09: total pertandingan 7 hari tab AH 185 vs OU 201
    karena AH hanya menghitung baris ber-prediction_ah. Definisi bersama:
    semua match settle dalam rentang."""
    import numpy as np
    from datetime import date
    from app import settled_match_count_7d
    df = pd.DataFrame([
        {'settlement_time': '2026-12-09 10:00:00', 'prediction_ah': 'HOME'},
        {'settlement_time': '2026-12-04 10:00:00', 'prediction_ah': np.nan},
        {'settlement_time': '2026-12-02 10:00:00', 'prediction_ah': 'AWAY'},
        {'settlement_time': None, 'prediction_ah': 'HOME'},
    ])
    assert settled_match_count_7d(df, date(2026, 12, 9)) == 2
    assert settled_match_count_7d(pd.DataFrame(), date(2026, 12, 9)) == 0


def test_market_accumulation_excludes_old_history_before_current_dataset():
    """Akumulasi nyata dataset seragam; baseline backtest terpisah.

    History lama di luar baseline tidak boleh masuk lagi sebagai
    ribuan match live.
    """
    from app import market_accumulated_profit
    df = _history()
    old = df.iloc[[1]].copy()
    old['match_uid'] = 'old1'
    old['settlement_time'] = '2026-09-01 10:00:00'
    df = pd.concat([df, old], ignore_index=True)
    baseline = {
        'match_uids': [],
        'ah': {'profit': -217495.0},
        'ou': {'profit': -95000.0},
    }
    # m2 OU menang +90.000 pada dataset saat ini; old1 OU menang
    # +90.000 lama dan profit baseline harus dikecualikan.
    assert market_accumulated_profit(df, 'ou', baseline) == pytest.approx(90000.0)


def test_cumulative_profit_series_baseline_terpisah():
    from app import cumulative_profit_series
    baseline = {
        'match_uids': [],
        'ah': {'profit': -217495.0},
        'ou': {'profit': -95000.0},
    }
    series = cumulative_profit_series(_history(), baseline)
    assert list(series.columns) == ['AH', 'OU', 'Total AH+OU']
    # Deret nyata mulai Rp0; baseline backtest tidak masuk deret.
    assert series.iloc[0]['AH'] == pytest.approx(0.0)
    assert series.iloc[-1]['AH'] == pytest.approx(90000.0)
    assert series.iloc[-1]['OU'] == pytest.approx(90000.0)
    assert series.iloc[-1]['Total AH+OU'] == pytest.approx(180000.0)
