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


def test_no_match_pnl_tab():
    """Tab MATCH P&L sudah dihapus dari daftar tab utama."""
    src = open('app.py', encoding='utf-8').read()
    assert 'MATCH P&L' not in src
    assert 'render_match_pnl' not in src
    assert 'render_ou_history' in src
