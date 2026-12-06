"""CS top-2 + 1X2 + BTTS tetap disimpan sebagai data pembelajaran (tanpa stake).

2026-12-06, permintaan Ery: CS yang dijeda tetap menyimpan 2 skor teratas
(skor + odds, stake 0) dengan label "2 Top kemungkinan skor"; 1X2 dan BTTS
juga tetap tersimpan (probabilitas + persentase) untuk evaluasi.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import reconstruct_summary_from_row


def _row(**over):
    base = {
        'home_team': 'Atletico Nacional', 'away_team': 'Millonarios',
        'league_name': 'Colombia Liga BetPlay',
        'prediction': 'OVER 2.5', 'recommendation': 'NO BET', 'stake': 0,
        'current_ou': 2.5, 'current_over_odds': 1.9, 'current_under_odds': 1.9,
        'cs_score_1': '1:1', 'cs_odds_1': 5.6, 'cs_stake_1': 0.0,
        'cs_score_2': '1:2', 'cs_odds_2': 13.0, 'cs_stake_2': 0.0,
        'cs_score_3': None, 'cs_odds_3': None, 'cs_stake_3': None,
        'prob_btts': 0.542,
        'prob_1x2_hybrid_home': 0.40, 'prob_1x2_hybrid_draw': 0.23,
        'prob_1x2_hybrid_away': 0.37,
    }
    base.update(over)
    return base


def test_reconstruct_cs_info_no_stake():
    """Baris CS stake 0 -> cs_betting_enabled False, skor tetap ada."""
    s = reconstruct_summary_from_row(_row())
    assert s['cs_recommendations'] == [(1, 1, 5.6), (1, 2, 13.0)]
    assert s['cs_betting_enabled'] is False


def test_reconstruct_cs_bet_with_stake():
    """Baris lama dengan stake > 0 -> cs_betting_enabled True."""
    s = reconstruct_summary_from_row(_row(cs_stake_1=43000.0, cs_stake_2=16000.0))
    assert s['cs_betting_enabled'] is True


def test_reconstruct_btts_prob_kept():
    s = reconstruct_summary_from_row(_row())
    assert s['prob_btts'] == 0.542
