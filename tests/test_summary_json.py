"""Tes unit summary_to_json / summary_from_json (utils.py).

Fitur: tombol "Lihat Kartu Prediksi Lengkap" di Pending Manager — summary
lengkap disimpan sebagai JSON di kolom summary_json saat Save Pending, lalu
dibaca kembali dan di-render dengan render_prediction_card.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import reconstruct_summary_from_row, summary_from_json, summary_to_json


class TestReconstructSummaryFromRow:
    def _zira_row(self):
        return {
            'home_team': 'Zira', 'away_team': 'Sabah', 'league_name': 'Azerbaijan',
            'prediction_ou': 1, 'current_ou': 2.75,
            'prediction': 'OVER 2.75',
            'current_over_odds': 2.0, 'current_under_odds': 1.8,
            'expected_goal': 2.8884, 'confidence_ou': 0.5508,
            'ev_over': -0.0101, 'ev_under': -0.0797,
            'kelly_over': 0.0, 'kelly_under': 0.0,
            'recommendation': 'NO BET', 'stake': 0.0,
            'prob_btts': 0.5892, 'confidence_btts': 0.5892, 'prediction_btts': 1,
            'top3_scores_json': '[[1, 1, 0.072], [0, 1, 0.057], [1, 2, 0.045]]',
            'cs_score_1': '1:1', 'cs_odds_1': 4.86,
            'cs_score_2': '0:1', 'cs_odds_2': 5.22,
            'cs_score_3': '1:2', 'cs_odds_3': 5.67,
            'open_odds_1x2_home': 1.73, 'market_odds_1x2_home': 1.73,
            'open_odds_1x2_draw': 3.60, 'market_odds_1x2_draw': 3.60,
            'open_odds_1x2_away': 4.50, 'market_odds_1x2_away': 4.50,
            'recommendation_btts': None, 'stake_btts': 0.0,
            'market_odds_btts_yes': None, 'market_odds_btts_no': None,
            'fair_odds_btts_yes': 1.697, 'fair_odds_btts_no': 2.435,
            'ev_btts_yes': None, 'ev_btts_no': None,
            'btts_filter_reason': None, 'btts_filtered': False,
            'coherence_reason': '',
            'prediction_ah': 'NO BET', 'stake_ah': 0.0, 'ah_line': -0.5,
            'ah_voor': 'AWAY', 'ev_ah_home': -0.016, 'ev_ah_away': -0.086,
            'ah_home_odds': 2.0, 'ah_away_odds': 1.8,
        }

    def test_reconstruct_matches_original(self):
        back = reconstruct_summary_from_row(self._zira_row())
        assert back is not None
        assert back['home'] == 'Zira' and back['away'] == 'Sabah'
        assert back['ou_pred'] == 'OVER' and back['ou_line'] == 2.75
        assert back['over_odds'] == 2.0 and back['under_odds'] == 1.8
        assert back['expected_goal'] == 2.8884
        assert abs(back['ev_over'] - (-0.0101)) < 1e-9
        assert abs(back['prob_btts'] - 0.5892) < 1e-9
        assert back['top3_scores'] == [(1, 1, 0.072), (0, 1, 0.057), (1, 2, 0.045)]
        assert back['cs_recommendations'] == [(1, 1, 4.86), (0, 1, 5.22), (1, 2, 5.67)]
        assert back['prediction_ah'] == 'NO BET' and back['ah_line'] == -0.5
        assert back['movement'] == {'home': 0.0, 'draw': 0.0, 'away': 0.0}
        assert back['rec_color'] == 'd'  # NO BET

    def test_prediction_ou_int_mapping(self):
        row = self._zira_row()
        row['prediction_ou'] = 0
        row['prediction'] = 'UNDER 2.75'
        assert reconstruct_summary_from_row(row)['ou_pred'] == 'UNDER'
        row['prediction_ou'] = 'OVER'  # string fallback
        assert reconstruct_summary_from_row(row)['ou_pred'] == 'OVER'

    def test_fallback_without_top3_json(self):
        row = self._zira_row()
        row['top3_scores_json'] = None
        back = reconstruct_summary_from_row(row)
        assert back['top3_scores'] == [(1, 1, None), (0, 1, None), (1, 2, None)]
        # prob_btts dari fair odds bila kolom prob_btts kosong.
        row['prob_btts'] = None
        back = reconstruct_summary_from_row(row)
        assert abs(back['prob_btts'] - 1.0 / 1.697) < 1e-9

    def test_invalid_rows(self):
        assert reconstruct_summary_from_row(None) is None
        assert reconstruct_summary_from_row({}) is None
        assert reconstruct_summary_from_row({'home_team': 'A'}) is None


class TestSummaryJson:
    def test_round_trip_basic(self):
        summary = {
            'home': 'Zira', 'away': 'Sabah', 'league': 'Azerbaijan',
            'ou_pred': 'UNDER', 'ou_line': 2.75, 'over_odds': 2.0,
            'under_odds': 1.8, 'recommendation': 'NO BET', 'stake': 0.0,
            'expected_goal': 2.63, 'confidence_ou': 0.54,
            'ev_over': -0.032, 'ev_under': -0.060,
            'prediction_ah': 'AWAY', 'stake_ah': 0.0, 'ah_line': -0.5,
            'top3_scores': [(1, 1, 0.072), (0, 1, 0.057), (1, 2, 0.045)],
            'cs_recommendations': [(1, 1, 4.86), (0, 1, 5.22), (1, 2, 5.67)],
            'coherence_reason': '1X2 HOME tidak didukung top-3 CS',
            'coherence_warnings': ['Strong Market Bias'],
            'movement': {'home': 0.2, 'draw': 0.0, 'away': -0.07},
        }
        text = summary_to_json(summary)
        assert isinstance(text, str)
        back = summary_from_json(text)
        assert back['home'] == 'Zira'
        assert back['ou_line'] == 2.75
        # Tuple menjadi list setelah JSON — tetap bisa di-unpack.
        assert back['top3_scores'][0] == [1, 1, 0.072]
        h, a, prob = back['top3_scores'][0]
        assert (h, a, prob) == (1, 1, 0.072)
        assert back['cs_recommendations'][1] == [0, 1, 5.22]
        assert back['movement']['away'] == -0.07
        assert back['coherence_reason'].startswith('1X2 HOME')

    def test_numpy_and_nan_sanitized(self):
        summary = {
            'home': 'A', 'away': 'B',
            'expected_goal': np.float64(2.63),
            'stake': np.int64(100000),
            'ev_over': float('nan'),
            'ev_under': float('inf'),
            'prob_btts': pd.NA,
            'top3_scores': [(np.int64(1), np.int64(1), np.float64(0.07))],
        }
        text = summary_to_json(summary)
        assert text is not None
        back = summary_from_json(text)
        assert back['expected_goal'] == 2.63
        assert isinstance(back['expected_goal'], float)
        assert back['stake'] == 100000
        assert isinstance(back['stake'], int)
        assert back['ev_over'] is None
        assert back['ev_under'] is None
        assert back['prob_btts'] is None
        assert back['top3_scores'][0] == [1, 1, 0.07]

    def test_invalid_inputs(self):
        assert summary_to_json(None) is None
        assert summary_to_json({}) is None
        assert summary_from_json(None) is None
        assert summary_from_json('') is None
        assert summary_from_json('bukan json') is None
        assert summary_from_json(float('nan')) is None
        assert summary_from_json('[1, 2]') is None  # bukan dict
