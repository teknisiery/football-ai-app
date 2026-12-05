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

from utils import summary_from_json, summary_to_json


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
