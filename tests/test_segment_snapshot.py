import pandas as pd
import pytest

from app import build_segment_snapshot, compute_segment_wpl


def _history():
    return pd.DataFrame([
        {
            'prediction_ah': 'AWAY', 'result_ah': 'HALF WIN',
            'stake_ah': 100000, 'ah_line': 0.25,
            'prediction': 'OVER 2.75', 'recommendation': 'TARUHAN OVER',
            'stake': 100000, 'current_ou': 2.75,
            'current_over_odds': 1.90, 'current_under_odds': 1.90,
            'home_goals': 2, 'away_goals': 1,
        },
        {
            'prediction_ah': 'AWAY', 'result_ah': 'FULL LOSE',
            'stake_ah': 100000, 'ah_line': 0.25,
            'prediction': 'OVER 2.75', 'recommendation': 'TARUHAN OVER',
            'stake': 100000, 'current_ou': 2.75,
            'current_over_odds': 1.90, 'current_under_odds': 1.90,
            'home_goals': 1, 'away_goals': 1,
        },
    ])


def test_compute_segment_wpl_counts_half_results_half():
    ah_wpl, ou_wpl = compute_segment_wpl(_history())
    assert ah_wpl[('AWAY', 0.25)] == [0.5, 0.5, 1.0]
    assert ou_wpl[('OVER', 2.75)] == [0.5, 0.5, 1.0]


def test_build_segment_snapshot_freezes_counts_conf_and_cs_weights():
    ah_wpl, ou_wpl = compute_segment_wpl(_history())
    row = {
        'prediction': 'OVER 2.75', 'confidence_ou': 0.62,
        'current_ou': 2.75,
        'prediction_ah': 'AWAY', 'ah_line': 0.25,
        'ah_away_odds': 1.78, 'ev_ah_away': 0.10,
        'cs_score_1': '1:1', 'cs_prob_1': 0.50,
        'cs_score_2': '2:1', 'cs_prob_2': 0.30,
    }
    snapshot = build_segment_snapshot(
        row, ah_wpl, ou_wpl,
        score_probs=[(1, 1, 0.50), (2, 1, 0.30), (0, 0, 0.20)],
        ah_model_prob=0.60,
        source='save',
    )
    assert snapshot['segment_snapshot_version'] == 1
    assert snapshot['segment_snapshot_source'] == 'save'
    assert snapshot['ah_segment_key'] == 'AWAY +0.25'
    assert snapshot['ou_segment_key'] == 'OVER 2.75'
    assert (snapshot['ah_segment_w'], snapshot['ah_segment_p'],
            snapshot['ah_segment_l']) == (0.5, 0.5, 1.0)
    assert snapshot['ah_conf_segment'] == pytest.approx(0.60, abs=0.03)
    assert snapshot['ou_conf_segment'] < 0.62
    assert snapshot['cs_prob_weighted_1'] is not None
    assert snapshot['cs_prob_weighted_2'] is not None
    assert snapshot['cs_segment_factor'] == pytest.approx(
        snapshot['cs_segment_ah_rate'] / 0.5)
