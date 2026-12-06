"""Tests untuk services/nobet_accuracy.py — benar/salah NO BET."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.nobet_accuracy import x12_nobet, ah_nobet, ou_nobet, btts_nobet


def test_x12_nobet_benar():
    row = {"home_goals": 2, "away_goals": 1,
           "prob_1x2_hybrid_home": 0.55, "prob_1x2_hybrid_draw": 0.25,
           "prob_1x2_hybrid_away": 0.20}
    assert x12_nobet(row) == "BENAR"


def test_x12_nobet_salah():
    row = {"home_goals": 0, "away_goals": 0,
           "prob_1x2_hybrid_home": 0.55, "prob_1x2_hybrid_draw": 0.25,
           "prob_1x2_hybrid_away": 0.20}
    assert x12_nobet(row) == "SALAH"


def test_x12_nobet_tanpa_data():
    assert x12_nobet({"home_goals": 1, "away_goals": 1}) is None


def test_ah_nobet_benar():
    # EV away lebih tinggi -> sisi AWAY; FT 0-2, line -0.5 -> AWAY menang.
    row = {"home_goals": 0, "away_goals": 2, "ah_line": -0.5,
           "ev_ah_home": 0.05, "ev_ah_away": 0.20,
           "ah_home_odds": 1.90, "ah_away_odds": 1.95}
    assert ah_nobet(row) == "BENAR"


def test_ah_nobet_salah():
    # EV home lebih tinggi -> sisi HOME; FT 0-2, line +0.25 -> HOME kalah.
    row = {"home_goals": 0, "away_goals": 2, "ah_line": 0.25,
           "ev_ah_home": 0.20, "ev_ah_away": 0.05,
           "ah_home_odds": 1.90, "ah_away_odds": 1.95}
    assert ah_nobet(row) == "SALAH"


def test_ah_nobet_push():
    # FT 1-1, line 0 -> push.
    row = {"home_goals": 1, "away_goals": 1, "ah_line": 0.0,
           "ev_ah_home": 0.10, "ev_ah_away": 0.05,
           "ah_home_odds": 1.90, "ah_away_odds": 1.95}
    assert ah_nobet(row) == "PUSH"


def test_ou_nobet_benar():
    row = {"home_goals": 2, "away_goals": 1, "prediction": "OVER 2.5",
           "current_ou": 2.5, "current_over_odds": 1.90}
    assert ou_nobet(row) == "BENAR"


def test_ou_nobet_salah():
    row = {"home_goals": 0, "away_goals": 0, "prediction": "OVER 2.5",
           "current_ou": 2.5, "current_over_odds": 1.90}
    assert ou_nobet(row) == "SALAH"


def test_ou_nobet_push():
    row = {"home_goals": 1, "away_goals": 1, "prediction": "UNDER 2.0",
           "current_ou": 2.0, "current_under_odds": 1.90}
    assert ou_nobet(row) == "PUSH"


def test_btts_nobet_benar():
    row = {"home_goals": 1, "away_goals": 1, "prob_btts": 0.65}
    assert btts_nobet(row) == "BENAR"


def test_btts_nobet_salah():
    row = {"home_goals": 1, "away_goals": 0, "prob_btts": 0.65}
    assert btts_nobet(row) == "SALAH"


def test_btts_nobet_dari_summary_json():
    import json
    row = {"home_goals": 0, "away_goals": 0,
           "summary_json": json.dumps({"prob_btts": 0.40})}
    assert btts_nobet(row) == "BENAR"  # model NO, aktual tidak BTTS


def test_btts_nobet_tanpa_data():
    assert btts_nobet({"home_goals": 1, "away_goals": 1}) is None


# --- Pilihan model untuk kartu history NO BET (2026-12-06) ---

def test_x12_top_pick():
    from services.nobet_accuracy import x12_top_pick
    row = {'prob_1x2_hybrid_home': 0.25, 'prob_1x2_hybrid_draw': 0.30,
           'prob_1x2_hybrid_away': 0.45}
    assert x12_top_pick(row) == 'AWAY'
    # Fallback ke prob model bila hybrid kosong.
    row2 = {'prob_1x2_model_home': 0.50, 'prob_1x2_model_draw': 0.25,
            'prob_1x2_model_away': 0.25}
    assert x12_top_pick(row2) == 'HOME'
    assert x12_top_pick({}) is None


def test_ah_top_pick():
    from services.nobet_accuracy import ah_top_pick
    assert ah_top_pick({'ev_ah_home': 0.10, 'ev_ah_away': -0.05}) == 'HOME'
    assert ah_top_pick({'ev_ah_home': -0.02, 'ev_ah_away': 0.08}) == 'AWAY'
    assert ah_top_pick({'ev_ah_home': 0.05}) is None


def test_btts_top_pick():
    from services.nobet_accuracy import btts_top_pick
    assert btts_top_pick({'prob_btts': 0.59}) == 'YES'
    assert btts_top_pick({'prob_btts': 0.41}) == 'NO'
    assert btts_top_pick({}) is None


def test_count_verdicts():
    from services.nobet_accuracy import count_verdicts, x12_nobet
    rows = [
        {'home_goals': 2, 'away_goals': 1, 'prob_1x2_hybrid_home': 0.5, 'prob_1x2_hybrid_draw': 0.25, 'prob_1x2_hybrid_away': 0.25},
        {'home_goals': 1, 'away_goals': 1, 'prob_1x2_hybrid_home': 0.5, 'prob_1x2_hybrid_draw': 0.25, 'prob_1x2_hybrid_away': 0.25},
        {'home_goals': 0, 'away_goals': 0},  # tanpa prob -> UNKNOWN
    ]
    c = count_verdicts(rows, x12_nobet)
    assert c == {'BENAR': 1, 'SALAH': 1, 'PUSH': 0, 'UNKNOWN': 1}
