import sys, types
import pandas as pd
sys.path.insert(0, ".")
# ah_decision import utils dari root repo (tidak di staging)
utils = types.ModuleType("utils")
utils.kelly_from_ev = lambda *a, **k: 0.0
utils.split_quarter_line = lambda line: [(line, 1.0)]
utils.round_stake = lambda v: round(v / 1000) * 1000
sys.modules.setdefault("utils", utils)
from services.shadow_governance import (
    apply_paper_ou_to_summary, evaluate_paper_ou, evaluate_paper_ah,
    ou_bet_side, paper_ou_hypothetical_stake)
from services.ah_decision import decide_ah

def test_taruhan_over_active():
    s = apply_paper_ou_to_summary(
        {"recommendation": "TARUHAN OVER", "stake": 100000.0})
    assert s["ou_paper_would_be_active"] is True
    assert s["ou_paper_stake_hypothetical"] == 100000.0
    assert s["stake"] == 0.0 and s["ou_stake_real"] == 0.0

def test_taruhan_under_and_no_bet():
    s = apply_paper_ou_to_summary(
        {"recommendation": "TARUHAN UNDER", "stake": 100000.0})
    assert s["ou_paper_would_be_active"] is True
    s = apply_paper_ou_to_summary(
        {"recommendation": "NO BET", "stake": 0.0,
         "ou_model_direction": "OVER"})
    assert s["ou_paper_would_be_active"] is False
    assert s["ou_paper_stake_hypothetical"] == 0.0

def test_old_broken_row_evaluator_roi():
    # Baris lama: TARUHAN tapi would_be False + hipotetis 0.
    rows = [{"match_uid": "a", "ou_paper_mode": True,
             "recommendation": "TARUHAN OVER",
             "ou_paper_would_be_active": False,
             "ou_paper_stake_hypothetical": 0.0,
             "ou_model_line": 2.5, "ou_selected_odds": 2.0,
             "home_goals": 2, "away_goals": 1},
            {"match_uid": "b", "ou_paper_mode": True,
             "recommendation": "NO BET",
             "ou_paper_stake_hypothetical": 0.0,
             "ou_model_direction": "OVER", "ou_model_line": 2.5,
             "ou_selected_odds": 2.0, "home_goals": 2, "away_goals": 1}]
    ev = evaluate_paper_ou(pd.DataFrame(rows))
    assert ev["paper_bets"] == 1 and ev["modal_hypothetical"] == 100000.0
    assert ev["profit_paper"] == 100000.0 and ev["roi_paper"] == 1.0
    assert ev["profit_real"] == 0.0
    assert paper_ou_hypothetical_stake(rows[0]) == 100000.0
    assert paper_ou_hypothetical_stake(rows[1]) == 0.0
    assert ou_bet_side({"recommendation": "TARUHAN UNDER"}) == "UNDER"

def test_prediction_ah_empty_becomes_no_bet():
    d = decide_ah(score_probs=None, ah_odds=None, odds_1x2=None)
    assert d["prediction_ah"] == "NO BET" and d["stake_ah"] == 0.0
    assert d["ah_no_bet_reason"] == "incomplete_data"
    d = decide_ah(score_probs=[(1, 0, 1.0)], ah_odds={
        "current_line": 0.5, "current_home": 0.9,
        "current_away": 1.9}, odds_1x2=None)
    assert d["prediction_ah"] == "NO BET"

def test_old_ah_empty_prediction_not_bet():
    rows = [{"match_uid": "c", "ah_paper_mode": True,
             "prediction_ah": "", "ah_model_side": "HOME",
             "ah_paper_stake_hypothetical": 0.0,
             "ah_stake_would_be": 0.0, "ah_line": 0.5,
             "ah_selected_odds": 2.0, "home_goals": 1, "away_goals": 0}]
    ev = evaluate_paper_ah(pd.DataFrame(rows))
    assert ev["paper_bets"] == 0 and ev["roi_paper"] is None
