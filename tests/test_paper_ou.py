import pandas as pd

from services.shadow_governance import (
    GOVERNANCE_COLUMNS, PAPER_OU_COLUMNS, apply_paper_ou_to_summary,
    evaluate_paper_ou, is_paper_ou,
)


def test_paper_ou_active_stake_real_zero_recommendation_kept():
    summary = {"recommendation": "OVER 2.5", "stake": 75000.0,
               "ou_selected_ev": 0.05, "ou_prob_selected": 0.55}
    apply_paper_ou_to_summary(summary, now="2026-12-15T13:52:00Z")
    assert summary["stake"] == 0.0
    assert summary["stake_ou"] == 0.0
    assert summary["ou_stake_real"] == 0.0
    assert summary["ou_stake_would_be"] == 75000.0
    assert summary["ou_paper_stake_hypothetical"] == 100000.0
    assert summary["ou_paper_would_be_active"] is True
    assert summary["ou_paper_label"] == "Paper OU"
    assert "1300" in summary["ou_paper_gate"]
    # Rekomendasi/EV/probabilitas tidak berubah.
    assert summary["recommendation"] == "OVER 2.5"
    assert summary["ou_selected_ev"] == 0.05
    assert is_paper_ou(summary)
    assert set(PAPER_OU_COLUMNS) <= set(GOVERNANCE_COLUMNS)


def test_paper_ou_no_bet_hypothetical_zero():
    summary = {"recommendation": "NO BET", "stake": 0.0}
    apply_paper_ou_to_summary(summary)
    assert summary["ou_paper_would_be_active"] is False
    assert summary["ou_paper_stake_hypothetical"] == 0.0
    assert is_paper_ou({"ou_paper_mode": "True"})
    assert not is_paper_ou({})


def test_evaluate_paper_ou_separate_real_zero():
    base = {"ou_paper_mode": True, "ou_paper_stake_hypothetical": 100000.0,
            "stake": 0.0, "current_ou": 2.5, "ou_model_line": 2.5}
    rows = [
        {**base, "match_uid": "m1", "recommendation": "OVER 2.5",
         "ou_selected_odds": 1.90, "home_goals": 2, "away_goals": 1},
        {**base, "match_uid": "m2", "recommendation": "UNDER 2.5",
         "ou_selected_odds": 1.90, "home_goals": 2, "away_goals": 1},
        {**base, "match_uid": "m3", "recommendation": "OVER 2.5",
         "ou_selected_odds": 1.90},
        # Baris nyata lama bukan paper: tidak ikut evaluator paper.
        {"match_uid": "m4", "recommendation": "OVER 2.5", "stake": 100000,
         "home_goals": 3, "away_goals": 0},
    ]
    result = evaluate_paper_ou(pd.DataFrame(rows))
    assert result["settled_n"] == 2
    assert result["pending_n"] == 1
    assert result["paper_bets"] == 2
    assert abs(result["profit_paper"] - (90000.0 - 100000.0)) < 1e-6
    assert result["profit_real"] == 0.0
    assert "1300" in result["gate"]
