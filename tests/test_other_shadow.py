import pandas as pd

from services.other_shadow import (
    OTHER_SHADOW_COLUMNS, compute_other_shadow, evaluate_other_shadow,
    settle_other_shadow)
from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES


def _summary(**kw):
    base = {
        "ou_model_direction": "UNDER", "ou_model_line": 3.25,
        "ou_over_odds": 1.90, "ou_under_odds": 1.90,
        "ou_selected_odds": 1.90, "ou_selected_ev": 0.05,
        "ou_prob_selected": 0.55, "confidence_ou_rd": 0.52,
        "ah_model_side": "AWAY", "ah_line": 1.0,
        "ah_display_line": 1.0, "ah_home_odds": 1.85,
        "ah_away_odds": 1.95, "ah_selected_odds": 1.95,
        "ah_selected_ev": 0.03, "recommendation": "UNDER 3.25",
        "stake": 100000,
    }
    base.update(kw)
    return base


ROW = {"kickoff_time": "2026-12-20 20:00:00",
       "odds_source": "goaloo", "odds_bookmaker": "Sbobet",
       "odds_snapshot_at": "2026-12-20T10:00:00Z",
       "stats_source": "makeyourstats",
       "stats_snapshot_at": "2026-12-20T09:00:00Z"}


def test_candidate_boundary_and_snapshot_fields():
    out = compute_other_shadow(_summary(), row=ROW, cs_odds={"OTHER": 3.0},
                               now="2026-12-20T11:00:00Z")
    assert out["other_shadow_status"] == "complete"
    assert out["other_shadow_candidate"] is True
    assert out["other_shadow_odds_other"] == 3.0
    assert out["other_shadow_confidence_rd"] == 0.52
    assert out["other_shadow_ah_side"] == "AWAY"
    assert out["other_shadow_veto_stake"] == 0.0
    assert set(OTHER_SHADOW_COLUMNS) == set(out)
    for odds, candidate in ((2.99, False), (4.99, True), (5.0, False)):
        got = compute_other_shadow(_summary(), row=ROW,
                                   cs_odds={"OTHER": odds},
                                   now="2026-12-20T11:00:00Z")
        assert got["other_shadow_candidate"] is candidate
    over = compute_other_shadow(_summary(ou_model_direction="OVER"),
                                row=ROW, cs_odds={"OTHER": 4.0},
                                now="2026-12-20T11:00:00Z")
    assert over["other_shadow_candidate"] is False


def test_incomplete_and_after_kickoff_not_candidate():
    missing = compute_other_shadow(_summary(), row=ROW, cs_odds={},
                                   now="2026-12-20T11:00:00Z")
    assert missing["other_shadow_status"] == "incomplete"
    assert missing["other_shadow_candidate"] is None
    late = compute_other_shadow(_summary(), row=ROW, cs_odds={"OTHER": 4.0},
                                now="2026-12-20T14:00:00Z")
    assert late["other_shadow_status"] == "after_kickoff"
    assert late["other_shadow_candidate"] is None


def test_settlement_quarter_exact():
    profit, label, outcome = settle_other_shadow(2, 1, "UNDER", 3.25, 1.90)
    assert label == "HALF WIN" and profit == 45000 and outcome == 0.75


def test_evaluator_roi_se_brier_clv_ah():
    rows = []
    for i, (home, away, league) in enumerate(
            [(2, 1, "A"), (3, 1, "B"), (1, 0, "A"), (2, 2, "B")]):
        snap = compute_other_shadow(_summary(), row=ROW,
                                    cs_odds={"OTHER": 4.0},
                                    now="2026-12-20T11:00:00Z")
        rows.append({**snap, "match_uid": f"m{i}", "home_team": "H",
                     "away_team": "A", "league_name": league,
                     "home_goals": home, "away_goals": away,
                     "close_over_odds": 1.80, "close_under_odds": 2.00,
                     "close_ou_record_at_utc": "2026-12-20T12:50:00Z"})
    result = evaluate_other_shadow(pd.DataFrame(rows))
    assert result["candidate_settled_n"] == 4
    assert result["roi"] is not None and result["roi_se"] is not None
    assert result["roi_ci90_cluster_low"] is not None
    assert result["brier_model"] is not None
    assert result["brier_market"] is not None
    assert abs(result["brier_diff_model_minus_market"]
               - (result["brier_model"] - result["brier_market"])) < 1e-12
    assert result["clv_adj_n"] == 4
    assert result["ah_n"] == 4
    assert result["min_settled"] == 200 and result["first_look_n"] == 100
    assert result["sample_gate_met"] is False


def test_registry_plus_one_hypothesis():
    assert TOTAL_HYPOTHESES == 42
    row = [r for r in SHADOW_REGISTRY if r["shadow"] == "other_3_5_under"]
    assert len(row) == 1 and row[0]["hypotheses"] == 1
    assert abs(row[0]["holm_alpha_family"] - 0.05 / 42) < 1e-12
