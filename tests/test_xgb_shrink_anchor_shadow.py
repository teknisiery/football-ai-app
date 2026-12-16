import pandas as pd

from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES
from services.xgb_shrink_anchor_shadow import (
    COLUMNS, VERSION, compute_xgb_shrink_anchor_shadow,
    evaluate_xgb_shrink_anchor_shadow,
)

ROW = {
    "kickoff_time": "2026-12-20 22:00:00",
    "current_ou": 2.5, "current_over_odds": 1.90,
    "current_under_odds": 1.90,
    "home_xg": 1.6, "away_xg": 1.2, "home_xga": 1.1, "away_xga": 1.4,
    "league_avg_goals": 2.7,
    "odds_source": "goaloo", "odds_bookmaker": "Bet365",
    "odds_snapshot_at": "2026-12-20T13:00:00Z",
    "stats_snapshot_at": "2026-12-20T12:00:00Z",
    "mentalitas_snapshot_at": "2026-12-20T12:00:00Z",
    "besoccer_snapshot_at_utc": "2026-12-20T12:00:00Z",
}
NOW = "2026-12-20T13:05:00Z"


def test_complete_snapshot_blend_and_no_production_change():
    summary = {"recommendation": "UNDER 2.5", "stake_ou": 50000}
    out = compute_xgb_shrink_anchor_shadow(summary, row=dict(ROW), now=NOW)
    assert set(out) == set(COLUMNS)
    assert out["xsa_version"] == VERSION
    assert out["xsa_status"] == "complete"
    assert abs(out["xsa_p_blend_over"] - (
        0.8 * out["xsa_p_market_over"]
        + 0.2 * out["xsa_p_model_over"])) < 1e-12
    assert out["xsa_decision"] in ("BET", "NO_BET")
    assert summary == {"recommendation": "UNDER 2.5", "stake_ou": 50000}


def test_incomplete_without_besoccer_and_after_kickoff():
    row = dict(ROW)
    row.pop("besoccer_snapshot_at_utc")
    out = compute_xgb_shrink_anchor_shadow({}, row=row, now=NOW)
    assert out["xsa_status"] == "incomplete"
    assert "besoccer_snapshot_at" in out["xsa_status_reason"]
    late = compute_xgb_shrink_anchor_shadow(
        {}, row=dict(ROW), now="2026-12-20T15:30:00Z")
    assert late["xsa_status"] == "after_kickoff"


def test_evaluator_brier_roi_clv_target():
    snap = compute_xgb_shrink_anchor_shadow({}, row=dict(ROW), now=NOW)
    snap.update(match_uid="m1", home_team="A", away_team="B",
                home_goals=2, away_goals=1, kickoff_time=ROW["kickoff_time"],
                close_over_odds=1.80, close_under_odds=2.00,
                close_ou_record_at_utc="2026-12-20T14:45:00Z",
                close_quality_ou="valid")
    # Paksa BET agar ROI/CLV teruji apa pun EV blend fixture.
    snap["xsa_decision"] = "BET"
    snap["xsa_side"] = "OVER"
    snap["xsa_selected_odds"] = 1.90
    result = evaluate_xgb_shrink_anchor_shadow(pd.DataFrame([snap]))
    assert result["settled_n"] == 1
    assert result["target_n"] == 1300
    assert result["brier_blend"] is not None
    assert result["brier_diff_blend_minus_market"] is not None
    # Tanda: blend - pasar, positif = blend lebih buruk.
    assert abs(result["brier_diff_blend_minus_market"]
               - (result["brier_blend"] - result["brier_market"])) < 1e-12
    assert result["gates"]["brier_beats_market"] is (
        result["brier_diff_blend_minus_market"] < 0)
    assert abs(result["profit_flat"] - 90000.0) < 1e-6
    assert result["clv_adj_n"] == 1
    assert result["gates"]["n>=1300_complete_settle"] is False


def test_registry_hypothesis_42():
    assert TOTAL_HYPOTHESES == 42
    entry = [r for r in SHADOW_REGISTRY
             if r["shadow"] == "xgb_shrink_anchor80"]
    assert len(entry) == 1
    assert "1300" in entry[0]["min_sample"]
