import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.anchor_variants_shadow import (
    compute_anchor_variants_shadow,
    evaluate_anchor_reverse_shadow,
    evaluate_dc_anchor_shadow,
    evaluate_line_shopping,
)
from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES

NOW = "2026-12-16T08:00:00Z"
KICKOFF = "2026-12-16 18:00:00"  # WIB


def _summary():
    return {
        "recommendation": "UNDER", "stake_ou": 0,
        "xgb_shrink_anchor_shadow": {
            "xsa_line": 3.0, "xsa_over_odds": 1.95,
            "xsa_under_odds": 1.95, "xsa_p_model_over": 0.60,
            "xsa_p_market_over": 0.50,
        },
    }


def _row(**extra):
    row = {
        "home_xg": 1.8, "away_xg": 1.2, "home_xga": 1.0,
        "away_xga": 1.6, "last5_home_xg": 2.0, "last5_away_xg": 1.0,
        "last5_home_xga": 0.9, "last5_away_xga": 1.8,
        "league_avg_goals": 2.7,
        "odds_snapshot_at_utc": "2026-12-16T07:00:00Z",
        "stats_snapshot_at_utc": "2026-12-16T06:00:00Z",
        "mentalitas_snapshot_at_utc": "2026-12-16T06:30:00Z",
        "besoccer_snapshot_at_utc": "2026-12-16T06:30:00Z",
    }
    row.update(extra)
    return row


def test_complete_reverse_weight_and_dc():
    out = compute_anchor_variants_shadow(
        _summary(), row=_row(), kickoff_time=KICKOFF, now=NOW)
    assert out["avr_status"] == "complete"
    assert out["avr_model_weight"] == 0.25  # garis 3.0
    assert abs(out["avr_p_blend_over"] - 0.525) < 1e-9
    assert out["dca_status"] == "complete"
    assert out["dca_lambda_home"] > out["dca_lambda_away"]
    assert 0.01 <= out["dca_p_blend_over"] <= 0.99
    # Line shopping kosong: incomplete shadow, bukan penolak gate.
    assert out["ls_status"] == "incomplete"


def test_reverse_weight_low_line():
    summary = _summary()
    summary["xgb_shrink_anchor_shadow"]["xsa_line"] = 2.5
    out = compute_anchor_variants_shadow(
        summary, row=_row(), kickoff_time=KICKOFF, now=NOW)
    assert out["avr_model_weight"] == 0.10
    assert abs(out["avr_p_blend_over"] - 0.51) < 1e-9


def test_line_shopping_best_price_same_line():
    out = compute_anchor_variants_shadow(
        _summary(),
        row=_row(ls_source="goaloo", ls_odds_snapshot_at_utc=NOW,
                 ls_bet365_odds_snapshot_at_utc=NOW,
                 ls_sbobet_odds_snapshot_at_utc=NOW,
                 ls_crown_odds_snapshot_at_utc=NOW,
                 ls_sbobet_ou_line=3.0, ls_sbobet_over_odds=2.02,
                 ls_sbobet_under_odds=1.90, ls_crown_ou_line=3.0,
                 ls_crown_over_odds=1.98, ls_crown_under_odds=1.97),
        kickoff_time=KICKOFF, now=NOW)
    assert out["ls_status"] == "complete"
    assert out["ls_best_over_bookmaker"] == "Sbobet"
    assert out["ls_best_over_odds"] == 2.02
    assert out["ls_best_under_bookmaker"] == "Crown"
    assert out["ls_best_over_gain_vs_bet365"] > 0


def test_after_kickoff_and_registry():
    out = compute_anchor_variants_shadow(
        _summary(), row=_row(), kickoff_time=KICKOFF,
        now="2026-12-16T12:00:00Z")
    assert out["avr_status"] == "after_kickoff"
    assert out["dca_status"] == "after_kickoff"
    names = [r["shadow"] for r in SHADOW_REGISTRY]
    assert "anchor_reverse_line_weight" in names
    assert "dc_xg_anchor80" in names
    assert "line_shopping_best_price" in names
    assert TOTAL_HYPOTHESES == 48


def test_evaluators_brier_roi_clv_target():
    import pandas as pd

    out = compute_anchor_variants_shadow(
        _summary(),
        row=_row(ls_source="goaloo", ls_odds_snapshot_at_utc=NOW,
                 ls_bet365_odds_snapshot_at_utc=NOW,
                 ls_sbobet_odds_snapshot_at_utc=NOW,
                 ls_crown_odds_snapshot_at_utc=NOW,
                 ls_sbobet_ou_line=3.0, ls_sbobet_over_odds=2.02,
                 ls_sbobet_under_odds=1.90, ls_crown_ou_line=3.0,
                 ls_crown_over_odds=1.98, ls_crown_under_odds=1.97),
        kickoff_time=KICKOFF, now=NOW)
    row = {**out, "match_uid": "m1", "home_team": "A",
           "away_team": "B", "home_goals": 2, "away_goals": 2,
           "kickoff_time": KICKOFF,
           "close_ou_record_at_utc": "2026-12-16T10:45:00Z",
           "close_over_odds": 1.90, "close_under_odds": 1.90}
    hist = pd.DataFrame([row])
    for fn in (evaluate_anchor_reverse_shadow,
               evaluate_dc_anchor_shadow):
        ev = fn(hist)
        assert ev["settled_n"] == 1
        assert ev["target_n"] == 1300
        assert ev["sample_progress"] == "1/1300"
        assert ev["brier_diff_blend_minus_market"] is not None
    ls = evaluate_line_shopping(hist)
    assert ls["complete_n"] == 1
    assert ls["gain_over_mean"] > 0
