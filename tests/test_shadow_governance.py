import pandas as pd

from services.shadow_governance import (
    PRIMARY_METRIC, SHADOW_REGISTRY, TOTAL_HYPOTHESES,
    apply_paper_ah_to_summary, clv_adjusted, close_quality,
    compute_shrunk_decision_shadow, evaluate_paper_ah,
    evaluate_shrunk_decision_shadow, utc_fields,
)


def _summary():
    return {
        "prediction_ah": "AWAY", "stake_ah": 111000,
        "ah_model_side": "AWAY", "ah_line": 0.25,
        "ah_display_line": 0.25, "ah_selected_odds": 1.90,
        "ou_model_direction": "OVER", "ou_model_line": 2.5,
        "ou_selected_odds": 1.95,
        "market_anchor_shadow": {
            "ma_ou_line": 2.5, "ma_ah_line": 0.25,
            "ma_market_p_over": 0.52, "ma_market_p_under": 0.48,
            "ma_market_p_ou_push": 0.0,
            "ma_prod20_p_over": 0.55, "ma_prod20_p_under": 0.45,
            "ma_prod20_p_ou_push": 0.0,
            "ma_market_p_ah_home": 0.45, "ma_market_p_ah_away": 0.45,
            "ma_market_p_ah_push": 0.10,
            "ma_prod20_p_ah_home": 0.42, "ma_prod20_p_ah_away": 0.48,
            "ma_prod20_p_ah_push": 0.10,
        },
    }


def test_paper_ah_stake_real_zero_hypothetical_flat():
    s = apply_paper_ah_to_summary(_summary())
    assert s["prediction_ah"] == "AWAY"
    assert s["stake_ah"] == 0.0
    assert s["ah_stake_real"] == 0.0
    assert s["ah_stake_would_be"] == 111000
    assert s["ah_paper_stake_hypothetical"] == 100000
    assert s["ah_paper_label"] == "Paper AH"


def test_paper_ah_no_bet_hypothetical_zero():
    s = _summary(); s["prediction_ah"] = "NO BET"; s["stake_ah"] = 0
    apply_paper_ah_to_summary(s)
    assert s["ah_paper_stake_hypothetical"] == 0.0
    assert s["ah_paper_would_be_active"] is False


def test_registry_primary_metric_and_holm():
    assert TOTAL_HYPOTHESES == sum(r["hypotheses"] for r in SHADOW_REGISTRY)
    # Shadow Other preregistrasi metrik utamanya ROI flat stratum,
    # bukan Brier; semua shadow lain tetap PRIMARY_METRIC.
    assert all(r["primary_metric"] == PRIMARY_METRIC
               for r in SHADOW_REGISTRY if r["shadow"] != "other_3_5_under")
    other = [r for r in SHADOW_REGISTRY if r["shadow"] == "other_3_5_under"]
    assert len(other) == 1 and "ROI flat" in other[0]["primary_metric"]
    assert all(r["holm_alpha_family"] == 0.05 / TOTAL_HYPOTHESES
               for r in SHADOW_REGISTRY)
    assert {r["shadow"] for r in SHADOW_REGISTRY} >= {
        "market_anchor", "opposite_ah", "ou_parlay_3_4_5",
        "shrunk_decision_80_20"}


def test_shrunk_decision_snapshot_and_evaluator():
    snap = compute_shrunk_decision_shadow(
        _summary(), row={"kickoff_time": "2026-12-14 20:00"},
        now="2026-12-14T10:00:00Z")
    assert snap["shrunk_ou_status"] == "complete"
    assert snap["shrunk_ah_status"] == "complete"
    assert snap["shrunk_snapshot_at_utc"].endswith("Z")
    assert snap["shrunk_kickoff_utc"] == "2026-12-14T13:00:00Z"
    row = {"match_uid": "m1", "home_goals": 2, "away_goals": 1, **snap}
    ev = evaluate_shrunk_decision_shadow(pd.DataFrame([row]))
    assert ev["ou"]["settled_n"] == 1
    assert ev["ou"]["brier_diff_shadow_minus_market"] is not None
    assert abs(ev["ou"]["brier_diff_shadow_minus_market"]
               - (ev["ou"]["brier_shadow"]
                  - ev["ou"]["brier_market"])) < 1e-12
    assert ev["ah"]["settled_n"] == 1


def test_close_quality_and_clv_adjusted():
    assert close_quality("2026-12-14 20:00",
                         "2026-12-14T12:45:00Z")[0] == "valid"
    assert close_quality("2026-12-14 20:00",
                         "2026-12-14T13:05:00Z")[0] == "after_kickoff"
    assert close_quality("2026-12-14 20:00",
                         "2026-12-14T11:00:00Z")[0] == "stale_gt_60m"
    adj = clv_adjusted({
        "kickoff_time": "2026-12-14 20:00",
        "close_ou_record_at": "2026-12-14T12:50:00Z",
        "ou_model_direction": "OVER", "ou_selected_odds": 2.0,
        "close_over_odds": 1.80, "close_under_odds": 2.00,
    })
    assert adj["close_quality_ou"] == "valid"
    assert adj["clv_adj_ou"] is not None


def test_utc_fields_and_paper_evaluator():
    fields = utc_fields({"kickoff_time": "2026-12-14 20:00",
                         "prediction_time": "2026-12-14T10:00:00+00:00"})
    assert fields["kickoff_utc"] == "2026-12-14T13:00:00Z"
    assert fields["prediction_time_utc"] == "2026-12-14T10:00:00Z"
    hist = pd.DataFrame([{
        "match_uid": "m1", "ah_paper_mode": True,
        "prediction_ah": "AWAY", "ah_line": 0.25,
        "ah_selected_odds": 1.90,
        "ah_paper_stake_hypothetical": 100000,
        "home_goals": 1, "away_goals": 1,
    }])
    ev = evaluate_paper_ah(hist)
    assert ev["paper_bets"] == 1
    assert ev["profit_real"] == 0.0
    assert abs(ev["profit_paper"] - 45000.0) < 1e-6  # half win +0,25


def test_excel_paper_ah_label_and_real_zero():
    from services.excel_table import build_excel_table_with_metadata
    hist = pd.DataFrame([{
        "match_uid": "m1", "home_team": "A", "away_team": "B",
        "league_name": "L", "kickoff_time": "2026-12-14 20:00",
        "prediction": "OVER 2.5", "recommendation": "OVER",
        "stake": 100000, "current_ou": 2.5, "ou_model_line": 2.5,
        "ou_selected_odds": 1.9, "prediction_ah": "AWAY",
        "ah_model_side": "AWAY", "ah_line": 0.25,
        "ah_display_line": 0.25, "ah_selected_odds": 1.9,
        "stake_ah": 0, "ah_paper_mode": True,
        "ah_paper_stake_hypothetical": 100000,
        "home_ht_goals": 0, "away_ht_goals": 0,
        "home_goals": 1, "away_goals": 1,
        "settlement_time": "2026-12-14T15:00:00Z",
    }])
    table = build_excel_table_with_metadata(
        pending_df=pd.DataFrame(), history_df=hist)
    row = table.iloc[0]
    assert str(row["Tips AH"]).startswith("Paper AH B +0.25")
    assert float(row["Stake AH"]) == 0.0
    assert float(row["Profit AH"]) == 0.0
    assert "Paper AH" in str(row["Tips Result AH"])
