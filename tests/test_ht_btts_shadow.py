import pandas as pd

from services.ht_btts_shadow import (
    compute_ht_btts_shadow, evaluate_ht_btts_shadow)
from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES


def _row(**over):
    row = {
        "op_fixture_id": "123",
        "op_snapshot_at_utc": "2026-12-20T05:12:00Z",
        "op_ou_ht_book": "pinnacle+30",
        "op_ou_ht_line": 1.0,
        "op_ou_ht_over_price": 1.95,
        "op_ou_ht_under_price": 1.95,
        "op_ou_ht05_book": "pinnacle+30",
        "op_ou_ht05_over_price": 1.35,
        "op_ou_ht05_under_price": 3.10,
        "op_btts_book": "singbet",
        "op_btts_yes_price": 1.90,
        "op_btts_no_price": 1.90,
    }
    row.update(over)
    return row


def test_complete_snapshot_fair_and_ev_side():
    out = compute_ht_btts_shadow(
        {"prob_btts": 0.60}, row=_row(),
        kickoff_time="2026-12-20 22:00:00")
    assert out["htbtts_status"] == "complete"
    assert abs(out["htbtts_ou_ht_p_over_fair"] - 0.5) < 1e-9
    assert out["htbtts_btts_side"] == "YES"
    assert out["htbtts_stake_hypothetical"] == 100000.0
    assert out["htbtts_stake_real"] == 0.0


def test_missing_op_columns_incomplete_not_blocking():
    out = compute_ht_btts_shadow(
        {"prob_btts": 0.55}, row={},
        kickoff_time="2026-12-20 22:00:00")
    assert out["htbtts_status"] == "incomplete"
    assert "ou_ht_sharp_pair" in out["htbtts_status_reason"]


def test_after_kickoff_and_nan_price():
    out = compute_ht_btts_shadow(
        {"prob_btts": 0.55},
        row=_row(op_btts_yes_price=float("nan")),
        kickoff_time="2026-12-20 12:00:00")
    assert out["htbtts_status"] == "after_kickoff"
    assert out["htbtts_btts_status"] == "incomplete"


def test_evaluator_brier_roi_and_colors():
    snap = compute_ht_btts_shadow(
        {"prob_btts": 0.60}, row=_row(),
        kickoff_time="2026-12-20 22:00:00")
    hist = pd.DataFrame([{
        **snap, "match_uid": "A|B|2026-12-20 22:00",
        "home_team": "A", "away_team": "B",
        "home_ht_goals": 1, "away_ht_goals": 0,
        "home_goals": 1, "away_goals": 1,
    }])
    ev = evaluate_ht_btts_shadow(hist)
    assert ev["ou_ht_settled_n"] == 1
    assert ev["btts_settled_n"] == 1
    assert ev["settled"][0]["ou_ht_outcome"] == "PUSH"
    assert ev["settled"][0]["btts_outcome"] == "FULL WIN"
    assert abs(ev["btts_profit_hypothetical"] - 90000.0) < 1e-6
    assert ev["btts_brier_diff_model_minus_fair"] < 0


def test_registry_two_new_hypotheses_total_50():
    names = [r["shadow"] for r in SHADOW_REGISTRY]
    assert "ou_ht_sharp_fair" in names
    assert "btts_sharp_model" in names
    assert TOTAL_HYPOTHESES == 50
