"""Regresi OU Line-Up Shadow v1 (dibekukan 2026-12-14)."""
import pandas as pd

from services.ou_line_up_shadow import (
    OU_LINE_UP_COLUMNS, OU_LINE_UP_VERSION, compute_ou_line_up_shadow,
    evaluate_ou_line_up_shadow, settle_ou_line_up,
)
from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES


def _summary(**over):
    summary = {
        "ou_model_direction": "UNDER", "ou_model_line": 2.75,
        "ou_over_odds": 1.95, "ou_under_odds": 1.85,
        "ou_selected_odds": 1.85, "ou_selected_ev": 0.04,
        "ou_prob_selected": 0.56, "recommendation": "UNDER",
        "stake": 100000,
        "confidence_calibration_shadow": {
            "cc_ou_side": "UNDER", "cc_ou_p_model_raw": 0.56,
            "cc_ou_p_market_devig": 0.51,
            "cc_ou_confidence_shadow": 0.52,
        },
    }
    summary.update(over)
    return summary


def _row(**over):
    row = {
        "kickoff_time": "2026-12-14 20:00",
        "open_ou": 2.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
        "current_ou": 2.75, "current_over_odds": 1.95,
        "current_under_odds": 1.85,
        "odds_source": "goaloo", "odds_bookmaker": "Bet365",
        "odds_snapshot_at": "2026-12-14T10:00:00Z",
        "ou_conf_segment": 0.54,
    }
    row.update(over)
    return row


def test_candidate_line_up_quarter_exact():
    snap = compute_ou_line_up_shadow(
        _summary(), row=_row(), now="2026-12-14T11:00:00Z")
    assert snap["ou_line_up_version"] == OU_LINE_UP_VERSION
    assert snap["ou_line_up_status"] == "complete"
    assert snap["ou_line_up_candidate"] is True
    assert snap["ou_line_up_line_delta"] == 0.25
    assert snap["ou_line_up_stake_hypothetical"] == 100000
    assert snap["ou_line_up_open_snapshot_method"] == \
        "open_observed_at_odds_snapshot"
    assert snap["ou_line_up_conf_segment"] == 0.54
    assert set(OU_LINE_UP_COLUMNS) <= set(snap)


def test_non_candidate_and_explicit_open_timestamp():
    snap = compute_ou_line_up_shadow(
        _summary(), row=_row(
            open_ou=2.75,
            ou_open_snapshot_at="2026-12-13T10:00:00Z"),
        now="2026-12-14T11:00:00Z")
    assert snap["ou_line_up_status"] == "complete"
    assert snap["ou_line_up_candidate"] is False
    assert snap["ou_line_up_stake_hypothetical"] == 0.0
    assert snap["ou_line_up_open_snapshot_at_utc"] == \
        "2026-12-13T10:00:00Z"


def test_incomplete_provenance_and_after_kickoff():
    missing = compute_ou_line_up_shadow(
        _summary(), row=_row(odds_source=None, odds_snapshot_at=None),
        now="2026-12-14T11:00:00Z")
    assert missing["ou_line_up_status"] == "incomplete"
    assert "odds_source" in missing["ou_line_up_status_reason"]
    after = compute_ou_line_up_shadow(
        _summary(), row=_row(), now="2026-12-14T13:00:00Z")
    assert after["ou_line_up_status"] == "after_kickoff"
    assert after["ou_line_up_candidate"] is None


def test_settlement_quarter_half_win():
    profit, label, outcome = settle_ou_line_up(
        1, 1, "UNDER", 2.75, 1.85)
    assert label == "FULL WIN" and outcome == 1.0
    profit, label, outcome = settle_ou_line_up(
        2, 1, "UNDER", 2.75, 1.85)
    assert label == "HALF LOSE" and outcome == 0.25
    assert profit == -50000


def test_evaluator_brier_roi_clv_and_dedupe():
    snap = compute_ou_line_up_shadow(
        _summary(), row=_row(), now="2026-12-14T11:00:00Z")
    pending = pd.DataFrame([{
        "match_uid": "m1", "home_team": "A", "away_team": "B",
        "kickoff_time": "2026-12-14 20:00", **snap}])
    history = pd.DataFrame([{
        "match_uid": "m1", "home_team": "A", "away_team": "B",
        "kickoff_time": "2026-12-14 20:00",
        "home_goals": 1, "away_goals": 1,
        "close_over_odds": 1.80, "close_under_odds": 2.00,
        "close_ou_record_at": "2026-12-14T12:50:00Z", **snap}])
    ev = evaluate_ou_line_up_shadow(history, pending_df=pending)
    assert ev["total_snapshot_n"] == 1
    assert ev["candidate_pending_n"] == 0
    assert ev["candidate_settled_n"] == 1
    assert ev["profit"] == 85000
    assert ev["roi"] == 0.85
    assert ev["brier_diff_rd_minus_market"] is not None
    assert abs(ev["brier_diff_rd_minus_market"]
               - (ev["brier_rd"] - ev["brier_market"])) < 1e-12
    assert ev["clv_adj_n"] == 1
    assert ev["sample_gate_met"] is False
    assert ev["by_side"]["UNDER"]["settled_n"] == 1


def test_registry_holm_includes_line_up():
    rows = {r["shadow"]: r for r in SHADOW_REGISTRY}
    assert rows["ou_line_up_v1"]["hypotheses"] == 1
    assert rows["ou_line_up_v1"]["min_sample"].startswith("200 kandidat")
    assert TOTAL_HYPOTHESES == sum(
        r["hypotheses"] for r in SHADOW_REGISTRY)
    assert all(r["holm_alpha_family"] == 0.05 / TOTAL_HYPOTHESES
               for r in SHADOW_REGISTRY)


def test_app_wiring_save_pending_and_lazy_learning():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "app.py").read_text()
    assert "from services.ou_line_up_shadow import" in source
    assert "compute_ou_line_up_shadow(" in source
    assert "evaluate_ou_line_up_shadow(" in source
    assert '"ou_line_up_shadow_eval"' in source
    assert "OU Line-Up Shadow v1 (prospektif)" in source
