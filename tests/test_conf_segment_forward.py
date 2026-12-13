import pandas as pd
import pytest

from app import build_segment_snapshot
from services.conf_segment_forward import (
    evaluate_conf_segment_forward,
    segment_bucket,
    settle_conf_segment,
)


def _row(**overrides):
    row = {
        "match_uid": "A|B|2026-12-14 20:00:00",
        "home_team": "A",
        "away_team": "B",
        "league_name": "Liga Uji",
        "kickoff_time": "2026-12-14 20:00:00",
        "segment_snapshot_version": 1,
        "segment_snapshot_at": "2026-12-14T10:00:00+00:00",
        "segment_snapshot_source": "save",
        # AH aktif HOME memberi voor 0,25; FT 2-1 menang penuh.
        "prediction_ah": "HOME",
        "stake_ah": 100000,
        "ah_model_side": "HOME",
        "ah_line": 0.25,
        "ah_display_line": -0.25,
        "ah_selected_odds": 1.90,
        "ah_home_odds": 1.90,
        "ah_away_odds": 1.90,
        "ah_segment_key": "HOME -0.25",
        "ah_segment_w": 10,
        "ah_segment_p": 2,
        "ah_segment_l": 8,
        "ah_segment_rate": 0.52,
        "ah_segment_model_prob": 0.60,
        "ah_conf_segment": 0.58,
        "ah_p_cover": 0.58,
        "ah_p_push": 0.04,
        "cc_ah_p_model_raw": 0.60,
        "cc_ah_p_market_devig": 0.52,
        "close_ah_line_internal": 0.25,
        "close_ah_home_odds": 1.80,
        "close_ah_away_odds": 2.00,
        # OU aktif OVER 2,5; FT 2-1 menang penuh.
        "prediction": "OVER 2.5",
        "recommendation": "TARUHAN OVER",
        "stake": 100000,
        "ou_model_direction": "OVER",
        "ou_model_line": 2.5,
        "current_ou": 2.5,
        "ou_selected_odds": 2.00,
        "ou_over_odds": 2.00,
        "ou_under_odds": 1.80,
        "current_over_odds": 2.00,
        "current_under_odds": 1.80,
        "ou_segment_key": "OVER 2.50",
        "ou_segment_w": 30,
        "ou_segment_p": 0,
        "ou_segment_l": 25,
        "ou_segment_rate": 0.53,
        "ou_segment_model_prob": 0.62,
        "ou_conf_segment": 0.59,
        "ou_prob_selected": 0.62,
        "cc_ou_p_model_raw": 0.62,
        "cc_ou_p_market_devig": 0.47,
        "close_ou_line": 2.5,
        "close_over_odds": 1.90,
        "close_under_odds": 1.90,
        "home_goals": 2,
        "away_goals": 1,
    }
    row.update(overrides)
    return row


def test_build_segment_snapshot_captures_ah_and_ou_no_bet_model_sides():
    row = {
        "prediction_ah": "NO BET",
        "stake_ah": 0,
        "ah_model_side": "AWAY",
        "ah_line": 0.25,
        "ah_away_odds": 1.90,
        "ev_ah_away": 0.01,
        "prediction": "NO BET",
        "recommendation": "NO BET",
        "stake": 0,
        "ou_model_direction": "UNDER",
        "ou_model_line": 2.75,
        "ou_prob_selected": 0.57,
    }
    ah_wpl = {("AWAY", 0.25): [12.0, 1.0, 7.0]}
    ou_wpl = {("UNDER", 2.75): [40.0, 0.0, 20.0]}
    snapshot = build_segment_snapshot(
        row, ah_wpl, ou_wpl, ah_model_prob=0.55, source="save")
    assert snapshot["segment_snapshot_source"] == "save"
    assert snapshot["ah_segment_key"] == "AWAY +0.25"
    assert snapshot["ah_conf_segment"] is not None
    assert snapshot["ou_segment_key"] == "UNDER 2.75"
    assert snapshot["ou_conf_segment"] is not None


def test_segment_bucket_boundaries():
    assert segment_bucket(0) == "lt20"
    assert segment_bucket(19.5) == "lt20"
    assert segment_bucket(20) == "20_49"
    assert segment_bucket(49.5) == "20_49"
    assert segment_bucket(50) == "ge50"


def test_settle_conf_segment_exact_quarter_lines():
    profit, label, outcome = settle_conf_segment(
        "ah", "AWAY", 0.25, 1.90, 1, 1)
    assert label == "HALF WIN"
    assert outcome == pytest.approx(0.75)
    assert profit == pytest.approx(45000)

    profit, label, outcome = settle_conf_segment(
        "ou", "UNDER", 2.75, 1.90, 2, 1)
    assert label == "HALF LOSE"
    assert outcome == pytest.approx(0.25)
    assert profit == pytest.approx(-50000)


def test_evaluator_only_exact_save_pre_kickoff_and_dedupes():
    settled = _row()
    backfill = _row(
        match_uid="C|D|2026-12-14 20:00:00",
        home_team="C", away_team="D",
        segment_snapshot_source="backfill")
    after_kickoff = _row(
        match_uid="E|F|2026-12-14 20:00:00",
        home_team="E", away_team="F",
        segment_snapshot_at="2026-12-14T13:00:00+00:00")
    pending_copy = dict(settled)
    pending_copy["home_goals"] = None
    pending_copy["away_goals"] = None

    result = evaluate_conf_segment_forward(
        pd.DataFrame([settled, backfill, after_kickoff]),
        pending_df=pd.DataFrame([pending_copy]),
        dataset_df=pd.DataFrame([settled]),
    )
    assert result["total_snapshot_match_n"] == 1
    assert result["excluded"]["non_save_source"] == 1
    assert result["excluded"]["after_kickoff"] == 1
    assert result["pending_n"] == 0
    assert result["settled_n"] == 2  # satu AH + satu OU, bukan duplikat

    ah = result["ah"]["statuses"]["active"]["20_49"]
    assert ah["settled_n"] == 1
    assert ah["profit"] == pytest.approx(90000)
    assert ah["roi"] == pytest.approx(0.90)
    assert ah["clv_mean"] == pytest.approx(1.90 / 1.80 - 1)
    assert ah["brier_segment"] == pytest.approx((0.58 - 1) ** 2)
    assert ah["brier_model"] == pytest.approx((0.60 - 1) ** 2)
    assert ah["brier_market"] == pytest.approx((0.52 - 1) ** 2)
    assert ah["ece_segment"] == pytest.approx(0.42)

    ou = result["ou"]["statuses"]["active"]["ge50"]
    assert ou["settled_n"] == 1
    assert ou["profit"] == pytest.approx(100000)
    assert ou["clv_mean"] == pytest.approx(2.00 / 1.90 - 1)


def test_evaluator_separates_no_bet_and_pending_metrics_settle_only():
    no_bet = _row(
        match_uid="G|H|2026-12-15 20:00:00",
        home_team="G", away_team="H",
        kickoff_time="2026-12-15 20:00:00",
        segment_snapshot_at="2026-12-15T10:00:00+00:00",
        prediction_ah="NO BET", stake_ah=0,
        recommendation="NO BET", stake=0,
        ah_segment_w=15, ah_segment_p=5, ah_segment_l=10,
        ou_segment_w=10, ou_segment_p=0, ou_segment_l=15,
        home_goals=0, away_goals=0,
    )
    pending = _row(
        match_uid="I|J|2026-12-16 20:00:00",
        home_team="I", away_team="J",
        kickoff_time="2026-12-16 20:00:00",
        segment_snapshot_at="2026-12-16T10:00:00+00:00",
        home_goals=None, away_goals=None,
    )
    result = evaluate_conf_segment_forward(
        pd.DataFrame([no_bet]), pending_df=pd.DataFrame([pending]))

    ah_no_bet = result["ah"]["statuses"]["no_bet"]["20_49"]
    assert ah_no_bet["settled_n"] == 1
    assert ah_no_bet["pending_n"] == 0
    # HOME -0,25 pada FT 0-0 = half lose.
    assert ah_no_bet["half_lose"] == 1
    assert ah_no_bet["profit"] == pytest.approx(-50000)

    ou_no_bet = result["ou"]["statuses"]["no_bet"]["20_49"]
    assert ou_no_bet["settled_n"] == 1
    assert ou_no_bet["full_lose"] == 1
    assert ou_no_bet["profit"] == pytest.approx(-100000)

    ah_active_pending = result["ah"]["statuses"]["active"]["20_49"]
    assert ah_active_pending["pending_n"] == 1
    assert ah_active_pending["settled_n"] == 0
    assert ah_active_pending["profit"] == 0
    assert ah_active_pending["roi"] is None
    assert ah_active_pending["brier_segment"] is None


def test_evaluator_chronological_blocks_and_old_rows_safe():
    rows = []
    for i in range(51):
        rows.append(_row(
            match_uid=f"A{i}|B{i}|2026-12-14 {i % 24:02d}:00:00",
            home_team=f"A{i}", away_team=f"B{i}",
            kickoff_time=f"2026-12-14 {i % 24:02d}:00:00",
            segment_snapshot_at="2026-12-13T10:00:00+00:00",
        ))
    old = {"match_uid": "old", "home_goals": 1, "away_goals": 0}
    result = evaluate_conf_segment_forward(
        pd.DataFrame(rows + [old]))
    blocks = result["ou"]["chronological_blocks"]["active"]
    assert [block["n"] for block in blocks] == [50, 1]
    assert blocks[0]["roi"] == pytest.approx(1.0)
    assert result["excluded"]["non_save_source"] == 0


def test_app_wiring_defensive_import_cache_and_learning_label():
    from pathlib import Path

    app_text = (
        Path(__file__).resolve().parents[1] / "app.py").read_text(
            encoding="utf-8")
    assert "from services.conf_segment_forward import" in app_text
    assert "evaluate_conf_segment_forward = None" in app_text
    assert "Evaluator Forward Conf Segmen (prospektif)" in app_text
    assert '"conf_segment_forward_eval"' in app_text
    assert "segment_snapshot_source='save'" in app_text
