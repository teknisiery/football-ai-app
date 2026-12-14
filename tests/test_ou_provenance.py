from services.provenance import (
    build_ou_closing_provenance,
    build_ou_open_provenance,
    build_prediction_provenance,
    normalize_record_time,
    parse_timezone_offset_minutes,
)
from services.score_correction import closing_defaults, normalize_closing_odds
from services.shadow_governance import close_quality, clv_adjusted


def test_offset_parser_and_raw_conversion():
    assert parse_timezone_offset_minutes("UTC+6") == 360
    assert parse_timezone_offset_minutes("+06:00") == 360
    assert parse_timezone_offset_minutes(360) == 360
    assert normalize_record_time("2026-12-14 18:55:00", 360) == (
        "2026-12-14 18:55:00", 360, "2026-12-14T12:55:00Z")
    # Naive tanpa offset tidak dikarang menjadi UTC.
    assert normalize_record_time("2026-12-14 18:55:00") == (
        "2026-12-14 18:55:00", None, None)


def test_open_provenance_exact_fields():
    out = build_ou_open_provenance({
        "open_ou": 2.5, "open_over_odds": 1.9, "open_under_odds": 1.9,
        "ou_open_record_at_raw": "2026-12-14 10:00:00",
        "ou_open_timezone_offset_minutes": 360,
        "ou_open_source": "goaloo", "ou_open_bookmaker": "Bet365",
        "ou_open_bookmaker_cid": "8", "ou_open_record_id": "rec-open-1",
    })
    assert out["ou_open_line"] == 2.5
    assert out["ou_open_record_at_utc"] == "2026-12-14T04:00:00Z"
    assert out["ou_open_timezone_verified"] is True
    assert out["ou_open_bookmaker_cid"] == "8"
    assert out["ou_open_record_id"] == "rec-open-1"


def test_prediction_provenance_includes_open_without_backfill():
    out = build_prediction_provenance({"kickoff_time": "2026-12-14 20:00:00"})
    assert out["ou_open_line"] is None
    assert out["ou_open_record_at_utc"] is None


def test_closing_provenance_raw_offset_utc_and_identity():
    out = build_ou_closing_provenance({
        "close_ou_record_at_raw": "2026-12-14 19:55:00",
        "close_ou_timezone_offset_minutes": 360,
        "close_ou_source": "goaloo", "close_ou_bookmaker": "Bet365",
        "close_ou_bookmaker_cid": "8", "close_ou_record_id": "rec-close-1",
    })
    assert out["close_ou_record_at_utc"] == "2026-12-14T13:55:00Z"
    assert out["close_ou_timezone_verified"] is True
    assert out["close_ou_record_id"] == "rec-close-1"


def test_exact_kickoff_separate_from_valid():
    kickoff = "2026-12-14 20:00:00"  # WIB = 13:00Z
    assert close_quality(kickoff, "2026-12-14T13:00:00Z")[0] == "exact_kickoff"
    assert close_quality(kickoff, "2026-12-14T12:59:00Z")[0] == "valid"
    assert close_quality(kickoff, "2026-12-14T12:30:00Z")[0] == "valid"
    assert close_quality(kickoff, "2026-12-14T13:01:00Z")[0] == "after_kickoff"


def test_clv_same_adjusted_baseline_together():
    out = clv_adjusted({
        "kickoff_time": "2026-12-14 20:00:00",
        "ou_model_direction": "UNDER", "ou_model_line": 2.5,
        "ou_selected_odds": 1.95, "ou_over_odds": 1.85,
        "ou_under_odds": 1.95, "close_ou_line": 2.5,
        "close_over_odds": 1.80, "close_under_odds": 2.00,
        "close_ou_record_at_utc": "2026-12-14T12:55:00Z",
    })
    assert out["close_quality_ou"] == "valid"
    assert out["clv_same_line_ou"] == 1.95 / 2.00 - 1
    assert out["clv_adj_ou"] is not None
    assert out["clv_baseline_margin_ou"] is not None
    assert out["clv_adj_minus_baseline_ou"] == (
        out["clv_adj_ou"] - out["clv_baseline_margin_ou"])


def test_score_correction_closing_provenance_roundtrip():
    normalized = normalize_closing_odds({
        "close_ou_line": 2.5, "close_over_odds": 1.8,
        "close_under_odds": 2.0,
        "close_ou_record_at_raw": "2026-12-14 19:55:00",
        "close_ou_timezone_offset_minutes": "360",
        "close_ou_timezone_verified": True,
        "close_ou_source": "goaloo", "close_ou_bookmaker": "Bet365",
        "close_ou_bookmaker_cid": "8", "close_ou_record_id": "rec-1",
    })
    assert normalized["close_ou_record_at_utc"] == "2026-12-14T13:55:00Z"
    assert normalized["close_ou_record_at"] == "2026-12-14T13:55:00Z"
    defaults = closing_defaults(normalized)
    assert defaults["close_ou_record_at_raw"] == "2026-12-14 19:55:00"
    assert defaults["close_ou_timezone_offset_minutes"] == 360
    assert defaults["close_ou_record_id"] == "rec-1"
