from datetime import datetime, timezone

from services.provenance import build_prediction_provenance


def test_provenance_from_csv_and_league_refresh():
    row = {
        "kickoff_time": "2026-12-10 20:00",
        "odds_source": "goaloo", "odds_bookmaker": "Bet365/Sbobet",
        "odds_snapshot_utc": "2026-12-10T10:00:00+00:00",
        "stats_source": "makeyourstats",
        "stats_snapshot_utc": "2026-12-10T09:00:00+00:00",
        "total_matches": 111, "league_avg_goals": 2.91,
    }
    out = build_prediction_provenance(
        row, {"status": "unchanged", "total_matches": 111},
        "2026-12-10T11:00:00+00:00",
        now=datetime(2026, 12, 10, 12, tzinfo=timezone.utc))
    assert out["prediction_time"] == "2026-12-10T12:00:00+00:00"
    assert out["prediction_after_kickoff"] is False
    assert out["odds_source"] == "goaloo"
    assert out["league_stats_source"] == "makeyourstats+futbol24+goaloo"
    assert out["league_stats_total_matches"] == 111


def test_provenance_unknown_not_fabricated_and_after_kickoff():
    out = build_prediction_provenance(
        {"kickoff_time": "2026-12-10 20:00"},
        {"status": "fetch_failed"}, "2026-12-10T14:00:00+00:00",
        now=datetime(2026, 12, 10, 14, tzinfo=timezone.utc))
    assert out["prediction_after_kickoff"] is True
    assert out["odds_source"] == "unknown"
    assert out["odds_snapshot_at"] is None
    assert out["league_stats_source"] == "stored_profile"
