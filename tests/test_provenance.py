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


# --- Gate provenance stats + pembacaan 60 baris lama tertukar ---
from services.provenance import (  # noqa: E402
    resolve_stats_provenance, validate_stats_provenance)

_LEGACY_SWAPPED = {
    "kickoff_time": "2026-12-14 19:00:00",
    "stats_source": "2026-12-13T15:16:02Z",
    "stats_snapshot_at": "",
}


def test_validate_stats_provenance_ok():
    assert validate_stats_provenance({
        "stats_source": "makeyourstats",
        "stats_snapshot_at": "2026-12-15T01:00:00Z"}) == []
    assert validate_stats_provenance({
        "stats_source": "makeyourstats",
        "stats_snapshot_at": "2026-12-15T08:00:00+07:00"}) == []


def test_validate_stats_provenance_rejects_swapped_and_empty():
    errors = validate_stats_provenance(_LEGACY_SWAPPED)
    assert len(errors) == 2
    assert "tertukar" in errors[0]
    assert "stats_snapshot_at kosong" in errors[1]
    errors = validate_stats_provenance({
        "stats_source": "", "stats_snapshot_at": "makeyourstats"})
    assert "stats_source kosong" in errors[0]
    assert "tertukar" in errors[1]
    errors = validate_stats_provenance({
        "stats_source": "goaloo",
        "stats_snapshot_at": "2026-12-15 01:00:00"})
    assert "wajib 'makeyourstats'" in errors[0]
    assert "bukan timestamp UTC ISO" in errors[1]
    assert validate_stats_provenance({}) != []


def test_resolve_legacy_swapped_without_fabricating_source():
    out = resolve_stats_provenance(_LEGACY_SWAPPED)
    assert out["stats_snapshot_at"] == "2026-12-13T15:16:02Z"
    assert out["stats_source"] is None
    assert out["stats_provenance_swapped"] is True
    out = resolve_stats_provenance({
        "stats_source": "makeyourstats",
        "stats_snapshot_at": "2026-12-15T08:00:00+07:00"})
    assert out["stats_snapshot_at"] == "2026-12-15T01:00:00Z"
    assert out["stats_provenance_swapped"] is False


def test_evaluators_read_legacy_swapped_snapshot():
    from services.shadow_governance import utc_fields
    fields = utc_fields(_LEGACY_SWAPPED)
    assert fields["stats_snapshot_at_utc"] == "2026-12-13T15:16:02Z"
    prov = build_prediction_provenance(_LEGACY_SWAPPED)
    assert prov["stats_snapshot_at"] == "2026-12-13T15:16:02Z"
    assert prov["stats_source"] == "unknown"


def test_pure_fair_odds_provenance_legacy_swapped_before_kickoff():
    from datetime import datetime as _dt
    from services.pure_fair_odds_shadow import _provenance
    out = _provenance(dict(
        _LEGACY_SWAPPED,
        mentalitas_source="futbol24",
        mentalitas_snapshot_at="2026-12-13T15:16:02Z",
        besoccer_source="besoccer",
        besoccer_snapshot_at_utc="2026-12-13T15:16:02Z"),
        _dt(2026, 12, 14, 12, tzinfo=timezone.utc))
    assert out["stats"]["snapshot_at_utc"] == \
        "2026-12-13T15:16:02+00:00"
    assert out["stats"]["before_kickoff"] is True
    assert out["stats"]["swapped_legacy"] is True
    assert out["complete_before_kickoff"] is True


def test_app_gate_wired_before_upload_and_save_pending():
    from pathlib import Path
    src = Path("app.py").read_text(encoding="utf-8")
    assert "_stats_provenance_errors(df)" in src
    assert "file tidak di-upload" in src
    assert "Save Pending ditolak, provenance" in src
