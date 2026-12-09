"""Provenance prediksi: kapan dibuat, odds dari mana/kapan, statistik liga apa.

Field sumber/waktu odds dan statistik tim hanya diisi dari CSV unggahan
bila tersedia. Bila tidak tersedia nilainya "unknown"/None — aplikasi
tidak mengarang provenance.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

PROVENANCE_COLUMNS = [
    "prediction_after_kickoff",
    "odds_source", "odds_bookmaker", "odds_snapshot_at",
    "stats_source", "stats_snapshot_at",
    "league_stats_source", "league_stats_status",
    "league_stats_snapshot_at", "league_stats_total_matches",
    "league_stats_avg_goals",
]

CLOSING_COLUMNS = [
    "close_ou_line", "close_over_odds", "close_under_odds",
    "close_ou_record_at", "clv_ou",
    "close_ah_line_internal", "close_ah_home_odds", "close_ah_away_odds",
    "close_ah_record_at", "clv_ah",
    "close_1x2_home_odds", "close_1x2_draw_odds", "close_1x2_away_odds",
    "close_1x2_record_at", "clv_1x2",
    "closing_source",
]


def _clean(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    return text if text and text.lower() not in ("nan", "none") else None


def _num(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _kickoff_utc(value):
    text = _clean(value)
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            parsed = datetime.strptime(text, fmt)
            # kickoff_time aplikasi disimpan dalam WIB (UTC+7).
            return parsed.replace(
                tzinfo=timezone(timedelta(hours=7))).astimezone(timezone.utc)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone(timedelta(hours=7)))
    return parsed.astimezone(timezone.utc)


def build_prediction_provenance(row, league_refresh_status=None,
                                league_refresh_at=None, now=None) -> dict:
    """Snapshot provenance saat prediksi disimpan ke Pending."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    kickoff = _kickoff_utc(row.get("kickoff_time"))
    status = (league_refresh_status or {}).get("status")
    if status in ("refreshed", "added", "unchanged"):
        league_source = "makeyourstats+futbol24+goaloo"
    elif status:
        league_source = "stored_profile"
    else:
        league_source = "unknown"
    total_matches = _num((league_refresh_status or {}).get("total_matches"))
    if total_matches is None:
        total_matches = _num(row.get("total_matches"))
    avg_goals = _num((league_refresh_status or {}).get("league_avg_goals"))
    if avg_goals is None:
        avg_goals = _num(row.get("league_avg_goals"))
    return {
        "prediction_time": now.isoformat(),
        "prediction_after_kickoff": (
            bool(kickoff and now > kickoff) if kickoff else None),
        "odds_source": _clean(row.get("odds_source")) or "unknown",
        "odds_bookmaker": _clean(row.get("odds_bookmaker")),
        "odds_snapshot_at": _clean(
            row.get("odds_snapshot_at") or row.get("odds_snapshot_utc")),
        "stats_source": _clean(
            row.get("stats_source") or row.get("team_stats_source"))
        or "unknown",
        "stats_snapshot_at": _clean(
            row.get("stats_snapshot_at") or row.get("stats_snapshot_utc")),
        "league_stats_source": league_source,
        "league_stats_status": status,
        "league_stats_snapshot_at": _clean(league_refresh_at),
        "league_stats_total_matches": (
            int(total_matches) if total_matches is not None else None),
        "league_stats_avg_goals": avg_goals,
    }
