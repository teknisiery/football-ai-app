"""Provenance prediksi: kapan dibuat, odds dari mana/kapan, statistik liga apa.

Field sumber/waktu odds dan statistik tim hanya diisi dari CSV unggahan
bila tersedia. Bila tidak tersedia nilainya "unknown"/None — aplikasi
tidak mengarang provenance.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

OU_OPEN_COLUMNS = [
    "ou_open_line", "ou_open_over_odds", "ou_open_under_odds",
    "ou_open_record_at_raw", "ou_open_timezone_offset_minutes",
    "ou_open_timezone_verified", "ou_open_record_at_utc",
    "ou_open_source", "ou_open_bookmaker", "ou_open_bookmaker_cid",
    "ou_open_record_id",
]
OU_CLOSING_PROVENANCE_COLUMNS = [
    "close_ou_record_at_raw", "close_ou_timezone_offset_minutes",
    "close_ou_timezone_verified", "close_ou_record_at_utc",
    "close_ou_source", "close_ou_bookmaker",
    "close_ou_bookmaker_cid", "close_ou_record_id",
]
PROVENANCE_COLUMNS = [
    "prediction_after_kickoff",
    "odds_source", "odds_bookmaker", "odds_snapshot_at",
    "stats_source", "stats_snapshot_at",
    "league_stats_source", "league_stats_status",
    "league_stats_snapshot_at", "league_stats_total_matches",
    "league_stats_avg_goals",
] + OU_OPEN_COLUMNS

CLOSING_COLUMNS = [
    "close_ou_line", "close_over_odds", "close_under_odds",
    "close_ou_record_at", "clv_ou",
    "close_ah_line_internal", "close_ah_home_odds", "close_ah_away_odds",
    "close_ah_record_at", "clv_ah",
    "close_1x2_home_odds", "close_1x2_draw_odds", "close_1x2_away_odds",
    "close_1x2_record_at", "clv_1x2",
    "closing_source",
] + OU_CLOSING_PROVENANCE_COLUMNS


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


STATS_SOURCE_REQUIRED = "makeyourstats"


def parse_iso_utc(value):
    """Timestamp ISO berzona -> string UTC '...Z', selain itu None.

    Tanggal polos dan timestamp naive tanpa zona ditolak: provenance
    stats wajib eksplisit UTC, tidak ditebak zonanya.
    """
    text = _clean(value)
    if not text or "T" not in text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_stats_provenance(row) -> dict:
    """Baca provenance stats, termasuk 60 baris lama 13-14 Des 2026 yang
    timestamp-nya nyangkut di stats_source dan stats_snapshot_at kosong.

    Data tersimpan tidak diubah; ini hanya pembacaan evaluator. Sumber
    baris tertukar tidak dikarang (None) karena nilai aslinya tertimpa
    timestamp.
    """
    row = row or {}
    source = _clean(row.get("stats_source")
                    or row.get("team_stats_source"))
    snapshot = _clean(row.get("stats_snapshot_at")
                      or row.get("stats_snapshot_utc"))
    snapshot_utc = parse_iso_utc(snapshot)
    if snapshot_utc is not None:
        return {
            "stats_source": (
                None if parse_iso_utc(source) is not None else source),
            "stats_snapshot_at": snapshot_utc,
            "stats_provenance_swapped": False,
        }
    source_utc = parse_iso_utc(source)
    if source_utc is not None:
        return {
            "stats_source": None,
            "stats_snapshot_at": source_utc,
            "stats_provenance_swapped": True,
        }
    return {
        "stats_source": source,
        "stats_snapshot_at": None,
        "stats_provenance_swapped": False,
    }


def validate_stats_provenance(row) -> list:
    """Gate sebelum upload/Save Pending: tolak provenance stats yang
    kosong/tertukar agar pola geser kolom 13-14 Des tidak terulang."""
    row = row or {}
    source = _clean(row.get("stats_source")
                    or row.get("team_stats_source"))
    snapshot = _clean(row.get("stats_snapshot_at")
                      or row.get("stats_snapshot_utc"))
    errors = []
    if source is None:
        errors.append(
            "stats_source kosong: wajib 'makeyourstats'.")
    elif parse_iso_utc(source) is not None:
        errors.append(
            f"stats_source berisi timestamp ({source}) — kolom "
            "tertukar: timestamp wajib di stats_snapshot_at dan "
            "stats_source wajib 'makeyourstats'.")
    elif source.lower() != STATS_SOURCE_REQUIRED:
        errors.append(
            f"stats_source='{source}' tidak diterima: wajib "
            "'makeyourstats'.")
    if snapshot is None:
        errors.append(
            "stats_snapshot_at kosong: wajib timestamp UTC ISO, "
            "contoh 2026-12-15T01:00:00Z.")
    elif snapshot.lower() == STATS_SOURCE_REQUIRED:
        errors.append(
            "stats_snapshot_at berisi 'makeyourstats' — kolom "
            "tertukar: timestamp UTC ISO wajib di stats_snapshot_at "
            "dan stats_source wajib 'makeyourstats'.")
    elif parse_iso_utc(snapshot) is None:
        errors.append(
            f"stats_snapshot_at='{snapshot}' bukan timestamp UTC "
            "ISO berzona: wajib format 2026-12-15T01:00:00Z.")
    return errors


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


def _first(row, keys):
    for key in keys:
        value = _clean((row or {}).get(key))
        if value is not None:
            return value
    return None


def _bool(value):
    if isinstance(value, bool):
        return value
    text = _clean(value)
    if text is None:
        return None
    lowered = text.lower()
    if lowered in ("true", "1", "yes", "ya", "verified"):
        return True
    if lowered in ("false", "0", "no", "tidak", "unverified"):
        return False
    return None


def parse_timezone_offset_minutes(value):
    """Offset eksplisit -> menit. Angka polos hanya dari kolom *_minutes.

    String menerima UTC+6, +06:00, +0600, +6. Nilai di luar -12..+14 jam
    ditolak agar offset tidak dikarang dari teks ambigu.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        minutes = int(value) if float(value).is_integer() else None
        return minutes if minutes is not None and -720 <= minutes <= 840 else None
    text = _clean(value)
    if text is None:
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        minutes = int(text)
        return minutes if -720 <= minutes <= 840 else None
    match = re.fullmatch(
        r"(?:UTC|GMT)?\s*([+-])(\d{1,2})(?::?(\d{2}))?", text, re.I)
    if not match:
        return None
    sign = 1 if match.group(1) == "+" else -1
    minutes = sign * (int(match.group(2)) * 60 + int(match.group(3) or 0))
    return minutes if -720 <= minutes <= 840 else None


def normalize_record_time(raw_value, offset_value=None,
                          offset_is_minutes=True, reference_value=None):
    """Raw timestamp + offset terverifikasi -> (raw, offset_menit, UTC ISO).

    Timestamp berzona pada raw dipakai apa adanya dan offsetnya diturunkan.
    Timestamp naive hanya dikonversi bila offset eksplisit tersedia; tanpa
    offset, UTC kosong (tidak mengasumsikan WIB/UTC). Raw popup Goaloo
    berformat "DD-MM HH:MM" tanpa tahun (54/55 baris nyata 14-15 Des):
    tahun diambil dari reference (kickoff match yang sama, kandidat
    terdekat), bukan ditebak dari tanggal hari ini.
    """
    raw = _clean(raw_value)
    if raw is None:
        return None, None, None
    parsed = None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(raw, fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        short = None
        for fmt in ("%d-%m %H:%M:%S", "%d-%m %H:%M"):
            try:
                short = datetime.strptime(raw, fmt)
                break
            except ValueError:
                continue
        reference = None
        ref_text = _clean(reference_value)
        if ref_text is not None:
            try:
                reference = datetime.fromisoformat(
                    ref_text.replace("Z", "+00:00")).replace(tzinfo=None)
            except ValueError:
                reference = None
        if short is not None and reference is not None:
            candidates = []
            for year in (reference.year - 1, reference.year,
                         reference.year + 1):
                try:
                    candidates.append(short.replace(year=year))
                except ValueError:
                    continue
            if candidates:
                parsed = min(
                    candidates,
                    key=lambda c: abs((c - reference).total_seconds()))
    if parsed is None:
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return raw, None, None
    if parsed.tzinfo is not None:
        offset = int(parsed.utcoffset().total_seconds() // 60)
        return raw, offset, parsed.astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
    if offset_is_minutes:
        offset = parse_timezone_offset_minutes(offset_value)
    else:
        hours = _num(offset_value)
        offset = int(hours * 60) if hours is not None and -12 <= hours <= 14 else None
    if offset is None:
        return raw, None, None
    parsed = parsed.replace(tzinfo=timezone(timedelta(minutes=offset)))
    return raw, offset, parsed.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _record_provenance(row, prefix, aliases):
    raw = _first(row, aliases["raw"])
    offset_raw = _first(row, aliases["offset_minutes"])
    offset_is_minutes = True
    if offset_raw is None:
        offset_raw = _first(row, aliases["offset"])
        offset_is_minutes = False
    raw, offset, utc = normalize_record_time(
        raw, offset_raw, offset_is_minutes=offset_is_minutes,
        reference_value=(row or {}).get("kickoff_time"))
    verified = _bool(_first(row, aliases["verified"]))
    if verified is None and offset is not None:
        # Offset eksplisit dari pipeline/form adalah bukti yang dicatat;
        # raw naive tanpa offset tetap tidak terverifikasi.
        verified = True
    return {
        f"{prefix}_record_at_raw": raw,
        f"{prefix}_timezone_offset_minutes": offset,
        f"{prefix}_timezone_verified": verified,
        f"{prefix}_record_at_utc": utc,
        f"{prefix}_source": _first(row, aliases["source"]),
        f"{prefix}_bookmaker": _first(row, aliases["bookmaker"]),
        f"{prefix}_bookmaker_cid": _first(row, aliases["cid"]),
        f"{prefix}_record_id": _first(row, aliases["record_id"]),
    }


def build_ou_open_provenance(row) -> dict:
    """Open OU exact dari CSV/Save Pending; kosong tidak dikarang."""
    row = row or {}
    out = _record_provenance(row, "ou_open", {
        "raw": ("ou_open_record_at_raw", "ou_open_record_at",
                "ou_open_snapshot_at", "open_ou_record_at",
                "open_odds_snapshot_at", "odds_open_snapshot_at"),
        "offset_minutes": ("ou_open_timezone_offset_minutes",
                           "open_ou_timezone_offset_minutes"),
        "offset": ("ou_open_timezone_offset", "open_ou_timezone_offset",
                   "ou_open_utc_offset"),
        "verified": ("ou_open_timezone_verified",),
        "source": ("ou_open_source", "open_ou_source"),
        "bookmaker": ("ou_open_bookmaker", "open_ou_bookmaker"),
        "cid": ("ou_open_bookmaker_cid", "ou_open_cid", "open_ou_cid"),
        "record_id": ("ou_open_record_id", "open_ou_record_id",
                      "ou_open_goaloo_record_id"),
    })
    out.update({
        "ou_open_line": _num(_first(row, (
            "ou_open_line", "open_ou", "open_ou_line"))),
        "ou_open_over_odds": _num(_first(row, (
            "ou_open_over_odds", "open_over_odds"))),
        "ou_open_under_odds": _num(_first(row, (
            "ou_open_under_odds", "open_under_odds"))),
    })
    return {column: out.get(column) for column in OU_OPEN_COLUMNS}


def build_ou_closing_provenance(row) -> dict:
    """Closing OU raw/offset/UTC/cid/bookmaker/record id/source."""
    row = row or {}
    out = _record_provenance(row, "close_ou", {
        "raw": ("close_ou_record_at_raw", "closing_ou_record_at_raw"),
        "offset_minutes": ("close_ou_timezone_offset_minutes",
                           "closing_ou_timezone_offset_minutes"),
        "offset": ("close_ou_timezone_offset", "close_ou_utc_offset"),
        "verified": ("close_ou_timezone_verified",),
        "source": ("close_ou_source", "closing_ou_source"),
        "bookmaker": ("close_ou_bookmaker", "closing_ou_bookmaker"),
        "cid": ("close_ou_bookmaker_cid", "close_ou_cid"),
        "record_id": ("close_ou_record_id", "closing_ou_record_id",
                      "close_ou_goaloo_record_id"),
    })
    # Kompatibilitas: close_ou_record_at adalah UTC ISO eksplisit.
    # Bila raw kosong, turunkan raw=UTC lama dan offset 0. Bila raw
    # terisi tetapi offset kosong sehingga UTC belum terbentuk,
    # close_ou_record_at_utc tetap diisi dari timestamp UTC eksplisit
    # itu (raw/offset/verified apa adanya, tidak dikarang) supaya
    # evaluator tidak kehilangan record yang sebenarnya ada.
    # Match lama tanpa field ini tetap kosong (tanpa backfill).
    if out["close_ou_record_at_utc"] is None:
        legacy = _clean(row.get("close_ou_record_at"))
        if legacy is not None:
            raw, offset, utc = normalize_record_time(legacy, 0)
            if utc is not None and out["close_ou_record_at_raw"] is None:
                out.update({
                    "close_ou_record_at_raw": raw,
                    "close_ou_timezone_offset_minutes": offset,
                    "close_ou_timezone_verified": True,
                    "close_ou_record_at_utc": utc,
                })
            elif utc is not None:
                out["close_ou_record_at_utc"] = utc
    return {column: out.get(column)
            for column in OU_CLOSING_PROVENANCE_COLUMNS}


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
    # Baris lama tertukar dibaca timestamp-nya dari stats_source;
    # baris baru sudah ditolak gate validate_stats_provenance.
    stats_prov = resolve_stats_provenance(row)
    return {
        "prediction_time": now.isoformat(),
        "prediction_after_kickoff": (
            bool(kickoff and now > kickoff) if kickoff else None),
        "odds_source": _clean(row.get("odds_source")) or "unknown",
        "odds_bookmaker": _clean(row.get("odds_bookmaker")),
        "odds_snapshot_at": _clean(
            row.get("odds_snapshot_at") or row.get("odds_snapshot_utc")),
        "stats_source": stats_prov["stats_source"] or "unknown",
        "stats_snapshot_at": stats_prov["stats_snapshot_at"],
        "league_stats_source": league_source,
        "league_stats_status": status,
        "league_stats_snapshot_at": _clean(league_refresh_at),
        "league_stats_total_matches": (
            int(total_matches) if total_matches is not None else None),
        "league_stats_avg_goals": avg_goals,
        **build_ou_open_provenance(row),
    }
