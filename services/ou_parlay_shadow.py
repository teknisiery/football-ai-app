"""Shadow pencatatan parlay OU prospektif (dibekukan 2026-12-14).

Definisi mengikuti laporan ``ou-parlay-shadow-20261214.md``. Snapshot
dibekukan saat Save Pending dan evaluator membentuk freeze tiap jam
secara deterministik hanya dari snapshot exact sebelum freeze. Ini
pencatatan shadow saja: bukan rekomendasi taruhan dan tidak mengubah
keputusan, threshold, atau stake produksi.

Confidence seleksi adalah confidence shadow OU (blend pasar 80% +
model 20%, disusutkan ke 50% dengan sigmoid(0,75*logit)). Confidence
legacy/produksi tidak dibaca untuk seleksi maupun ranking. Kategori
shadow menang/push/kalah mempertahankan probabilitas push blend dan
menggeser massa menang/kalah sampai probabilitas fraksionalnya persis
confidence shadow; EV shadow karena itu exact untuk garis utuh,
setengah, dan kuarter, bukan pendekatan biner.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Optional

OU_PARLAY_VERSION = "ou-parlay-shadow-v1"
OU_PARLAY_STAKE = 100000.0
OU_PARLAY_MIN_CONFIDENCE = 0.52
OU_PARLAY_MIN_EV = 0.0
OU_PARLAY_MIN_ODDS = 1.70
OU_PARLAY_MAX_ODDS = 2.10
OU_PARLAY_MIN_LINE = 2.0
OU_PARLAY_MAX_LINE = 3.5
OU_PARLAY_FREEZE_MIN_MINUTES = 30
OU_PARLAY_FREEZE_MAX_MINUTES = 210
OU_PARLAY_SHRINK_LOGIT = 0.75
# Ery 2026-12-14: minimal 3 match per parlay; hanya 3/4/5 leg nested.
OU_PARLAY_SIZES = (3, 4, 5)
OU_PARLAY_MIN_SIZE = 3
OU_PARLAY_MAX_SIZE = 5

OU_PARLAY_COLUMNS = [
    "ou_parlay_version", "ou_parlay_snapshot_at", "ou_parlay_kickoff_utc",
    "ou_parlay_status", "ou_parlay_status_reason", "ou_parlay_late_flag",
    "ou_parlay_match_uid", "ou_parlay_home_team", "ou_parlay_away_team",
    "ou_parlay_league_name", "ou_parlay_league_code",
    "ou_parlay_side", "ou_parlay_line", "ou_parlay_odds",
    "ou_parlay_over_odds", "ou_parlay_under_odds",
    "ou_parlay_p_market_win", "ou_parlay_p_market_push",
    "ou_parlay_p_market_lose", "ou_parlay_p_market_fractional",
    "ou_parlay_p_model_win", "ou_parlay_p_model_push",
    "ou_parlay_p_model_lose", "ou_parlay_p_model_fractional",
    "ou_parlay_p_blend_win", "ou_parlay_p_blend_push",
    "ou_parlay_p_blend_lose", "ou_parlay_p_blend_fractional",
    "ou_parlay_p_shadow_win", "ou_parlay_p_shadow_push",
    "ou_parlay_p_shadow_lose", "ou_parlay_confidence_shadow",
    "ou_parlay_ev_shadow", "ou_parlay_ev_shadow_exact",
    "ou_parlay_ev_shadow_method", "ou_parlay_confidence_source",
    "ou_parlay_uses_legacy_confidence",
    "ou_parlay_conf_segment", "ou_parlay_segment_key",
    "ou_parlay_segment_w", "ou_parlay_segment_p", "ou_parlay_segment_l",
    "ou_parlay_segment_n", "ou_parlay_segment_snapshot_at",
    "ou_parlay_segment_snapshot_source",
    "ou_parlay_fair_a_status", "ou_parlay_fair_a_expected",
    "ou_parlay_fair_a_odds", "ou_parlay_fair_a_same_direction",
    "ou_parlay_fair_b_status", "ou_parlay_fair_b_expected",
    "ou_parlay_fair_b_odds", "ou_parlay_fair_b_same_direction",
    "ou_parlay_production_recommendation", "ou_parlay_production_stake",
    "ou_parlay_production_active",
]

_STATUSES = ("complete", "incomplete", "after_kickoff")
_LABELS = ("FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE")
_WIB = timezone(timedelta(hours=7))


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _prob(value) -> Optional[float]:
    out = _num(value)
    return out if out is not None and 0.0 <= out <= 1.0 else None


def _odds(value) -> Optional[float]:
    out = _num(value)
    return out if out is not None and out > 1.0 else None


def _text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") else None


def _bool(value) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    number = _num(value)
    if number is not None:
        return bool(number)
    text = _text(value)
    if text is None:
        return None
    lowered = text.lower()
    if lowered in ("true", "1", "yes", "ya"):
        return True
    if lowered in ("false", "0", "no", "tidak"):
        return False
    return None


def _side(value) -> Optional[str]:
    side = str(value or "").strip().upper()
    return side if side in ("OVER", "UNDER") else None


def _parse_time(value, naive_timezone=_WIB):
    if isinstance(value, datetime):
        parsed = value
    else:
        text = _text(value)
        if text is None:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
            if parsed is None:
                return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=naive_timezone)
    return parsed.astimezone(timezone.utc)


def _shrink(probability):
    p = _prob(probability)
    if p is None:
        return None
    p = min(max(p, 0.001), 0.999)
    logit = math.log(p / (1.0 - p))
    return 1.0 / (1.0 + math.exp(-OU_PARLAY_SHRINK_LOGIT * logit))


def _categories(source, variant, side):
    """Kategori menang/push/kalah sisi terpilih dari market_anchor."""
    if not isinstance(source, dict) or source.get("error") or side is None:
        return None
    win_key = f"ma_{variant}_p_over" if side == "OVER" else f"ma_{variant}_p_under"
    lose_key = f"ma_{variant}_p_under" if side == "OVER" else f"ma_{variant}_p_over"
    win = _prob(source.get(win_key))
    push = _prob(source.get(f"ma_{variant}_p_ou_push"))
    lose = _prob(source.get(lose_key))
    if None in (win, push, lose):
        return None
    total = win + push + lose
    if total <= 0 or abs(total - 1.0) > 1e-4:
        return None
    return (win / total, push / total, lose / total)


def _shadow_categories(blend):
    if blend is None:
        return None, None
    win, push, lose = blend
    fractional = win + 0.5 * push
    confidence = _shrink(fractional)
    if confidence is None:
        return None, None
    shadow_win = confidence - 0.5 * push
    shadow_lose = 1.0 - shadow_win - push
    if shadow_win < -1e-9 or shadow_lose < -1e-9:
        return None, confidence
    return (max(0.0, shadow_win), push, max(0.0, shadow_lose)), confidence


def _fair_stratum(pfo, candidate, side):
    prefix = f"pfo_{candidate}_"
    status = _text(pfo.get(prefix + "status")) if isinstance(pfo, dict) else None
    if side is None or not isinstance(pfo, dict):
        return status, None, None, None
    selected = "over" if side == "OVER" else "under"
    opposite = "under" if side == "OVER" else "over"
    expected = _prob(pfo.get(f"{prefix}ou_{selected}_expected"))
    opposite_expected = _prob(pfo.get(f"{prefix}ou_{opposite}_expected"))
    fair_odds = _odds(pfo.get(f"{prefix}fair_ou_{selected}"))
    same = None
    if expected is not None and opposite_expected is not None:
        same = bool(expected > opposite_expected)
    return status, expected, fair_odds, same


def compute_ou_parlay_shadow(summary, row=None, kickoff_time=None, now=None):
    """Snapshot parlay OU exact saat Save Pending.

    ``row`` adalah baris Pending yang sudah memuat identitas dan snapshot
    segmen source='save'; ``summary`` memuat market_anchor, confidence
    shadow, dan fair odds A/B. Status complete mensyaratkan kategori
    blend exact, conf segmen exact, serta fair odds A dan B complete
    (proksi gate data komplit seragam yang tersedia di aplikasi).
    Kekurangan apa pun ditandai incomplete tanpa nilai karangan.
    """
    summary = summary or {}
    row = row or {}
    now_utc = _parse_time(now, naive_timezone=timezone.utc) \
        if now is not None else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_raw = kickoff_time
    if kickoff_raw is None:
        kickoff_raw = row.get("kickoff_time", summary.get("kickoff_time"))
    kickoff_utc = _parse_time(kickoff_raw)

    side = _side(summary.get("ou_model_direction")) or _side(
        row.get("ou_model_direction")) or _side(summary.get("ou_pred"))
    line = _num(summary.get("ou_model_line"))
    if line is None:
        line = _num(row.get("ou_model_line"))
    if line is None:
        line = _num(summary.get("ou_line"))
    if line is not None and line <= 0:
        line = None
    over_odds = _odds(summary.get("ou_over_odds")) or _odds(row.get("ou_over_odds"))
    under_odds = _odds(summary.get("ou_under_odds")) or _odds(row.get("ou_under_odds"))
    odds = over_odds if side == "OVER" else under_odds if side == "UNDER" else None
    if odds is None:
        odds = _odds(summary.get("ou_selected_odds")) or _odds(row.get("ou_selected_odds"))

    ma = summary.get("market_anchor_shadow") or {}
    # Garis kategori market_anchor harus sama dengan garis leg; bila
    # tidak, kategori itu bukan untuk leg ini dan snapshot incomplete.
    ma_line = _num(ma.get("ma_ou_line")) if isinstance(ma, dict) else None
    line_matches = bool(
        line is not None and ma_line is not None
        and abs(line - ma_line) <= 1e-9)
    market = _categories(ma, "market", side) if line_matches else None
    model = _categories(ma, "prod", side) if line_matches else None
    blend = _categories(ma, "prod20", side) if line_matches else None
    shadow, confidence = _shadow_categories(blend)

    cc = summary.get("confidence_calibration_shadow") or {}
    cc_confidence = _prob(cc.get("cc_ou_confidence_shadow")) \
        if isinstance(cc, dict) else None
    cc_side = _side(cc.get("cc_ou_side")) if isinstance(cc, dict) else None
    cc_base_source = _text(cc.get("cc_ou_base_source")) \
        if isinstance(cc, dict) else None
    confidence_matches = bool(
        confidence is not None and cc_confidence is not None
        and cc_side == side and cc_base_source == "blend80_20"
        and abs(confidence - cc_confidence) <= 1e-6)

    ev_shadow = None
    if shadow is not None and odds is not None:
        ev_shadow = shadow[0] * (odds - 1.0) - shadow[2]

    segment_w = _num(row.get("ou_segment_w"))
    segment_p = _num(row.get("ou_segment_p"))
    segment_l = _num(row.get("ou_segment_l"))
    segment_n = None
    if None not in (segment_w, segment_p, segment_l):
        segment_n = segment_w + segment_p + segment_l
    conf_segment = _prob(row.get("ou_conf_segment"))
    segment_source = _text(row.get("segment_snapshot_source"))
    segment_at = _text(row.get("segment_snapshot_at"))

    pfo = summary.get("pure_fair_odds_shadow") or {}
    fair_a = _fair_stratum(pfo, "a", side)
    fair_b = _fair_stratum(pfo, "b", side)

    match_uid = _text(row.get("match_uid"))
    home = _text(row.get("home_team")) or _text(summary.get("home"))
    away = _text(row.get("away_team")) or _text(summary.get("away"))
    league_name = _text(row.get("league_name")) or _text(summary.get("league_name"))
    league_code = _text(row.get("league_code")) or _text(summary.get("league_code"))

    missing = []
    if side is None:
        missing.append("side")
    if line is None:
        missing.append("line")
    if odds is None:
        missing.append("odds")
    if kickoff_utc is None:
        missing.append("kickoff")
    if not match_uid:
        missing.append("match_uid")
    if not home or not away:
        missing.append("teams")
    if not league_name and not league_code:
        missing.append("league")
    if market is None:
        missing.append("market_categories")
    if model is None:
        missing.append("model_categories")
    if blend is None or shadow is None:
        missing.append("blend_shadow_categories")
    if not confidence_matches:
        missing.append("confidence_shadow_blend80_20")
    if ev_shadow is None:
        missing.append("ev_shadow_exact")
    if conf_segment is None or segment_n is None or segment_source != "save":
        missing.append("conf_segment_exact_save")
    if fair_a[0] != "complete" or fair_a[1] is None or fair_a[2] is None:
        missing.append("fair_odds_a_complete")
    if fair_b[0] != "complete" or fair_b[1] is None or fair_b[2] is None:
        missing.append("fair_odds_b_complete")

    late = bool(kickoff_utc is not None and now_utc >= kickoff_utc)
    if late:
        status = "after_kickoff"
        reason = "snapshot_at_or_after_kickoff"
        if missing:
            reason += ";missing:" + ",".join(missing)
    elif missing:
        status = "incomplete"
        reason = "missing:" + ",".join(missing)
    else:
        status = "complete"
        reason = None

    def cat_values(categories):
        if categories is None:
            return None, None, None, None
        return (*categories, categories[0] + 0.5 * categories[1])

    market_values = cat_values(market)
    model_values = cat_values(model)
    blend_values = cat_values(blend)
    production_stake = _num(summary.get("stake"))
    if production_stake is None:
        production_stake = _num(row.get("stake"))
    recommendation = _text(summary.get("recommendation")) or _text(
        row.get("recommendation"))

    out = {column: None for column in OU_PARLAY_COLUMNS}
    out.update({
        "ou_parlay_version": OU_PARLAY_VERSION,
        "ou_parlay_snapshot_at": now_utc.isoformat(),
        "ou_parlay_kickoff_utc": kickoff_utc.isoformat() if kickoff_utc else None,
        "ou_parlay_status": status,
        "ou_parlay_status_reason": reason,
        "ou_parlay_late_flag": late,
        "ou_parlay_match_uid": match_uid,
        "ou_parlay_home_team": home,
        "ou_parlay_away_team": away,
        "ou_parlay_league_name": league_name,
        "ou_parlay_league_code": league_code,
        "ou_parlay_side": side,
        "ou_parlay_line": line,
        "ou_parlay_odds": odds,
        "ou_parlay_over_odds": over_odds,
        "ou_parlay_under_odds": under_odds,
        "ou_parlay_p_market_win": market_values[0],
        "ou_parlay_p_market_push": market_values[1],
        "ou_parlay_p_market_lose": market_values[2],
        "ou_parlay_p_market_fractional": market_values[3],
        "ou_parlay_p_model_win": model_values[0],
        "ou_parlay_p_model_push": model_values[1],
        "ou_parlay_p_model_lose": model_values[2],
        "ou_parlay_p_model_fractional": model_values[3],
        "ou_parlay_p_blend_win": blend_values[0],
        "ou_parlay_p_blend_push": blend_values[1],
        "ou_parlay_p_blend_lose": blend_values[2],
        "ou_parlay_p_blend_fractional": blend_values[3],
        "ou_parlay_p_shadow_win": shadow[0] if shadow else None,
        "ou_parlay_p_shadow_push": shadow[1] if shadow else None,
        "ou_parlay_p_shadow_lose": shadow[2] if shadow else None,
        "ou_parlay_confidence_shadow": confidence,
        "ou_parlay_ev_shadow": ev_shadow,
        "ou_parlay_ev_shadow_exact": bool(ev_shadow is not None),
        "ou_parlay_ev_shadow_method": (
            "exact_shadow_categories_push_preserved"
            if ev_shadow is not None else None),
        "ou_parlay_confidence_source": (
            "blend80_20_logit_shrink_0.75_to_50"
            if confidence is not None else None),
        "ou_parlay_uses_legacy_confidence": False,
        "ou_parlay_conf_segment": conf_segment,
        "ou_parlay_segment_key": _text(row.get("ou_segment_key")),
        "ou_parlay_segment_w": segment_w,
        "ou_parlay_segment_p": segment_p,
        "ou_parlay_segment_l": segment_l,
        "ou_parlay_segment_n": segment_n,
        "ou_parlay_segment_snapshot_at": segment_at,
        "ou_parlay_segment_snapshot_source": segment_source,
        "ou_parlay_fair_a_status": fair_a[0],
        "ou_parlay_fair_a_expected": fair_a[1],
        "ou_parlay_fair_a_odds": fair_a[2],
        "ou_parlay_fair_a_same_direction": fair_a[3],
        "ou_parlay_fair_b_status": fair_b[0],
        "ou_parlay_fair_b_expected": fair_b[1],
        "ou_parlay_fair_b_odds": fair_b[2],
        "ou_parlay_fair_b_same_direction": fair_b[3],
        "ou_parlay_production_recommendation": recommendation,
        "ou_parlay_production_stake": production_stake,
        "ou_parlay_production_active": bool(
            production_stake is not None and production_stake > 0
            and str(recommendation or "").upper() != "NO BET"),
    })
    return out


def settle_ou_parlay_leg(home_goals, away_goals, side, line, odds):
    """Multiplier Asian exact satu leg.

    Mengembalikan ``(multiplier, label, outcome_fraction)`` dengan
    full win=odds, half win=(odds+1)/2, push=1, half lose=0,5,
    full lose=0.
    """
    side = _side(side)
    line = _num(line)
    odds = _odds(odds)
    home = _num(home_goals)
    away = _num(away_goals)
    if None in (side, line, odds, home, away):
        return None, None, None
    total = int(home) + int(away)
    quarters = round(line * 4)
    sub_lines = [(line - 0.25, 0.5), (line + 0.25, 0.5)] \
        if quarters % 2 == 1 else [(line, 1.0)]
    multiplier = 0.0
    outcome = 0.0
    results = []
    for sub_line, weight in sub_lines:
        margin = total - sub_line if side == "OVER" else sub_line - total
        if margin > 0:
            results.append("WIN")
            multiplier += weight * odds
            outcome += weight
        elif margin == 0:
            results.append("PUSH")
            multiplier += weight * 1.0
            outcome += 0.5 * weight
        else:
            results.append("LOSE")
            outcome += 0.0
    if all(result == "WIN" for result in results):
        label = "FULL WIN"
    elif all(result == "LOSE" for result in results):
        label = "FULL LOSE"
    elif all(result == "PUSH" for result in results):
        label = "PUSH"
    elif "WIN" in results:
        label = "HALF WIN"
    else:
        label = "HALF LOSE"
    return float(multiplier), label, float(outcome)


def _entry(row):
    if _text(row.get("ou_parlay_version")) != OU_PARLAY_VERSION:
        return None
    status = _text(row.get("ou_parlay_status"))
    if status not in _STATUSES:
        status = "incomplete"
    home = _text(row.get("ou_parlay_home_team")) or _text(row.get("home_team"))
    away = _text(row.get("ou_parlay_away_team")) or _text(row.get("away_team"))
    snapshot_at = _parse_time(
        row.get("ou_parlay_snapshot_at"), naive_timezone=timezone.utc)
    kickoff = _parse_time(
        row.get("ou_parlay_kickoff_utc"), naive_timezone=timezone.utc)
    if kickoff is None:
        kickoff = _parse_time(row.get("kickoff_time"))
    return {
        "match_uid": _text(row.get("ou_parlay_match_uid")) or _text(row.get("match_uid")),
        "match": f"{home} vs {away}" if home and away else (
            _text(row.get("match_uid")) or "Match tanpa nama"),
        "home_team": home,
        "away_team": away,
        "league_name": _text(row.get("ou_parlay_league_name")) or _text(row.get("league_name")),
        "league_code": _text(row.get("ou_parlay_league_code")) or _text(row.get("league_code")),
        "kickoff_time": _text(row.get("kickoff_time")),
        "kickoff_utc": kickoff.isoformat() if kickoff else None,
        "kickoff_dt": kickoff,
        "snapshot_at": snapshot_at.isoformat() if snapshot_at else None,
        "snapshot_dt": snapshot_at,
        "status": status,
        "status_reason": _text(row.get("ou_parlay_status_reason")),
        "late_flag": _bool(row.get("ou_parlay_late_flag")),
        "side": _side(row.get("ou_parlay_side")),
        "line": _num(row.get("ou_parlay_line")),
        "odds": _odds(row.get("ou_parlay_odds")),
        "confidence_shadow": _prob(row.get("ou_parlay_confidence_shadow")),
        "ev_shadow": _num(row.get("ou_parlay_ev_shadow")),
        "ev_shadow_exact": _bool(row.get("ou_parlay_ev_shadow_exact")),
        "p_market_fractional": _prob(row.get("ou_parlay_p_market_fractional")),
        "p_shadow_win": _prob(row.get("ou_parlay_p_shadow_win")),
        "p_shadow_push": _prob(row.get("ou_parlay_p_shadow_push")),
        "p_shadow_lose": _prob(row.get("ou_parlay_p_shadow_lose")),
        "conf_segment": _prob(row.get("ou_parlay_conf_segment")),
        "segment_n": _num(row.get("ou_parlay_segment_n")),
        "segment_snapshot_source": _text(row.get("ou_parlay_segment_snapshot_source")),
        "fair_a_status": _text(row.get("ou_parlay_fair_a_status")),
        "fair_a_expected": _prob(row.get("ou_parlay_fair_a_expected")),
        "fair_a_odds": _odds(row.get("ou_parlay_fair_a_odds")),
        "fair_a_same_direction": _bool(row.get("ou_parlay_fair_a_same_direction")),
        "fair_b_status": _text(row.get("ou_parlay_fair_b_status")),
        "fair_b_expected": _prob(row.get("ou_parlay_fair_b_expected")),
        "fair_b_odds": _odds(row.get("ou_parlay_fair_b_odds")),
        "fair_b_same_direction": _bool(row.get("ou_parlay_fair_b_same_direction")),
        "production_active": _bool(row.get("ou_parlay_production_active")),
        "uses_legacy_confidence": _bool(row.get("ou_parlay_uses_legacy_confidence")),
    }


def _identity(row, entry):
    uid = entry.get("match_uid") or _text(row.get("match_uid"))
    if uid:
        return ("uid", uid)
    return (
        "match", (entry.get("home_team") or "").lower(),
        (entry.get("away_team") or "").lower(),
        entry.get("kickoff_utc") or entry.get("kickoff_time") or "")


def _iter_rows(df):
    if df is None or getattr(df, "empty", True):
        return
    if "ou_parlay_version" not in getattr(df, "columns", []):
        return
    for _, row in df.iterrows():
        yield row


def _collect_records(history_df, pending_df, dataset_df):
    records = {}
    status_rank = {"complete": 3, "after_kickoff": 2, "incomplete": 1}
    sources = (
        (history_df, "settled", 2),
        (dataset_df, "settled", 2),
        (pending_df, "pending", 1),
    )
    for df, source_kind, source_rank in sources:
        for row in _iter_rows(df):
            entry = _entry(row)
            if entry is None:
                continue
            identity = _identity(row, entry)
            quality = (status_rank[entry["status"]], source_rank)
            record = records.get(identity)
            if record is None:
                record = {
                    "identity": identity,
                    "entry": entry,
                    "quality": quality,
                    "pending_source": False,
                    "home_goals": None,
                    "away_goals": None,
                    "close_ou_line": None,
                    "close_over_odds": None,
                    "close_under_odds": None,
                }
                records[identity] = record
            elif quality > record["quality"]:
                record["entry"] = entry
                record["quality"] = quality
            if source_kind == "pending":
                record["pending_source"] = True
            else:
                home_goals = _num(row.get("home_goals"))
                away_goals = _num(row.get("away_goals"))
                if home_goals is not None and away_goals is not None \
                        and record["home_goals"] is None:
                    record["home_goals"] = int(home_goals)
                    record["away_goals"] = int(away_goals)
                for field in ("close_ou_line", "close_over_odds", "close_under_odds"):
                    if record[field] is None:
                        record[field] = _num(row.get(field))
    return list(records.values())


def _is_complete(entry):
    return bool(
        entry.get("status") == "complete"
        and entry.get("late_flag") is not True
        and entry.get("snapshot_dt") is not None
        and entry.get("kickoff_dt") is not None
        and entry["snapshot_dt"] < entry["kickoff_dt"]
        and entry.get("side") is not None
        and entry.get("line") is not None
        and entry.get("odds") is not None
        and entry.get("confidence_shadow") is not None
        and entry.get("ev_shadow") is not None
        and entry.get("ev_shadow_exact") is True
        and entry.get("p_market_fractional") is not None
        and entry.get("conf_segment") is not None
        and entry.get("segment_snapshot_source") == "save"
        and entry.get("fair_a_status") == "complete"
        and entry.get("fair_b_status") == "complete"
        and entry.get("uses_legacy_confidence") is not True)


def _eligible(entry):
    return bool(
        _is_complete(entry)
        and entry["confidence_shadow"] >= OU_PARLAY_MIN_CONFIDENCE
        and entry["ev_shadow"] > OU_PARLAY_MIN_EV
        and OU_PARLAY_MIN_ODDS <= entry["odds"] <= OU_PARLAY_MAX_ODDS
        and OU_PARLAY_MIN_LINE <= entry["line"] <= OU_PARLAY_MAX_LINE)


def _league_key(entry):
    # Alias lama dan kanonis liga yang sama: jangan dua leg satu liga.
    try:
        from services.league_alias import league_group_key
        return league_group_key(entry.get("league_code"),
                                entry.get("league_name"))
    except Exception:
        return (entry.get("league_code") or entry.get("league_name")
                or "").strip().lower()


def _team_keys(entry):
    return {
        (entry.get("home_team") or "").strip().lower(),
        (entry.get("away_team") or "").strip().lower(),
    } - {""}


def _form_parlays(records):
    """Freeze tiap jam UTC; leg terpilih tidak dipakai ulang."""
    eligible_records = [r for r in records if _eligible(r["entry"])]
    if not eligible_records:
        return [], eligible_records
    first_snapshot = min(r["entry"]["snapshot_dt"] for r in eligible_records)
    freeze = first_snapshot.replace(minute=0, second=0, microsecond=0)
    if freeze <= first_snapshot:
        freeze += timedelta(hours=1)
    last_freeze = max(
        r["entry"]["kickoff_dt"] - timedelta(minutes=OU_PARLAY_FREEZE_MIN_MINUTES)
        for r in eligible_records)
    used = set()
    parlays = []
    while freeze <= last_freeze:
        pool = []
        for record in eligible_records:
            entry = record["entry"]
            if record["identity"] in used:
                continue
            minutes_to_kickoff = (
                entry["kickoff_dt"] - freeze).total_seconds() / 60.0
            if entry["snapshot_dt"] < freeze and \
                    OU_PARLAY_FREEZE_MIN_MINUTES < minutes_to_kickoff \
                    <= OU_PARLAY_FREEZE_MAX_MINUTES:
                pool.append(record)
        pool.sort(key=lambda r: (
            -r["entry"]["ev_shadow"],
            -r["entry"]["confidence_shadow"],
            r["entry"]["kickoff_dt"],
            r["entry"].get("match_uid") or r["entry"]["match"],
        ))
        selected = []
        leagues = set()
        teams = set()
        for record in pool:
            entry = record["entry"]
            league = _league_key(entry)
            entry_teams = _team_keys(entry)
            if league and league in leagues:
                continue
            if entry_teams & teams:
                continue
            selected.append(record)
            if league:
                leagues.add(league)
            teams.update(entry_teams)
            if len(selected) == OU_PARLAY_MAX_SIZE:
                break
        if len(selected) >= OU_PARLAY_MIN_SIZE:
            for size in OU_PARLAY_SIZES:
                if len(selected) >= size:
                    parlays.append({
                        "size": size,
                        "freeze_at": freeze.isoformat(),
                        "freeze_dt": freeze,
                        "records": selected[:size],
                    })
            for record in selected:
                used.add(record["identity"])
        freeze += timedelta(hours=1)
    return parlays, eligible_records


def _clv(record, entry):
    close_line = _num(record.get("close_ou_line"))
    if close_line is None or entry.get("line") is None \
            or abs(close_line - entry["line"]) > 1e-9:
        return None
    close_odds = _odds(record.get(
        "close_over_odds" if entry["side"] == "OVER" else "close_under_odds"))
    if close_odds is None or entry.get("odds") is None:
        return None
    return entry["odds"] / close_odds - 1.0


def _public_leg(record, parlay):
    entry = record["entry"]
    leg = {
        key: entry.get(key) for key in (
            "match_uid", "match", "home_team", "away_team", "league_name",
            "league_code", "kickoff_utc", "snapshot_at", "side", "line",
            "odds", "confidence_shadow", "ev_shadow", "ev_shadow_exact",
            "p_market_fractional", "conf_segment", "segment_n",
            "fair_a_status", "fair_a_expected", "fair_a_odds",
            "fair_a_same_direction", "fair_b_status", "fair_b_expected",
            "fair_b_odds", "fair_b_same_direction", "production_active")
    }
    leg.update({
        "freeze_at": parlay["freeze_at"],
        "parlay_size": parlay["size"],
        "home_goals": record.get("home_goals"),
        "away_goals": record.get("away_goals"),
        "clv": _clv(record, entry),
        "result": None,
        "multiplier": None,
        "outcome_fraction": None,
        "single_profit": None,
    })
    if record.get("home_goals") is not None and record.get("away_goals") is not None:
        multiplier, label, outcome = settle_ou_parlay_leg(
            record["home_goals"], record["away_goals"],
            entry["side"], entry["line"], entry["odds"])
        leg.update({
            "result": label,
            "multiplier": multiplier,
            "outcome_fraction": outcome,
            "single_profit": (
                OU_PARLAY_STAKE * (multiplier - 1.0)
                if multiplier is not None else None),
        })
    return leg


def _public_parlay(parlay):
    legs = [_public_leg(record, parlay) for record in parlay["records"]]
    settled = all(leg["result"] is not None for leg in legs)
    return_multiplier = None
    profit = None
    if settled:
        return_multiplier = 1.0
        for leg in legs:
            return_multiplier *= leg["multiplier"]
        profit = OU_PARLAY_STAKE * (return_multiplier - 1.0)
    odds_product = 1.0
    shadow_product = 1.0
    for leg in legs:
        odds_product *= leg["odds"]
        shadow_product *= leg["confidence_shadow"]
    return {
        "size": parlay["size"],
        "freeze_at": parlay["freeze_at"],
        "freeze_dt": parlay["freeze_dt"],
        "status": "settled" if settled else "pending",
        "legs": legs,
        "leg_labels": [
            f"{leg['match']} {leg['side']} {leg['line']:g} @{leg['odds']:.2f}"
            for leg in legs],
        "odds_product": odds_product,
        "shadow_product": shadow_product,
        "return_multiplier": return_multiplier,
        "stake": OU_PARLAY_STAKE,
        "profit": profit,
        "hit": bool(profit is not None and profit > 0),
        "push": bool(profit is not None and abs(profit) <= 1e-9),
    }


def _group_stats(parlays):
    parlays = sorted(parlays, key=lambda p: (p["freeze_dt"], p["size"]))
    pending = [p for p in parlays if p["status"] == "pending"]
    settled = [p for p in parlays if p["status"] == "settled"]
    n = len(settled)
    profit = sum(p["profit"] for p in settled)
    cumulative = peak = max_drawdown = 0.0
    max_win_streak = max_lose_streak = 0
    current_win = current_lose = 0
    current_streak_type = None
    current_streak = 0
    for parlay in settled:
        cumulative += parlay["profit"]
        peak = max(peak, cumulative)
        max_drawdown = min(max_drawdown, cumulative - peak)
        if parlay["profit"] > 0:
            current_win += 1
            current_lose = 0
            current_streak_type, current_streak = "WIN", current_win
        elif parlay["profit"] < 0:
            current_lose += 1
            current_win = 0
            current_streak_type, current_streak = "LOSE", current_lose
        else:
            current_win = current_lose = 0
            current_streak_type, current_streak = "PUSH", 1
        max_win_streak = max(max_win_streak, current_win)
        max_lose_streak = max(max_lose_streak, current_lose)

    settled_legs = [leg for p in settled for leg in p["legs"]]
    shadow_pairs = [
        (leg["confidence_shadow"], leg["outcome_fraction"])
        for leg in settled_legs if leg["outcome_fraction"] is not None]
    market_pairs = [
        (leg["p_market_fractional"], leg["outcome_fraction"])
        for leg in settled_legs
        if leg["p_market_fractional"] is not None
        and leg["outcome_fraction"] is not None]
    clvs = [leg["clv"] for leg in settled_legs if leg["clv"] is not None]
    single_profit = sum(leg["single_profit"] for leg in settled_legs)
    return {
        "pending_n": len(pending),
        "settled_n": n,
        "total_n": len(parlays),
        "hit_n": sum(1 for p in settled if p["hit"]),
        "push_n": sum(1 for p in settled if p["push"]),
        "hit_rate": (sum(1 for p in settled if p["hit"]) / n if n else None),
        "stake_per_parlay": OU_PARLAY_STAKE,
        "modal": OU_PARLAY_STAKE * n,
        "profit": float(profit),
        "roi": float(profit / (OU_PARLAY_STAKE * n)) if n else None,
        "max_drawdown": float(max_drawdown),
        "current_drawdown": float(cumulative - peak if settled else 0.0),
        "max_win_streak": max_win_streak,
        "max_lose_streak": max_lose_streak,
        "current_streak_type": current_streak_type,
        "current_streak": current_streak,
        "leg_settled_n": len(settled_legs),
        "brier_shadow": (
            float(sum((p - y) ** 2 for p, y in shadow_pairs) / len(shadow_pairs))
            if shadow_pairs else None),
        "brier_market": (
            float(sum((p - y) ** 2 for p, y in market_pairs) / len(market_pairs))
            if market_pairs else None),
        "clv_n": len(clvs),
        "clv_mean": float(sum(clvs) / len(clvs)) if clvs else None,
        "clv_positive": (
            float(sum(1 for value in clvs if value > 0) / len(clvs))
            if clvs else None),
        "single_leg_profit": float(single_profit),
        "single_leg_roi": (
            float(single_profit / (OU_PARLAY_STAKE * len(settled_legs)))
            if settled_legs else None),
        "pending_parlays": pending,
        "settled_parlays": settled,
        "parlays": parlays,
        "legs": [leg for p in parlays for leg in p["legs"]],
    }


def evaluate_ou_parlay_shadow(history_df, pending_df=None, dataset_df=None):
    """Evaluator prospektif freeze tiap jam dari snapshot exact.

    Parlay hanya 3, 4, dan 5 leg nested terpisah (minimal 3 match;
    tidak ada parlay 2 leg). Snapshot lama tanpa versi, incomplete,
    dan after_kickoff/late dikeluarkan. FT dan closing hanya diambil dari history/dataset;
    pembentukan parlay tidak membaca FT. Parlay Pending hanya dihitung
    dan didaftar; profit/ROI/Brier/CLV hanya dari parlay settle.
    """
    records = _collect_records(history_df, pending_df, dataset_df)
    status_counts = {status: 0 for status in _STATUSES}
    for record in records:
        status_counts[record["entry"]["status"]] += 1
    complete_records = [r for r in records if _is_complete(r["entry"])]
    raw_parlays, eligible_records = _form_parlays(records)
    public = [_public_parlay(parlay) for parlay in raw_parlays]
    groups = {
        size: _group_stats([p for p in public if p["size"] == size])
        for size in OU_PARLAY_SIZES
    }
    return {
        "version": OU_PARLAY_VERSION,
        "stake_per_parlay": OU_PARLAY_STAKE,
        "total_snapshot_n": len(records),
        "complete_snapshot_n": len(complete_records),
        "eligible_snapshot_n": len(eligible_records),
        "incomplete_n": status_counts["incomplete"],
        "after_kickoff_n": status_counts["after_kickoff"],
        "excluded_n": len(records) - len(complete_records),
        "pending_n": sum(g["pending_n"] for g in groups.values()),
        "settled_n": sum(g["settled_n"] for g in groups.values()),
        "total_n": sum(g["total_n"] for g in groups.values()),
        "groups": groups,
        "sizes": OU_PARLAY_SIZES,
        "parlay_3": groups[3],
        "parlay_4": groups[4],
        "parlay_5": groups[5],
    }
