"""OU Line-Up Shadow v1 (dibekukan 2026-12-14, izin Ery).

Kandidat prospektif bila garis OU current snapshot naik >=0,25 dari
garis open, sisi mengikuti model OU apa adanya (stratum OVER/UNDER
dicatat terpisah, tidak dipilih retroaktif). Stake hipotetis flat
Rp100.000, settlement Asian exact. Snapshot hanya exact Save Pending
sebelum kickoff: open/current line+odds, timestamp/sumber provenance,
probabilitas model/R&D/pasar, EV, conf segmen exact bila tersedia.

Metrik utama evaluator: selisih Brier fraksional berpasangan
R&D vs pasar (R&D - pasar; positif = R&D lebih buruk,
negatif = R&D lebih baik) pada kandidat
settle. Gerbang sekunder ROI flat >0 dan CLV disesuaikan garis
(close_quality valid 1-30 menit (exact_kickoff terpisah) sebelum kickoff) >0. Minimum 200
kandidat settle lintas >=4 pekan sebelum promosi dipertimbangkan.
Produksi OU/threshold/stake tidak dibaca sebagai perintah dan tidak
diubah; rekomendasi/stake produksi hanya konteks audit.

Provenance open: timestamp eksplisit dari CSV bila ada
(ou_open_snapshot_at/open_odds_snapshot_at/odds_open_snapshot_at).
Bila tidak ada, open dicatat sebagai teramati pada odds_snapshot_at
(metode open_observed_at_odds_snapshot) — waktu pasar membuka garis
tidak dikarang. Snapshot/provenance sesudah kickoff tidak masuk
evaluator.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Optional

OU_LINE_UP_VERSION = "ou-line-up-shadow-v1-20261214"
OU_LINE_UP_RULE = "current_minus_open_gte_0.25_side_model_flat100k"
OU_LINE_UP_MIN_DELTA = 0.25
OU_LINE_UP_STAKE = 100000.0
OU_LINE_UP_MIN_SETTLED = 200
OU_LINE_UP_MIN_WEEKS = 4
_WIB = timezone(timedelta(hours=7))

OU_LINE_UP_COLUMNS = [
    "ou_line_up_version", "ou_line_up_rule",
    "ou_line_up_snapshot_at_utc", "ou_line_up_kickoff_utc",
    "ou_line_up_status", "ou_line_up_status_reason",
    "ou_line_up_candidate", "ou_line_up_decision",
    "ou_line_up_side", "ou_line_up_open_line",
    "ou_line_up_current_line", "ou_line_up_line_delta",
    "ou_line_up_open_over_odds", "ou_line_up_open_under_odds",
    "ou_line_up_current_over_odds", "ou_line_up_current_under_odds",
    "ou_line_up_open_selected_odds", "ou_line_up_selected_odds",
    "ou_line_up_p_model", "ou_line_up_p_model_source",
    "ou_line_up_p_rd", "ou_line_up_p_rd_source",
    "ou_line_up_p_market", "ou_line_up_p_market_source",
    "ou_line_up_ev_model", "ou_line_up_ev_rd_fractional",
    "ou_line_up_conf_segment",
    "ou_line_up_odds_source", "ou_line_up_odds_bookmaker",
    "ou_line_up_open_snapshot_at_utc", "ou_line_up_open_snapshot_method",
    "ou_line_up_open_record_at_raw",
    "ou_line_up_open_timezone_offset_minutes",
    "ou_line_up_open_timezone_verified", "ou_line_up_open_source",
    "ou_line_up_open_bookmaker", "ou_line_up_open_bookmaker_cid",
    "ou_line_up_open_record_id",
    "ou_line_up_current_snapshot_at_utc",
    "ou_line_up_current_snapshot_method",
    "ou_line_up_stake_hypothetical",
    "ou_line_up_production_recommendation",
    "ou_line_up_production_stake",
]
_STATUSES = ("complete", "incomplete", "after_kickoff")
_LABELS = ("FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE")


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


def _side(value) -> Optional[str]:
    side = str(value or "").strip().upper()
    return side if side in ("OVER", "UNDER") else None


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
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                        "%Y-%m-%d"):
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


def _iso_utc(parsed):
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if parsed else None


def _first(row, keys):
    for key in keys:
        if row.get(key) is not None and _text(row.get(key)) is not None:
            return row.get(key), key
    return None, None


def compute_ou_line_up_shadow(summary, row=None, kickoff_time=None,
                              now=None) -> dict:
    """Snapshot OU Line-Up dari summary final + baris CSV/Save Pending."""
    summary = summary or {}
    row = row or {}
    now_utc = _parse_time(now, naive_timezone=timezone.utc) \
        if now is not None else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_raw = kickoff_time or row.get("kickoff_time") \
        or summary.get("kickoff_time")
    kickoff_utc = _parse_time(kickoff_raw)

    side = _side(summary.get("ou_model_direction")) \
        or _side(summary.get("ou_pred"))
    if side is None:
        recommendation = str(summary.get("recommendation") or "").upper()
        side = "OVER" if "OVER" in recommendation else \
            "UNDER" if "UNDER" in recommendation else None

    def line_of(keys):
        for source in (row, summary):
            for key in keys:
                value = _num(source.get(key))
                if value is not None and value > 0:
                    return value
        return None

    def odds_of(keys):
        for source in (row, summary):
            for key in keys:
                value = _odds(source.get(key))
                if value is not None:
                    return value
        return None

    open_line = line_of(("open_ou", "ou_open_line", "open_ou_line"))
    current_line = line_of(("current_ou", "ou_current_line",
                            "current_ou_line", "ou_model_line", "ou_line"))
    open_over = odds_of(("open_over_odds", "ou_open_over_odds"))
    open_under = odds_of(("open_under_odds", "ou_open_under_odds"))
    current_over = odds_of(("current_over_odds", "ou_over_odds",
                            "over_odds"))
    current_under = odds_of(("current_under_odds", "ou_under_odds",
                             "under_odds"))
    selected_odds = current_over if side == "OVER" else \
        current_under if side == "UNDER" else None
    if selected_odds is None:
        selected_odds = _odds(summary.get("ou_selected_odds"))
    open_selected = open_over if side == "OVER" else \
        open_under if side == "UNDER" else None
    line_delta = (round(current_line - open_line, 4)
                  if None not in (open_line, current_line) else None)

    cc = summary.get("confidence_calibration_shadow")
    cc = cc if isinstance(cc, dict) and not cc.get("error") else {}
    if _side(cc.get("cc_ou_side")) not in (None, side):
        cc = {}
    p_model = _prob(cc.get("cc_ou_p_model_raw"))
    p_model_source = "confidence_shadow_model_raw" if p_model is not None \
        else None
    if p_model is None:
        p_model = _prob(summary.get("ou_prob_selected"))
        p_model_source = "ou_prob_selected" if p_model is not None else None
    p_rd = _prob(cc.get("cc_ou_confidence_shadow"))
    p_rd_source = "confidence_calibration_shadow" if p_rd is not None \
        else None
    if p_rd is None:
        p_rd = _prob(summary.get("confidence_ou_rd"))
        p_rd_source = "confidence_ou_rd" if p_rd is not None else None
    p_market = _prob(cc.get("cc_ou_p_market_devig"))
    p_market_source = "confidence_shadow_market_devig" \
        if p_market is not None else None
    if p_market is None and current_over and current_under and side:
        inv_over, inv_under = 1.0 / current_over, 1.0 / current_under
        p_market = (inv_over if side == "OVER" else inv_under) \
            / (inv_over + inv_under)
        p_market_source = "binary_devig_approx"

    ev_model = _num(summary.get("ou_selected_ev"))
    if ev_model is None and side == "OVER":
        ev_model = _num(summary.get("ou_ev_over")) \
            if _num(summary.get("ou_ev_over")) is not None \
            else _num(summary.get("ev_over"))
    elif ev_model is None and side == "UNDER":
        ev_model = _num(summary.get("ou_ev_under")) \
            if _num(summary.get("ou_ev_under")) is not None \
            else _num(summary.get("ev_under"))
    ev_rd = (p_rd * (selected_odds - 1.0) - (1.0 - p_rd)
             if p_rd is not None and selected_odds else None)
    conf_segment = _prob(row.get("ou_conf_segment"))
    if conf_segment is None:
        conf_segment = _prob(summary.get("ou_conf_segment"))

    odds_source = _text(row.get("odds_source")) \
        or _text(summary.get("odds_source"))
    odds_bookmaker = _text(row.get("odds_bookmaker")) \
        or _text(summary.get("odds_bookmaker"))
    open_source = _text(row.get("ou_open_source")) or odds_source
    open_bookmaker = _text(row.get("ou_open_bookmaker")) or odds_bookmaker
    open_cid = _text(row.get("ou_open_bookmaker_cid"))
    open_record_id = _text(row.get("ou_open_record_id"))
    open_raw_text = _text(row.get("ou_open_record_at_raw"))
    open_offset = _num(row.get("ou_open_timezone_offset_minutes"))
    open_verified = _bool(row.get("ou_open_timezone_verified"))
    current_raw, current_key = _first(row, (
        "odds_snapshot_at", "odds_snapshot_utc",
        "ou_current_snapshot_at", "current_odds_snapshot_at"))
    if current_raw is None:
        current_raw, current_key = _first(summary, (
            "odds_snapshot_at", "odds_snapshot_utc"))
    current_at = _parse_time(current_raw, naive_timezone=timezone.utc)
    open_raw, open_key = _first(row, (
        "ou_open_record_at_utc", "ou_open_record_at_raw",
        "ou_open_snapshot_at", "open_odds_snapshot_at",
        "odds_open_snapshot_at", "open_snapshot_at"))
    if open_raw is not None:
        if open_key == "ou_open_record_at_raw" and open_offset is not None:
            open_at = _parse_time(
                open_raw,
                naive_timezone=timezone(timedelta(minutes=int(open_offset))))
        elif open_key == "ou_open_record_at_raw":
            # Raw naive tanpa offset tidak dikarang jadi UTC.
            open_at = None
        else:
            open_at = _parse_time(open_raw, naive_timezone=timezone.utc)
        open_method = f"explicit:{open_key}"
    elif current_at is not None:
        open_at = current_at
        open_method = "open_observed_at_odds_snapshot"
    else:
        open_at = None
        open_method = None
    current_method = f"explicit:{current_key}" if current_key else None

    missing = []
    for name, value in (
            ("side", side), ("open_line", open_line),
            ("current_line", current_line),
            ("open_over_odds", open_over),
            ("open_under_odds", open_under),
            ("current_over_odds", current_over),
            ("current_under_odds", current_under),
            ("selected_odds", selected_odds),
            ("p_model", p_model), ("p_rd", p_rd),
            ("p_market", p_market), ("ev_model", ev_model),
            ("kickoff", kickoff_utc), ("odds_source", odds_source),
            ("open_snapshot_at", open_at),
            ("current_snapshot_at", current_at)):
        if value is None:
            missing.append(name)
    provenance_after = bool(
        kickoff_utc and ((open_at and open_at >= kickoff_utc)
                         or (current_at and current_at >= kickoff_utc)))
    if provenance_after:
        missing.append("provenance_before_kickoff")

    if kickoff_utc is not None and now_utc >= kickoff_utc:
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

    candidate = bool(status == "complete" and line_delta is not None
                     and line_delta >= OU_LINE_UP_MIN_DELTA - 1e-9)
    out = {column: None for column in OU_LINE_UP_COLUMNS}
    out.update({
        "ou_line_up_version": OU_LINE_UP_VERSION,
        "ou_line_up_rule": OU_LINE_UP_RULE,
        "ou_line_up_snapshot_at_utc": _iso_utc(now_utc),
        "ou_line_up_kickoff_utc": _iso_utc(kickoff_utc),
        "ou_line_up_status": status,
        "ou_line_up_status_reason": reason,
        "ou_line_up_candidate": candidate if status == "complete" else None,
        "ou_line_up_decision": (
            "CANDIDATE" if candidate else "NO_CANDIDATE")
        if status == "complete" else None,
        "ou_line_up_side": side,
        "ou_line_up_open_line": open_line,
        "ou_line_up_current_line": current_line,
        "ou_line_up_line_delta": line_delta,
        "ou_line_up_open_over_odds": open_over,
        "ou_line_up_open_under_odds": open_under,
        "ou_line_up_current_over_odds": current_over,
        "ou_line_up_current_under_odds": current_under,
        "ou_line_up_open_selected_odds": open_selected,
        "ou_line_up_selected_odds": selected_odds,
        "ou_line_up_p_model": p_model,
        "ou_line_up_p_model_source": p_model_source,
        "ou_line_up_p_rd": p_rd,
        "ou_line_up_p_rd_source": p_rd_source,
        "ou_line_up_p_market": p_market,
        "ou_line_up_p_market_source": p_market_source,
        "ou_line_up_ev_model": ev_model,
        "ou_line_up_ev_rd_fractional": ev_rd,
        "ou_line_up_conf_segment": conf_segment,
        "ou_line_up_odds_source": odds_source,
        "ou_line_up_odds_bookmaker": odds_bookmaker,
        "ou_line_up_open_snapshot_at_utc": _iso_utc(open_at),
        "ou_line_up_open_snapshot_method": open_method,
        "ou_line_up_open_record_at_raw": open_raw_text,
        "ou_line_up_open_timezone_offset_minutes": (
            int(open_offset) if open_offset is not None else None),
        "ou_line_up_open_timezone_verified": open_verified,
        "ou_line_up_open_source": open_source,
        "ou_line_up_open_bookmaker": open_bookmaker,
        "ou_line_up_open_bookmaker_cid": open_cid,
        "ou_line_up_open_record_id": open_record_id,
        "ou_line_up_current_snapshot_at_utc": _iso_utc(current_at),
        "ou_line_up_current_snapshot_method": current_method,
        "ou_line_up_stake_hypothetical":
            OU_LINE_UP_STAKE if candidate else 0.0,
        "ou_line_up_production_recommendation":
            _text(summary.get("recommendation")),
        "ou_line_up_production_stake": _num(summary.get("stake")),
    })
    return out


def settle_ou_line_up(home_goals, away_goals, side, line, odds,
                      stake=OU_LINE_UP_STAKE):
    """Settlement exact OU; (profit, label, outcome_fraction)."""
    side, line, odds, stake = _side(side), _num(line), _odds(odds), _num(stake)
    home, away = _num(home_goals), _num(away_goals)
    if None in (side, line, odds, stake, home, away) or stake <= 0:
        return None, None, None
    total = int(home) + int(away)
    if round(line * 4) % 2 == 1:
        sub_lines = [(line - 0.25, 0.5), (line + 0.25, 0.5)]
    else:
        sub_lines = [(line, 1.0)]
    profit = outcome = 0.0
    results = []
    for sub_line, weight in sub_lines:
        margin = total - sub_line if side == "OVER" else sub_line - total
        if margin > 0:
            results.append("WIN")
            profit += stake * weight * (odds - 1.0)
            outcome += weight
        elif margin == 0:
            results.append("PUSH")
            outcome += 0.5 * weight
        else:
            results.append("LOSE")
            profit -= stake * weight
    if all(r == "WIN" for r in results):
        label = "FULL WIN"
    elif all(r == "LOSE" for r in results):
        label = "FULL LOSE"
    elif all(r == "PUSH" for r in results):
        label = "PUSH"
    elif "WIN" in results:
        label = "HALF WIN"
    else:
        label = "HALF LOSE"
    return round(float(profit), 2), label, float(outcome)


def _close_quality(kickoff_utc, record_at):
    kickoff = _parse_time(kickoff_utc, naive_timezone=timezone.utc)
    record = _parse_time(record_at, naive_timezone=timezone.utc)
    if kickoff is None or record is None:
        return "unknown", None
    minutes = (kickoff - record).total_seconds() / 60.0
    if minutes < 0:
        return "after_kickoff", minutes
    if minutes == 0:
        return "exact_kickoff", minutes
    if minutes <= 30:
        return "valid", minutes
    if minutes <= 60:
        return "early_30_60m", minutes
    return "stale_gt_60m", minutes


def _clv_adjusted(entry, row):
    """EV vs distribusi penutupan de-vig; hanya quality valid dihitung."""
    quality, minutes = _close_quality(
        entry.get("kickoff_utc") or row.get("kickoff_time"),
        _text(row.get("close_ou_record_at_utc")) or row.get("close_ou_record_at"))
    close_over = _odds(row.get("close_over_odds"))
    close_under = _odds(row.get("close_under_odds"))
    if quality != "valid" or not close_over or not close_under \
            or not entry.get("odds"):
        return None, quality, minutes
    inv_over, inv_under = 1.0 / close_over, 1.0 / close_under
    p_close = (inv_over if entry["side"] == "OVER" else inv_under) \
        / (inv_over + inv_under)
    return (p_close * (entry["odds"] - 1.0) - (1.0 - p_close),
            quality, minutes)


def _entry(row):
    if _text(row.get("ou_line_up_version")) != OU_LINE_UP_VERSION:
        return None
    status = _text(row.get("ou_line_up_status"))
    home, away = _text(row.get("home_team")), _text(row.get("away_team"))
    return {
        "match": f"{home} vs {away}" if home and away else
        (_text(row.get("match_uid")) or "Match tanpa nama"),
        "league_name": _text(row.get("league_name")),
        "kickoff_time": _text(row.get("kickoff_time")),
        "kickoff_utc": _text(row.get("ou_line_up_kickoff_utc")),
        "snapshot_at": _text(row.get("ou_line_up_snapshot_at_utc")),
        "status": status if status in _STATUSES else "incomplete",
        "status_reason": _text(row.get("ou_line_up_status_reason")),
        "candidate": _bool(row.get("ou_line_up_candidate")),
        "side": _side(row.get("ou_line_up_side")),
        "open_line": _num(row.get("ou_line_up_open_line")),
        "line": _num(row.get("ou_line_up_current_line")),
        "line_delta": _num(row.get("ou_line_up_line_delta")),
        "odds": _odds(row.get("ou_line_up_selected_odds")),
        "p_model": _prob(row.get("ou_line_up_p_model")),
        "p_rd": _prob(row.get("ou_line_up_p_rd")),
        "p_market": _prob(row.get("ou_line_up_p_market")),
        "ev_model": _num(row.get("ou_line_up_ev_model")),
        "conf_segment": _prob(row.get("ou_line_up_conf_segment")),
        "odds_source": _text(row.get("ou_line_up_odds_source")),
        "open_snapshot_at": _text(
            row.get("ou_line_up_open_snapshot_at_utc")),
        "current_snapshot_at": _text(
            row.get("ou_line_up_current_snapshot_at_utc")),
    }


def _is_complete_candidate(entry):
    return bool(entry["status"] == "complete" and entry["candidate"]
                and entry["side"] and entry["line"] is not None
                and entry["odds"] is not None
                and entry["line_delta"] is not None
                and entry["line_delta"] >= OU_LINE_UP_MIN_DELTA - 1e-9)


def _stats(pending, settled):
    settled = sorted(settled, key=lambda e: (
        e.get("kickoff_utc") or "", e.get("match") or ""))
    counts = {label: 0 for label in _LABELS}
    for entry in settled:
        counts[entry["result"]] += 1
    n = len(settled)
    profit = sum(e["profit"] for e in settled)
    paired = [e for e in settled
              if e.get("p_rd") is not None and e.get("p_market") is not None]
    brier_rd = (sum((e["p_rd"] - e["outcome_fraction"]) ** 2
                    for e in paired) / len(paired)) if paired else None
    brier_market = (sum((e["p_market"] - e["outcome_fraction"]) ** 2
                        for e in paired) / len(paired)) if paired else None
    model_pairs = [e for e in settled if e.get("p_model") is not None]
    brier_model = (sum((e["p_model"] - e["outcome_fraction"]) ** 2
                       for e in model_pairs) / len(model_pairs)) \
        if model_pairs else None
    clvs = [e["clv_adj"] for e in settled if e.get("clv_adj") is not None]
    kickoffs = [k for k in (_parse_time(e.get("kickoff_utc"),
                                        naive_timezone=timezone.utc)
                            for e in settled) if k]
    iso_weeks = {(k.isocalendar()[0], k.isocalendar()[1]) for k in kickoffs}
    span_days = ((max(kickoffs) - min(kickoffs)).days
                 if len(kickoffs) >= 2 else 0)
    return {
        "pending_n": len(pending), "settled_n": n,
        "full_win": counts["FULL WIN"], "half_win": counts["HALF WIN"],
        "push": counts["PUSH"], "half_lose": counts["HALF LOSE"],
        "full_lose": counts["FULL LOSE"],
        "w": counts["FULL WIN"] + 0.5 * counts["HALF WIN"],
        "p": counts["PUSH"] + 0.5 * counts["HALF WIN"]
        + 0.5 * counts["HALF LOSE"],
        "l": counts["FULL LOSE"] + 0.5 * counts["HALF LOSE"],
        "win_fractional_rate": (
            sum(e["outcome_fraction"] for e in settled) / n if n else None),
        "stake_per_bet": OU_LINE_UP_STAKE,
        "modal": OU_LINE_UP_STAKE * n, "profit": float(profit),
        "roi": float(profit / (OU_LINE_UP_STAKE * n)) if n else None,
        "brier_n": len(paired), "brier_rd": brier_rd,
        "brier_market": brier_market,
        "brier_diff_rd_minus_market": (
            brier_rd - brier_market
            if None not in (brier_market, brier_rd) else None),
        "brier_model_n": len(model_pairs), "brier_model": brier_model,
        "clv_adj_n": len(clvs),
        "clv_adj_mean": float(sum(clvs) / len(clvs)) if clvs else None,
        "clv_adj_positive": (
            float(sum(1 for v in clvs if v > 0) / len(clvs))
            if clvs else None),
        "distinct_iso_weeks": len(iso_weeks), "span_days": span_days,
        "pending_matches": pending, "settled_matches": settled,
    }


def evaluate_ou_line_up_shadow(history_df, pending_df=None,
                               dataset_df=None) -> dict:
    """Evaluator kandidat complete sebelum kickoff saja.

    Dedupe per match_uid (history settle menang atas Pending).
    Snapshot incomplete/after_kickoff dan non-kandidat hanya dihitung,
    tidak masuk profit/Brier/CLV.
    """
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "ou_line_up_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            entry = _entry(row)
            if entry is None:
                continue
            uid = _text(row.get("match_uid")) or (
                f"{entry['match']}|{entry.get('kickoff_utc')}")
            record = records.get(uid, {"entry": entry, "row": row,
                                       "pending_source": False})
            record["entry"], record["row"] = entry, row
            if kind == "pending":
                record["pending_source"] = True
            records[uid] = record

    status_counts = {status: 0 for status in _STATUSES}
    noncandidate_n = 0
    pending, settled = [], []
    for record in records.values():
        entry = dict(record["entry"])
        row = record["row"]
        status_counts[entry["status"]] += 1
        if entry["status"] == "complete" and not entry["candidate"]:
            noncandidate_n += 1
        if not _is_complete_candidate(entry):
            continue
        home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
        if home is not None and away is not None:
            profit, label, outcome = settle_ou_line_up(
                home, away, entry["side"], entry["line"], entry["odds"])
            if label is None:
                continue
            clv, quality, minutes = _clv_adjusted(entry, row)
            entry.update({
                "home_goals": int(home), "away_goals": int(away),
                "result": label, "profit": profit,
                "outcome_fraction": outcome, "clv_adj": clv,
                "close_quality": quality,
                "close_minutes_before_kickoff": minutes,
            })
            settled.append(entry)
        elif record["pending_source"]:
            entry.update({"result": None, "profit": None,
                          "outcome_fraction": None, "clv_adj": None})
            pending.append(entry)

    result = _stats(pending, settled)
    result.update({
        "version": OU_LINE_UP_VERSION, "rule": OU_LINE_UP_RULE,
        "total_snapshot_n": len(records),
        "complete_n": status_counts["complete"],
        "incomplete_n": status_counts["incomplete"],
        "after_kickoff_n": status_counts["after_kickoff"],
        "noncandidate_n": noncandidate_n,
        "candidate_pending_n": len(pending),
        "candidate_settled_n": len(settled),
        "min_settled": OU_LINE_UP_MIN_SETTLED,
        "min_weeks": OU_LINE_UP_MIN_WEEKS,
        "sample_gate_met": bool(
            len(settled) >= OU_LINE_UP_MIN_SETTLED
            and result["distinct_iso_weeks"] >= OU_LINE_UP_MIN_WEEKS),
        "by_side": {
            side: _stats(
                [e for e in pending if e["side"] == side],
                [e for e in settled if e["side"] == side])
            for side in ("OVER", "UNDER")},
    })
    return result
