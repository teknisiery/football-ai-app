"""Forward test threshold EV OU (dibekukan 2026-12-13).

Uji prospektif paralel untuk sisi OU terpilih model produksi:
threshold EV mentah dan EV shadow masing-masing ``>0%``, ``>2%``,
``>5%``, ``>8%``, dan ``>10%``. Definisi ini dibekukan sebelum data
prospektif terkumpul; hasil historis tidak dipakai memilih satu
threshold pemenang di muka.

Snapshot hanya dicatat saat Save Pending. Keputusan, stake, dan
threshold OU produksi tidak dibaca sebagai perintah dan tidak diubah:
rekomendasi/stake produksi hanya disimpan sebagai konteks audit.
Evaluator memakai stake flat hipotetis Rp100.000 untuk setiap
threshold yang lolos, termasuk match produksi NO BET, dengan
settlement exact garis kuarter (half win/push/half lose).

Probabilitas shadow adalah confidence shadow OU yang sudah ada
(blend pasar/model yang menyusut menuju 50%). Probabilitas itu adalah
probabilitas fraksional ``P(menang) + 0,5 * P(push)``. Karena itu EV
shadow hanya exact bila kategori menang/push/kalah shadow tersedia
atau garis setengah tidak mempunyai push; pada garis utuh/kuarter
tanpa kategori shadow, EV dihitung dari probabilitas fraksional dan
ditandai ``approx`` secara eksplisit.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Optional

OU_EV_FORWARD_VERSION = "ou-ev-threshold-forward-v1"
OU_EV_FORWARD_THRESHOLDS = (0.0, 0.02, 0.05, 0.08, 0.10)
OU_EV_FORWARD_STAKE = 100000.0

_THRESHOLD_LABELS = tuple(
    f"gt_{int(threshold * 100)}" for threshold in OU_EV_FORWARD_THRESHOLDS)

OU_EV_FORWARD_COLUMNS = [
    "ou_ev_fwd_version", "ou_ev_fwd_snapshot_at", "ou_ev_fwd_kickoff_utc",
    "ou_ev_fwd_status", "ou_ev_fwd_status_reason",
    "ou_ev_fwd_thresholds_json",
    "ou_ev_fwd_side", "ou_ev_fwd_line", "ou_ev_fwd_odds",
    "ou_ev_fwd_over_odds", "ou_ev_fwd_under_odds",
    "ou_ev_fwd_ev_raw",
    "ou_ev_fwd_p_model", "ou_ev_fwd_p_model_source",
    "ou_ev_fwd_p_market", "ou_ev_fwd_p_market_source",
    "ou_ev_fwd_p_shadow", "ou_ev_fwd_p_shadow_source",
    "ou_ev_fwd_ev_shadow", "ou_ev_fwd_ev_shadow_exact",
    "ou_ev_fwd_ev_shadow_method",
    "ou_ev_fwd_p_shadow_cover", "ou_ev_fwd_p_shadow_push",
    "ou_ev_fwd_p_shadow_lose",
    "ou_ev_fwd_production_recommendation",
    "ou_ev_fwd_production_stake", "ou_ev_fwd_production_active",
] + [
    f"ou_ev_fwd_{kind}_pass_{label}"
    for kind in ("raw", "shadow") for label in _THRESHOLD_LABELS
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
    if out is None or out < 0.0 or out > 1.0:
        return None
    return out


def _odds(value) -> Optional[float]:
    out = _num(value)
    return out if out is not None and out > 1.0 else None


def _text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "nat"):
        return None
    return text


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


def _parse_time(value, naive_timezone=timezone(timedelta(hours=7))):
    """Parse timestamp; kickoff aplikasi tanpa offset adalah WIB."""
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


def _summary_side(summary) -> Optional[str]:
    for key in ("ou_model_direction", "ou_pred"):
        side = _side(summary.get(key))
        if side:
            return side
    recommendation = str(summary.get("recommendation") or "").upper()
    if "OVER" in recommendation:
        return "OVER"
    if "UNDER" in recommendation:
        return "UNDER"
    return None


def _cc_ou(summary, side) -> dict:
    cc = summary.get("confidence_calibration_shadow")
    if not isinstance(cc, dict) or cc.get("error"):
        return {}
    cc_side = _side(cc.get("cc_ou_side"))
    if side is not None and cc_side is not None and cc_side != side:
        return {}
    return cc


def _shadow_ev(side, line, odds, p_shadow, cc):
    """EV shadow exact bila kategori tersedia; selain itu approx."""
    if odds is None or p_shadow is None:
        return None, None, None, (None, None, None)

    cover = _prob(cc.get("cc_ou_p_shadow_cover"))
    push = _prob(cc.get("cc_ou_p_shadow_push"))
    lose = _prob(cc.get("cc_ou_p_shadow_lose"))
    if None not in (cover, push, lose):
        total = cover + push + lose
        fractional = cover + 0.5 * push
        if abs(total - 1.0) <= 1e-6 and abs(fractional - p_shadow) <= 1e-6:
            return (
                cover * (odds - 1.0) - lose,
                True,
                "exact_shadow_categories",
                (cover, push, lose),
            )

    fractional_ev = p_shadow * (odds - 1.0) - (1.0 - p_shadow)
    # Garis setengah tidak bisa push, jadi probabilitas fraksional
    # shadow adalah probabilitas menang itu sendiri.
    if line is not None and abs((line * 2) - round(line * 2)) <= 1e-9 \
            and abs(round(line * 2) % 2) == 1:
        return (
            fractional_ev,
            True,
            "exact_no_push_fractional_probability",
            (p_shadow, 0.0, 1.0 - p_shadow),
        )
    return (
        fractional_ev,
        False,
        "approx_fractional_probability",
        (None, None, None),
    )


def compute_ou_ev_threshold_forward(summary, kickoff_time=None,
                                    now=None) -> dict:
    """Snapshot forward test dari summary OU yang sudah final.

    Fungsi ini murni membaca summary. ``kickoff_time`` tanpa offset
    ditafsirkan WIB, sesuai konvensi aplikasi. Snapshot sesudah atau
    tepat pada kickoff ditandai ``after_kickoff`` dan tidak masuk
    evaluator; data inti yang hilang ditandai ``incomplete`` tanpa
    nilai karangan.
    """
    summary = summary or {}
    now_utc = _parse_time(now, naive_timezone=timezone.utc) \
        if now is not None else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_raw = kickoff_time
    if kickoff_raw is None:
        kickoff_raw = summary.get("kickoff_time")
    kickoff_utc = _parse_time(kickoff_raw)

    side = _summary_side(summary)
    line = _num(summary.get("ou_model_line"))
    if line is None:
        line = _num(summary.get("ou_line"))
    if line is not None and line <= 0:
        line = None
    over_odds = _odds(summary.get("ou_over_odds"))
    if over_odds is None:
        over_odds = _odds(summary.get("over_odds"))
    under_odds = _odds(summary.get("ou_under_odds"))
    if under_odds is None:
        under_odds = _odds(summary.get("under_odds"))
    odds = over_odds if side == "OVER" else (
        under_odds if side == "UNDER" else None)
    if odds is None:
        odds = _odds(summary.get("ou_selected_odds"))

    ev_raw = _num(summary.get("ou_selected_ev"))
    if ev_raw is None and side == "OVER":
        ev_raw = _num(summary.get("ou_ev_over"))
        if ev_raw is None:
            ev_raw = _num(summary.get("ev_over"))
    elif ev_raw is None and side == "UNDER":
        ev_raw = _num(summary.get("ou_ev_under"))
        if ev_raw is None:
            ev_raw = _num(summary.get("ev_under"))

    cc = _cc_ou(summary, side)
    p_model = _prob(cc.get("cc_ou_p_model_raw"))
    p_model_source = "confidence_shadow_model_raw" if p_model is not None \
        else None
    if p_model is None:
        p_model = _prob(summary.get("ou_prob_selected"))
        p_model_source = "ou_prob_selected" if p_model is not None else None
    if p_model is None and side == "OVER":
        p_model = _prob(summary.get("ou_prob_over"))
        p_model_source = "ou_prob_over" if p_model is not None else None
    elif p_model is None and side == "UNDER":
        p_model = _prob(summary.get("ou_prob_under"))
        p_model_source = "ou_prob_under" if p_model is not None else None

    p_market = _prob(cc.get("cc_ou_p_market_devig"))
    p_market_source = "confidence_shadow_market_devig" \
        if p_market is not None else None
    if p_market is None and over_odds is not None and under_odds is not None \
            and side is not None:
        inverse_over = 1.0 / over_odds
        inverse_under = 1.0 / under_odds
        p_market = (
            inverse_over if side == "OVER" else inverse_under
        ) / (inverse_over + inverse_under)
        p_market_source = "binary_devig_approx"

    p_shadow = _prob(cc.get("cc_ou_confidence_shadow"))
    p_shadow_source = None
    if p_shadow is not None:
        base_source = _text(cc.get("cc_ou_base_source"))
        p_shadow_source = (
            f"confidence_calibration_shadow:{base_source}"
            if base_source else "confidence_calibration_shadow")
    ev_shadow, ev_shadow_exact, ev_shadow_method, shadow_categories = \
        _shadow_ev(side, line, odds, p_shadow, cc)

    missing = []
    if side is None:
        missing.append("side")
    if line is None:
        missing.append("line")
    if odds is None:
        missing.append("odds")
    if ev_raw is None:
        missing.append("ev_raw")
    if p_model is None:
        missing.append("p_model")
    if kickoff_utc is None:
        missing.append("kickoff")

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

    production_stake = _num(summary.get("stake"))
    production_recommendation = _text(summary.get("recommendation"))
    out = {column: None for column in OU_EV_FORWARD_COLUMNS}
    out.update({
        "ou_ev_fwd_version": OU_EV_FORWARD_VERSION,
        "ou_ev_fwd_snapshot_at": now_utc.isoformat(),
        "ou_ev_fwd_kickoff_utc": (
            kickoff_utc.isoformat() if kickoff_utc else None),
        "ou_ev_fwd_status": status,
        "ou_ev_fwd_status_reason": reason,
        "ou_ev_fwd_thresholds_json": json.dumps(
            list(OU_EV_FORWARD_THRESHOLDS)),
        "ou_ev_fwd_side": side,
        "ou_ev_fwd_line": line,
        "ou_ev_fwd_odds": odds,
        "ou_ev_fwd_over_odds": over_odds,
        "ou_ev_fwd_under_odds": under_odds,
        "ou_ev_fwd_ev_raw": ev_raw,
        "ou_ev_fwd_p_model": p_model,
        "ou_ev_fwd_p_model_source": p_model_source,
        "ou_ev_fwd_p_market": p_market,
        "ou_ev_fwd_p_market_source": p_market_source,
        "ou_ev_fwd_p_shadow": p_shadow,
        "ou_ev_fwd_p_shadow_source": p_shadow_source,
        "ou_ev_fwd_ev_shadow": ev_shadow,
        "ou_ev_fwd_ev_shadow_exact": ev_shadow_exact,
        "ou_ev_fwd_ev_shadow_method": ev_shadow_method,
        "ou_ev_fwd_p_shadow_cover": shadow_categories[0],
        "ou_ev_fwd_p_shadow_push": shadow_categories[1],
        "ou_ev_fwd_p_shadow_lose": shadow_categories[2],
        "ou_ev_fwd_production_recommendation": production_recommendation,
        "ou_ev_fwd_production_stake": production_stake,
        "ou_ev_fwd_production_active": bool(
            production_stake is not None and production_stake > 0
            and str(production_recommendation or "").upper() != "NO BET"),
    })
    for kind, ev in (("raw", ev_raw), ("shadow", ev_shadow)):
        for threshold, label in zip(
                OU_EV_FORWARD_THRESHOLDS, _THRESHOLD_LABELS):
            out[f"ou_ev_fwd_{kind}_pass_{label}"] = (
                bool(ev > threshold) if ev is not None else None)
    return out


def settle_ou_ev_forward(home_goals, away_goals, side, line, odds,
                         stake=OU_EV_FORWARD_STAKE):
    """Settlement exact OU satu snapshot.

    Mengembalikan ``(profit, label, outcome_fraction)``. Garis kuarter
    di-split menjadi dua sub-garis setengah stake; outcome fraksional
    full win 1, half win 0,75, push 0,5, half lose 0,25, full lose 0.
    """
    side = _side(side)
    line = _num(line)
    odds = _odds(odds)
    stake = _num(stake)
    home = _num(home_goals)
    away = _num(away_goals)
    if (side is None or line is None or odds is None or stake is None
            or stake <= 0 or home is None or away is None):
        return None, None, None
    total = int(home) + int(away)
    quarters = round(line * 4)
    if quarters % 2 == 1:
        sub_lines = [(line - 0.25, 0.5), (line + 0.25, 0.5)]
    else:
        sub_lines = [(line, 1.0)]
    profit = 0.0
    outcome = 0.0
    results = []
    for sub_line, weight in sub_lines:
        margin = total - sub_line if side == "OVER" else sub_line - total
        if margin > 0:
            result = "WIN"
            profit += stake * weight * (odds - 1.0)
            outcome += weight
        elif margin == 0:
            result = "PUSH"
            outcome += 0.5 * weight
        else:
            result = "LOSE"
            profit -= stake * weight
        results.append(result)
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
    return float(profit), label, float(outcome)


def _identity(row, entry) -> tuple:
    uid = _text(row.get("match_uid"))
    if uid:
        return ("uid", uid)
    home = _text(row.get("home_team"))
    away = _text(row.get("away_team"))
    kickoff = _text(row.get("kickoff_time")) or entry.get("kickoff_utc")
    if home and away:
        return ("match", home.lower(), away.lower(), kickoff or "")
    return (
        "snapshot", entry.get("snapshot_at") or "", entry.get("side"),
        entry.get("line"), entry.get("ev_raw"))


def _entry(row) -> Optional[dict]:
    if _text(row.get("ou_ev_fwd_version")) != OU_EV_FORWARD_VERSION:
        return None
    status = _text(row.get("ou_ev_fwd_status"))
    if status not in _STATUSES:
        status = "incomplete"
    home = _text(row.get("home_team"))
    away = _text(row.get("away_team"))
    return {
        "match": f"{home} vs {away}" if home and away else (
            _text(row.get("match_uid")) or "Match tanpa nama"),
        "home_team": home,
        "away_team": away,
        "league_name": _text(row.get("league_name")),
        "kickoff_time": _text(row.get("kickoff_time")),
        "kickoff_utc": _text(row.get("ou_ev_fwd_kickoff_utc")),
        "snapshot_at": _text(row.get("ou_ev_fwd_snapshot_at")),
        "status": status,
        "status_reason": _text(row.get("ou_ev_fwd_status_reason")),
        "side": _side(row.get("ou_ev_fwd_side")),
        "line": _num(row.get("ou_ev_fwd_line")),
        "odds": _odds(row.get("ou_ev_fwd_odds")),
        "ev_raw": _num(row.get("ou_ev_fwd_ev_raw")),
        "p_model": _prob(row.get("ou_ev_fwd_p_model")),
        "p_market": _prob(row.get("ou_ev_fwd_p_market")),
        "p_shadow": _prob(row.get("ou_ev_fwd_p_shadow")),
        "ev_shadow": _num(row.get("ou_ev_fwd_ev_shadow")),
        "ev_shadow_exact": _bool(row.get("ou_ev_fwd_ev_shadow_exact")),
        "ev_shadow_method": _text(row.get("ou_ev_fwd_ev_shadow_method")),
        "production_recommendation": _text(
            row.get("ou_ev_fwd_production_recommendation")),
        "production_stake": _num(row.get("ou_ev_fwd_production_stake")),
        "production_active": _bool(
            row.get("ou_ev_fwd_production_active")),
    }


def _iter_rows(df):
    if df is None or getattr(df, "empty", True):
        return
    if "ou_ev_fwd_version" not in getattr(df, "columns", []):
        return
    for _, row in df.iterrows():
        yield row


def _is_complete_entry(entry) -> bool:
    return bool(
        entry.get("status") == "complete"
        and entry.get("side") is not None
        and entry.get("line") is not None
        and entry.get("odds") is not None
        and entry.get("ev_raw") is not None
        and entry.get("p_model") is not None)


def _collect_records(history_df, pending_df, dataset_df):
    """Dedupe snapshot; FT/closing hanya dari history/dataset."""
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
                for field in ("close_ou_line", "close_over_odds",
                              "close_under_odds"):
                    if record[field] is None:
                        record[field] = _num(row.get(field))
    return list(records.values())


def _sort_key(entry):
    kickoff = _parse_time(entry.get("kickoff_utc"), timezone.utc) \
        or _parse_time(entry.get("kickoff_time"))
    return (
        kickoff.timestamp() if kickoff else float("inf"),
        entry.get("snapshot_at") or "",
        entry.get("match") or "",
    )


def _clv(record, entry):
    close_line = _num(record.get("close_ou_line"))
    if close_line is None or entry.get("line") is None \
            or abs(close_line - entry["line"]) > 1e-9:
        return None
    close_odds = _odds(record.get(
        "close_over_odds" if entry["side"] == "OVER"
        else "close_under_odds"))
    if close_odds is None or entry.get("odds") is None:
        return None
    return entry["odds"] / close_odds - 1.0


def _probability_metrics(entries, field):
    pairs = [
        (entry[field], entry["outcome_fraction"])
        for entry in entries if entry.get(field) is not None]
    if not pairs:
        return {"n": 0, "brier": None, "log_loss": None,
                "mean_probability": None}
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    log_loss = -sum(
        y * math.log(min(max(p, 1e-9), 1 - 1e-9))
        + (1 - y) * math.log(min(max(1 - p, 1e-9), 1 - 1e-9))
        for p, y in pairs) / len(pairs)
    return {
        "n": len(pairs),
        "brier": float(brier),
        "log_loss": float(log_loss),
        "mean_probability": float(sum(p for p, _ in pairs) / len(pairs)),
    }


def _group_stats(threshold, pending_entries, settled_entries) -> dict:
    settled = sorted(settled_entries, key=_sort_key)
    pending = sorted(pending_entries, key=_sort_key)
    n = len(settled)
    profit = sum(entry["profit"] for entry in settled)
    counts = {label: 0 for label in _LABELS}
    for entry in settled:
        counts[entry["result"]] += 1

    cumulative = 0.0
    peak = 0.0
    max_drawdown = 0.0
    max_win_streak = max_lose_streak = 0
    current_win = current_lose = 0
    current_streak_type = None
    current_streak = 0
    for entry in settled:
        cumulative += entry["profit"]
        peak = max(peak, cumulative)
        max_drawdown = min(max_drawdown, cumulative - peak)
        outcome = entry["outcome_fraction"]
        if outcome > 0.5:
            current_win += 1
            current_lose = 0
            current_streak_type = "WIN"
            current_streak = current_win
        elif outcome < 0.5:
            current_lose += 1
            current_win = 0
            current_streak_type = "LOSE"
            current_streak = current_lose
        else:
            current_win = current_lose = 0
            current_streak_type = "PUSH"
            current_streak = 1
        max_win_streak = max(max_win_streak, current_win)
        max_lose_streak = max(max_lose_streak, current_lose)
    current_drawdown = cumulative - peak if settled else 0.0

    clvs = [entry["clv"] for entry in settled if entry.get("clv") is not None]
    model_metrics = _probability_metrics(settled, "p_model")
    market_metrics = _probability_metrics(settled, "p_market")
    shadow_metrics = _probability_metrics(settled, "p_shadow")
    win_fractional_sum = sum(
        entry["outcome_fraction"] for entry in settled)
    return {
        "threshold": threshold,
        "pending_n": len(pending),
        "settled_n": n,
        "total_n": len(pending) + n,
        "full_win": counts["FULL WIN"],
        "half_win": counts["HALF WIN"],
        "push": counts["PUSH"],
        "half_lose": counts["HALF LOSE"],
        "full_lose": counts["FULL LOSE"],
        "w": counts["FULL WIN"] + 0.5 * counts["HALF WIN"],
        "p": (counts["PUSH"] + 0.5 * counts["HALF WIN"]
              + 0.5 * counts["HALF LOSE"]),
        "l": counts["FULL LOSE"] + 0.5 * counts["HALF LOSE"],
        "win_fractional_sum": float(win_fractional_sum),
        "win_fractional_rate": (
            float(win_fractional_sum / n) if n else None),
        "stake_per_bet": OU_EV_FORWARD_STAKE,
        "modal": OU_EV_FORWARD_STAKE * n,
        "profit": float(profit),
        "roi": float(profit / (OU_EV_FORWARD_STAKE * n)) if n else None,
        "brier_model_n": model_metrics["n"],
        "brier_model": model_metrics["brier"],
        "log_loss_model": model_metrics["log_loss"],
        "mean_p_model": model_metrics["mean_probability"],
        "brier_market_n": market_metrics["n"],
        "brier_market": market_metrics["brier"],
        "log_loss_market": market_metrics["log_loss"],
        "mean_p_market": market_metrics["mean_probability"],
        "brier_shadow_n": shadow_metrics["n"],
        "brier_shadow": shadow_metrics["brier"],
        "log_loss_shadow": shadow_metrics["log_loss"],
        "mean_p_shadow": shadow_metrics["mean_probability"],
        "clv_n": len(clvs),
        "clv_mean": float(sum(clvs) / len(clvs)) if clvs else None,
        "clv_positive": (
            float(sum(1 for value in clvs if value > 0) / len(clvs))
            if clvs else None),
        "max_drawdown": float(max_drawdown),
        "current_drawdown": float(current_drawdown),
        "max_win_streak": max_win_streak,
        "max_lose_streak": max_lose_streak,
        "current_streak_type": current_streak_type,
        "current_streak": current_streak,
        "pending_shadow_exact_n": sum(
            1 for entry in pending if entry.get("ev_shadow_exact") is True),
        "pending_shadow_approx_n": sum(
            1 for entry in pending if entry.get("ev_shadow_exact") is False),
        "settled_shadow_exact_n": sum(
            1 for entry in settled if entry.get("ev_shadow_exact") is True),
        "settled_shadow_approx_n": sum(
            1 for entry in settled if entry.get("ev_shadow_exact") is False),
        "pending_matches": pending,
        "settled_matches": settled,
    }


def evaluate_ou_ev_threshold_forward(history_df, pending_df=None,
                                     dataset_df=None) -> dict:
    """Evaluator prospektif per jenis EV dan threshold paralel.

    Hanya snapshot ``complete`` sebelum kickoff yang masuk kelompok
    threshold. Snapshot Pending hanya dihitung; profit, ROI,
    Brier/log-loss, CLV, drawdown, dan streak hanya dari snapshot
    settle di history/dataset_with_goal. Match yang sama di beberapa
    sumber dihitung sekali dan salinan Pending match settle tidak
    dihitung ganda. Baris lama tanpa snapshot dilewati aman.
    """
    records = _collect_records(history_df, pending_df, dataset_df)
    complete_pending = []
    complete_settled = []
    status_counts = {status: 0 for status in _STATUSES}
    unsettled_history_n = 0

    for record in records:
        entry = dict(record["entry"])
        status_counts[entry["status"]] += 1
        if not _is_complete_entry(entry):
            continue
        if record["home_goals"] is not None \
                and record["away_goals"] is not None:
            profit, label, outcome = settle_ou_ev_forward(
                record["home_goals"], record["away_goals"],
                entry["side"], entry["line"], entry["odds"])
            if label is None:
                continue
            entry.update({
                "home_goals": record["home_goals"],
                "away_goals": record["away_goals"],
                "result": label,
                "profit": profit,
                "outcome_fraction": outcome,
                "clv": _clv(record, entry),
            })
            complete_settled.append(entry)
        elif record["pending_source"]:
            entry.update({
                "result": None, "profit": None,
                "outcome_fraction": None, "clv": None,
            })
            complete_pending.append(entry)
        else:
            unsettled_history_n += 1

    result = {
        "version": OU_EV_FORWARD_VERSION,
        "thresholds": list(OU_EV_FORWARD_THRESHOLDS),
        "stake_per_bet": OU_EV_FORWARD_STAKE,
        "total_snapshot_n": len(records),
        "complete_n": status_counts["complete"],
        "incomplete_n": status_counts["incomplete"],
        "after_kickoff_n": status_counts["after_kickoff"],
        "pending_snapshot_n": len(complete_pending),
        "settled_snapshot_n": len(complete_settled),
        "unsettled_history_n": unsettled_history_n,
    }
    for kind, field in (("raw", "ev_raw"), ("shadow", "ev_shadow")):
        groups = {}
        for threshold, label in zip(
                OU_EV_FORWARD_THRESHOLDS, _THRESHOLD_LABELS):
            pending = [
                entry for entry in complete_pending
                if entry.get(field) is not None
                and entry[field] > threshold]
            settled = [
                entry for entry in complete_settled
                if entry.get(field) is not None
                and entry[field] > threshold]
            groups[label] = _group_stats(threshold, pending, settled)
        result[kind] = groups
    result["total_n"] = result["pending_snapshot_n"] \
        + result["settled_snapshot_n"]
    result["pending_n"] = result["pending_snapshot_n"]
    result["settled_n"] = result["settled_snapshot_n"]
    return result
