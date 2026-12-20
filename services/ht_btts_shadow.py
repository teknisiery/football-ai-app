"""Shadow OU HT + BTTS dari harga sharp OddsPapi.

Keputusan Ery 2026-12-20: BTTS dan OU HT diambil untuk tambahan
prediksi ke depan. Integrasi ini hanya pencatatan prospektif Paper
Rp0; keputusan utama OU/AH, stake, threshold, dan gate upload tidak
berubah. Harga sharp masuk lewat kolom op_* yang di-join kolektor
OddsPapi ke baris upload sebelum Save Pending. Tanpa kolom op_*
snapshot berstatus incomplete dan tidak menahan upload.

OU HT dinilai sebagai baseline probabilitas fair sharp (garis utama
dan Over 0,5 bila ada) melawan gol babak pertama. BTTS menilai
probabilitas model aplikasi melawan probabilitas fair sharp; sisi
shadow hanya dicatat bila EV model > 2%, stake hipotetis flat
Rp100.000, stake nyata Rp0. Metrik utama selisih Brier berpasangan
model-pasar untuk BTTS dan Brier fair sharp untuk OU HT; ROI flat
hipotetis sekunder. Target 1300 complete prospektif settle per pasar
sebelum promosi dipertimbangkan.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

TARGET_N = 1300
_WIB = timezone(timedelta(hours=7))
HT_BTTS_VERSION = "ht-btts-shadow-v1-20261220"
HT_BTTS_RULE = "oddspapi_sharp_ou_ht_fair_btts_model_vs_fair_ev2"

HT_BTTS_COLUMNS = [
    "htbtts_version", "htbtts_rule", "htbtts_snapshot_at_utc",
    "htbtts_kickoff_utc", "htbtts_status", "htbtts_status_reason",
    "htbtts_fixture_id",
    "htbtts_ou_ht_status", "htbtts_ou_ht_book", "htbtts_ou_ht_line",
    "htbtts_ou_ht_over_price", "htbtts_ou_ht_under_price",
    "htbtts_ou_ht_p_over_fair", "htbtts_ou_ht_p_under_fair",
    "htbtts_ou_ht05_book", "htbtts_ou_ht05_over_price",
    "htbtts_ou_ht05_under_price", "htbtts_ou_ht05_p_over_fair",
    "htbtts_btts_status", "htbtts_btts_book",
    "htbtts_btts_yes_price", "htbtts_btts_no_price",
    "htbtts_btts_p_yes_fair", "htbtts_btts_p_no_fair",
    "htbtts_btts_p_yes_model", "htbtts_btts_ev_yes",
    "htbtts_btts_ev_no", "htbtts_btts_side",
    "htbtts_stake_hypothetical", "htbtts_stake_real",
]


def _num(v):
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _text(v):
    if v is None:
        return None
    text = str(v).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") \
        else None


def _parse_time(v, naive=_WIB):
    if isinstance(v, datetime):
        parsed = v
    else:
        text = _text(v)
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
        parsed = parsed.replace(tzinfo=naive)
    return parsed.astimezone(timezone.utc)


def _iso(parsed):
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if parsed else None


def _fair_pair(price_a, price_b):
    if price_a is None or price_b is None \
            or price_a <= 1.0 or price_b <= 1.0:
        return None
    qa, qb = 1.0 / price_a, 1.0 / price_b
    return qa / (qa + qb), qb / (qa + qb)


def compute_ht_btts_shadow(summary, row=None, kickoff_time=None,
                           now=None):
    summary, row = summary or {}, row or {}
    merged = {**summary, **row}
    snapshot_utc = _parse_time(
        merged.get("op_snapshot_at_utc"), timezone.utc)
    if snapshot_utc is None:
        snapshot_utc = _parse_time(now, timezone.utc) if now \
            is not None else datetime.now(timezone.utc)
    if snapshot_utc is None:
        snapshot_utc = datetime.now(timezone.utc)
    kickoff_utc = _parse_time(
        kickoff_time or merged.get("kickoff_time")
        or merged.get("kickoff_utc"))

    ou_line = _num(merged.get("op_ou_ht_line"))
    ou_over = _num(merged.get("op_ou_ht_over_price"))
    ou_under = _num(merged.get("op_ou_ht_under_price"))
    ou_fair = _fair_pair(ou_over, ou_under) \
        if ou_line is not None else None
    ou05_over = _num(merged.get("op_ou_ht05_over_price"))
    ou05_under = _num(merged.get("op_ou_ht05_under_price"))
    ou05_fair = _fair_pair(ou05_over, ou05_under)
    btts_yes = _num(merged.get("op_btts_yes_price"))
    btts_no = _num(merged.get("op_btts_no_price"))
    btts_fair = _fair_pair(btts_yes, btts_no)
    p_model = _num(summary.get("prob_btts"))
    if p_model is not None and not 0.0 < p_model < 1.0:
        p_model = None

    ou_status = "complete" if ou_fair else "incomplete"
    btts_status = "complete" if btts_fair and p_model is not None \
        else "incomplete"
    missing = []
    if kickoff_utc is None:
        missing.append("kickoff")
    if not ou_fair:
        missing.append("ou_ht_sharp_pair")
    if not btts_fair:
        missing.append("btts_sharp_pair")
    if p_model is None:
        missing.append("prob_btts_model")
    if kickoff_utc is not None and snapshot_utc >= kickoff_utc:
        status = "after_kickoff"
        reason = "snapshot_at_or_after_kickoff"
        if missing:
            reason += ";missing:" + ",".join(missing)
    elif ou_status == "complete" and btts_status == "complete" \
            and kickoff_utc is not None:
        status, reason = "complete", None
    elif ou_fair or btts_fair:
        status = "partial"
        reason = "missing:" + ",".join(missing) if missing else None
    else:
        status = "incomplete"
        reason = "missing:" + ",".join(missing)

    ev_yes = p_model * btts_yes - 1.0 \
        if p_model is not None and btts_yes else None
    ev_no = (1.0 - p_model) * btts_no - 1.0 \
        if p_model is not None and btts_no else None
    side = None
    if ev_yes is not None and ev_no is not None:
        if ev_yes > 0.02 and ev_yes >= ev_no:
            side = "YES"
        elif ev_no > 0.02:
            side = "NO"

    out = {column: None for column in HT_BTTS_COLUMNS}
    out.update({
        "htbtts_version": HT_BTTS_VERSION,
        "htbtts_rule": HT_BTTS_RULE,
        "htbtts_snapshot_at_utc": _iso(snapshot_utc),
        "htbtts_kickoff_utc": _iso(kickoff_utc),
        "htbtts_status": status,
        "htbtts_status_reason": reason,
        "htbtts_fixture_id": _text(merged.get("op_fixture_id")),
        "htbtts_ou_ht_status": ou_status,
        "htbtts_ou_ht_book": _text(merged.get("op_ou_ht_book")),
        "htbtts_ou_ht_line": ou_line,
        "htbtts_ou_ht_over_price": ou_over,
        "htbtts_ou_ht_under_price": ou_under,
        "htbtts_ou_ht05_book": _text(merged.get("op_ou_ht05_book")),
        "htbtts_ou_ht05_over_price": ou05_over,
        "htbtts_ou_ht05_under_price": ou05_under,
        "htbtts_btts_status": btts_status,
        "htbtts_btts_book": _text(merged.get("op_btts_book")),
        "htbtts_btts_yes_price": btts_yes,
        "htbtts_btts_no_price": btts_no,
        "htbtts_btts_p_yes_model": p_model,
        "htbtts_btts_ev_yes": ev_yes,
        "htbtts_btts_ev_no": ev_no,
        "htbtts_btts_side": side,
        "htbtts_stake_hypothetical": 100000.0 if side else 0.0,
        "htbtts_stake_real": 0.0,
    })
    if ou_fair:
        out["htbtts_ou_ht_p_over_fair"] = ou_fair[0]
        out["htbtts_ou_ht_p_under_fair"] = ou_fair[1]
    if ou05_fair:
        out["htbtts_ou_ht05_p_over_fair"] = ou05_fair[0]
    if btts_fair:
        out["htbtts_btts_p_yes_fair"] = btts_fair[0]
        out["htbtts_btts_p_no_fair"] = btts_fair[1]
    return out


def _over_fraction(total, line):
    """Fraksi hasil Over: 1 menang, 0,5 push/setengah, 0 kalah."""
    parts = []
    base = math.floor(line * 2) / 2
    lines = [base, base + 0.5] if abs(line - base - 0.25) < 1e-9 \
        else [line]
    for part in lines:
        parts.append(1.0 if total > part else
                     0.5 if total == part else 0.0)
    return sum(parts) / len(parts)


def _outcome_label(fraction):
    return {1.0: "FULL WIN", 0.75: "HALF WIN", 0.5: "PUSH",
            0.25: "HALF LOSE", 0.0: "FULL LOSE"}.get(
                fraction, "PUSH")


def evaluate_ht_btts_shadow(history_df, pending_df=None,
                            dataset_df=None):
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "htbtts_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            if _text(row.get("htbtts_version")) != HT_BTTS_VERSION:
                continue
            uid = _text(row.get("match_uid")) or "|".join(str(
                row.get(k)) for k in ("home_team", "away_team",
                                      "htbtts_kickoff_utc"))
            old = records.get(uid, {})
            records[uid] = {"row": row, "pending_source":
                            old.get("pending_source", False)
                            or kind == "pending"}
    counts = {"complete": 0, "partial": 0, "incomplete": 0,
              "after_kickoff": 0}
    pending, settled = [], []
    for record in records.values():
        row = record["row"]
        status = _text(row.get("htbtts_status")) or "incomplete"
        if status in counts:
            counts[status] += 1
        if status == "after_kickoff":
            continue
        entry = {
            "match": f"{row.get('home_team')} vs {row.get('away_team')}",
            "kickoff_utc": _text(row.get("htbtts_kickoff_utc")),
            "status": status,
            "ou_ht_line": _num(row.get("htbtts_ou_ht_line")),
            "ou_ht_p_over_fair": _num(
                row.get("htbtts_ou_ht_p_over_fair")),
            "ou_ht05_p_over_fair": _num(
                row.get("htbtts_ou_ht05_p_over_fair")),
            "btts_p_yes_fair": _num(row.get("htbtts_btts_p_yes_fair")),
            "btts_p_yes_model": _num(
                row.get("htbtts_btts_p_yes_model")),
            "btts_side": _text(row.get("htbtts_btts_side")),
            "btts_yes_price": _num(row.get("htbtts_btts_yes_price")),
            "btts_no_price": _num(row.get("htbtts_btts_no_price")),
        }
        ht_home = _num(row.get("home_ht_goals"))
        ht_away = _num(row.get("away_ht_goals"))
        ft_home = _num(row.get("home_goals"))
        ft_away = _num(row.get("away_goals"))
        scored = False
        if ht_home is not None and ht_away is not None:
            ht_total = int(ht_home) + int(ht_away)
            entry["ht"] = f"{int(ht_home)}-{int(ht_away)}"
            if entry["ou_ht_line"] is not None \
                    and entry["ou_ht_p_over_fair"] is not None:
                frac = _over_fraction(ht_total, entry["ou_ht_line"])
                entry["ou_ht_outcome"] = _outcome_label(frac)
                entry["ou_ht_brier_fair"] = (
                    entry["ou_ht_p_over_fair"] - frac) ** 2
                scored = True
            if entry["ou_ht05_p_over_fair"] is not None:
                y = 1.0 if ht_total >= 1 else 0.0
                entry["ou_ht05_outcome"] = (
                    "FULL WIN" if y else "FULL LOSE")
                entry["ou_ht05_brier_fair"] = (
                    entry["ou_ht05_p_over_fair"] - y) ** 2
                scored = True
        if ft_home is not None and ft_away is not None:
            ft_home, ft_away = int(ft_home), int(ft_away)
            entry["ft"] = f"{ft_home}-{ft_away}"
            y = 1.0 if ft_home > 0 and ft_away > 0 else 0.0
            if entry["btts_p_yes_fair"] is not None:
                entry["btts_brier_fair"] = (
                    entry["btts_p_yes_fair"] - y) ** 2
                scored = True
            if entry["btts_p_yes_model"] is not None:
                entry["btts_brier_model"] = (
                    entry["btts_p_yes_model"] - y) ** 2
            side = entry["btts_side"]
            if side in ("YES", "NO"):
                won = (y == 1.0) == (side == "YES")
                price = entry["btts_yes_price"] if side == "YES" \
                    else entry["btts_no_price"]
                entry["btts_outcome"] = (
                    "FULL WIN" if won else "FULL LOSE")
                entry["btts_profit_hypothetical"] = (
                    100000.0 * (price - 1.0) if won and price
                    else -100000.0)
            else:
                entry["btts_outcome"] = "NO BET"
                entry["btts_profit_hypothetical"] = 0.0
        if scored:
            settled.append(entry)
        elif record["pending_source"]:
            pending.append(entry)
    settled.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))
    pending.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))

    def mean(key):
        vals = [e[key] for e in settled if e.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    def count(key):
        return sum(1 for e in settled if e.get(key) is not None)

    paired = [e for e in settled
              if e.get("btts_brier_model") is not None
              and e.get("btts_brier_fair") is not None]
    brier_diff = (sum(e["btts_brier_model"] - e["btts_brier_fair"]
                      for e in paired) / len(paired)) if paired \
        else None
    bets = [e for e in settled if e.get("btts_side") in ("YES", "NO")]
    profit = sum(e.get("btts_profit_hypothetical") or 0.0
                 for e in bets)
    ou_n = count("ou_ht_brier_fair")
    btts_n = len(paired)
    return {
        "version": HT_BTTS_VERSION, "rule": HT_BTTS_RULE,
        "total_snapshot_n": len(records),
        "complete_n": counts["complete"],
        "partial_n": counts["partial"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "pending_n": len(pending), "settled_n": len(settled),
        "target_n": TARGET_N,
        "ou_ht_settled_n": ou_n,
        "ou_ht_brier_fair": mean("ou_ht_brier_fair"),
        "ou_ht05_settled_n": count("ou_ht05_brier_fair"),
        "ou_ht05_brier_fair": mean("ou_ht05_brier_fair"),
        "btts_settled_n": btts_n,
        "btts_brier_model": mean("btts_brier_model"),
        "btts_brier_fair": mean("btts_brier_fair"),
        "btts_brier_diff_model_minus_fair": brier_diff,
        "btts_bet_n": len(bets),
        "btts_profit_hypothetical": profit,
        "btts_roi_flat": (profit / (100000.0 * len(bets))
                          if bets else None),
        "sample_progress": f"OU HT {ou_n}/{TARGET_N}; "
                           f"BTTS {btts_n}/{TARGET_N}",
        "gates": {
            "ou_ht_n>=1300": ou_n >= TARGET_N,
            "btts_n>=1300": btts_n >= TARGET_N,
            "btts_brier_beats_fair": bool(
                brier_diff is not None and brier_diff < 0),
            "btts_roi_flat_positive": bool(
                bets and profit > 0),
        },
        "settled": settled, "pending": pending,
    }
