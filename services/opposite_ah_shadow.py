"""Opposite AH shadow prospektif (Ery, 2026-12-13).

Definisi dibekukan sebelum data prospektif terkumpul, berdasarkan
hitung exact dataset komplit: opposite AH aktif profit historis
(+5,47% ROI, 173 taruhan) tetapi sangat digerakkan satu blok buruk
12 Desember malam, CLV opposite negatif, dan CI bootstrap mencakup
nol. Karena itu opposite hanya DICATAT sebagai shadow; keputusan,
stake, dan threshold AH produksi tidak berubah.

Definisi:
- AH produksi aktif: opposite adalah sisi berlawanan dengan garis
  display berlawanan tanda, odds opposite exact dari snapshot upload,
  stake sama dengan stake produksi.
- AH NO BET: opposite adalah sisi berlawanan dari sisi model NO BET,
  stake hipotetis flat Rp100.000, ditandai terpisah
  (``no_bet_hypothetical``) dan tidak dicampur taruhan aktif.
- Snapshot disimpan sebelum kickoff bersama EV/confidence produksi
  bila tersedia. Baris lama tanpa snapshot dibiarkan kosong; tidak
  ada backfill karangan.
- Evaluator memisahkan aktif vs NO BET hipotetis: Pending/settle,
  W/P/L, modal, profit, ROI, dan CLV opposite same-line bila closing
  odds pada garis internal yang sama tersedia.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

OPPOSITE_AH_VERSION = "opposite-ah-shadow-v1"
OPPOSITE_AH_NO_BET_STAKE = 100000.0

OPPOSITE_AH_COLUMNS = [
    "opp_ah_version", "opp_ah_snapshot_at", "opp_ah_status",
    "opp_ah_production_side", "opp_ah_side",
    "opp_ah_line", "opp_ah_display_line",
    "opp_ah_odds", "opp_ah_stake",
    "opp_ah_production_ev", "opp_ah_production_confidence",
]

_GROUPS = ("active", "no_bet_hypothetical")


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


def _side(value) -> Optional[str]:
    side = str(value or "").strip().upper()
    return side if side in ("HOME", "AWAY") else None


def _display_line(internal_line, side) -> Optional[float]:
    """Konvensi bandar: HOME -line, AWAY +line (lihat ah_decision)."""
    line = _num(internal_line)
    if line is None or side not in ("HOME", "AWAY"):
        return None
    return -line if side == "HOME" else line


def compute_opposite_ah_shadow(summary) -> dict:
    """Snapshot opposite AH dari summary prediksi yang sudah final.

    Membaca keputusan produksi; tidak mengubah apa pun. Bila sisi
    model, garis, atau odds opposite tidak lengkap, snapshot ditandai
    ``incomplete`` tanpa sisi/odds karangan.
    """
    summary = summary or {}
    out = {column: None for column in OPPOSITE_AH_COLUMNS}
    out.update({
        "opp_ah_version": OPPOSITE_AH_VERSION,
        "opp_ah_snapshot_at": datetime.now(timezone.utc).isoformat(),
        "opp_ah_status": "incomplete",
    })

    prediction = str(summary.get("prediction_ah") or "").strip().upper()
    production_side = _side(summary.get("ah_model_side")) or _side(prediction)
    stake_production = _num(summary.get("stake_ah"))
    active = prediction in ("HOME", "AWAY") and (stake_production or 0) > 0
    no_bet = prediction == "NO BET" and production_side is not None
    if not active and not no_bet:
        return out
    if active:
        production_side = prediction

    line = _num(summary.get("ah_line"))
    opposite_side = "AWAY" if production_side == "HOME" else "HOME"
    opposite_odds = _num(summary.get(
        "ah_home_odds" if opposite_side == "HOME" else "ah_away_odds"))
    if line is None or opposite_odds is None or opposite_odds <= 1.0:
        return out

    # Confidence produksi: snapshot kalibrasi bila sudah dihitung,
    # bila tidak probabilitas fraksional sisi model (cover + 0,5 push).
    confidence = None
    cc = summary.get("confidence_calibration_shadow")
    if isinstance(cc, dict) and not cc.get("error"):
        confidence = _prob(cc.get("cc_ah_confidence_production"))
    if confidence is None:
        cover = _prob(summary.get("ah_p_cover"))
        push = _prob(summary.get("ah_p_push"))
        if cover is not None:
            confidence = min(max(
                cover + 0.5 * (push or 0.0), 0.0), 1.0)

    out.update({
        "opp_ah_status": "active" if active else "no_bet_hypothetical",
        "opp_ah_production_side": production_side,
        "opp_ah_side": opposite_side,
        "opp_ah_line": line,
        "opp_ah_display_line": _display_line(line, opposite_side),
        "opp_ah_odds": opposite_odds,
        "opp_ah_stake": (
            stake_production if active else OPPOSITE_AH_NO_BET_STAKE),
        "opp_ah_production_ev": _num(summary.get("ah_selected_ev")),
        "opp_ah_production_confidence": confidence,
    })
    return out


def format_opposite_ah_text(row) -> str:
    """Baris kartu Pending; kosong untuk baris lama tanpa snapshot."""
    if row is None:
        return ""
    get = row.get if hasattr(row, "get") else lambda _k: None
    if str(get("opp_ah_version") or "").strip() != OPPOSITE_AH_VERSION:
        return ""
    status = str(get("opp_ah_status") or "").strip()
    side = _side(get("opp_ah_side"))
    if status not in _GROUPS or side is None:
        return ""
    display = _num(get("opp_ah_display_line"))
    odds = _num(get("opp_ah_odds"))
    stake = _num(get("opp_ah_stake"))
    line_txt = f" {display:+.2f}" if display is not None else ""
    odds_txt = f" @{odds:.2f}" if odds is not None and odds > 1 else ""
    stake_txt = f" - Rp{stake:,.0f}" if stake is not None else ""
    label = "aktif" if status == "active" else "NO BET hipotetis"
    return (
        f"Opposite AH shadow ({label}): {side}{line_txt}{odds_txt}"
        f"{stake_txt} (shadow, tidak memengaruhi taruhan)")


def settle_opposite_ah(home_goals, away_goals, line, side, stake, odds):
    """Settlement exact satu opposite AH, termasuk garis kuarter.

    Mengembalikan (profit, label) dengan label FULL WIN / HALF WIN /
    PUSH / HALF LOSE / FULL LOSE. Garis internal positif = home
    memberi voor; home cover bila selisih gol > garis.
    """
    line = _num(line)
    stake = _num(stake)
    odds = _num(odds)
    side = _side(side)
    if (line is None or stake is None or stake <= 0
            or odds is None or odds <= 1.0 or side is None):
        return None, None
    try:
        diff = int(home_goals) - int(away_goals)
    except (TypeError, ValueError):
        return None, None
    # Garis kuarter (.25/.75) di-split dua garis setengah stake.
    quarters = round(line * 4)
    if quarters % 2 == 1:
        sub_lines = [(line - 0.25, 0.5), (line + 0.25, 0.5)]
    else:
        sub_lines = [(line, 1.0)]
    profit = 0.0
    results = []
    for sub_line, weight in sub_lines:
        if diff > sub_line:
            home_result = "WIN"
        elif diff == sub_line:
            home_result = "PUSH"
        else:
            home_result = "LOSE"
        result = home_result if side == "HOME" else (
            "WIN" if home_result == "LOSE" else (
                "LOSE" if home_result == "WIN" else "PUSH"))
        results.append(result)
        if result == "WIN":
            profit += stake * weight * (odds - 1.0)
        elif result == "LOSE":
            profit -= stake * weight
    if results == ["WIN"] or results == ["WIN", "WIN"]:
        label = "FULL WIN"
    elif results == ["LOSE"] or results == ["LOSE", "LOSE"]:
        label = "FULL LOSE"
    elif all(result == "PUSH" for result in results):
        label = "PUSH"
    elif "WIN" in results:
        label = "HALF WIN"
    else:
        label = "HALF LOSE"
    return profit, label


def _identity(row) -> str:
    uid = str(row.get("match_uid") or "").strip()
    if uid:
        return uid
    home = str(row.get("home_team") or "").strip()
    away = str(row.get("away_team") or "").strip()
    return f"{home}|{away}|{row.get('kickoff_time') or ''}"


def _entry(row):
    if str(row.get("opp_ah_version") or "").strip() != OPPOSITE_AH_VERSION:
        return None
    status = str(row.get("opp_ah_status") or "").strip()
    side = _side(row.get("opp_ah_side"))
    line = _num(row.get("opp_ah_line"))
    odds = _num(row.get("opp_ah_odds"))
    stake = _num(row.get("opp_ah_stake"))
    if (status not in _GROUPS or side is None or line is None
            or odds is None or odds <= 1.0
            or stake is None or stake <= 0):
        return None
    home = str(row.get("home_team") or "").strip()
    away = str(row.get("away_team") or "").strip()
    return {
        "match": f"{home} vs {away}" if home and away else _identity(row),
        "kickoff_time": row.get("kickoff_time"),
        "status": status,
        "production_side": _side(row.get("opp_ah_production_side")),
        "side": side,
        "line": line,
        "display_line": _num(row.get("opp_ah_display_line")),
        "odds": odds,
        "stake": stake,
        "production_ev": _num(row.get("opp_ah_production_ev")),
        "production_confidence": _prob(
            row.get("opp_ah_production_confidence")),
        "snapshot_at": row.get("opp_ah_snapshot_at"),
    }


def _iter_rows(df):
    if df is None or getattr(df, "empty", True):
        return
    if "opp_ah_version" not in getattr(df, "columns", []):
        return
    for _, row in df.iterrows():
        yield row


def _clv_opposite(row, entry):
    """CLV opposite hanya bila closing pada garis internal sama."""
    close_line = _num(row.get("close_ah_line_internal"))
    if close_line is None or abs(close_line - entry["line"]) > 1e-9:
        return None
    close_odds = _num(row.get(
        "close_ah_home_odds" if entry["side"] == "HOME"
        else "close_ah_away_odds"))
    if close_odds is None or close_odds <= 1.0:
        return None
    return entry["odds"] / close_odds - 1.0


def _group_stats(entries) -> dict:
    settled = [e for e in entries if e.get("result")]
    modal = sum(e["stake"] for e in settled)
    profit = sum(e["profit"] for e in settled)
    counts = {label: 0 for label in (
        "FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE")}
    for entry in settled:
        counts[entry["result"]] += 1
    clvs = [e["clv"] for e in settled if e.get("clv") is not None]
    return {
        "pending_n": len(entries) - len(settled),
        "settled_n": len(settled),
        "total_n": len(entries),
        "full_win": counts["FULL WIN"],
        "half_win": counts["HALF WIN"],
        "push": counts["PUSH"],
        "half_lose": counts["HALF LOSE"],
        "full_lose": counts["FULL LOSE"],
        # W/P/L fraksional: half win = W0,5+P0,5, half lose = P0,5+L0,5.
        "w": counts["FULL WIN"] + 0.5 * counts["HALF WIN"],
        "p": (counts["PUSH"] + 0.5 * counts["HALF WIN"]
              + 0.5 * counts["HALF LOSE"]),
        "l": counts["FULL LOSE"] + 0.5 * counts["HALF LOSE"],
        "modal": modal,
        "profit": profit,
        "roi": profit / modal if modal > 0 else None,
        "clv_n": len(clvs),
        "clv_mean": sum(clvs) / len(clvs) if clvs else None,
        "clv_positive": (
            sum(1 for value in clvs if value > 0) / len(clvs)
            if clvs else None),
    }


def evaluate_opposite_ah_shadow(history_df, pending_df=None,
                                dataset_df=None) -> dict:
    """Evaluasi prospektif opposite AH, aktif vs NO BET hipotetis.

    Match yang sama di history dan dataset_with_goal dihitung sekali;
    salinan Pending dari match yang sudah settle tidak dihitung ganda.
    Baris lama tanpa snapshot opposite dilewati aman.
    """
    entries = {group: [] for group in _GROUPS}
    settled_ids = set()
    for source_df in (history_df, dataset_df):
        for row in _iter_rows(source_df):
            entry = _entry(row)
            if entry is None:
                continue
            identity = _identity(row)
            if identity in settled_ids:
                continue
            home_goals = _num(row.get("home_goals"))
            away_goals = _num(row.get("away_goals"))
            if home_goals is None or away_goals is None:
                continue
            profit, label = settle_opposite_ah(
                home_goals, away_goals, entry["line"], entry["side"],
                entry["stake"], entry["odds"])
            if label is None:
                continue
            settled_ids.add(identity)
            entry["result"] = label
            entry["profit"] = profit
            entry["clv"] = _clv_opposite(row, entry)
            entries[entry["status"]].append(entry)

    pending_ids = set()
    for row in _iter_rows(pending_df):
        entry = _entry(row)
        if entry is None:
            continue
        identity = _identity(row)
        if identity in settled_ids or identity in pending_ids:
            continue
        pending_ids.add(identity)
        entry["result"] = None
        entry["profit"] = None
        entry["clv"] = None
        entries[entry["status"]].append(entry)

    result = {}
    for group in _GROUPS:
        group_entries = sorted(
            entries[group],
            key=lambda e: (str(e.get("kickoff_time") or ""),
                           e.get("match") or ""))
        stats = _group_stats(group_entries)
        stats["pending_matches"] = [
            e for e in group_entries if not e.get("result")]
        stats["settled_matches"] = [
            e for e in group_entries if e.get("result")]
        result[group] = stats
    combined_entries = sorted(
        entries["active"] + entries["no_bet_hypothetical"],
        key=lambda e: (str(e.get("kickoff_time") or ""),
                       e.get("match") or ""))
    combined = _group_stats(combined_entries)
    combined["pending_matches"] = [
        e for e in combined_entries if not e.get("result")]
    combined["settled_matches"] = [
        e for e in combined_entries if e.get("result")]
    result["combined"] = combined
    result["total_n"] = sum(result[group]["total_n"] for group in _GROUPS)
    result["pending_n"] = sum(
        result[group]["pending_n"] for group in _GROUPS)
    result["settled_n"] = sum(
        result[group]["settled_n"] for group in _GROUPS)
    return result
