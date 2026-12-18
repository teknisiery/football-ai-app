"""Panel e-process prospektif hipotesis primer anchor80 (Ery 2026-12-18).

Pemantauan anytime-valid selisih Brier fraksional berpasangan blend
anchor80 vs pasar, rumus beku laporan eprocess-20261218.md:

- g = (m-y)^2 - (q-y)^2, q = p blend Over, m = p pasar Over,
  y = fraksi settlement Over (1/0,75/0,5/0,25/0). Positif = blend
  lebih baik. H0: E[g|masa lalu] <= 0.
- Campuran Kelly predictable lambda {0; 0,5; 1; 2; 4} x lambda0=1,
  tiap komponen di-cap min(6, 0,9/B_t), B_t batas |g| pra-match.
  E_t = rata-rata kekayaan 5 komponen, urutan kickoff UTC
  (seri: match_uid).
- Ambang alpha 0,05: e >= 20 (Ville). Panel pemantauan saja:
  BUKAN gerbang promosi baru dan e < 20 bukan bukti gagal. Gerbang
  primer n>=1300 complete prospektif settle + Brier mengalahkan
  pasar + ROI flat positif + CLV bersih positif tidak berubah.

Batch prospektif baru: e mulai 1 sejak panel dipasang. Snapshot
ep_* dibekukan tepat Save Pending dari snapshot xsa final dengan
definisi probabilitas fraksional kuarter terkoreksi
(xsa_p_def=frac_quarter_v2); baris lama tanpa ep_* tidak pernah
masuk e dan tidak di-backfill. Inklusi complete wajib xsa complete,
snapshot sebelum kickoff, kickoff sesudah trained_through model
XGB beku, provenance model valid, q/m/garis finite.

Hanya pencatatan/pemantauan: keputusan, threshold, stake Paper
OU/AH Rp0, dan gate data tidak berubah. Ini pemantauan hipotesis
primer yang sama, bukan hipotesis baru: registri tetap 48.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone

EP_VERSION = "eprocess-anchor80-v1-20261218"
EP_RULE = "kelly_mixture_0_05_1_2_4_cap09_brier_frac_quarter_v2"
P_DEF = "frac_quarter_v2"
ALPHA = 0.05
THRESHOLD = 20.0
LAMBDA_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)
LAMBDA_CAP = 6.0
_WIB = timezone(timedelta(hours=7))
_HERE = os.path.dirname(os.path.abspath(__file__))

COLUMNS = [
    "ep_version", "ep_rule", "ep_snapshot_at_utc", "ep_kickoff_utc",
    "ep_status", "ep_status_reason", "ep_line", "ep_side",
    "ep_decision", "ep_q_blend_over", "ep_m_market_over", "ep_p_def",
]
EPROCESS_COLUMNS = COLUMNS


def _num(v):
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _text(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    text = str(v).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") else None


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
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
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


def frac_outcome(total, line):
    """Fraksi settlement Over: garis kuarter dipecah dua sub-garis."""
    def one(bound):
        return 1.0 if total > bound else 0.5 if total == bound else 0.0
    frac = line - math.floor(line)
    if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
        return (one(line - 0.25) + one(line + 0.25)) / 2
    return one(line)


def result_label(y_side):
    """Label hasil sisi shadow untuk indikator warna bersama."""
    if y_side is None:
        return None
    return {1.0: "FULL WIN", 0.75: "HALF WIN", 0.5: "PUSH",
            0.25: "HALF LOSE", 0.0: "FULL LOSE"}.get(round(y_side, 2))


def compute_eprocess_snapshot(row=None, now=None):
    """Bekukan snapshot ep_* dari baris Save Pending final (xsa_*)."""
    row = row or {}
    now_utc = _parse_time(now, timezone.utc) if now is not None \
        else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_utc = _parse_time(row.get("xsa_kickoff_utc")
                              or row.get("kickoff_time"), timezone.utc)
    q = _num(row.get("xsa_p_blend_over"))
    m = _num(row.get("xsa_p_market_over"))
    line = _num(row.get("xsa_line"))
    reasons = []
    if _text(row.get("xsa_status")) != "complete":
        reasons.append("xsa_not_complete")
    if _text(row.get("xsa_p_def")) != P_DEF:
        reasons.append("p_def_not_frac_quarter_v2")
    if _text(row.get("model_provenance_status")) != "valid":
        reasons.append("model_provenance_not_valid")
    if q is None or not 0.0 < q < 1.0:
        reasons.append("q_invalid")
    if m is None or not 0.0 < m < 1.0:
        reasons.append("m_invalid")
    if line is None:
        reasons.append("line_missing")
    if kickoff_utc is None:
        reasons.append("kickoff_missing")
    elif now_utc >= kickoff_utc:
        reasons.append("snapshot_at_or_after_kickoff")
    status = "complete" if not reasons else "incomplete"
    out = {column: None for column in COLUMNS}
    out.update({
        "ep_version": EP_VERSION, "ep_rule": EP_RULE,
        "ep_snapshot_at_utc": _iso(now_utc),
        "ep_kickoff_utc": _iso(kickoff_utc),
        "ep_status": status,
        "ep_status_reason": ";".join(reasons) or None,
        "ep_line": line, "ep_side": _text(row.get("xsa_side")),
        "ep_decision": _text(row.get("xsa_decision")),
        "ep_q_blend_over": q, "ep_m_market_over": m,
        "ep_p_def": _text(row.get("xsa_p_def")),
    })
    return out


def _trained_through():
    try:
        meta = json.load(open(os.path.join(
            _HERE, "xgb_shrink_anchor_meta.json")))
    except Exception:
        return None
    return _parse_time(meta.get("trained_through_utc")
                       or meta.get("train_kickoff_max"))


def evaluate_eprocess_panel(history_df, pending_df=None, dataset_df=None):
    """E-process batch prospektif ep_*; e=1 bila belum ada settle."""
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "ep_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            if _text(row.get("ep_version")) != EP_VERSION:
                continue
            uid = _text(row.get("match_uid")) or "|".join(str(
                row.get(k)) for k in ("home_team", "away_team",
                                      "ep_kickoff_utc"))
            old = records.get(uid, {})
            records[uid] = {"row": row, "uid": uid, "pending_source":
                            old.get("pending_source", False)
                            or kind == "pending"}
    trained_through = _trained_through()
    counts = {"complete": 0, "incomplete": 0}
    excluded = 0
    pending, settled = [], []
    for record in records.values():
        row = record["row"]
        status = _text(row.get("ep_status")) or "incomplete"
        if status in counts:
            counts[status] += 1
        if status != "complete":
            continue
        kick = _parse_time(row.get("ep_kickoff_utc"), timezone.utc)
        snap = _parse_time(row.get("ep_snapshot_at_utc"), timezone.utc)
        q = _num(row.get("ep_q_blend_over"))
        m = _num(row.get("ep_m_market_over"))
        line = _num(row.get("ep_line"))
        if (trained_through is None or kick is None or snap is None
                or not kick > trained_through or not snap < kick
                or q is None or m is None or line is None
                or _text(row.get("ep_p_def")) != P_DEF):
            excluded += 1
            continue
        entry = {
            "match_uid": record["uid"],
            "match": f"{row.get('home_team')} vs {row.get('away_team')}",
            "kickoff_utc": _iso(kick), "line": line,
            "side": _text(row.get("ep_side")),
            "decision": _text(row.get("ep_decision")),
            "q_blend_over": q, "m_market_over": m,
        }
        home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
        if home is not None and away is not None:
            total = int(home) + int(away)
            y = frac_outcome(total, line)
            y_side = y if entry["side"] != "UNDER" else 1.0 - y
            entry.update({
                "ft": f"{int(home)}-{int(away)}", "y_frac": y,
                "hasil": result_label(y_side),
                "g": (m - y) ** 2 - (q - y) ** 2,
                "bound": max(abs(m ** 2 - q ** 2),
                             abs((m - 1) ** 2 - (q - 1) ** 2), 1e-12),
            })
            settled.append(entry)
        elif record["pending_source"]:
            pending.append(dict(entry, ft=None, hasil=None))
    settled.sort(key=lambda e: (e["kickoff_utc"], e["match_uid"]))
    pending.sort(key=lambda e: (e["kickoff_utc"], e["match_uid"]))
    wealth = [1.0] * len(LAMBDA_GRID)
    e_prev = 1.0
    e_peak = 1.0
    lambda_last = None
    for entry in settled:
        cap = min(LAMBDA_CAP, 0.9 / entry["bound"])
        lam_j = [min(grid, cap) for grid in LAMBDA_GRID]
        lambda_last = (sum(w * lam for w, lam in zip(wealth, lam_j))
                       / sum(wealth))
        wealth = [w * (1.0 + lam * entry["g"])
                  for w, lam in zip(wealth, lam_j)]
        e_value = sum(wealth) / len(wealth)
        entry.update(lambda_t=lambda_last, factor=e_value / e_prev,
                     e_cum=e_value)
        e_peak = max(e_peak, e_value)
        e_prev = e_value
    n = len(settled)
    mean_g = sum(e["g"] for e in settled) / n if n else None
    return {
        "version": EP_VERSION, "rule": EP_RULE,
        "alpha": ALPHA, "threshold": THRESHOLD,
        "total_snapshot_n": len(records),
        "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "excluded_provenance_n": excluded,
        "trained_through_utc": _iso(trained_through),
        "pending_n": len(pending), "settled_n": n,
        "e_value": e_prev, "e_peak": e_peak,
        "crossed_threshold": bool(e_peak >= THRESHOLD),
        "mean_g": mean_g,
        "brier_diff_blend_minus_market": (-mean_g
                                          if mean_g is not None else None),
        "lambda_last": lambda_last,
        "pending_matches": pending, "settled_matches": settled,
    }
