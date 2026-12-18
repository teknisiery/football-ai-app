"""Shadow XGB shrinkage + market-anchor 80/20 (Ery 2026-12-15).

Model total gol XGBoost Poisson shrinkage kuat (depth2, lr0.03,
lambda10) dibekukan dari snapshot exact 15 Des 06:54, probabilitas
Over fraksional diblend 80% pasar de-vig + 20% model. Snapshot saat
Save Pending sebelum kickoff; keputusan shadow EV blend >2%, stake
flat hipotetis Rp100.000. Hanya pencatatan: keputusan, threshold,
stake OU/AH produksi tidak berubah. Metrik utama selisih Brier
fraksional berpasangan blend - pasar (positif = blend lebih
buruk, negatif = blend lebih baik) pada snapshot complete prospektif
settle; gerbang sekunder ROI flat >0 dan CLV disesuaikan garis >0;
target n>=1300 complete settle.

Hipotesis primer (Ery 2026-12-17): shadow ini satu-satunya primer,
alpha 0,05 satu sisi pada selisih Brier OU blend-pasar; shadow lain
eksploratori FDR. Gerbang n>=1300 + ROI flat + CLV tetap. Evaluator
prospektif hanya menghitung kickoff > trained_through meta dan
snapshot/prediction_time < kickoff.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from datetime import datetime, timedelta, timezone

VERSION = "xgb-shrink-anchor80-shadow-v1-20261215"
RULE = "xgb_shrink_depth2_lr003_lambda10_anchor80_ev2_flat100k"
TARGET_N = 1300
STAKE = 100000.0
EV_THRESHOLD = 0.02
_WIB = timezone(timedelta(hours=7))
_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL = None
_META = None

COLUMNS = [
    "xsa_version", "xsa_rule", "xsa_snapshot_at_utc", "xsa_kickoff_utc",
    "xsa_status", "xsa_status_reason", "xsa_lambda_total",
    "xsa_p_model_over", "xsa_p_market_over", "xsa_p_blend_over",
    "xsa_side", "xsa_line", "xsa_over_odds", "xsa_under_odds",
    "xsa_selected_odds", "xsa_ev_blend", "xsa_decision",
    "xsa_stake_hypothetical", "xsa_features_present",
    "xsa_features_total", "xsa_odds_source", "xsa_odds_bookmaker",
    "xsa_odds_snapshot_at_utc", "xsa_stats_snapshot_at_utc",
    "xsa_mentalitas_snapshot_at_utc", "xsa_besoccer_snapshot_at_utc",
    "xsa_production_recommendation", "xsa_production_stake",
    "xsa_p_def",
]
# Definisi probabilitas Over fraksional terkoreksi garis kuarter
# (Ery 2026-12-18): penanda batch prospektif panel e-process.
# Baris lama tanpa penanda ini definisi lama, tidak di-backfill.
P_DEF = "frac_quarter_v2"
XGB_SHRINK_ANCHOR_COLUMNS = COLUMNS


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


def _load():
    global _MODEL, _META
    if _MODEL is None:
        from xgboost import XGBRegressor
        _META = json.load(open(os.path.join(
            _HERE, "xgb_shrink_anchor_meta.json")))
        _MODEL = XGBRegressor()
        _MODEL.load_model(os.path.join(
            _HERE, "xgb_shrink_anchor_model.json"))
    return _MODEL, _META


def _p_over_frac(lam, line):
    """E[fraksi settlement Over] Poisson(lambda total).

    Garis kuarter dipecah dua sub-garis (2,25 = 2,0+2,5;
    2,75 = 2,5+3,0) persis _frac_outcome: E[y] garis 2,25 =
    P(T>=3)+0,25*P(T=2), garis 2,75 = P(T>=4)+0,75*P(T=3).
    Definisi lama memberi P(T>=3) untuk keduanya (cacat
    eprocess-20261218.md §5.1, diperbaiki Ery 2026-12-18).
    """
    lam = min(max(float(lam), 0.2), 8.0)

    def pmf(k):
        return math.exp(-lam) * lam ** k / math.factorial(k)

    def one(bound):
        # P(T>bound) + 0,5*P(T=bound) bila bound bulat (push).
        fl = math.floor(bound)
        cdf = sum(pmf(k) for k in range(fl + 1))
        p = 1.0 - cdf
        if abs(bound - fl) < 1e-9:
            p += 0.5 * pmf(fl)
        return p

    frac = line - math.floor(line)
    if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
        p = (one(line - 0.25) + one(line + 0.25)) / 2
    else:
        p = one(line)
    return min(max(p, 0.01), 0.99)


def compute_xgb_shrink_anchor_shadow(summary, row=None,
                                     kickoff_time=None, now=None):
    summary, row = summary or {}, row or {}
    merged = {**summary, **row}
    now_utc = _parse_time(now, timezone.utc) if now is not None \
        else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_utc = _parse_time(
        kickoff_time or merged.get("kickoff_time")
        or merged.get("kickoff_utc"))
    line = _num(merged.get("current_ou")) or _num(merged.get("ou_line")) \
        or _num(merged.get("ou_model_line"))
    over_odds = _num(merged.get("current_over_odds")) \
        or _num(merged.get("ou_over_odds"))
    under_odds = _num(merged.get("current_under_odds")) \
        or _num(merged.get("ou_under_odds"))
    odds_at = _parse_time(merged.get("odds_snapshot_at")
                          or merged.get("odds_snapshot_at_utc"),
                          timezone.utc)
    stats_at = _parse_time(merged.get("stats_snapshot_at")
                           or merged.get("stats_snapshot_at_utc"),
                           timezone.utc)
    ment_at = _parse_time(merged.get("mentalitas_snapshot_at")
                          or merged.get("mentalitas_snapshot_at_utc"),
                          timezone.utc)
    bes_at = _parse_time(merged.get("besoccer_snapshot_at_utc")
                         or merged.get("besoccer_snapshot_at"),
                         timezone.utc)

    lam = p_model = p_market = p_blend = None
    present = total = 0
    error = None
    try:
        model, meta = _load()
        feats = meta["features"]
        total = len(feats)
        values = []
        for feat, median in zip(feats, meta["medians"]):
            value = _num(merged.get(feat))
            if value is None:
                values.append(median)
            else:
                present += 1
                values.append(value)
        lam = float(model.predict([values])[0])
        if line is not None:
            p_model = _p_over_frac(lam, line)
    except Exception as exc:  # artefak/modul rusak: catat, jangan ganggu produksi
        error = f"model_error:{exc}"
    if over_odds and under_odds and over_odds > 1 and under_odds > 1:
        inv_o, inv_u = 1 / over_odds, 1 / under_odds
        p_market = inv_o / (inv_o + inv_u)
    if p_model is not None and p_market is not None:
        p_blend = 0.8 * p_market + 0.2 * p_model

    side = ev = selected = None
    if p_blend is not None and over_odds and under_odds:
        ev_over = p_blend * (over_odds - 1) - (1 - p_blend)
        ev_under = (1 - p_blend) * (under_odds - 1) - p_blend
        if ev_over >= ev_under:
            side, ev, selected = "OVER", ev_over, over_odds
        else:
            side, ev, selected = "UNDER", ev_under, under_odds

    missing = [name for name, value in (
        ("kickoff", kickoff_utc), ("line", line),
        ("over_odds", over_odds), ("under_odds", under_odds),
        ("p_blend", p_blend), ("odds_snapshot_at", odds_at),
        ("stats_snapshot_at", stats_at),
        ("mentalitas_snapshot_at", ment_at),
        ("besoccer_snapshot_at", bes_at)) if value is None]
    for name, stamp in (("odds", odds_at), ("stats", stats_at),
                        ("mentalitas", ment_at), ("besoccer", bes_at)):
        if stamp and kickoff_utc and stamp >= kickoff_utc:
            missing.append(f"{name}_after_kickoff")
    if error:
        missing.append(error)
    if kickoff_utc is not None and now_utc >= kickoff_utc:
        status = "after_kickoff"
        reason = "snapshot_at_or_after_kickoff"
        if missing:
            reason += ";missing:" + ",".join(missing)
    elif missing:
        status, reason = "incomplete", "missing:" + ",".join(missing)
    else:
        status, reason = "complete", None
    decision = None
    if status == "complete":
        decision = "BET" if ev is not None and ev > EV_THRESHOLD else "NO_BET"
    out = {column: None for column in COLUMNS}
    out.update({
        "xsa_version": VERSION, "xsa_rule": RULE,
        "xsa_snapshot_at_utc": _iso(now_utc),
        "xsa_kickoff_utc": _iso(kickoff_utc),
        "xsa_status": status, "xsa_status_reason": reason,
        "xsa_lambda_total": lam, "xsa_p_model_over": p_model,
        "xsa_p_market_over": p_market, "xsa_p_blend_over": p_blend,
        "xsa_side": side, "xsa_line": line,
        "xsa_over_odds": over_odds, "xsa_under_odds": under_odds,
        "xsa_selected_odds": selected, "xsa_ev_blend": ev,
        "xsa_decision": decision,
        "xsa_stake_hypothetical": STAKE if decision == "BET" else 0.0,
        "xsa_features_present": present, "xsa_features_total": total,
        "xsa_odds_source": _text(merged.get("odds_source")),
        "xsa_odds_bookmaker": _text(merged.get("odds_bookmaker")),
        "xsa_odds_snapshot_at_utc": _iso(odds_at),
        "xsa_stats_snapshot_at_utc": _iso(stats_at),
        "xsa_mentalitas_snapshot_at_utc": _iso(ment_at),
        "xsa_besoccer_snapshot_at_utc": _iso(bes_at),
        "xsa_production_recommendation": _text(
            summary.get("recommendation")),
        "xsa_production_stake": _num(summary.get("stake_ou")),
        "xsa_p_def": P_DEF,
    })
    return out


def _frac_outcome(total, line):
    def one(bound):
        return 1.0 if total > bound else 0.5 if total == bound else 0.0
    frac = line - math.floor(line)
    if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
        return (one(line - 0.25) + one(line + 0.25)) / 2
    return one(line)


def _settle_profit(total, line, side, odds):
    outcome = _frac_outcome(total, line)
    if side == "UNDER":
        outcome = 1.0 - outcome
    # outcome: 1 full win, .75 half win, .5 push, .25 half lose, 0 lose
    if outcome == 1.0:
        return STAKE * (odds - 1)
    if outcome == 0.75:
        return STAKE * 0.5 * (odds - 1)
    if outcome == 0.5:
        return 0.0
    if outcome == 0.25:
        return -STAKE * 0.5
    return -STAKE


def _clv_adj(entry, row):
    """EV taruhan shadow terhadap closing de-vig; valid 1-30 mnt pra-KO."""
    kickoff = _parse_time(_text(row.get("kickoff_time"))
                          or entry.get("kickoff_utc"))
    close_at = _parse_time(_text(row.get("close_ou_record_at_utc"))
                           or row.get("close_ou_record_at"), timezone.utc)
    # Quality tersimpan bisa basi "unknown" dari Save Pending (closing
    # belum ada saat itu). Bila timestamp closing final terparse,
    # quality WAJIB dihitung ulang darinya; nilai tersimpan hanya
    # fallback bila timestamp tidak ada/tidak terparse.
    quality = _text(row.get("close_quality_ou"))
    minutes = None
    if kickoff and close_at:
        minutes = (kickoff - close_at).total_seconds() / 60.0
        quality = "after_kickoff" if minutes < 0 else \
            "exact_kickoff" if minutes == 0 else \
            "valid" if minutes <= 30 else \
            "early_30_60m" if minutes <= 60 else "stale_gt_60m"
    if quality != "valid":
        return None, quality, minutes
    close_over = _num(row.get("close_over_odds"))
    close_under = _num(row.get("close_under_odds"))
    if not close_over or not close_under or close_over <= 1 \
            or close_under <= 1 or not entry.get("odds"):
        return None, quality, minutes
    inv_o, inv_u = 1 / close_over, 1 / close_under
    p_close_over = inv_o / (inv_o + inv_u)
    p_close = p_close_over if entry["side"] == "OVER" else 1 - p_close_over
    return p_close * (entry["odds"] - 1) - (1 - p_close), quality, minutes


def evaluate_xgb_shrink_anchor_shadow(history_df, pending_df=None,
                                      dataset_df=None):
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "xsa_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            if _text(row.get("xsa_version")) != VERSION:
                continue
            uid = _text(row.get("match_uid")) or "|".join(str(
                row.get(k)) for k in ("home_team", "away_team",
                                      "xsa_kickoff_utc"))
            old = records.get(uid, {})
            records[uid] = {"row": row, "pending_source":
                            old.get("pending_source", False)
                            or kind == "pending"}
    try:
        _meta = json.load(open(os.path.join(
            _HERE, "xgb_shrink_anchor_meta.json")))
    except Exception:
        _meta = {}
    trained_through = _parse_time(
        _meta.get("trained_through_utc") or _meta.get("train_kickoff_max"))
    counts = {"complete": 0, "incomplete": 0, "after_kickoff": 0}
    excluded_provenance = 0
    pending, settled = [], []
    for record in records.values():
        row = record["row"]
        status = _text(row.get("xsa_status")) or "incomplete"
        if status in counts:
            counts[status] += 1
        if status != "complete":
            continue
        # Validator provenance prospektif: kickoff wajib sesudah
        # trained_through model beku dan snapshot sebelum kickoff.
        _kick = _parse_time(row.get("xsa_kickoff_utc")
                            or row.get("kickoff_time"))
        _snap = _parse_time(row.get("xsa_snapshot_at_utc")
                            or row.get("prediction_time_utc")
                            or row.get("prediction_time"))
        # Baris tercap provenance model invalid (meta kosong/mismatch
        # saat Save Pending) tidak pernah masuk gerbang, walau kickoff
        # sesudah trained_through XGB. Status kosong = baris lama
        # pra-validator, tetap dihitung (audit sah 36/1300).
        _prov_status = _text(row.get("model_provenance_status"))
        if (_prov_status == "invalid"
                or trained_through is None or _kick is None
                or _snap is None
                or not (_kick > trained_through and _snap < _kick)):
            excluded_provenance += 1
            continue
        entry = {
            "match": f"{row.get('home_team')} vs {row.get('away_team')}",
            "kickoff_utc": _text(row.get("xsa_kickoff_utc")),
            "side": _text(row.get("xsa_side")),
            "line": _num(row.get("xsa_line")),
            "odds": _num(row.get("xsa_selected_odds")),
            "ev": _num(row.get("xsa_ev_blend")),
            "decision": _text(row.get("xsa_decision")),
            "p_model": _num(row.get("xsa_p_model_over")),
            "p_market": _num(row.get("xsa_p_market_over")),
            "p_blend": _num(row.get("xsa_p_blend_over")),
            "p_def": _text(row.get("xsa_p_def")),
        }
        home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
        if home is not None and away is not None:
            total = int(home) + int(away)
            entry["ft"] = f"{int(home)}-{int(away)}"
            entry["y_frac"] = _frac_outcome(total, entry["line"])
            entry["profit"] = _settle_profit(
                total, entry["line"], entry["side"], entry["odds"]) \
                if entry["decision"] == "BET" else 0.0
            clv, quality, minutes = _clv_adj(entry, row) \
                if entry["decision"] == "BET" else (None, None, None)
            entry.update(clv_adj=clv, close_quality=quality,
                         close_minutes_before_kickoff=minutes)
            settled.append(entry)
        elif record["pending_source"]:
            settled_entry = dict(entry, ft=None, profit=None, clv_adj=None)
            pending.append(settled_entry)
    settled.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))
    pending.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))
    n = len(settled)
    bets = [e for e in settled if e["decision"] == "BET"]
    units = [e["profit"] / STAKE for e in bets]
    roi = sum(units) / len(units) if units else None
    roi_se = statistics.stdev(units) / math.sqrt(len(units)) \
        if len(units) >= 2 else None

    def brier(key):
        vals = [(e[key] - e["y_frac"]) ** 2 for e in settled
                if e.get(key) is not None]
        return sum(vals) / len(vals) if vals else None
    b_blend, b_market, b_model = brier("p_blend"), brier("p_market"), \
        brier("p_model")
    diff = (b_blend - b_market) if None not in (b_market, b_blend) else None
    _diffs = [(e["p_blend"] - e["y_frac"]) ** 2
              - (e["p_market"] - e["y_frac"]) ** 2
              for e in settled
              if e.get("p_blend") is not None
              and e.get("p_market") is not None]
    if len(_diffs) >= 2:
        _sd = statistics.stdev(_diffs)
        _se = _sd / math.sqrt(len(_diffs)) if _sd > 0 else None
        # H1 primer: selisih Brier < 0, alpha 0,05 satu sisi (normal).
        primary_p = (0.5 * (1 + math.erf(
            (sum(_diffs) / len(_diffs)) / _se / math.sqrt(2)))
            if _se else None)
    else:
        primary_p = None
    clvs = [e["clv_adj"] for e in bets if e.get("clv_adj") is not None]
    clv_mean = sum(clvs) / len(clvs) if clvs else None
    return {
        "version": VERSION, "rule": RULE,
        "total_snapshot_n": len(records),
        "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "excluded_provenance_n": excluded_provenance,
        "trained_through_utc": _iso(trained_through),
        "primary_alpha": 0.05, "primary_p_one_sided": primary_p,
        "pending_n": len(pending), "settled_n": n,
        "settled_frac_quarter_v2_n": sum(
            1 for e in settled if e.get("p_def") == P_DEF),
        "target_n": TARGET_N, "sample_progress": f"{n}/{TARGET_N}",
        "sample_gate_met": n >= TARGET_N,
        "bets": len(bets), "no_bets": n - len(bets),
        "brier_blend": b_blend, "brier_market": b_market,
        "brier_model": b_model,
        "brier_diff_blend_minus_market": diff,
        "profit_flat": float(sum(e["profit"] for e in bets)),
        "roi_flat": roi, "roi_se": roi_se,
        "clv_adj_n": len(clvs), "clv_adj_mean": clv_mean,
        "gates": {
            "n>=1300_complete_settle": n >= TARGET_N,
            "brier_beats_market": bool(diff is not None and diff < 0),
            "primary_brier_alpha05_one_sided": bool(
                primary_p is not None and primary_p < 0.05),
            "roi_flat_positive": bool(roi is not None and roi > 0),
            "clv_adj_positive": bool(clv_mean is not None and clv_mean > 0),
        },
        "pending_matches": pending, "settled_matches": settled,
    }
