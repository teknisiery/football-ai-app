"""Shadow fair 1X2 de-vig Shin vs proporsional.

Preregistrasi R&D 2026-12-17, persetujuan Ery memasang shadow.
Uji offline 915 match: Shin membantu 1X2 (Brier -0,001030,
logloss -0,002103, CI90 tidak mencakup nol) tetapi memperburuk
Correct Score, jadi Shin hanya untuk probabilitas fair 1X2.
Definisi beku persis uji: q=1/odds, S=sum(q); bila S<=1 pakai
proporsional; selain itu selesaikan z Shin via biseksi 100 iterasi
p_i=(sqrt(z^2+4(1-z)q_i^2/S)-z)/(2(1-z)), lalu normalisasi.
Baseline pembanding de-vig proporsional q/S. Hanya pencatatan
Paper Rp0; keputusan, stake, threshold, dan gate produksi tidak
berubah. Target n>=1300 complete prospektif settle; metrik utama
selisih Brier 1X2 Shin-proporsional berpasangan (negatif = Shin
lebih baik), sekunder selisih logloss.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

TARGET_N = 1300
_WIB = timezone(timedelta(hours=7))
SHIN_VERSION = "shin-1x2-shadow-v1-20261217"
SHIN_RULE = "shin_devig_1x2_vs_proportional_bisect100"

SHIN_1X2_COLUMNS = [
    "shin1x2_version", "shin1x2_rule", "shin1x2_snapshot_at_utc",
    "shin1x2_kickoff_utc", "shin1x2_status", "shin1x2_status_reason",
    "shin1x2_odds_home", "shin1x2_odds_draw", "shin1x2_odds_away",
    "shin1x2_overround", "shin1x2_z",
    "shin1x2_p_home", "shin1x2_p_draw", "shin1x2_p_away",
    "shin1x2_p_home_prop", "shin1x2_p_draw_prop",
    "shin1x2_p_away_prop", "shin1x2_stake_hypothetical",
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


def proportional_probs(odds):
    q = [1.0 / o for o in odds]
    total = sum(q)
    return [x / total for x in q]


def shin_probs(odds):
    """Probabilitas Shin + z; persis rumus uji offline 2026-12-17."""
    q = [1.0 / o for o in odds]
    total = sum(q)
    if total <= 1.0:
        return proportional_probs(odds), 0.0

    def probs(z):
        return [(math.sqrt(z * z + 4 * (1 - z) * x * x / total) - z)
                / (2 * (1 - z)) for x in q]

    lo, hi = 0.0, 0.999999
    for _ in range(100):
        mid = (lo + hi) / 2
        if sum(probs(mid)) > 1:
            lo = mid
        else:
            hi = mid
    z = (lo + hi) / 2
    p = probs(z)
    mass = sum(p)
    return [x / mass for x in p], z


def _odds(summary, row):
    merged = {**summary, **row}
    odds = []
    market = summary.get("market_odds_1x2") or row.get(
        "market_odds_1x2")
    for key in ("home", "draw", "away"):
        value = None
        if isinstance(market, dict):
            value = _num(market.get(key))
        if value is None:
            value = _num(merged.get(f"market_odds_1x2_{key}"))
        odds.append(value)
    if any(o is None or o <= 1.0 for o in odds):
        return None
    return odds


def compute_shin_1x2_shadow(summary, row=None, kickoff_time=None,
                            now=None):
    summary, row = summary or {}, row or {}
    merged = {**summary, **row}
    now_utc = _parse_time(now, timezone.utc) if now is not None \
        else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_utc = _parse_time(
        kickoff_time or merged.get("kickoff_time")
        or merged.get("kickoff_utc"))
    odds = _odds(summary, row)
    stamps = {}
    for name, keys in (
            ("odds", ("odds_snapshot_at", "odds_snapshot_at_utc")),
            ("stats", ("stats_snapshot_at", "stats_snapshot_at_utc")),
            ("mentalitas", ("mentalitas_snapshot_at",
                            "mentalitas_snapshot_at_utc")),
            ("besoccer", ("besoccer_snapshot_at_utc",
                          "besoccer_snapshot_at"))):
        stamps[name] = next(
            (_parse_time(merged.get(k), timezone.utc) for k in keys
             if _parse_time(merged.get(k), timezone.utc)), None)
    missing = [name for name, value in (
        ("kickoff", kickoff_utc), ("odds_1x2", odds))
        if value is None]
    for name, stamp in stamps.items():
        if stamp is None:
            missing.append(f"{name}_snapshot_at")
        elif kickoff_utc and stamp >= kickoff_utc:
            missing.append(f"{name}_after_kickoff")
    if kickoff_utc is not None and now_utc >= kickoff_utc:
        status = "after_kickoff"
        reason = "snapshot_at_or_after_kickoff"
        if missing:
            reason += ";missing:" + ",".join(missing)
    elif missing:
        status, reason = "incomplete", "missing:" + ",".join(missing)
    else:
        status, reason = "complete", None
    p_shin = p_prop = None
    z = overround = None
    if odds:
        p_shin, z = shin_probs(odds)
        p_prop = proportional_probs(odds)
        overround = sum(1.0 / o for o in odds)
    out = {column: None for column in SHIN_1X2_COLUMNS}
    out.update({
        "shin1x2_version": SHIN_VERSION, "shin1x2_rule": SHIN_RULE,
        "shin1x2_snapshot_at_utc": _iso(now_utc),
        "shin1x2_kickoff_utc": _iso(kickoff_utc),
        "shin1x2_status": status, "shin1x2_status_reason": reason,
        "shin1x2_overround": overround, "shin1x2_z": z,
        "shin1x2_stake_hypothetical": 0.0,
    })
    if odds:
        for key, value in zip(("home", "draw", "away"), odds):
            out[f"shin1x2_odds_{key}"] = value
        for key, value in zip(("home", "draw", "away"), p_shin):
            out[f"shin1x2_p_{key}"] = value
        for key, value in zip(("home", "draw", "away"), p_prop):
            out[f"shin1x2_p_{key}_prop"] = value
    return out


def evaluate_shin_1x2_shadow(history_df, pending_df=None,
                             dataset_df=None):
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "shin1x2_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            if _text(row.get("shin1x2_version")) != SHIN_VERSION:
                continue
            uid = _text(row.get("match_uid")) or "|".join(str(
                row.get(k)) for k in ("home_team", "away_team",
                                      "shin1x2_kickoff_utc"))
            old = records.get(uid, {})
            records[uid] = {"row": row, "pending_source":
                            old.get("pending_source", False)
                            or kind == "pending"}
    counts = {"complete": 0, "incomplete": 0, "after_kickoff": 0}
    pending, settled = [], []
    for record in records.values():
        row = record["row"]
        status = _text(row.get("shin1x2_status")) or "incomplete"
        if status in counts:
            counts[status] += 1
        if status != "complete":
            continue
        p_shin = [_num(row.get(f"shin1x2_p_{k}"))
                  for k in ("home", "draw", "away")]
        p_prop = [_num(row.get(f"shin1x2_p_{k}_prop"))
                  for k in ("home", "draw", "away")]
        entry = {
            "match": f"{row.get('home_team')} vs {row.get('away_team')}",
            "kickoff_utc": _text(row.get("shin1x2_kickoff_utc")),
            "p_shin": p_shin, "p_prop": p_prop,
            "z": _num(row.get("shin1x2_z")),
            "overround": _num(row.get("shin1x2_overround")),
        }
        home, away = _num(row.get("home_goals")), \
            _num(row.get("away_goals"))
        if home is not None and away is not None \
                and None not in p_shin and None not in p_prop:
            home, away = int(home), int(away)
            idx = 0 if home > away else 1 if home == away else 2
            y = [1.0 if i == idx else 0.0 for i in range(3)]
            entry.update({
                "ft": f"{home}-{away}",
                "outcome": ("H", "D", "A")[idx],
                "brier": sum((p - t) ** 2
                             for p, t in zip(p_shin, y)),
                "brier_prop": sum((p - t) ** 2
                                  for p, t in zip(p_prop, y)),
                "logloss": -math.log(max(p_shin[idx], 1e-15)),
                "logloss_prop": -math.log(max(p_prop[idx], 1e-15)),
            })
            settled.append(entry)
        elif record["pending_source"]:
            pending.append(dict(entry, ft=None))
    settled.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))
    pending.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))

    def mean(key, rows=settled):
        vals = [e[key] for e in rows if e.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    def diff(key, base):
        rows = [e for e in settled if e.get(key) is not None
                and e.get(base) is not None]
        if not rows:
            return None, 0
        return (sum(e[key] - e[base] for e in rows) / len(rows),
                len(rows))

    brier_diff, _ = diff("brier", "brier_prop")
    ll_diff, _ = diff("logloss", "logloss_prop")
    n = len(settled)
    return {
        "version": SHIN_VERSION, "rule": SHIN_RULE,
        "total_snapshot_n": len(records),
        "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "pending_n": len(pending), "settled_n": n,
        "target_n": TARGET_N, "sample_progress": f"{n}/{TARGET_N}",
        "sample_gate_met": n >= TARGET_N,
        "brier": mean("brier"), "brier_prop": mean("brier_prop"),
        "brier_diff_shin_minus_prop": brier_diff,
        "logloss": mean("logloss"),
        "logloss_prop": mean("logloss_prop"),
        "logloss_diff_shin_minus_prop": ll_diff,
        "gates": {
            "n>=1300_complete_settle": n >= TARGET_N,
            "brier_beats_prop": bool(
                brier_diff is not None and brier_diff < 0),
            "logloss_beats_prop": bool(
                ll_diff is not None and ll_diff < 0),
        },
        "settled": settled, "pending": pending,
    }
