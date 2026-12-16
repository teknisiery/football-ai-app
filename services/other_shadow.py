"""Shadow odds Other 3-<5 + UNDER (preregistrasi Ery 2026-12-15).

Kandidat prospektif: odds Correct Score Other exact 3 <= odds < 5
pada snapshot Save Pending sebelum kickoff dan arah OU aplikasi
UNDER. Hanya pencatatan: keputusan, threshold, stake OU/AH produksi
tidak berubah; hipotesis veto dicatat stake shadow Rp0. AH sekunder
(Paper tetap). Metrik utama ROI flat arah UNDER dalam stratum +
CI90 bootstrap cluster liga; sekunder Brier model vs pasar dan CLV
disesuaikan garis close_quality valid. Lihat pertama n=100,
keputusan paling cepat n=200 kandidat settle.
"""
from __future__ import annotations

import math
import random
import statistics
from datetime import datetime, timedelta, timezone
from typing import Optional

OTHER_SHADOW_VERSION = "other-3-5-under-shadow-v1-20261215"
OTHER_SHADOW_RULE = "3<=odds_other<5_and_ou_under_flat100k_veto0"
OTHER_MIN, OTHER_MAX = 3.0, 5.0
OTHER_STAKE = 100000.0
OTHER_MIN_SETTLED = 200
OTHER_FIRST_LOOK = 100
_WIB = timezone(timedelta(hours=7))
OTHER_SHADOW_COLUMNS = [
    "other_shadow_version", "other_shadow_rule",
    "other_shadow_snapshot_at_utc", "other_shadow_kickoff_utc",
    "other_shadow_status", "other_shadow_status_reason",
    "other_shadow_candidate", "other_shadow_decision",
    "other_shadow_odds_other", "other_shadow_odds_other_source",
    "other_shadow_ou_side", "other_shadow_ou_line",
    "other_shadow_ou_over_odds", "other_shadow_ou_under_odds",
    "other_shadow_ou_selected_odds", "other_shadow_ou_ev",
    "other_shadow_p_model", "other_shadow_p_rd",
    "other_shadow_p_market", "other_shadow_confidence_rd",
    "other_shadow_ah_side", "other_shadow_ah_line_internal",
    "other_shadow_ah_display_line", "other_shadow_ah_home_odds",
    "other_shadow_ah_away_odds", "other_shadow_ah_selected_odds",
    "other_shadow_ah_ev", "other_shadow_odds_source",
    "other_shadow_odds_bookmaker",
    "other_shadow_odds_snapshot_at_utc",
    "other_shadow_stats_source", "other_shadow_stats_snapshot_at_utc",
    "other_shadow_stake_hypothetical", "other_shadow_veto_stake",
    "other_shadow_production_recommendation",
    "other_shadow_production_stake",
]
_STATUSES = ("complete", "incomplete", "after_kickoff")
_LABELS = ("FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE")


def _num(v):
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _prob(v):
    out = _num(v)
    if out is not None and 1.0 < out <= 100.0:
        out /= 100.0
    return out if out is not None and 0.0 <= out <= 1.0 else None


def _odds(v):
    out = _num(v)
    return out if out is not None and out > 1.0 else None


def _text(v):
    if v is None:
        return None
    text = str(v).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") else None


def _bool(v):
    if isinstance(v, bool):
        return v
    n = _num(v)
    if n is not None:
        return bool(n)
    t = _text(v)
    return {"true": True, "1": True, "yes": True,
            "false": False, "0": False, "no": False}.get(
                t.lower()) if t else None


def _parse_time(v, naive_timezone=_WIB):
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
        parsed = parsed.replace(tzinfo=naive_timezone)
    return parsed.astimezone(timezone.utc)


def _iso(parsed):
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if parsed else None


def _first(sources, keys):
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in keys:
            if _text(source.get(key)) is not None:
                return source.get(key), key
    return None, None


def _odds_other(summary, row, cs_odds):
    for source in (cs_odds, summary.get("cs_odds"), row, summary):
        if not isinstance(source, dict):
            continue
        for key in ("OTHER", "Other", "other", "odds_other_all",
                    "odds_other", "cs_odds_other", "other_shadow_odds_other"):
            value = _odds(source.get(key))
            if value is not None:
                return value, key
    return None, None


def compute_other_shadow(summary, row=None, cs_odds=None,
                         kickoff_time=None, now=None) -> dict:
    summary, row = summary or {}, row or {}
    now_utc = _parse_time(now, timezone.utc) if now is not None \
        else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_utc = _parse_time(
        kickoff_time or row.get("kickoff_time") or summary.get("kickoff_time"))
    side_raw = _text(summary.get("ou_model_direction")) \
        or _text(summary.get("ou_pred")) or _text(row.get("ou_model_direction"))
    side = side_raw.upper() if side_raw and side_raw.upper() in (
        "OVER", "UNDER") else None
    if side is None:
        rec = str(summary.get("recommendation") or "").upper()
        side = "OVER" if "OVER" in rec else "UNDER" if "UNDER" in rec else None

    def pick(keys, fn=_num):
        raw, _ = _first((row, summary), keys)
        return fn(raw)

    line = pick(("ou_model_line", "ou_line", "current_ou"))
    over_odds = pick(("ou_over_odds", "current_over_odds", "over_odds"), _odds)
    under_odds = pick(("ou_under_odds", "current_under_odds", "under_odds"), _odds)
    selected = under_odds if side == "UNDER" else over_odds if side == "OVER" \
        else pick(("ou_selected_odds",), _odds)
    odds_other, other_source = _odds_other(summary, row, cs_odds)
    cc = summary.get("confidence_calibration_shadow")
    cc = cc if isinstance(cc, dict) and not cc.get("error") else {}
    if _text(cc.get("cc_ou_side")) and str(cc.get("cc_ou_side")).upper() != side:
        cc = {}
    p_model = _prob(cc.get("cc_ou_p_model_raw")) \
        or _prob(summary.get("ou_prob_selected")) \
        or _prob(row.get("ou_prob_selected"))
    p_rd = _prob(cc.get("cc_ou_confidence_shadow")) \
        or _prob(summary.get("confidence_ou_rd")) \
        or _prob(row.get("confidence_ou"))
    p_market = _prob(cc.get("cc_ou_p_market_devig"))
    if p_market is None and over_odds and under_odds and side:
        inv_o, inv_u = 1 / over_odds, 1 / under_odds
        p_market = (inv_u if side == "UNDER" else inv_o) / (inv_o + inv_u)
    ev = pick(("ou_selected_ev", "ou_ev_under" if side == "UNDER"
               else "ou_ev_over"))
    ah_side_raw = _text(summary.get("ah_model_side")) or _text(row.get("ah_model_side"))
    ah_side = ah_side_raw.upper() if ah_side_raw and \
        ah_side_raw.upper() in ("HOME", "AWAY") else None
    ah_line = pick(("ah_line", "ah_line_internal"))
    ah_display = pick(("ah_display_line",))
    if ah_display is None and ah_line is not None and ah_side:
        ah_display = -ah_line if ah_side == "HOME" else ah_line
    ah_home = pick(("ah_home_odds",), _odds)
    ah_away = pick(("ah_away_odds",), _odds)
    ah_selected = pick(("ah_selected_odds",), _odds) or (
        ah_home if ah_side == "HOME" else ah_away if ah_side == "AWAY" else None)
    ah_ev = pick(("ah_selected_ev",))
    odds_source = _text(row.get("odds_source")) or _text(summary.get("odds_source"))
    odds_bookmaker = _text(row.get("odds_bookmaker")) \
        or _text(summary.get("odds_bookmaker"))
    odds_at_raw, _ = _first((row, summary), (
        "odds_snapshot_at", "odds_snapshot_utc", "ou_current_snapshot_at"))
    odds_at = _parse_time(odds_at_raw, timezone.utc)
    stats_source = _text(row.get("stats_source")) or _text(summary.get("stats_source"))
    stats_at_raw, _ = _first((row, summary), (
        "stats_snapshot_at", "stats_snapshot_at_utc"))
    # Baris lama tertukar: timestamp nyangkut di stats_source.
    if stats_at_raw is None and stats_source and "T" in stats_source:
        stats_at_raw, stats_source = stats_source, "unknown_swapped_legacy"
    stats_at = _parse_time(stats_at_raw, timezone.utc)

    missing = [name for name, value in (
        ("odds_other", odds_other), ("ou_side", side), ("ou_line", line),
        ("ou_over_odds", over_odds), ("ou_under_odds", under_odds),
        ("ou_selected_odds", selected), ("ou_ev", ev),
        ("p_model", p_model), ("p_rd", p_rd), ("p_market", p_market),
        ("kickoff", kickoff_utc), ("odds_source", odds_source),
        ("odds_snapshot_at", odds_at)) if value is None]
    if kickoff_utc and odds_at and odds_at >= kickoff_utc:
        missing.append("provenance_before_kickoff")
    ah_missing = ah_side is None or ah_display is None or ah_selected is None
    if kickoff_utc is not None and now_utc >= kickoff_utc:
        status, reason = "after_kickoff", "snapshot_at_or_after_kickoff"
        if missing:
            reason += ";missing:" + ",".join(missing)
    elif missing:
        status, reason = "incomplete", "missing:" + ",".join(missing)
    else:
        status = "complete"
        reason = "ah_secondary_missing" if ah_missing else None
    candidate = bool(status == "complete" and side == "UNDER"
                     and OTHER_MIN <= odds_other < OTHER_MAX)
    out = {column: None for column in OTHER_SHADOW_COLUMNS}
    out.update({
        "other_shadow_version": OTHER_SHADOW_VERSION,
        "other_shadow_rule": OTHER_SHADOW_RULE,
        "other_shadow_snapshot_at_utc": _iso(now_utc),
        "other_shadow_kickoff_utc": _iso(kickoff_utc),
        "other_shadow_status": status,
        "other_shadow_status_reason": reason,
        "other_shadow_candidate": candidate if status == "complete" else None,
        "other_shadow_decision": ("CANDIDATE" if candidate else "NO_CANDIDATE")
        if status == "complete" else None,
        "other_shadow_odds_other": odds_other,
        "other_shadow_odds_other_source": other_source,
        "other_shadow_ou_side": side,
        "other_shadow_ou_line": line,
        "other_shadow_ou_over_odds": over_odds,
        "other_shadow_ou_under_odds": under_odds,
        "other_shadow_ou_selected_odds": selected,
        "other_shadow_ou_ev": ev,
        "other_shadow_p_model": p_model,
        "other_shadow_p_rd": p_rd,
        "other_shadow_p_market": p_market,
        "other_shadow_confidence_rd": p_rd,
        "other_shadow_ah_side": ah_side,
        "other_shadow_ah_line_internal": ah_line,
        "other_shadow_ah_display_line": ah_display,
        "other_shadow_ah_home_odds": ah_home,
        "other_shadow_ah_away_odds": ah_away,
        "other_shadow_ah_selected_odds": ah_selected,
        "other_shadow_ah_ev": ah_ev,
        "other_shadow_odds_source": odds_source,
        "other_shadow_odds_bookmaker": odds_bookmaker,
        "other_shadow_odds_snapshot_at_utc": _iso(odds_at),
        "other_shadow_stats_source": stats_source,
        "other_shadow_stats_snapshot_at_utc": _iso(stats_at),
        "other_shadow_stake_hypothetical": OTHER_STAKE if candidate else 0.0,
        "other_shadow_veto_stake": 0.0,
        "other_shadow_production_recommendation": _text(summary.get("recommendation")),
        "other_shadow_production_stake": _num(summary.get("stake")),
    })
    return out


def _settle_margin(margin, odds, stake=OTHER_STAKE):
    if margin is None or _odds(odds) is None or not stake:
        return None, None, None
    # margin kuarter: dua sub-garis margin +/-0,25
    if abs((margin * 4) % 2) == 1:
        parts = [(margin - 0.25, .5), (margin + 0.25, .5)]
    else:
        parts = [(margin, 1.0)]
    profit = outcome = 0.0
    results = []
    for sub, weight in parts:
        if sub > 0:
            results.append("WIN"); profit += stake * weight * (odds - 1); outcome += weight
        elif sub == 0:
            results.append("PUSH"); outcome += .5 * weight
        else:
            results.append("LOSE"); profit -= stake * weight
    label = ("FULL WIN" if all(r == "WIN" for r in results) else
             "FULL LOSE" if all(r == "LOSE" for r in results) else
             "PUSH" if all(r == "PUSH" for r in results) else
             "HALF WIN" if "WIN" in results else "HALF LOSE")
    return round(profit, 2), label, outcome


def settle_other_shadow(home, away, side, line, odds, stake=OTHER_STAKE):
    home, away, line = _num(home), _num(away), _num(line)
    if None in (home, away, line) or side not in ("OVER", "UNDER"):
        return None, None, None
    total = int(home) + int(away)
    margin = total - line if side == "OVER" else line - total
    return _settle_margin(margin, odds, stake)


def _entry(row):
    if _text(row.get("other_shadow_version")) != OTHER_SHADOW_VERSION:
        return None
    home, away = _text(row.get("home_team")), _text(row.get("away_team"))
    status = _text(row.get("other_shadow_status"))
    return {
        "match": f"{home} vs {away}" if home and away else
        (_text(row.get("match_uid")) or "Match tanpa nama"),
        "league_name": _text(row.get("league_name")) or "unknown",
        "kickoff_utc": _text(row.get("other_shadow_kickoff_utc")),
        "snapshot_at": _text(row.get("other_shadow_snapshot_at_utc")),
        "status": status if status in _STATUSES else "incomplete",
        "status_reason": _text(row.get("other_shadow_status_reason")),
        "candidate": _bool(row.get("other_shadow_candidate")),
        "odds_other": _odds(row.get("other_shadow_odds_other")),
        "side": _text(row.get("other_shadow_ou_side")),
        "line": _num(row.get("other_shadow_ou_line")),
        "odds": _odds(row.get("other_shadow_ou_selected_odds")),
        "ev": _num(row.get("other_shadow_ou_ev")),
        "p_model": _prob(row.get("other_shadow_p_model")),
        "p_rd": _prob(row.get("other_shadow_p_rd")),
        "p_market": _prob(row.get("other_shadow_p_market")),
        "confidence_rd": _prob(row.get("other_shadow_confidence_rd")),
        "ah_side": _text(row.get("other_shadow_ah_side")),
        "ah_display_line": _num(row.get("other_shadow_ah_display_line")),
        "ah_odds": _odds(row.get("other_shadow_ah_selected_odds")),
        "odds_source": _text(row.get("other_shadow_odds_source")),
        "odds_snapshot_at": _text(row.get("other_shadow_odds_snapshot_at_utc")),
    }


def _is_candidate(e):
    return bool(e["status"] == "complete" and e["candidate"]
                and e["side"] == "UNDER" and e["odds_other"] is not None
                and OTHER_MIN <= e["odds_other"] < OTHER_MAX
                and e["line"] is not None and e["odds"] is not None)


def _close_clv(entry, row):
    kickoff = _parse_time(entry.get("kickoff_utc"), timezone.utc)
    record = _parse_time(_text(row.get("close_ou_record_at_utc"))
                         or row.get("close_ou_record_at"), timezone.utc)
    if kickoff is None or record is None:
        return None, "unknown", None
    minutes = (kickoff - record).total_seconds() / 60
    quality = ("after_kickoff" if minutes < 0 else "exact_kickoff"
               if minutes == 0 else "valid" if minutes <= 30 else
               "early_30_60m" if minutes <= 60 else "stale_gt_60m")
    close_over, close_under = _odds(row.get("close_over_odds")), _odds(row.get("close_under_odds"))
    if quality != "valid" or not close_over or not close_under:
        return None, quality, minutes
    inv_o, inv_u = 1 / close_over, 1 / close_under
    p_close = inv_u / (inv_o + inv_u)  # kandidat selalu UNDER
    return p_close * (entry["odds"] - 1) - (1 - p_close), quality, minutes


def _cluster_ci90(settled):
    if len(settled) < 2:
        return None, None, 0
    clusters = {}
    for e in settled:
        clusters.setdefault(e["league_name"], []).append(e["profit"] / OTHER_STAKE)
    leagues = list(clusters)
    if len(leagues) < 2:
        return None, None, len(leagues)
    rng = random.Random(20261215)
    means = []
    for _ in range(2000):
        units = []
        for _ in leagues:
            units.extend(clusters[rng.choice(leagues)])
        means.append(sum(units) / len(units))
    means.sort()
    return means[int(.05 * len(means))], means[int(.95 * len(means)) - 1], len(leagues)


def evaluate_other_shadow(history_df, pending_df=None, dataset_df=None) -> dict:
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "other_shadow_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            entry = _entry(row)
            if entry is None:
                continue
            uid = _text(row.get("match_uid")) or f"{entry['match']}|{entry['kickoff_utc']}"
            old = records.get(uid, {})
            records[uid] = {"entry": entry, "row": row,
                            "pending_source": old.get("pending_source", False)
                            or kind == "pending"}
    counts = {s: 0 for s in _STATUSES}
    noncandidate = 0
    pending, settled = [], []
    for record in records.values():
        entry, row = dict(record["entry"]), record["row"]
        counts[entry["status"]] += 1
        if entry["status"] == "complete" and not entry["candidate"]:
            noncandidate += 1
        if not _is_candidate(entry):
            continue
        home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
        if home is not None and away is not None:
            profit, label, outcome = settle_other_shadow(
                home, away, entry["side"], entry["line"], entry["odds"])
            if label is None:
                continue
            clv, quality, minutes = _close_clv(entry, row)
            ah_profit = ah_label = None
            if entry["ah_side"] in ("HOME", "AWAY") \
                    and entry["ah_display_line"] is not None and entry["ah_odds"]:
                diff = int(home) - int(away)
                margin = (diff if entry["ah_side"] == "HOME" else -diff) \
                    + entry["ah_display_line"]
                ah_profit, ah_label, _ = _settle_margin(margin, entry["ah_odds"])
            entry.update(home_goals=int(home), away_goals=int(away),
                         result=label, profit=profit,
                         outcome_fraction=outcome, clv_adj=clv,
                         close_quality=quality,
                         close_minutes_before_kickoff=minutes,
                         ah_profit=ah_profit, ah_result=ah_label,
                         veto_profit=0.0)
            settled.append(entry)
        elif record["pending_source"]:
            entry.update(result=None, profit=None, outcome_fraction=None,
                         clv_adj=None, ah_profit=None)
            pending.append(entry)
    settled.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))
    n = len(settled)
    profits = [e["profit"] for e in settled]
    units = [p / OTHER_STAKE for p in profits]
    roi = sum(units) / n if n else None
    roi_se = (statistics.stdev(units) / math.sqrt(n)) if n >= 2 else None
    ci_low, ci_high, cluster_n = _cluster_ci90(settled)
    paired = [e for e in settled if e["p_model"] is not None and e["p_market"] is not None]
    brier_model = sum((e["p_model"] - e["outcome_fraction"]) ** 2 for e in paired) / len(paired) if paired else None
    brier_market = sum((e["p_market"] - e["outcome_fraction"]) ** 2 for e in paired) / len(paired) if paired else None
    rd = [e for e in settled if e["p_rd"] is not None and e["p_market"] is not None]
    brier_rd = sum((e["p_rd"] - e["outcome_fraction"]) ** 2 for e in rd) / len(rd) if rd else None
    clvs = [e["clv_adj"] for e in settled if e["clv_adj"] is not None]
    ah = [e["ah_profit"] for e in settled if e.get("ah_profit") is not None]
    label_counts = {label: sum(e["result"] == label for e in settled) for label in _LABELS}
    return {
        "version": OTHER_SHADOW_VERSION, "rule": OTHER_SHADOW_RULE,
        "total_snapshot_n": len(records), "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "noncandidate_n": noncandidate,
        "candidate_pending_n": len(pending), "candidate_settled_n": n,
        "min_settled": OTHER_MIN_SETTLED, "first_look_n": OTHER_FIRST_LOOK,
        "sample_gate_met": n >= OTHER_MIN_SETTLED,
        "first_look_met": n >= OTHER_FIRST_LOOK,
        **{label.lower().replace(" ", "_"): label_counts[label] for label in _LABELS},
        "w": label_counts["FULL WIN"] + .5 * label_counts["HALF WIN"],
        "p": label_counts["PUSH"] + .5 * label_counts["HALF WIN"] + .5 * label_counts["HALF LOSE"],
        "l": label_counts["FULL LOSE"] + .5 * label_counts["HALF LOSE"],
        "stake_per_bet": OTHER_STAKE, "modal": OTHER_STAKE * n,
        "profit": float(sum(profits)), "roi": roi, "roi_se": roi_se,
        "roi_ci90_cluster_low": ci_low, "roi_ci90_cluster_high": ci_high,
        "cluster_league_n": cluster_n,
        "brier_n": len(paired), "brier_model": brier_model,
        "brier_market": brier_market,
        "brier_diff_model_minus_market": (
            brier_model - brier_market if None not in (brier_market, brier_model) else None),
        "brier_rd": brier_rd,
        "clv_adj_n": len(clvs),
        "clv_adj_mean": sum(clvs) / len(clvs) if clvs else None,
        "ah_n": len(ah), "ah_profit_flat": float(sum(ah)) if ah else None,
        "ah_roi_flat": sum(ah) / (OTHER_STAKE * len(ah)) if ah else None,
        "veto_profit": 0.0,
        "pending_matches": pending, "settled_matches": settled,
    }
