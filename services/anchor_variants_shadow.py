"""Shadow anchor bobot terbalik + Dixon-Coles xG anchor80 + line shopping.

Preregistrasi R&D 2026-12-16, persetujuan Ery memasang shadow.
Definisi beku persis uji rd-gagasan-20261216:
- Anchor terbalik: bobot model XGB-shrink 0,10 garis <=2,5;
  0,20 garis 2,75; 0,25 garis >=3,0; sisanya pasar de-vig.
- DC xG shrinkage: lambda att/def dari xG/xGA All Season 65% +
  Last 5 35% (geometrik), shrinkage 30% ke prior liga/2,
  rho -0,10 grid 0-10; blend 80% pasar + 20% DC.
- Line shopping: snapshot harga Sbobet/Crown OU/AH di samping
  Bet365 bila kolektor menyediakannya, provenance timestamp UTC;
  TIDAK masuk gate komplit, tidak mengubah keputusan/stake.
Semua hanya pencatatan Paper Rp0, EV>2% flat hipotetis Rp100.000,
target n>=1300 complete prospektif settle, metrik utama selisih
Brier fraksional blend-pasar (positif = lebih buruk), gerbang
sekunder ROI flat >0 + CLV disesuaikan garis >0.
"""
from __future__ import annotations

import math
import statistics
from datetime import datetime, timedelta, timezone

TARGET_N = 1300
STAKE = 100000.0
EV_THRESHOLD = 0.02
_WIB = timezone(timedelta(hours=7))

AVR_VERSION = "anchor-reverse-shadow-v1-20261216"
AVR_RULE = "xgb_shrink_w010_le25_w020_275_w025_ge30_ev2_flat100k"
DCA_VERSION = "dc-xg-anchor80-shadow-v1-20261216"
DCA_RULE = "dc_xg_as65_l5_35_shrink30_rho-010_anchor80_ev2_flat100k"
LS_VERSION = "line-shopping-shadow-v1-20261216"

_FIELDS = ("version", "rule", "snapshot_at_utc", "kickoff_utc",
           "status", "status_reason", "p_model_over", "p_market_over",
           "p_blend_over", "side", "line", "over_odds", "under_odds",
           "selected_odds", "ev_blend", "decision",
           "stake_hypothetical")
AVR_COLUMNS = [f"avr_{f}" for f in _FIELDS] + ["avr_model_weight"]
DCA_COLUMNS = [f"dca_{f}" for f in _FIELDS] + [
    "dca_lambda_home", "dca_lambda_away"]
LS_COLUMNS = [
    "ls_version", "ls_snapshot_at_utc", "ls_kickoff_utc", "ls_status",
    "ls_status_reason", "ls_source", "ls_odds_snapshot_at_utc",
    "ls_bet365_ou_line", "ls_bet365_over_odds", "ls_bet365_under_odds",
    "ls_sbobet_ou_line", "ls_sbobet_over_odds", "ls_sbobet_under_odds",
    "ls_crown_ou_line", "ls_crown_over_odds", "ls_crown_under_odds",
    "ls_bet365_ah_line", "ls_bet365_ah_home_odds",
    "ls_bet365_ah_away_odds", "ls_sbobet_ah_line",
    "ls_sbobet_ah_home_odds", "ls_sbobet_ah_away_odds",
    "ls_crown_ah_line", "ls_crown_ah_home_odds",
    "ls_crown_ah_away_odds", "ls_best_over_bookmaker",
    "ls_best_over_odds", "ls_best_under_bookmaker",
    "ls_best_under_odds", "ls_best_over_gain_vs_bet365",
    "ls_best_under_gain_vs_bet365",
]
ANCHOR_VARIANTS_COLUMNS = AVR_COLUMNS + DCA_COLUMNS + LS_COLUMNS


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


def _weight(line):
    return 0.10 if line <= 2.5 else 0.20 if line <= 2.75 else 0.25


def _dc_lambda(att, opp_xga, att5, opp5, league_avg):
    vals = [_num(v) for v in (att, opp_xga, att5, opp5, league_avg)]
    if any(v is None for v in vals):
        return None
    att, opp_xga, att5, opp5, league_avg = vals
    base = math.sqrt(max(att, 0.05) * max(opp_xga, 0.05))
    base5 = math.sqrt(max(att5, 0.05) * max(opp5, 0.05))
    raw = math.exp(0.65 * math.log(base) + 0.35 * math.log(base5))
    prior = min(max(league_avg, 1.5), 4.0) / 2
    return math.exp(0.70 * math.log(raw) + 0.30 * math.log(prior))


def _poisson_pmf(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def _dc_p_over(lam_home, lam_away, line, rho=-0.10):
    grid = [[_poisson_pmf(h, lam_home) * _poisson_pmf(a, lam_away)
             for a in range(11)] for h in range(11)]
    grid[0][0] *= 1 - lam_home * lam_away * rho
    grid[0][1] *= 1 + lam_home * rho
    grid[1][0] *= 1 + lam_away * rho
    grid[1][1] *= 1 - rho
    total_mass = sum(max(c, 0.0) for row in grid for c in row)
    if total_mass <= 0:
        return None

    def score(total):
        frac = line - math.floor(line)
        if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
            def one(bound):
                return 1.0 if total > bound else 0.5 \
                    if total == bound else 0.0
            return (one(line - 0.25) + one(line + 0.25)) / 2
        return 1.0 if total > line else 0.5 if total == line else 0.0

    p = sum(max(grid[h][a], 0.0) * score(h + a)
            for h in range(11) for a in range(11)) / total_mass
    return min(max(p, 0.01), 0.99)


def _base_inputs(summary, row, kickoff_time, now):
    summary, row = summary or {}, row or {}
    merged = {**summary, **row}
    now_utc = _parse_time(now, timezone.utc) if now is not None \
        else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_utc = _parse_time(
        kickoff_time or merged.get("kickoff_time")
        or merged.get("kickoff_utc"))
    xsa = summary.get("xgb_shrink_anchor_shadow") or {}
    if not isinstance(xsa, dict) or "error" in xsa:
        xsa = {}
    line = _num(xsa.get("xsa_line")) or _num(merged.get("current_ou")) \
        or _num(merged.get("ou_line"))
    over = _num(xsa.get("xsa_over_odds")) \
        or _num(merged.get("current_over_odds"))
    under = _num(xsa.get("xsa_under_odds")) \
        or _num(merged.get("current_under_odds"))
    p_market = _num(xsa.get("xsa_p_market_over"))
    if p_market is None and over and under and over > 1 and under > 1:
        inv_o, inv_u = 1 / over, 1 / under
        p_market = inv_o / (inv_o + inv_u)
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
    return merged, xsa, now_utc, kickoff_utc, line, over, under, \
        p_market, stamps


def _finish(prefix, version, rule, now_utc, kickoff_utc, p_model,
            p_market, p_blend, line, over, under, stamps, extra):
    missing = [name for name, value in (
        ("kickoff", kickoff_utc), ("line", line),
        ("over_odds", over), ("under_odds", under),
        ("p_blend", p_blend)) if value is None]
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
    side = ev = selected = None
    if p_blend is not None and over and under:
        ev_over = p_blend * (over - 1) - (1 - p_blend)
        ev_under = (1 - p_blend) * (under - 1) - p_blend
        if ev_over >= ev_under:
            side, ev, selected = "OVER", ev_over, over
        else:
            side, ev, selected = "UNDER", ev_under, under
    decision = None
    if status == "complete":
        decision = "BET" if ev is not None and ev > EV_THRESHOLD \
            else "NO_BET"
    out = {
        f"{prefix}_version": version, f"{prefix}_rule": rule,
        f"{prefix}_snapshot_at_utc": _iso(now_utc),
        f"{prefix}_kickoff_utc": _iso(kickoff_utc),
        f"{prefix}_status": status,
        f"{prefix}_status_reason": reason,
        f"{prefix}_p_model_over": p_model,
        f"{prefix}_p_market_over": p_market,
        f"{prefix}_p_blend_over": p_blend,
        f"{prefix}_side": side, f"{prefix}_line": line,
        f"{prefix}_over_odds": over, f"{prefix}_under_odds": under,
        f"{prefix}_selected_odds": selected,
        f"{prefix}_ev_blend": ev, f"{prefix}_decision": decision,
        f"{prefix}_stake_hypothetical":
            STAKE if decision == "BET" else 0.0,
    }
    out.update(extra)
    return out


def compute_anchor_variants_shadow(summary, row=None,
                                   kickoff_time=None, now=None):
    merged, xsa, now_utc, kickoff_utc, line, over, under, \
        p_market, stamps = _base_inputs(summary, row, kickoff_time, now)
    # Anchor terbalik memakai p_model XGB-shrink snapshot xsa.
    p_xgb = _num(xsa.get("xsa_p_model_over")) \
        or _num(merged.get("xsa_p_model_over"))
    weight = _weight(line) if line is not None else None
    p_avr = (1 - weight) * p_market + weight * p_xgb \
        if None not in (weight, p_market, p_xgb) else None
    out = _finish("avr", AVR_VERSION, AVR_RULE, now_utc, kickoff_utc,
                  p_xgb, p_market, p_avr, line, over, under, stamps,
                  {"avr_model_weight": weight})
    # Dixon-Coles xG shrinkage dari kolom stats snapshot.
    lam_home = _dc_lambda(
        merged.get("home_xg"), merged.get("away_xga"),
        merged.get("last5_home_xg"), merged.get("last5_away_xga"),
        merged.get("league_avg_goals"))
    lam_away = _dc_lambda(
        merged.get("away_xg"), merged.get("home_xga"),
        merged.get("last5_away_xg"), merged.get("last5_home_xga"),
        merged.get("league_avg_goals"))
    p_dc = _dc_p_over(lam_home, lam_away, line) \
        if None not in (lam_home, lam_away, line) else None
    p_dca = 0.8 * p_market + 0.2 * p_dc \
        if None not in (p_market, p_dc) else None
    out.update(_finish(
        "dca", DCA_VERSION, DCA_RULE, now_utc, kickoff_utc, p_dc,
        p_market, p_dca, line, over, under, stamps,
        {"dca_lambda_home": lam_home, "dca_lambda_away": lam_away}))
    out.update(compute_line_shopping_snapshot(
        summary, row=row, kickoff_time=kickoff_time, now=now))
    return out


def compute_line_shopping_snapshot(summary, row=None,
                                   kickoff_time=None, now=None):
    """Harga bandar kedua dari kolektor; kosong = incomplete shadow.

    Kolektor mengisi kolom ls_sbobet_*/ls_crown_* + ls_source +
    ls_odds_snapshot_at_utc pada CSV odds. Tanpa itu status
    incomplete dan gate komplit produksi TIDAK terpengaruh.
    """
    merged, _xsa, now_utc, kickoff_utc, line, over, under, \
        _p_market, _stamps = _base_inputs(summary, row, kickoff_time,
                                          now)
    out = {column: None for column in LS_COLUMNS}
    odds_at = _parse_time(merged.get("ls_odds_snapshot_at_utc")
                          or merged.get("ls_odds_snapshot_at"),
                          timezone.utc)
    out.update({
        "ls_version": LS_VERSION,
        "ls_snapshot_at_utc": _iso(now_utc),
        "ls_kickoff_utc": _iso(kickoff_utc),
        "ls_source": _text(merged.get("ls_source")),
        "ls_odds_snapshot_at_utc": _iso(odds_at),
        "ls_bet365_ou_line": line,
        "ls_bet365_over_odds": over,
        "ls_bet365_under_odds": under,
        "ls_bet365_ah_line": _num(merged.get("ah_line"))
        or _num(merged.get("current_ah")),
        "ls_bet365_ah_home_odds": _num(merged.get("ah_home_odds")),
        "ls_bet365_ah_away_odds": _num(merged.get("ah_away_odds")),
    })
    for book in ("sbobet", "crown"):
        for suffix in ("ou_line", "over_odds", "under_odds",
                       "ah_line", "ah_home_odds", "ah_away_odds"):
            out[f"ls_{book}_{suffix}"] = _num(
                merged.get(f"ls_{book}_{suffix}"))
    # Harga terbaik hanya pada garis OU sama dengan Bet365.
    for side_name, bet365 in (("over", over), ("under", under)):
        candidates = [("Bet365", bet365)] if bet365 else []
        for book in ("sbobet", "crown"):
            book_line = out[f"ls_{book}_ou_line"]
            book_odds = out[f"ls_{book}_{side_name}_odds"]
            if book_odds and book_odds > 1 and line is not None \
                    and book_line is not None \
                    and abs(book_line - line) < 1e-9:
                candidates.append((book.capitalize(), book_odds))
        if candidates:
            best_book, best_odds = max(candidates, key=lambda c: c[1])
            out[f"ls_best_{side_name}_bookmaker"] = best_book
            out[f"ls_best_{side_name}_odds"] = best_odds
            if bet365:
                out[f"ls_best_{side_name}_gain_vs_bet365"] = \
                    best_odds / bet365 - 1
    missing = []
    if kickoff_utc is None:
        missing.append("kickoff")
    if odds_at is None:
        missing.append("ls_odds_snapshot_at")
    elif kickoff_utc and odds_at >= kickoff_utc:
        missing.append("ls_odds_after_kickoff")
    if not out["ls_source"]:
        missing.append("ls_source")
    for book in ("sbobet", "crown"):
        if out[f"ls_{book}_over_odds"] is None \
                and out[f"ls_{book}_under_odds"] is None:
            missing.append(f"{book}_ou_odds")
    if kickoff_utc is not None and now_utc >= kickoff_utc:
        out["ls_status"] = "after_kickoff"
        out["ls_status_reason"] = "snapshot_at_or_after_kickoff"
        if missing:
            out["ls_status_reason"] += ";missing:" + ",".join(missing)
    elif missing:
        out["ls_status"] = "incomplete"
        out["ls_status_reason"] = "missing:" + ",".join(missing)
    else:
        out["ls_status"] = "complete"
        out["ls_status_reason"] = None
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
    kickoff = _parse_time(_text(row.get("kickoff_time"))
                          or entry.get("kickoff_utc"))
    close_at = _parse_time(_text(row.get("close_ou_record_at_utc"))
                           or row.get("close_ou_record_at"),
                           timezone.utc)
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
    p_close = p_close_over if entry["side"] == "OVER" \
        else 1 - p_close_over
    return p_close * (entry["odds"] - 1) - (1 - p_close), quality, \
        minutes


def _evaluate(prefix, version, rule, history_df, pending_df=None,
              dataset_df=None):
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or f"{prefix}_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            if _text(row.get(f"{prefix}_version")) != version:
                continue
            uid = _text(row.get("match_uid")) or "|".join(str(
                row.get(k)) for k in ("home_team", "away_team",
                                      f"{prefix}_kickoff_utc"))
            old = records.get(uid, {})
            records[uid] = {"row": row, "pending_source":
                            old.get("pending_source", False)
                            or kind == "pending"}
    counts = {"complete": 0, "incomplete": 0, "after_kickoff": 0}
    pending, settled = [], []
    for record in records.values():
        row = record["row"]
        status = _text(row.get(f"{prefix}_status")) or "incomplete"
        if status in counts:
            counts[status] += 1
        if status != "complete":
            continue
        entry = {
            "match": f"{row.get('home_team')} vs {row.get('away_team')}",
            "kickoff_utc": _text(row.get(f"{prefix}_kickoff_utc")),
            "side": _text(row.get(f"{prefix}_side")),
            "line": _num(row.get(f"{prefix}_line")),
            "odds": _num(row.get(f"{prefix}_selected_odds")),
            "ev": _num(row.get(f"{prefix}_ev_blend")),
            "decision": _text(row.get(f"{prefix}_decision")),
            "p_model": _num(row.get(f"{prefix}_p_model_over")),
            "p_market": _num(row.get(f"{prefix}_p_market_over")),
            "p_blend": _num(row.get(f"{prefix}_p_blend_over")),
        }
        home, away = _num(row.get("home_goals")), \
            _num(row.get("away_goals"))
        if home is not None and away is not None \
                and entry["line"] is not None:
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
            pending.append(dict(entry, ft=None, profit=None,
                                clv_adj=None))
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
    diff = (b_blend - b_market) \
        if None not in (b_market, b_blend) else None
    clvs = [e["clv_adj"] for e in bets if e.get("clv_adj") is not None]
    clv_mean = sum(clvs) / len(clvs) if clvs else None
    return {
        "version": version, "rule": rule,
        "total_snapshot_n": len(records),
        "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "pending_n": len(pending), "settled_n": n,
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
            "roi_flat_positive": bool(roi is not None and roi > 0),
            "clv_adj_positive": bool(
                clv_mean is not None and clv_mean > 0),
        },
        "settled": settled, "pending": pending,
    }


def evaluate_anchor_reverse_shadow(history_df, pending_df=None,
                                   dataset_df=None):
    return _evaluate("avr", AVR_VERSION, AVR_RULE, history_df,
                     pending_df=pending_df, dataset_df=dataset_df)


def evaluate_dc_anchor_shadow(history_df, pending_df=None,
                              dataset_df=None):
    return _evaluate("dca", DCA_VERSION, DCA_RULE, history_df,
                     pending_df=pending_df, dataset_df=dataset_df)


def evaluate_line_shopping(history_df, pending_df=None,
                           dataset_df=None):
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "ls_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            if _text(row.get("ls_version")) != LS_VERSION:
                continue
            uid = _text(row.get("match_uid")) or "|".join(str(
                row.get(k)) for k in ("home_team", "away_team",
                                      "ls_kickoff_utc"))
            old = records.get(uid, {})
            records[uid] = {"row": row, "pending_source":
                            old.get("pending_source", False)
                            or kind == "pending"}
    counts = {"complete": 0, "incomplete": 0, "after_kickoff": 0}
    gains_over, gains_under, best_books = [], [], {}
    for record in records.values():
        row = record["row"]
        status = _text(row.get("ls_status")) or "incomplete"
        if status in counts:
            counts[status] += 1
        if status != "complete":
            continue
        for side_name, gains in (("over", gains_over),
                                 ("under", gains_under)):
            gain = _num(row.get(f"ls_best_{side_name}_gain_vs_bet365"))
            if gain is not None:
                gains.append(gain)
            book = _text(row.get(f"ls_best_{side_name}_bookmaker"))
            if book:
                best_books[book] = best_books.get(book, 0) + 1
    return {
        "version": LS_VERSION, "total_snapshot_n": len(records),
        "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "gain_over_n": len(gains_over),
        "gain_over_mean": (sum(gains_over) / len(gains_over)
                           if gains_over else None),
        "gain_under_n": len(gains_under),
        "gain_under_mean": (sum(gains_under) / len(gains_under)
                            if gains_under else None),
        "best_bookmaker_counts": best_books,
        "target_n": TARGET_N,
    }
