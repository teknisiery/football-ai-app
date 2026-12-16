"""AH V3 residual Paper Shadow (preregistrasi Ery 2026-12-14).

Satu kandidat beku untuk memperbaiki bias split lambda AH produksi
(rasio xG saja, tanpa keunggulan kandang dan tanpa xGA lawan; audit
workspace/review/ah-audit-perbaikan-20261214.md):

- Lambda home/away xGA-aware dari xG/xGA All Season + Last 5:
  raw_home = rata-rata((home_xg_as + away_xga_as)/2,
                        (home_xg_l5 + away_xga_l5)/2), raw_away simetris.
- Home advantage eksplisit tetap 0,35 gol (prior audit, dibekukan
  sebelum data prospektif; tidak diestimasi ulang dari data berjalan):
  margin digeser +0,35 lalu kedua lambda diskalakan ke total lambda
  model OU produksi (expected_goal) agar total gol tidak berubah.
- Probabilitas AH exact grid Dixon-Coles rho -0,1 (sama produksi),
  garis internal snapshot (positif = home memberi voor, sudah
  diselesaikan dari favorit 1X2 oleh decide_ah).
- Keputusan paper: probabilitas fraksional blend 80% pasar de-vig +
  20% V3; kategori menang/push/kalah blend memakai probabilitas push
  V3. Sisi EV blend tertinggi; BET paper bila EV blend > 2%, stake
  hipotetis flat Rp100.000. Stake nyata selalu Rp0.
- Snapshot exact dibekukan saat Save Pending sebelum kickoff beserta
  provenance, fitur, dan daftar missing. Snapshot incomplete /
  after_kickoff dicatat tetapi dikeluarkan dari evaluator.
- Metrik utama: selisih Brier fraksional berpasangan blend vs pasar
  perspektif HOME pada semua match paper complete settle (bukan hanya
  taruhan, agar bebas bias seleksi sisi). Gerbang sekunder: ROI flat
  paper > 0 dan CLV disesuaikan garis (close_quality valid 1-30 menit (exact_kickoff terpisah)
  sebelum kickoff) > 0. Sampel menuju 700 paper settle.

Paper AH produksi, rekomendasi tampil, dan keputusan produksi tidak
diubah modul ini. Mentalitas/BeSoccer/PPG tidak masuk V3 (belum
terbukti menambah nilai pada audit).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Optional

try:
    from services.provenance import resolve_stats_provenance
except Exception:  # redeploy sebagian: modul lama belum punya helper
    resolve_stats_provenance = None

AH_V3_VERSION = "ah-v3-residual-paper-v1-20261214"
AH_V3_RULE = ("lambda_xga_aware_as_l5_home_adv_0.35_dc_rho_-0.1_"
              "blend80_market_20_v3_ev_blend_gt_2pct_paper_flat100k")
AH_V3_HOME_ADVANTAGE = 0.35
AH_V3_RHO = -0.1
AH_V3_MARKET_WEIGHT = 0.8
AH_V3_MODEL_WEIGHT = 0.2
AH_V3_EV_THRESHOLD = 0.02
AH_V3_STAKE_HYPOTHETICAL = 100000.0
AH_V3_MIN_SAMPLE = 700
AH_V3_MAX_GOALS = 10
_WIB = timezone(timedelta(hours=7))

_FEATURES = (
    "home_xg_as", "home_xga_as", "away_xg_as", "away_xga_as",
    "home_xg_l5", "home_xga_l5", "away_xg_l5", "away_xga_l5",
)
AH_V3_COLUMNS = [
    "ah_v3_version", "ah_v3_rule", "ah_v3_snapshot_at_utc",
    "ah_v3_kickoff_utc", "ah_v3_status", "ah_v3_status_reason",
    "ah_v3_missing_features",
    "ah_v3_odds_source", "ah_v3_odds_bookmaker",
    "ah_v3_odds_snapshot_at_utc", "ah_v3_stats_source",
    "ah_v3_stats_snapshot_at_utc",
] + [f"ah_v3_{f}" for f in _FEATURES] + [
    "ah_v3_lambda_total", "ah_v3_lambda_home", "ah_v3_lambda_away",
    "ah_v3_home_advantage", "ah_v3_rho",
    "ah_v3_market_weight", "ah_v3_model_weight", "ah_v3_ev_threshold",
    "ah_v3_line_internal", "ah_v3_home_odds", "ah_v3_away_odds",
    "ah_v3_p_v3_home_win", "ah_v3_p_v3_push", "ah_v3_p_v3_home_lose",
    "ah_v3_p_v3_home_fractional", "ah_v3_p_market_home_fractional",
    "ah_v3_p_blend_home_fractional",
    "ah_v3_ev_blend_home", "ah_v3_ev_blend_away",
    "ah_v3_side", "ah_v3_display_line", "ah_v3_odds",
    "ah_v3_p_cover", "ah_v3_p_push", "ah_v3_p_lose",
    "ah_v3_p_v3_fractional", "ah_v3_p_market_fractional",
    "ah_v3_confidence", "ah_v3_ev", "ah_v3_decision",
    "ah_v3_stake_hypothetical", "ah_v3_stake_real",
]


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _prob(value) -> Optional[float]:
    out = _num(value)
    return out if out is not None and 0.0 <= out <= 1.0 else None


def _text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") else None


def _parse_time_utc(value, naive_timezone=_WIB):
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


def _iso_utc(value, naive_timezone=_WIB):
    parsed = _parse_time_utc(value, naive_timezone=naive_timezone)
    if parsed is None:
        return None
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _get(row, *keys):
    for key in keys:
        if isinstance(row, dict) and row.get(key) is not None:
            return row.get(key)
    return None


def _feature(row, name):
    aliases = {
        "home_xg_as": ("home_xg_as", "home_xg"),
        "home_xga_as": ("home_xga_as", "home_xga"),
        "away_xg_as": ("away_xg_as", "away_xg"),
        "away_xga_as": ("away_xga_as", "away_xga"),
        "home_xg_l5": ("home_xg_l5", "last5_home_xg"),
        "home_xga_l5": ("home_xga_l5", "last5_home_xga"),
        "away_xg_l5": ("away_xg_l5", "last5_away_xg"),
        "away_xga_l5": ("away_xga_l5", "last5_away_xga"),
    }[name]
    return _num(_get(row, f"ah_v3_{name}", *aliases))


def ah_v3_lambdas(features, lambda_total=None):
    """Lambda V3 xGA-aware + home advantage, diskalakan ke total.

    features: dict 8 nilai xG/xGA AS+L5. Mengembalikan
    (lambda_home, lambda_away, lambda_total) atau None bila fitur
    tidak lengkap/tidak positif.
    """
    vals = {f: _num(features.get(f)) for f in _FEATURES}
    if any(v is None or v < 0 for v in vals.values()):
        return None
    raw_home = 0.5 * (
        (vals["home_xg_as"] + vals["away_xga_as"]) / 2.0
        + (vals["home_xg_l5"] + vals["away_xga_l5"]) / 2.0)
    raw_away = 0.5 * (
        (vals["away_xg_as"] + vals["home_xga_as"]) / 2.0
        + (vals["away_xg_l5"] + vals["home_xga_l5"]) / 2.0)
    # Home advantage eksplisit: geser margin +0,35, total raw tetap.
    adj_home = max(0.05, raw_home + AH_V3_HOME_ADVANTAGE / 2.0)
    adj_away = max(0.05, raw_away - AH_V3_HOME_ADVANTAGE / 2.0)
    total = _num(lambda_total)
    if total is None or total <= 0:
        total = adj_home + adj_away
    scale = total / (adj_home + adj_away)
    return adj_home * scale, adj_away * scale, total


def _poisson_pmf(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def ah_v3_cover_probs(lambda_home, lambda_away, line):
    """(p_home_win, p_push, p_home_lose) fraksional exact garis AH.

    Grid Dixon-Coles rho -0,1 dinormalisasi; garis kuarter di-split
    dua sub-garis berbobot 0,5 (push kuarter = setengah push).
    """
    line = _num(line)
    if line is None or lambda_home is None or lambda_away is None:
        return None
    diff_probs = {}
    total = 0.0
    for h in range(AH_V3_MAX_GOALS + 1):
        for a in range(AH_V3_MAX_GOALS + 1):
            prob = (_poisson_pmf(h, lambda_home)
                    * _poisson_pmf(a, lambda_away))
            if h == 0 and a == 0:
                prob *= (1 - lambda_home * lambda_away * AH_V3_RHO)
            elif h == 1 and a == 0:
                prob *= (1 + lambda_away * AH_V3_RHO)
            elif h == 0 and a == 1:
                prob *= (1 + lambda_home * AH_V3_RHO)
            elif h == 1 and a == 1:
                prob *= (1 - AH_V3_RHO)
            prob = max(0.0, prob)
            diff_probs[h - a] = diff_probs.get(h - a, 0.0) + prob
            total += prob
    if total <= 0:
        return None
    diff_probs = {d: p / total for d, p in diff_probs.items()}
    base = math.floor(line)
    rem = round(line - base, 2)
    if rem == 0.25:
        sub_lines = [(float(base), 0.5), (base + 0.5, 0.5)]
    elif rem == 0.75:
        sub_lines = [(base + 0.5, 0.5), (base + 1.0, 0.5)]
    else:
        sub_lines = [(line, 1.0)]
    p_win = p_push = p_lose = 0.0
    for sub, weight in sub_lines:
        p_win += weight * sum(p for d, p in diff_probs.items() if d > sub)
        p_lose += weight * sum(p for d, p in diff_probs.items() if d < sub)
        if float(sub).is_integer():
            p_push += weight * diff_probs.get(int(sub), 0.0)
    norm = p_win + p_push + p_lose
    if norm <= 0:
        return None
    return p_win / norm, p_push / norm, p_lose / norm


def _devig_pair(odds_a, odds_b):
    a, b = _num(odds_a), _num(odds_b)
    if not a or not b or a <= 1 or b <= 1:
        return None, None
    pa, pb = 1.0 / a, 1.0 / b
    return pa / (pa + pb), pb / (pa + pb)


def _blend_categories(p_blend_fractional, p_push):
    """Kategori blend dari probabilitas fraksional + push V3."""
    if p_blend_fractional is None or p_push is None:
        return None
    win = p_blend_fractional - 0.5 * p_push
    lose = 1.0 - win - p_push
    if win < -1e-9 or lose < -1e-9:
        return None
    return max(0.0, win), p_push, max(0.0, lose)


def compute_ah_v3_shadow(feature_row=None, summary=None,
                         kickoff_time=None, now=None):
    """Snapshot AH V3 Paper Shadow; tidak mengubah summary produksi."""
    feature_row = feature_row if isinstance(feature_row, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    now_utc = _parse_time_utc(now, naive_timezone=timezone.utc) \
        if now is not None else datetime.now(timezone.utc)
    kickoff_raw = kickoff_time or _get(
        feature_row, "kickoff_time", "ah_v3_kickoff_utc") \
        or summary.get("kickoff_time")
    kickoff_utc = _parse_time_utc(kickoff_raw)
    features = {f: _feature(feature_row, f) for f in _FEATURES}
    missing = [f for f, v in features.items() if v is None or v < 0]
    line = _num(_get(summary, "ah_line")
                if summary.get("ah_line") is not None
                else _get(feature_row, "ah_v3_line_internal", "ah_line"))
    home_odds = _num(summary.get("ah_home_odds")
                     if summary.get("ah_home_odds") is not None
                     else _get(feature_row, "ah_v3_home_odds",
                               "ah_home_odds"))
    away_odds = _num(summary.get("ah_away_odds")
                     if summary.get("ah_away_odds") is not None
                     else _get(feature_row, "ah_v3_away_odds",
                               "ah_away_odds"))
    lambda_total_in = _num(summary.get("expected_goal")
                           if summary.get("expected_goal") is not None
                           else _get(feature_row, "ah_v3_lambda_total",
                                     "expected_goal"))
    lambdas = ah_v3_lambdas(features, lambda_total_in) \
        if not missing else None
    cats = ah_v3_cover_probs(lambdas[0], lambdas[1], line) \
        if lambdas and line is not None else None
    p_market_home, p_market_away = _devig_pair(home_odds, away_odds)
    p_v3_home_frac = cats[0] + 0.5 * cats[1] if cats else None
    p_blend_home_frac = (
        AH_V3_MARKET_WEIGHT * p_market_home
        + AH_V3_MODEL_WEIGHT * p_v3_home_frac
        if p_market_home is not None and p_v3_home_frac is not None
        else None)
    blend_home = _blend_categories(
        p_blend_home_frac, cats[1] if cats else None)
    blend_away = _blend_categories(
        1.0 - p_blend_home_frac if p_blend_home_frac is not None else None,
        cats[1] if cats else None)
    ev_home = (blend_home[0] * home_odds + blend_home[1] - 1.0
               if blend_home and home_odds and home_odds > 1 else None)
    ev_away = (blend_away[0] * away_odds + blend_away[1] - 1.0
               if blend_away and away_odds and away_odds > 1 else None)
    reasons = list(missing)
    if line is None:
        reasons.append("ah_line")
    if not home_odds or home_odds <= 1 or not away_odds or away_odds <= 1:
        reasons.append("ah_odds")
    if cats is None and not missing and line is not None:
        reasons.append("categories")
    if ev_home is None or ev_away is None:
        if "ev_blend" not in reasons:
            reasons.append("ev_blend")
    if kickoff_utc is None:
        reasons.append("kickoff")
    if kickoff_utc and now_utc > kickoff_utc:
        status = "after_kickoff"
    elif reasons:
        status = "incomplete"
    else:
        status = "complete"
    side = odds = ev = confidence = None
    p_cover = p_push = p_lose = None
    p_v3_frac = p_market_frac = None
    decision = None
    stake = 0.0
    if ev_home is not None and ev_away is not None:
        side = "HOME" if ev_home >= ev_away else "AWAY"
        if side == "HOME":
            odds, ev = home_odds, ev_home
            p_cover, p_push, p_lose = blend_home
            p_v3_frac, p_market_frac = p_v3_home_frac, p_market_home
            confidence = p_blend_home_frac
        else:
            odds, ev = away_odds, ev_away
            p_cover, p_push, p_lose = blend_away
            p_v3_frac = 1.0 - p_v3_home_frac
            p_market_frac = p_market_away
            confidence = 1.0 - p_blend_home_frac
        if status == "complete":
            decision = "BET" if ev > AH_V3_EV_THRESHOLD else "NO BET"
            stake = AH_V3_STAKE_HYPOTHETICAL if decision == "BET" else 0.0
    out = {c: None for c in AH_V3_COLUMNS}
    out.update({
        "ah_v3_version": AH_V3_VERSION,
        "ah_v3_rule": AH_V3_RULE,
        "ah_v3_snapshot_at_utc": _iso_utc(now_utc, timezone.utc),
        "ah_v3_kickoff_utc": _iso_utc(kickoff_utc, timezone.utc),
        "ah_v3_status": status,
        "ah_v3_status_reason": ",".join(reasons) or None,
        "ah_v3_missing_features": ",".join(missing) or None,
        "ah_v3_odds_source": _text(_get(
            feature_row, "ah_v3_odds_source", "odds_source")),
        "ah_v3_odds_bookmaker": _text(_get(
            feature_row, "ah_v3_odds_bookmaker", "odds_bookmaker")),
        "ah_v3_odds_snapshot_at_utc": _iso_utc(_get(
            feature_row, "ah_v3_odds_snapshot_at_utc",
            "odds_snapshot_at"), timezone.utc),
        # Baris lama tertukar: timestamp di stats_source dibaca
        # sebagai snapshot, sumber tidak dikarang.
        "ah_v3_stats_source": _text(_get(
            feature_row, "ah_v3_stats_source")) or (
            resolve_stats_provenance(feature_row)["stats_source"]
            if resolve_stats_provenance is not None
            else _text(_get(feature_row, "stats_source"))),
        "ah_v3_stats_snapshot_at_utc": _iso_utc(_get(
            feature_row, "ah_v3_stats_snapshot_at_utc") or (
            resolve_stats_provenance(feature_row)["stats_snapshot_at"]
            if resolve_stats_provenance is not None
            else _get(feature_row, "stats_snapshot_at")), timezone.utc),
        "ah_v3_lambda_total": lambdas[2] if lambdas else lambda_total_in,
        "ah_v3_lambda_home": lambdas[0] if lambdas else None,
        "ah_v3_lambda_away": lambdas[1] if lambdas else None,
        "ah_v3_home_advantage": AH_V3_HOME_ADVANTAGE,
        "ah_v3_rho": AH_V3_RHO,
        "ah_v3_market_weight": AH_V3_MARKET_WEIGHT,
        "ah_v3_model_weight": AH_V3_MODEL_WEIGHT,
        "ah_v3_ev_threshold": AH_V3_EV_THRESHOLD,
        "ah_v3_line_internal": line,
        "ah_v3_home_odds": home_odds,
        "ah_v3_away_odds": away_odds,
        "ah_v3_p_v3_home_win": cats[0] if cats else None,
        "ah_v3_p_v3_push": cats[1] if cats else None,
        "ah_v3_p_v3_home_lose": cats[2] if cats else None,
        "ah_v3_p_v3_home_fractional": p_v3_home_frac,
        "ah_v3_p_market_home_fractional": p_market_home,
        "ah_v3_p_blend_home_fractional": p_blend_home_frac,
        "ah_v3_ev_blend_home": ev_home,
        "ah_v3_ev_blend_away": ev_away,
        "ah_v3_side": side,
        "ah_v3_display_line": (
            -line if side == "HOME" else line if side == "AWAY"
            else None) if line is not None else None,
        "ah_v3_odds": odds,
        "ah_v3_p_cover": p_cover,
        "ah_v3_p_push": p_push,
        "ah_v3_p_lose": p_lose,
        "ah_v3_p_v3_fractional": p_v3_frac,
        "ah_v3_p_market_fractional": p_market_frac,
        "ah_v3_confidence": confidence,
        "ah_v3_ev": ev,
        "ah_v3_decision": decision,
        "ah_v3_stake_hypothetical": stake,
        "ah_v3_stake_real": 0.0,
    })
    for name in _FEATURES:
        out[f"ah_v3_{name}"] = features[name]
    return out


def _fractional_outcome(side, line, home_goals, away_goals):
    line = _num(line)
    if line is None or home_goals is None or away_goals is None:
        return None
    base = math.floor(line)
    rem = round(line - base, 2)
    if rem == 0.25:
        sub_lines = (float(base), base + 0.5)
    elif rem == 0.75:
        sub_lines = (base + 0.5, base + 1.0)
    else:
        sub_lines = (line,)
    scores = []
    for part in sub_lines:
        margin = (home_goals - away_goals) - part
        if side == "AWAY":
            margin = -margin
        scores.append(1.0 if margin > 0 else 0.5 if margin == 0 else 0.0)
    return sum(scores) / len(scores)


def _profit_fractional(outcome, odds, stake):
    if outcome is None or not odds or odds <= 1:
        return None
    multiplier = {1.0: odds, 0.75: (odds + 1) / 2, 0.5: 1.0,
                  0.25: 0.5, 0.0: 0.0}.get(round(float(outcome), 2))
    return stake * (multiplier - 1.0) if multiplier is not None else None


def _close_quality(kickoff_time, record_at):
    kickoff = _parse_time_utc(kickoff_time)
    record = _parse_time_utc(record_at, naive_timezone=timezone.utc)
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


def _records(df):
    if df is None or getattr(df, "empty", True):
        return []
    return [r.to_dict() for _, r in df.iterrows()]


def evaluate_ah_v3_shadow(history_df, pending_df=None, dataset_df=None):
    """Evaluator AH V3: Brier utama vs pasar, ROI flat, CLV adj valid."""
    seen = {}
    for df in (pending_df, dataset_df, history_df):
        for row in _records(df):
            if row.get("ah_v3_version") != AH_V3_VERSION:
                continue
            seen[_text(row.get("match_uid")) or str(id(row))] = row
    counts = {"complete": 0, "incomplete": 0, "after_kickoff": 0}
    pending = settled = bets = no_bets = 0
    brier_blend = brier_market = 0.0
    brier_n = 0
    profit = modal = 0.0
    w = p = l = 0.0
    clv_values = []
    weeks = set()
    for row in seen.values():
        status = str(row.get("ah_v3_status") or "")
        if status in counts:
            counts[status] += 1
        if status != "complete":
            continue
        home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
        if home is None or away is None:
            pending += 1
            continue
        settled += 1
        kickoff = _parse_time_utc(
            row.get("ah_v3_kickoff_utc") or row.get("kickoff_time"))
        if kickoff is not None:
            iso = kickoff.isocalendar()
            weeks.add((iso[0], iso[1]))
        outcome_home = _fractional_outcome(
            "HOME", row.get("ah_v3_line_internal"),
            int(home), int(away))
        p_blend = _prob(row.get("ah_v3_p_blend_home_fractional"))
        p_market = _prob(row.get("ah_v3_p_market_home_fractional"))
        if outcome_home is not None and p_blend is not None \
                and p_market is not None:
            brier_blend += (p_blend - outcome_home) ** 2
            brier_market += (p_market - outcome_home) ** 2
            brier_n += 1
        if row.get("ah_v3_decision") == "NO BET":
            no_bets += 1
        if row.get("ah_v3_decision") != "BET":
            continue
        bets += 1
        stake = _num(row.get("ah_v3_stake_hypothetical")) or 0.0
        modal += stake
        outcome = _fractional_outcome(
            str(row.get("ah_v3_side") or "").upper(),
            row.get("ah_v3_line_internal"), int(home), int(away))
        if outcome is not None:
            w += {1.0: 1.0, 0.75: 0.5}.get(round(outcome, 2), 0.0)
            p += {0.75: 0.5, 0.5: 1.0, 0.25: 0.5}.get(
                round(outcome, 2), 0.0)
            l += {0.25: 0.5, 0.0: 1.0}.get(round(outcome, 2), 0.0)
        gained = _profit_fractional(
            outcome, _num(row.get("ah_v3_odds")), stake)
        if gained is not None:
            profit += gained
        quality, _minutes = _close_quality(
            _text(row.get("kickoff_time")) or row.get("ah_v3_kickoff_utc"),
            _text(row.get("close_ah_record_at_utc")) or row.get("close_ah_record_at"))
        p_close_home, p_close_away = _devig_pair(
            row.get("close_ah_home_odds"), row.get("close_ah_away_odds"))
        side = str(row.get("ah_v3_side") or "").upper()
        p_close = p_close_home if side == "HOME" else \
            p_close_away if side == "AWAY" else None
        odds = _num(row.get("ah_v3_odds"))
        if quality == "valid" and p_close is not None \
                and odds and odds > 1:
            clv_values.append(p_close * (odds - 1.0) - (1.0 - p_close))
    brier_diff = ((brier_blend - brier_market) / brier_n
                  if brier_n else None)
    roi = profit / modal if modal else None
    clv_mean = sum(clv_values) / len(clv_values) if clv_values else None
    return {
        "version": AH_V3_VERSION,
        "total_snapshot_n": len(seen),
        "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "pending_n": pending,
        "settled_n": settled,
        "bets": bets,
        "no_bets": no_bets,
        "w": w, "p": p, "l": l,
        "brier_n": brier_n,
        "brier_blend": brier_blend / brier_n if brier_n else None,
        "brier_market": brier_market / brier_n if brier_n else None,
        "brier_diff_blend_minus_market": brier_diff,
        "profit_flat": profit,
        "modal_flat": modal,
        "roi_flat": roi,
        "clv_adj_n": len(clv_values),
        "clv_adj_mean": clv_mean,
        "weeks_n": len(weeks),
        "min_sample": AH_V3_MIN_SAMPLE,
        "sample_progress": settled / AH_V3_MIN_SAMPLE,
        "gates": {
            "sample_700": settled >= AH_V3_MIN_SAMPLE,
            "brier_beats_market": bool(
                brier_diff is not None and brier_diff < 0),
            "roi_flat_positive": bool(roi is not None and roi > 0),
            "clv_adj_positive": bool(
                clv_mean is not None and clv_mean > 0),
        },
    }
