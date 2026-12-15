"""Shadow pencatatan fair odds murni tanpa pasar (2026-12-13).

Dua kandidat dibekukan sejak awal dan tidak dipilih dari data lama:
A prosedur utama (seleksi inner memilih varian penuh dengan prob
BeSoccer pada 227 match komplit settle) dan B varian penuh tanpa
prob BeSoccer. Parameter dua Poisson ridge home/away ada di
``pure_fair_odds_params.json``.

Lambda hanya dari fitur non-pasar. Odds/garis pasar snapshot disimpan
terpisah sebagai benchmark/value/CLV dan hanya menjadi titik evaluasi
AH/OU; tidak masuk fitur, lambda, atau fair odds. Shadow ini bukan
rekomendasi, keputusan, atau stake.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

try:
    from services.provenance import resolve_stats_provenance
except Exception:  # redeploy sebagian: modul lama belum punya helper
    resolve_stats_provenance = None

PURE_FAIR_ODDS_VERSION = "pure-fair-odds-shadow-v1"
_CANDIDATES = ("a", "b")
_MARKETS = ("1x2", "ah", "ou", "cs")
CS_SCORES = (
    [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2),
     (4, 0), (4, 1), (4, 2), (4, 3)]
    + [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3),
       (0, 4), (1, 4), (2, 4), (3, 4)]
    + [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
)
CS_LABELS = [f"{h}-{a}" for h, a in CS_SCORES] + ["Other"]
BANNED_FEATURE_TOKENS = (
    "odds", "ah_", "ou_", "cs_", "closing", "market", "pasar", "line")

_PARAMS = json.loads(
    (Path(__file__).with_name("pure_fair_odds_params.json"))
    .read_text(encoding="utf-8"))
FEATURES = {
    cand: list(_PARAMS["candidates"][cand]["features"])
    for cand in _CANDIDATES
}

_CANDIDATE_FIELDS = (
    "status", "variant", "alpha", "shrink", "rho", "train_n",
    "feature_provenance_json", "missing_features_json",
    "lambda_home", "lambda_away",
    "p_1x2_home", "p_1x2_draw", "p_1x2_away",
    "fair_1x2_home", "fair_1x2_draw", "fair_1x2_away",
    "ah_home_categories_json", "ah_away_categories_json",
    "ah_home_expected", "ah_away_expected",
    "fair_ah_home", "fair_ah_away",
    "balanced_ah_line_internal", "balanced_ah_home_display",
    "ou_over_categories_json", "ou_under_categories_json",
    "ou_over_expected", "ou_under_expected",
    "fair_ou_over", "fair_ou_under", "balanced_ou_line",
    "cs_probs_json", "cs_fair_odds_json",
    "cs_top1", "cs_top1_p", "cs_top1_fair",
    "cs_top2", "cs_top2_p", "cs_top2_fair",
    "cs_top3", "cs_top3_p", "cs_top3_fair",
)
PURE_FAIR_ODDS_COLUMNS = [
    "pfo_version", "pfo_snapshot_at", "pfo_kickoff_utc",
    "pfo_before_kickoff",
    # Benchmark pasar terpisah; bukan input model.
    "pfo_mkt_1x2_home_odds", "pfo_mkt_1x2_draw_odds",
    "pfo_mkt_1x2_away_odds", "pfo_mkt_ah_line_internal",
    "pfo_mkt_ah_home_odds", "pfo_mkt_ah_away_odds",
    "pfo_mkt_ou_line", "pfo_mkt_ou_over_odds",
    "pfo_mkt_ou_under_odds", "pfo_mkt_cs_odds_json",
    "pfo_mkt_source", "pfo_mkt_snapshot_at",
] + [
    f"pfo_{cand}_{field}"
    for cand in _CANDIDATES for field in _CANDIDATE_FIELDS
]


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _get(row, *names):
    if row is None:
        return None
    getter = row.get if hasattr(row, "get") else lambda _k: None
    for name in names:
        value = getter(name)
        if value is not None and str(value).strip().lower() not in (
                "", "nan", "none"):
            return value
    return None


def _parse_time(value):
    if value is None:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    if parsed.tzinfo is None:
        # kickoff_time aplikasi dan timestamp provenance CSV rutinitas:
        # kickoff WIB; provenance yang eksplisit UTC memakai offset/Z.
        parsed = parsed.replace(
            tzinfo=timezone(timedelta(hours=7)))
    return parsed.astimezone(timezone.utc)


def _form_points(value):
    chars = [c for c in str(value or "").upper() if c in "WDL"][:5]
    if not chars:
        return None
    return sum({"W": 3, "D": 1, "L": 0}[c] for c in chars)


def _side_raw(row, side):
    opp = "away" if side == "home" else "home"
    team_count = _num(_get(row, "league_team_count"))
    own_pos = _num(_get(row, f"{side}_position"))
    opp_pos = _num(_get(row, f"{opp}_position"))
    position_diff = None
    if team_count and team_count > 1 and own_pos and opp_pos:
        position_diff = ((team_count - own_pos)
                         - (team_count - opp_pos)) / (team_count - 1)
    own_form = _form_points(_get(
        row, f"{side}_form_results", f"{side}_form_league",
        f"{side}_form"))
    opp_form = _form_points(_get(
        row, f"{opp}_form_results", f"{opp}_form_league", f"{opp}_form"))
    kickoff = _parse_time(_get(row, "kickoff_time", "kickoff_wib"))
    own_last = _parse_time(_get(
        row, f"{side}_last_match_date_league",
        f"{side}_last_match_date"))
    opp_last = _parse_time(_get(
        row, f"{opp}_last_match_date_league",
        f"{opp}_last_match_date"))
    rest_diff = None
    if kickoff and own_last and opp_last:
        own_rest = min(max((kickoff.date() - own_last.date()).days, 0), 30)
        opp_rest = min(max((kickoff.date() - opp_last.date()).days, 0), 30)
        rest_diff = own_rest - opp_rest
    own_index = _num(_get(
        row, f"{side}_index", f"mentalitas_{side}_index",
        f"{side}_mentalitas_index"))
    opp_index = _num(_get(
        row, f"{opp}_index", f"mentalitas_{opp}_index",
        f"{opp}_mentalitas_index"))
    own_cov = _num(_get(
        row, f"{side}_coverage", f"mentalitas_{side}_coverage",
        f"{side}_mentalitas_coverage"))
    opp_cov = _num(_get(
        row, f"{opp}_coverage", f"mentalitas_{opp}_coverage",
        f"{opp}_mentalitas_coverage"))
    own_fatigue = _num(_get(
        row, f"{side}_matches_last_14d_league",
        f"{side}_matches_last_14d", f"mentalitas_{side}_matches_14d"))
    opp_fatigue = _num(_get(
        row, f"{opp}_matches_last_14d_league",
        f"{opp}_matches_last_14d", f"mentalitas_{opp}_matches_14d"))
    elo_own = _num(_get(row, f"besoccer_elo_{side}"))
    elo_opp = _num(_get(row, f"besoccer_elo_{opp}"))
    prob_own = _num(_get(row, f"besoccer_elo_prob_{side}"))
    prob_draw = _num(_get(row, "besoccer_elo_prob_draw"))
    prob_opp = _num(_get(row, f"besoccer_elo_prob_{opp}"))
    # Dataset mentalitas menyimpan persen; terima juga fraksi 0-1.
    def _pct(value):
        if value is None:
            return None
        return value / 100.0 if value > 1.0 else value

    return {
        "own_xg_as": _num(_get(row, f"{side}_xg_as", f"{side}_xg")),
        "opp_xga_as": _num(_get(row, f"{opp}_xga_as", f"{opp}_xga")),
        "own_xg_l5": _num(_get(
            row, f"{side}_xg_l5", f"last5_{side}_xg")),
        "opp_xga_l5": _num(_get(
            row, f"{opp}_xga_l5", f"last5_{opp}_xga")),
        "own_goals_l5": _num(_get(
            row, f"{side}_goals_l5", f"last5_{side}_avg_goals")),
        "opp_conceded_l5": _num(_get(
            row, f"{opp}_conceded_l5", f"last5_{opp}_conceded")),
        "own_ppg_as": _num(_get(
            row, f"{side}_ppg_as", f"{side}_ppg_all")),
        "opp_ppg_as": _num(_get(
            row, f"{opp}_ppg_as", f"{opp}_ppg_all")),
        "own_ppg_l5": _num(_get(
            row, f"{side}_ppg_l5", f"{side}_ppg_last5")),
        "opp_ppg_l5": _num(_get(
            row, f"{opp}_ppg_l5", f"{opp}_ppg_last5")),
        "own_o25_l5": _num(_get(
            row, f"{side}_o25_l5", f"last5_{side}_over25")),
        "opp_o25_l5": _num(_get(
            row, f"{opp}_o25_l5", f"last5_{opp}_over25")),
        "own_btts_l5": _num(_get(
            row, f"{side}_btts_l5", f"last5_{side}_btts")),
        "opp_btts_l5": _num(_get(
            row, f"{opp}_btts_l5", f"last5_{opp}_btts")),
        "position_pct_diff": position_diff,
        "form_pts5_diff": (
            own_form - opp_form
            if own_form is not None and opp_form is not None else None),
        "mental_index_diff": (
            own_index - opp_index
            if own_index is not None and opp_index is not None else None),
        "mental_coverage_diff": (
            own_cov - opp_cov
            if own_cov is not None and opp_cov is not None else None),
        "fatigue14_diff": (
            own_fatigue - opp_fatigue
            if own_fatigue is not None and opp_fatigue is not None
            else None),
        "rest_days_diff": rest_diff,
        "besoccer_elo_diff_10": (
            (elo_own - elo_opp) / 10.0
            if elo_own is not None and elo_opp is not None else None),
        "own_besoccer_tilt": _num(_get(row, f"besoccer_tilt_{side}")),
        "opp_besoccer_tilt": _num(_get(row, f"besoccer_tilt_{opp}")),
        "own_besoccer_xg": _num(_get(row, f"besoccer_xg_{side}")),
        "opp_besoccer_xg": _num(_get(row, f"besoccer_xg_{opp}")),
        "besoccer_prob_own": _pct(prob_own),
        "besoccer_prob_draw": _pct(prob_draw),
        "besoccer_prob_opp": _pct(prob_opp),
    }


def extract_pure_features(row):
    """Fitur own-vs-opponent home/away; tidak membaca kolom pasar."""
    return _side_raw(row, "home"), _side_raw(row, "away")


def _provenance(row, kickoff_utc):
    specs = {
        "stats": (("stats_source",), ("stats_snapshot_at",)),
        "mentalitas": (
            ("mentalitas_source",),
            ("mentalitas_snapshot_at", "mentalitas_snapshot_at_utc",
             "snapshot_at_utc")),
        "besoccer": (
            ("besoccer_source",),
            ("besoccer_snapshot_at_utc", "besoccer_snapshot_at")),
    }
    out = {}
    complete = True
    for name, (source_names, time_names) in specs.items():
        source = _get(row, *source_names)
        stamp_raw = _get(row, *time_names)
        swapped = False
        if name == "stats" and resolve_stats_provenance is not None:
            # 60 baris lama: timestamp nyangkut di stats_source dibaca
            # sebagai snapshot; sumber asli tertimpa, tidak dikarang,
            # tetapi bukti snapshot sebelum kickoff tetap diakui.
            resolved = resolve_stats_provenance(row)
            source = resolved["stats_source"]
            stamp_raw = resolved["stats_snapshot_at"]
            swapped = resolved["stats_provenance_swapped"]
        stamp = _parse_time(stamp_raw)
        # Timestamp provenance rutinitas dinyatakan UTC ISO. Bila tanpa
        # offset, jangan tafsirkan sebagai WIB seperti kickoff.
        if stamp_raw and not any(
                token in str(stamp_raw)
                for token in ("Z", "+", "-")):
            stamp = None
        elif stamp_raw and "T" in str(stamp_raw) and not any(
                token in str(stamp_raw)[10:]
                for token in ("Z", "+", "-")):
            try:
                stamp = datetime.fromisoformat(
                    str(stamp_raw)).replace(
                        tzinfo=timezone.utc)
            except ValueError:
                stamp = None
        before = bool(stamp and kickoff_utc and stamp < kickoff_utc)
        out[name] = {
            "source": str(source) if source else None,
            "snapshot_at_utc": stamp.isoformat() if stamp else None,
            "before_kickoff": before,
            "swapped_legacy": swapped,
        }
        complete = complete and (bool(source) or swapped) and before
    out["complete_before_kickoff"] = complete
    return out


def _lambda(candidate, side, features):
    spec = _PARAMS["candidates"][candidate]
    model = spec[side]
    eta = float(model["coef"][0])
    for i, name in enumerate(spec["features"]):
        value = features[name]
        z = (value - model["mean"][i]) / model["std"][i]
        eta += float(model["coef"][i + 1]) * z
    raw = math.exp(min(max(eta, -4.0), 2.5))
    shrink = float(spec["params"]["shrink"])
    return min(max(model["y_mean"] + shrink * (raw - model["y_mean"]),
                   0.05), 5.0)


def score_grid(lambda_home, lambda_away, rho=-0.06, max_goals=12):
    def pmf(lam):
        return [math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))
                for k in range(max_goals + 1)]

    ph, pa = pmf(lambda_home), pmf(lambda_away)
    grid = [[ph[h] * pa[a] for a in range(max_goals + 1)]
            for h in range(max_goals + 1)]
    tau = [
        [1 - lambda_home * lambda_away * rho, 1 + lambda_home * rho],
        [1 + lambda_away * rho, 1 - rho],
    ]
    for h in range(2):
        for a in range(2):
            grid[h][a] *= max(tau[h][a], 0.01)
    total = sum(sum(r) for r in grid)
    return [[value / total for value in r] for r in grid]


def _categories(margins_weights):
    out = [0.0] * 5
    for margin, weight in margins_weights:
        if margin >= 0.5 - 1e-9:
            idx = 0
        elif margin > 0:
            idx = 1
        elif abs(margin) < 1e-9:
            idx = 2
        elif margin > -0.5 + 1e-9:
            idx = 3
        else:
            idx = 4
        out[idx] += weight
    total = sum(out)
    return [value / total for value in out]


def ah_category_probs(grid, internal_line, side="home"):
    pairs = []
    for h, row in enumerate(grid):
        for a, weight in enumerate(row):
            margin = (h - a - internal_line if side == "home"
                      else a - h + internal_line)
            pairs.append((margin, weight))
    return _categories(pairs)


def ou_category_probs(grid, line, side="over"):
    pairs = []
    for h, row in enumerate(grid):
        for a, weight in enumerate(row):
            total = h + a
            margin = total - line if side == "over" else line - total
            pairs.append((margin, weight))
    return _categories(pairs)


def expected_score(categories):
    return sum(p * score for p, score in zip(
        categories, (1.0, 0.75, 0.5, 0.25, 0.0)))


def fair_odds_from_categories(categories):
    win, half_win, _push, half_loss, loss = categories
    denominator = win + 0.5 * half_win
    if denominator <= 1e-12:
        return None
    return 1.0 + (loss + 0.5 * half_loss) / denominator


def ev_from_categories(categories, odds):
    win, half_win, _push, half_loss, loss = categories
    return (odds - 1) * (win + 0.5 * half_win) - 0.5 * half_loss - loss


def _balanced_line(grid, market):
    if market == "ah":
        candidates = [x / 4 for x in range(-12, 13)]
        score = lambda line: abs(
            expected_score(ah_category_probs(grid, line, "home")) - 0.5)
    else:
        candidates = [x / 4 for x in range(2, 23)]
        score = lambda line: abs(
            expected_score(ou_category_probs(grid, line, "over")) - 0.5)
    return min(candidates, key=score)


def _market_snapshot(summary, market):
    market = market or {}
    cs_odds = market.get("cs_odds") or summary.get("cs_odds") or {}
    normalized_cs = {}
    if isinstance(cs_odds, dict):
        for label in CS_LABELS:
            value = _num(cs_odds.get(label) or cs_odds.get(
                label.replace("-", ":")) or cs_odds.get(label.upper()))
            if value and value > 1:
                normalized_cs[label] = value
    return {
        "pfo_mkt_1x2_home_odds": _num(
            market.get("x12_home") or (summary.get("market_odds_1x2") or {})
            .get("home")),
        "pfo_mkt_1x2_draw_odds": _num(
            market.get("x12_draw") or (summary.get("market_odds_1x2") or {})
            .get("draw")),
        "pfo_mkt_1x2_away_odds": _num(
            market.get("x12_away") or (summary.get("market_odds_1x2") or {})
            .get("away")),
        "pfo_mkt_ah_line_internal": _num(
            market.get("ah_line", summary.get("ah_line"))),
        "pfo_mkt_ah_home_odds": _num(
            market.get("ah_home", summary.get("ah_home_odds"))),
        "pfo_mkt_ah_away_odds": _num(
            market.get("ah_away", summary.get("ah_away_odds"))),
        "pfo_mkt_ou_line": _num(market.get("ou_line", summary.get("ou_line"))),
        "pfo_mkt_ou_over_odds": _num(
            market.get("ou_over", summary.get("over_odds"))),
        "pfo_mkt_ou_under_odds": _num(
            market.get("ou_under", summary.get("under_odds"))),
        "pfo_mkt_cs_odds_json": (
            json.dumps(normalized_cs) if normalized_cs else None),
        "pfo_mkt_source": market.get("source"),
        "pfo_mkt_snapshot_at": market.get("snapshot_at"),
    }


def compute_pure_fair_odds_shadow(row, summary=None, market=None,
                                  now=None) -> dict:
    """Snapshot A/B. Pasar hanya benchmark/titik evaluasi AH-OU."""
    summary = summary or {}
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    kickoff = _parse_time(_get(row, "kickoff_time", "kickoff_wib"))
    before = bool(kickoff and now < kickoff)
    provenance = _provenance(row, kickoff)
    home_features, away_features = extract_pure_features(row)
    benchmark = _market_snapshot(summary, market)
    out = {column: None for column in PURE_FAIR_ODDS_COLUMNS}
    out.update({
        "pfo_version": PURE_FAIR_ODDS_VERSION,
        "pfo_snapshot_at": now.astimezone(timezone.utc).isoformat(),
        "pfo_kickoff_utc": kickoff.isoformat() if kickoff else None,
        "pfo_before_kickoff": before,
        **benchmark,
    })
    for candidate in _CANDIDATES:
        spec = _PARAMS["candidates"][candidate]
        params = spec["params"]
        prefix = f"pfo_{candidate}_"
        missing = sorted({
            name for name in spec["features"]
            if home_features.get(name) is None
            or away_features.get(name) is None
        })
        out.update({
            prefix + "variant": params["variant"],
            prefix + "alpha": params["alpha"],
            prefix + "shrink": params["shrink"],
            prefix + "rho": params["rho"],
            prefix + "train_n": _PARAMS["trained_on_complete_settled"],
            prefix + "feature_provenance_json": json.dumps(
                provenance, ensure_ascii=False),
            prefix + "missing_features_json": json.dumps(missing),
        })
        if not before:
            out[prefix + "status"] = "after_kickoff"
            continue
        if missing or not provenance["complete_before_kickoff"]:
            out[prefix + "status"] = "incomplete"
            continue
        lambda_home = _lambda(candidate, "home", home_features)
        lambda_away = _lambda(candidate, "away", away_features)
        grid = score_grid(lambda_home, lambda_away, params["rho"])
        p_home = sum(grid[h][a] for h in range(13) for a in range(h))
        p_draw = sum(grid[i][i] for i in range(13))
        p_away = sum(grid[h][a] for a in range(13) for h in range(a))
        ah_line = benchmark["pfo_mkt_ah_line_internal"]
        ou_line = benchmark["pfo_mkt_ou_line"]
        ah_home = ah_away = ou_over = ou_under = None
        if ah_line is not None:
            ah_home = ah_category_probs(grid, ah_line, "home")
            ah_away = ah_category_probs(grid, ah_line, "away")
        if ou_line is not None:
            ou_over = ou_category_probs(grid, ou_line, "over")
            ou_under = ou_category_probs(grid, ou_line, "under")
        cs_probs = [grid[h][a] for h, a in CS_SCORES]
        cs_probs.append(max(0.0, 1.0 - sum(cs_probs)))
        total_cs = sum(cs_probs)
        cs_probs = [p / total_cs for p in cs_probs]
        top = sorted(range(26), key=lambda i: cs_probs[i], reverse=True)[:3]
        balanced_ah = _balanced_line(grid, "ah")
        out.update({
            prefix + "status": "complete",
            prefix + "lambda_home": lambda_home,
            prefix + "lambda_away": lambda_away,
            prefix + "p_1x2_home": p_home,
            prefix + "p_1x2_draw": p_draw,
            prefix + "p_1x2_away": p_away,
            prefix + "fair_1x2_home": 1 / p_home,
            prefix + "fair_1x2_draw": 1 / p_draw,
            prefix + "fair_1x2_away": 1 / p_away,
            prefix + "ah_home_categories_json": (
                json.dumps(ah_home) if ah_home else None),
            prefix + "ah_away_categories_json": (
                json.dumps(ah_away) if ah_away else None),
            prefix + "ah_home_expected": (
                expected_score(ah_home) if ah_home else None),
            prefix + "ah_away_expected": (
                expected_score(ah_away) if ah_away else None),
            prefix + "fair_ah_home": (
                fair_odds_from_categories(ah_home) if ah_home else None),
            prefix + "fair_ah_away": (
                fair_odds_from_categories(ah_away) if ah_away else None),
            prefix + "balanced_ah_line_internal": balanced_ah,
            prefix + "balanced_ah_home_display": -balanced_ah,
            prefix + "ou_over_categories_json": (
                json.dumps(ou_over) if ou_over else None),
            prefix + "ou_under_categories_json": (
                json.dumps(ou_under) if ou_under else None),
            prefix + "ou_over_expected": (
                expected_score(ou_over) if ou_over else None),
            prefix + "ou_under_expected": (
                expected_score(ou_under) if ou_under else None),
            prefix + "fair_ou_over": (
                fair_odds_from_categories(ou_over) if ou_over else None),
            prefix + "fair_ou_under": (
                fair_odds_from_categories(ou_under) if ou_under else None),
            prefix + "balanced_ou_line": _balanced_line(grid, "ou"),
            prefix + "cs_probs_json": json.dumps(cs_probs),
            prefix + "cs_fair_odds_json": json.dumps(
                [1 / p if p > 0 else None for p in cs_probs]),
        })
        for rank, idx in enumerate(top, 1):
            out[prefix + f"cs_top{rank}"] = CS_LABELS[idx]
            out[prefix + f"cs_top{rank}_p"] = cs_probs[idx]
            out[prefix + f"cs_top{rank}_fair"] = 1 / cs_probs[idx]
    return out


def _json_list(value):
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, list) else None


def _json_dict(value):
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _devig(odds):
    values = [_num(value) for value in odds]
    if any(value is None or value <= 1 for value in values):
        return None
    inverse = [1 / value for value in values]
    total = sum(inverse)
    return [value / total for value in inverse]


def _actual_category(margin):
    if margin >= 0.5 - 1e-9:
        return 0
    if margin > 0:
        return 1
    if abs(margin) < 1e-9:
        return 2
    if margin > -0.5 + 1e-9:
        return 3
    return 4


def _ece(pairs):
    if not pairs:
        return None
    total = 0.0
    for lo in [i / 10 for i in range(10)]:
        hi = lo + 0.1
        part = [(p, y) for p, y in pairs
                if lo <= p < hi or (hi >= 1 and p == 1)]
        if part:
            total += len(part) / len(pairs) * abs(
                sum(p for p, _ in part) / len(part)
                - sum(y for _, y in part) / len(part))
    return total


def _identity(row):
    uid = str(row.get("match_uid") or "").strip()
    if uid:
        return uid
    return (f"{row.get('home_team') or ''}|{row.get('away_team') or ''}|"
            f"{row.get('kickoff_time') or ''}")


def _rows(df):
    if df is None or getattr(df, "empty", True):
        return
    if "pfo_version" not in getattr(df, "columns", []):
        return
    for _, row in df.iterrows():
        if str(row.get("pfo_version") or "") == PURE_FAIR_ODDS_VERSION:
            yield row


def _candidate_entry(row, candidate):
    prefix = f"pfo_{candidate}_"
    if str(row.get(prefix + "status") or "") != "complete":
        return None
    return {
        "candidate": candidate,
        "match": f"{row.get('home_team') or ''} vs "
                 f"{row.get('away_team') or ''}",
        "kickoff_time": row.get("kickoff_time"),
        "lambda_home": _num(row.get(prefix + "lambda_home")),
        "lambda_away": _num(row.get(prefix + "lambda_away")),
        "p_1x2": [_num(row.get(prefix + f"p_1x2_{side}"))
                  for side in ("home", "draw", "away")],
        "ah_home": _json_list(row.get(prefix + "ah_home_categories_json")),
        "ah_away": _json_list(row.get(prefix + "ah_away_categories_json")),
        "ou_over": _json_list(row.get(prefix + "ou_over_categories_json")),
        "ou_under": _json_list(row.get(prefix + "ou_under_categories_json")),
        "cs_probs": _json_list(row.get(prefix + "cs_probs_json")),
    }


def _market_entry(row):
    return {
        "x12_odds": [_num(row.get(f"pfo_mkt_1x2_{side}_odds"))
                     for side in ("home", "draw", "away")],
        "ah_line": _num(row.get("pfo_mkt_ah_line_internal")),
        "ah_odds": [_num(row.get("pfo_mkt_ah_home_odds")),
                    _num(row.get("pfo_mkt_ah_away_odds"))],
        "ou_line": _num(row.get("pfo_mkt_ou_line")),
        "ou_odds": [_num(row.get("pfo_mkt_ou_over_odds")),
                    _num(row.get("pfo_mkt_ou_under_odds"))],
        "cs_odds": _json_dict(row.get("pfo_mkt_cs_odds_json")),
    }


def _metric_bucket():
    return {"brier": [], "log_loss": [], "ece_pairs": []}


def _finish_bucket(bucket):
    return {
        "n": len(bucket["brier"]),
        "brier": (sum(bucket["brier"]) / len(bucket["brier"])
                  if bucket["brier"] else None),
        "log_loss": (sum(bucket["log_loss"]) / len(bucket["log_loss"])
                     if bucket["log_loss"] else None),
        "ece": _ece(bucket["ece_pairs"]),
    }


def _add_vector(bucket, probs, actual_idx):
    if not probs or any(p is None for p in probs):
        return
    y = [1.0 if i == actual_idx else 0.0 for i in range(len(probs))]
    bucket["brier"].append(sum((p - yy) ** 2 for p, yy in zip(probs, y)))
    bucket["log_loss"].append(-math.log(max(probs[actual_idx], 1e-12)))
    top = max(range(len(probs)), key=lambda i: probs[i])
    bucket["ece_pairs"].append(
        (probs[top], 1.0 if top == actual_idx else 0.0))


def _add_fractional(bucket, probability, y):
    if probability is None:
        return
    p = min(max(probability, 1e-9), 1 - 1e-9)
    bucket["brier"].append((p - y) ** 2)
    bucket["log_loss"].append(
        -(y * math.log(p) + (1 - y) * math.log(1 - p)))
    bucket["ece_pairs"].append((p, y))


def _profit_categories(categories, odds, actual_category):
    actual = [1.0 if i == actual_category else 0.0 for i in range(5)]
    return ev_from_categories(actual, odds)


def _betting_options(entry, market, row, home_goals, away_goals):
    options = {name: [] for name in _MARKETS}
    outcome = 0 if home_goals > away_goals else (
        1 if home_goals == away_goals else 2)
    for i, label in enumerate(("HOME", "DRAW", "AWAY")):
        odds = market["x12_odds"][i]
        p = entry["p_1x2"][i]
        if odds and odds > 1 and p is not None:
            close = _num(row.get(
                f"close_1x2_{label.lower()}_odds"))
            options["1x2"].append({
                "selection": label, "ev": p * odds - 1, "odds": odds,
                "profit": 100000 * ((odds - 1) if outcome == i else -1),
                "clv": odds / close - 1 if close and close > 1 else None,
            })
    if market["ah_line"] is not None:
        for label, cats, odds, margin, close_col in (
                ("HOME", entry["ah_home"], market["ah_odds"][0],
                 home_goals - away_goals - market["ah_line"],
                 "close_ah_home_odds"),
                ("AWAY", entry["ah_away"], market["ah_odds"][1],
                 away_goals - home_goals + market["ah_line"],
                 "close_ah_away_odds")):
            if cats and odds and odds > 1:
                close_line = _num(row.get("close_ah_line_internal"))
                close = _num(row.get(close_col))
                clv = (odds / close - 1
                       if close and close > 1 and close_line is not None
                       and abs(close_line - market["ah_line"]) < 1e-9
                       else None)
                options["ah"].append({
                    "selection": label,
                    "ev": ev_from_categories(cats, odds), "odds": odds,
                    "profit": 100000 * _profit_categories(
                        cats, odds, _actual_category(margin)),
                    "clv": clv,
                })
    if market["ou_line"] is not None:
        total = home_goals + away_goals
        for label, cats, odds, margin, close_col in (
                ("OVER", entry["ou_over"], market["ou_odds"][0],
                 total - market["ou_line"], "close_over_odds"),
                ("UNDER", entry["ou_under"], market["ou_odds"][1],
                 market["ou_line"] - total, "close_under_odds")):
            if cats and odds and odds > 1:
                close_line = _num(row.get("close_ou_line"))
                close = _num(row.get(close_col))
                clv = (odds / close - 1
                       if close and close > 1 and close_line is not None
                       and abs(close_line - market["ou_line"]) < 1e-9
                       else None)
                options["ou"].append({
                    "selection": label,
                    "ev": ev_from_categories(cats, odds), "odds": odds,
                    "profit": 100000 * _profit_categories(
                        cats, odds, _actual_category(margin)),
                    "clv": clv,
                })
    actual_cs = (CS_SCORES.index((home_goals, away_goals))
                 if (home_goals, away_goals) in CS_SCORES else 25)
    if entry["cs_probs"]:
        for i, label in enumerate(CS_LABELS):
            odds = _num(market["cs_odds"].get(label))
            if odds and odds > 1:
                options["cs"].append({
                    "selection": label,
                    "ev": entry["cs_probs"][i] * odds - 1, "odds": odds,
                    "profit": 100000 * (
                        (odds - 1) if actual_cs == i else -1),
                    "clv": None,
                })
    return options


def evaluate_pure_fair_odds_shadow(history_df, pending_df=None,
                                   dataset_df=None) -> dict:
    """Evaluasi settle saja; Pending hanya dihitung menunggu."""
    result = {}
    settled_ids = {cand: set() for cand in _CANDIDATES}
    pending_ids = {cand: set() for cand in _CANDIDATES}
    for candidate in _CANDIDATES:
        buckets = {
            market: {"model": _metric_bucket(), "market": _metric_bucket()}
            for market in _MARKETS
        }
        betting = {
            threshold: {
                market: {"bets": 0, "profit": 0.0, "clvs": []}
                for market in _MARKETS
            }
            for threshold in (0.02, 0.05)
        }
        pending_matches = []
        settled_matches = []
        for source in (history_df, dataset_df):
            for row in _rows(source):
                entry = _candidate_entry(row, candidate)
                if entry is None:
                    continue
                identity = _identity(row)
                if identity in settled_ids[candidate]:
                    continue
                home_goals = _num(row.get("home_goals"))
                away_goals = _num(row.get("away_goals"))
                if home_goals is None or away_goals is None:
                    continue
                home_goals, away_goals = int(home_goals), int(away_goals)
                settled_ids[candidate].add(identity)
                settled_matches.append(entry)
                market = _market_entry(row)
                outcome = 0 if home_goals > away_goals else (
                    1 if home_goals == away_goals else 2)
                _add_vector(buckets["1x2"]["model"], entry["p_1x2"], outcome)
                _add_vector(
                    buckets["1x2"]["market"], _devig(market["x12_odds"]),
                    outcome)
                if market["ah_line"] is not None and entry["ah_home"]:
                    y = (1, 0.75, 0.5, 0.25, 0)[_actual_category(
                        home_goals - away_goals - market["ah_line"])]
                    _add_fractional(
                        buckets["ah"]["model"],
                        expected_score(entry["ah_home"]), y)
                    market_p = _devig(market["ah_odds"])
                    _add_fractional(
                        buckets["ah"]["market"],
                        market_p[0] if market_p else None, y)
                if market["ou_line"] is not None and entry["ou_over"]:
                    y = (1, 0.75, 0.5, 0.25, 0)[_actual_category(
                        home_goals + away_goals - market["ou_line"])]
                    _add_fractional(
                        buckets["ou"]["model"],
                        expected_score(entry["ou_over"]), y)
                    market_p = _devig(market["ou_odds"])
                    _add_fractional(
                        buckets["ou"]["market"],
                        market_p[0] if market_p else None, y)
                actual_cs = (
                    CS_SCORES.index((home_goals, away_goals))
                    if (home_goals, away_goals) in CS_SCORES else 25)
                _add_vector(
                    buckets["cs"]["model"], entry["cs_probs"], actual_cs)
                cs_market_odds = [
                    _num(market["cs_odds"].get(label)) for label in CS_LABELS]
                _add_vector(
                    buckets["cs"]["market"], _devig(cs_market_odds),
                    actual_cs)
                options = _betting_options(
                    entry, market, row, home_goals, away_goals)
                for threshold in (0.02, 0.05):
                    for market_name in _MARKETS:
                        eligible = [
                            option for option in options[market_name]
                            if option["ev"] > threshold]
                        if not eligible:
                            continue
                        best = max(eligible, key=lambda option: option["ev"])
                        stats = betting[threshold][market_name]
                        stats["bets"] += 1
                        stats["profit"] += best["profit"]
                        if best["clv"] is not None:
                            stats["clvs"].append(best["clv"])
        for row in _rows(pending_df):
            entry = _candidate_entry(row, candidate)
            if entry is None:
                continue
            identity = _identity(row)
            if (identity in settled_ids[candidate]
                    or identity in pending_ids[candidate]):
                continue
            pending_ids[candidate].add(identity)
            pending_matches.append(entry)
        markets = {}
        for market_name in _MARKETS:
            simulations = {}
            for threshold in (0.02, 0.05):
                stats = betting[threshold][market_name]
                simulations[f"ev_gt_{int(threshold * 100)}"] = {
                    "bets": stats["bets"],
                    "profit": stats["profit"],
                    "roi": (stats["profit"] / (100000 * stats["bets"])
                            if stats["bets"] else None),
                    "clv_n": len(stats["clvs"]),
                    "clv_mean": (sum(stats["clvs"]) / len(stats["clvs"])
                                 if stats["clvs"] else None),
                }
            markets[market_name] = {
                "model": _finish_bucket(buckets[market_name]["model"]),
                "market": _finish_bucket(buckets[market_name]["market"]),
                "simulations": simulations,
            }
        result[candidate] = {
            "pending_n": len(pending_matches),
            "settled_n": len(settled_matches),
            "total_n": len(pending_matches) + len(settled_matches),
            "pending_matches": pending_matches,
            "settled_matches": settled_matches,
            "markets": markets,
        }
    result["total_n"] = sum(result[c]["total_n"] for c in _CANDIDATES)
    result["pending_n"] = sum(result[c]["pending_n"] for c in _CANDIDATES)
    result["settled_n"] = sum(result[c]["settled_n"] for c in _CANDIDATES)
    return result
