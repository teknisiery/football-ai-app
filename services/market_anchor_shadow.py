"""Shadow test market_anchor (Ery, 2026-12-09).

Menghitung probabilitas berjangkar pasar dan dua blend tetap 80% pasar +
20% model (xG sederhana dan model produksi) untuk disimpan saat Save
Pending dan dinilai prospektif setelah settle. Hasil shadow TIDAK mengubah
rekomendasi, stake, atau keputusan produksi apa pun.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from services.market_anchor import (
    ah_wpl,
    fit_market_lambdas,
    ou_wpl,
    p_1x2,
    p_btts,
    pool_grids,
    score_grid,
    split_line,
    xg_lambdas,
)

MARKET_ANCHOR_VERSION = "market-anchor-shadow-v1"
MARKET_ANCHOR_W_MODEL = 0.20
MARKET_ANCHOR_EV_MIN = 0.03
MARKET_ANCHOR_MIN_ODDS = 1.30

_VARIANTS = ("market", "xg", "prod", "xg20", "prod20")
_PROB_SUFFIXES = (
    "p_over", "p_ou_push", "p_under",
    "p_ah_home", "p_ah_push", "p_ah_away",
    "p_home", "p_draw", "p_away", "p_btts",
)

MARKET_ANCHOR_COLUMNS = [
    "ma_version", "ma_snapshot_at", "ma_w_model", "ma_prior_home_share",
    "ma_market_lh", "ma_market_la", "ma_market_total", "ma_market_rms",
    "ma_margin_ou", "ma_margin_1x2", "ma_margin_ah",
    "ma_xg_lh", "ma_xg_la", "ma_prod_lh", "ma_prod_la",
    "ma_ou_line", "ma_over_odds", "ma_under_odds",
    "ma_ah_line_internal", "ma_ah_home_odds", "ma_ah_away_odds",
    "ma_1x2_home_odds", "ma_1x2_draw_odds", "ma_1x2_away_odds",
] + [
    f"ma_{variant}_{suffix}"
    for variant in _VARIANTS for suffix in _PROB_SUFFIXES
] + [
    "ma_xg20_decision", "ma_xg20_recommendations_json",
    "ma_xg20_ou_side", "ma_xg20_ou_ev", "ma_xg20_ah_side", "ma_xg20_ah_ev",
    "ma_prod20_decision", "ma_prod20_recommendations_json",
    "ma_prod20_ou_side", "ma_prod20_ou_ev",
    "ma_prod20_ah_side", "ma_prod20_ah_ev",
]


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _valid_odds(value) -> Optional[float]:
    out = _num(value)
    return out if out is not None and out > 1.0 else None


def _production_grid(score_probs):
    """Grid skor model produksi (0-10 x 0-10) dari score_probs aplikasi."""
    if not score_probs:
        return None, None, None
    grid = np.zeros((11, 11), dtype=float)
    for item in score_probs:
        try:
            home, away, prob = int(item[0]), int(item[1]), float(item[2])
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= home <= 10 and 0 <= away <= 10 and math.isfinite(prob) and prob > 0:
            grid[home, away] += prob
    total = grid.sum()
    if total <= 0:
        return None, None, None
    grid /= total
    goals = np.arange(11)
    return grid, float((grid.sum(axis=1) * goals).sum()), float(
        (grid.sum(axis=0) * goals).sum())


def _probabilities(grid, ou_line, ah_home_line):
    if grid is None:
        return {suffix: None for suffix in _PROB_SUFFIXES}
    p_over, p_ou_push, p_under = ou_wpl(grid, ou_line)
    if ah_home_line is None:
        p_ah_home = p_ah_push = p_ah_away = None
    else:
        p_ah_home, p_ah_push, p_ah_away = ah_wpl(grid, ah_home_line)
    p_home, p_draw, p_away = p_1x2(grid)
    return {
        "p_over": float(p_over), "p_ou_push": float(p_ou_push),
        "p_under": float(p_under),
        "p_ah_home": p_ah_home, "p_ah_push": p_ah_push,
        "p_ah_away": p_ah_away,
        "p_home": float(p_home), "p_draw": float(p_draw),
        "p_away": float(p_away), "p_btts": float(p_btts(grid)),
    }


def _selection(market, side, odds, p_win, p_push, p_lose):
    if odds is None or p_win is None or p_push is None or p_lose is None:
        return None
    return {
        "market": market, "side": side, "odds": float(odds),
        "p_win": float(p_win), "p_push": float(p_push),
        "p_lose": float(p_lose),
        "ev": float(p_win * (odds - 1.0) - p_lose),
    }


def _blend_decision(prefix, probs, ou_line, over_odds, under_odds,
                    ah_line_internal, ah_home_odds, ah_away_odds):
    selections = [
        _selection("OU", f"OVER {ou_line:g}", over_odds,
                   probs["p_over"], probs["p_ou_push"], probs["p_under"]),
        _selection("OU", f"UNDER {ou_line:g}", under_odds,
                   probs["p_under"], probs["p_ou_push"], probs["p_over"]),
    ]
    if ah_line_internal is not None:
        selections += [
            _selection(
                "AH", f"HOME {-ah_line_internal:+g}", ah_home_odds,
                probs["p_ah_home"], probs["p_ah_push"], probs["p_ah_away"]),
            _selection(
                "AH", f"AWAY {ah_line_internal:+g}", ah_away_odds,
                probs["p_ah_away"], probs["p_ah_push"], probs["p_ah_home"]),
        ]
    selections = [s for s in selections if s is not None]
    best = {}
    for selection in selections:
        market = selection["market"]
        if market not in best or selection["ev"] > best[market]["ev"]:
            best[market] = selection
    recommendations = [
        selection for selection in best.values()
        if selection["ev"] >= MARKET_ANCHOR_EV_MIN
        and selection["odds"] >= MARKET_ANCHOR_MIN_ODDS
    ]
    recommendations.sort(key=lambda s: -s["ev"])
    decision = "NO BET" if not recommendations else "BET " + "; ".join(
        f"{s['market']} {s['side']}" for s in recommendations)
    return {
        f"ma_{prefix}_decision": decision,
        f"ma_{prefix}_recommendations_json": json.dumps(recommendations),
        f"ma_{prefix}_ou_side": best.get("OU", {}).get("side"),
        f"ma_{prefix}_ou_ev": best.get("OU", {}).get("ev"),
        f"ma_{prefix}_ah_side": best.get("AH", {}).get("side"),
        f"ma_{prefix}_ah_ev": best.get("AH", {}).get("ev"),
    }


def compute_market_anchor_shadow(row, ou_line, over_odds, under_odds,
                                 odds_1x2=None, ah_decision=None,
                                 score_probs=None) -> dict:
    """Snapshot shadow market_anchor untuk satu match.

    ah_decision memakai konvensi aplikasi: ah_line positif = home memberi
    voor. market_anchor memakai home_line negatif = home memberi voor,
    jadi tandanya dibalik di sini.
    """
    ou_line = _num(ou_line)
    over_odds = _valid_odds(over_odds)
    under_odds = _valid_odds(under_odds)
    if ou_line is None or over_odds is None or under_odds is None:
        raise ValueError("Odds OU tidak valid untuk market_anchor shadow")

    x12 = None
    if odds_1x2:
        candidate = {side: _valid_odds(odds_1x2.get(side))
                     for side in ("home", "draw", "away")}
        if all(candidate.values()):
            x12 = candidate

    ah_line_internal = _num((ah_decision or {}).get("ah_line"))
    ah_home_odds = _valid_odds((ah_decision or {}).get("ah_home_odds"))
    ah_away_odds = _valid_odds((ah_decision or {}).get("ah_away_odds"))
    ah = None
    if ah_line_internal is not None and ah_home_odds and ah_away_odds:
        ah = {"home_line": -ah_line_internal,
              "home": ah_home_odds, "away": ah_away_odds}
    else:
        ah_line_internal = None
        ah_home_odds = ah_away_odds = None

    home_avg = _num(row.get("home_avg_goals")) if hasattr(row, "get") else None
    away_avg = _num(row.get("away_avg_goals")) if hasattr(row, "get") else None
    if home_avg and away_avg and home_avg > 0 and away_avg > 0:
        prior_home_share = home_avg / (home_avg + away_avg)
    else:
        prior_home_share = 0.54
    prior_home_share = min(max(prior_home_share, 0.35), 0.65)

    market = fit_market_lambdas(
        ou={"line": ou_line, "over": over_odds, "under": under_odds},
        x12=x12, ah=ah, prior_home_share=prior_home_share)
    market_grid = market["grid"]

    xg = xg_lambdas(row)
    xg_grid = score_grid(*xg) if xg else None
    prod_grid, prod_lh, prod_la = _production_grid(score_probs)

    grids = {
        "market": market_grid,
        "xg": xg_grid,
        "prod": prod_grid,
        "xg20": pool_grids(market_grid, xg_grid, MARKET_ANCHOR_W_MODEL)
        if xg_grid is not None else None,
        "prod20": pool_grids(market_grid, prod_grid, MARKET_ANCHOR_W_MODEL)
        if prod_grid is not None else None,
    }
    ah_home_line = -ah_line_internal if ah_line_internal is not None else None
    probabilities = {
        variant: _probabilities(grid, ou_line, ah_home_line)
        for variant, grid in grids.items()
    }

    out = {column: None for column in MARKET_ANCHOR_COLUMNS}
    out.update({
        "ma_version": MARKET_ANCHOR_VERSION,
        "ma_snapshot_at": datetime.now(timezone.utc).isoformat(),
        "ma_w_model": MARKET_ANCHOR_W_MODEL,
        "ma_prior_home_share": float(prior_home_share),
        "ma_market_lh": float(market["lh"]),
        "ma_market_la": float(market["la"]),
        "ma_market_total": float(market["total"]),
        "ma_market_rms": float(market["rms"]),
        "ma_margin_ou": market["margins"].get("ou"),
        "ma_margin_1x2": market["margins"].get("x12"),
        "ma_margin_ah": market["margins"].get("ah"),
        "ma_xg_lh": float(xg[0]) if xg else None,
        "ma_xg_la": float(xg[1]) if xg else None,
        "ma_prod_lh": prod_lh,
        "ma_prod_la": prod_la,
        "ma_ou_line": ou_line,
        "ma_over_odds": over_odds,
        "ma_under_odds": under_odds,
        "ma_ah_line_internal": ah_line_internal,
        "ma_ah_home_odds": ah_home_odds,
        "ma_ah_away_odds": ah_away_odds,
        "ma_1x2_home_odds": x12.get("home") if x12 else None,
        "ma_1x2_draw_odds": x12.get("draw") if x12 else None,
        "ma_1x2_away_odds": x12.get("away") if x12 else None,
    })
    for variant, probs in probabilities.items():
        for suffix, value in probs.items():
            out[f"ma_{variant}_{suffix}"] = value
    for prefix in ("xg20", "prod20"):
        out.update(_blend_decision(
            prefix, probabilities[prefix], ou_line, over_odds, under_odds,
            ah_line_internal, ah_home_odds, ah_away_odds))
    return out


def _binary_scores(pairs):
    pairs = [(p, y) for p, y in pairs if p is not None and y is not None]
    if not pairs:
        return None, None, 0
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    logloss = -sum(
        y * math.log(min(max(p, 1e-9), 1 - 1e-9))
        + (1 - y) * math.log(min(max(1 - p, 1e-9), 1 - 1e-9))
        for p, y in pairs) / len(pairs)
    return float(brier), float(logloss), len(pairs)


def _fractional_outcome(value, line):
    """Fraksi settlement sisi atas/home: menang 1, push 0,5, kalah 0.

    Garis kuarter dinilai dari dua sub-garisnya, misalnya Over 2,25
    dengan total 2 gol = 0,25 (half lose), bukan 0; Over 2,75 dengan
    total 3 gol = 0,75 (half win), bukan 1.
    """
    subs = split_line(line)
    return sum(1.0 if value > sub else 0.5 if value == sub else 0.0
               for sub in subs) / len(subs)


def _settle_fraction(margin):
    """Fraksi menang taruhan dari margin hasil terhadap garis."""
    if margin > 0:
        return 1.0
    if margin < 0:
        return 0.0
    return 0.5  # push: setengah stake kembali, profit 0


def _recommendation_profit(rec, row, home_goals, away_goals, stake=100000.0):
    odds = _valid_odds(rec.get("odds"))
    side = str(rec.get("side") or "")
    if odds is None:
        return None
    if rec.get("market") == "OU":
        line = _num(row.get("ma_ou_line"))
        if line is None:
            return None
        total = home_goals + away_goals
        margins = []
        for sub in (line - 0.25, line + 0.25) if abs(line * 4 % 2) == 1 else (line,):
            margins.append(total - sub if side.startswith("OVER") else sub - total)
    elif rec.get("market") == "AH":
        line = _num(row.get("ma_ah_line_internal"))
        if line is None:
            return None
        diff = home_goals - away_goals
        margins = []
        for sub in (line - 0.25, line + 0.25) if abs(line * 4 % 2) == 1 else (line,):
            margins.append(diff - sub if side.startswith("HOME") else sub - diff)
    else:
        return None
    profit = 0.0
    for margin in margins:
        frac = _settle_fraction(margin)
        profit += (stake / len(margins)) * (
            frac * (odds - 1.0) - (1.0 - frac) if margin != 0 else 0.0)
        # Quarter-line: satu sub-garis push dan satu menang/kalah berarti
        # half win/half lose; rumus di atas memberi +setengah profit atau
        # -setengah stake karena sub-stake push berprofit 0.
    return float(profit)


def evaluate_market_anchor_shadow(history_df) -> dict:
    """Evaluasi prospektif snapshot market_anchor pada match yang settle.

    Brier/log-loss OU dan AH memakai fraksi settlement yang konsisten:
    probabilitas menang + setengah probabilitas push, dinilai terhadap
    fraksi menang aktual + setengah fraksi push. Dengan begitu half
    win/half lose pada garis kuarter tidak dinilai sebagai hasil penuh.
    ROI rekomendasi memakai stake flat Rp100.000 per rekomendasi shadow.
    """
    result = {"n": 0, "variants": {}, "recommendations": {}}
    if history_df is None or getattr(history_df, "empty", True):
        return result
    if "ma_version" not in history_df.columns:
        return result
    rows = []
    for _, row in history_df.iterrows():
        if str(row.get("ma_version") or "") != MARKET_ANCHOR_VERSION:
            continue
        home_goals = _num(row.get("home_goals"))
        away_goals = _num(row.get("away_goals"))
        if home_goals is None or away_goals is None:
            continue
        rows.append((row, int(home_goals), int(away_goals)))
    result["n"] = len(rows)

    for variant in _VARIANTS:
        ou_pairs, ah_pairs, btts_pairs = [], [], []
        x12_brier, x12_logloss, x12_n = 0.0, 0.0, 0
        for row, home_goals, away_goals in rows:
            ou_line = _num(row.get("ma_ou_line"))
            p_over = _num(row.get(f"ma_{variant}_p_over"))
            p_ou_push = _num(row.get(f"ma_{variant}_p_ou_push"))
            if ou_line is not None and p_over is not None \
                    and p_ou_push is not None:
                total = home_goals + away_goals
                ou_pairs.append((
                    p_over + 0.5 * p_ou_push,
                    _fractional_outcome(total, ou_line)))
            ah_line = _num(row.get("ma_ah_line_internal"))
            p_home_cover = _num(row.get(f"ma_{variant}_p_ah_home"))
            p_ah_push = _num(row.get(f"ma_{variant}_p_ah_push"))
            if ah_line is not None and p_home_cover is not None \
                    and p_ah_push is not None:
                diff = home_goals - away_goals
                ah_pairs.append((
                    p_home_cover + 0.5 * p_ah_push,
                    _fractional_outcome(diff, ah_line)))
            p_btts = _num(row.get(f"ma_{variant}_p_btts"))
            if p_btts is not None:
                btts_pairs.append((p_btts, 1.0 if home_goals > 0
                                   and away_goals > 0 else 0.0))
            probs = [_num(row.get(f"ma_{variant}_{suffix}"))
                     for suffix in ("p_home", "p_draw", "p_away")]
            if all(p is not None for p in probs) and sum(probs) > 0:
                probs = [p / sum(probs) for p in probs]
                actual = 0 if home_goals > away_goals else (
                    1 if home_goals == away_goals else 2)
                x12_brier += sum((p - (1.0 if i == actual else 0.0)) ** 2
                                 for i, p in enumerate(probs))
                x12_logloss += -math.log(min(max(probs[actual], 1e-9), 1.0))
                x12_n += 1
        ou_brier, ou_logloss, ou_n = _binary_scores(ou_pairs)
        ah_brier, ah_logloss, ah_n = _binary_scores(ah_pairs)
        btts_brier, btts_logloss, btts_n = _binary_scores(btts_pairs)
        result["variants"][variant] = {
            "ou_brier": ou_brier, "ou_logloss": ou_logloss, "ou_n": ou_n,
            "ah_brier": ah_brier, "ah_logloss": ah_logloss, "ah_n": ah_n,
            "btts_brier": btts_brier, "btts_logloss": btts_logloss,
            "btts_n": btts_n,
            "x12_brier": x12_brier / x12_n if x12_n else None,
            "x12_logloss": x12_logloss / x12_n if x12_n else None,
            "x12_n": x12_n,
        }

    for prefix in ("xg20", "prod20"):
        bets = wins = 0
        profit = 0.0
        for row, home_goals, away_goals in rows:
            try:
                recommendations = json.loads(
                    row.get(f"ma_{prefix}_recommendations_json") or "[]")
            except (TypeError, ValueError):
                recommendations = []
            for rec in recommendations if isinstance(recommendations, list) else []:
                rec_profit = _recommendation_profit(
                    rec, row, home_goals, away_goals)
                if rec_profit is None:
                    continue
                bets += 1
                wins += 1 if rec_profit > 0 else 0
                profit += rec_profit
        result["recommendations"][prefix] = {
            "bets": bets, "wins": wins, "profit": float(profit),
            "roi": profit / (bets * 100000.0) if bets else None,
        }
    return result
