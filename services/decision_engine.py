# services/decision_engine.py
"""Fungsi-fungsi pengambilan keputusan untuk OU dan 1X2."""
from typing import Dict, Optional, Tuple
from services.match_pnl import apply_1x2_odds_floor
# P0-7: default threshold memakai satu sumber kebenaran (threshold_service).
from services.threshold_service import DEFAULT_EV_OVER, DEFAULT_EV_UNDER


def evaluate_ou_decision(
    prob_over: float,
    ev_over: float,
    ev_under: float,
    ev_th_over: float = DEFAULT_EV_OVER,
    ev_th_under: float = DEFAULT_EV_UNDER,
    default_stake: float = 100000.0,
    ou_line: Optional[float] = None,
    over_odds: Optional[float] = None,
    under_odds: Optional[float] = None,
) -> Dict:
    """
    Tentukan rekomendasi Over/Under berdasarkan probabilitas dan EV.

    Returns
    -------
    dict with keys:
        ou_pred (str): "OVER" atau "UNDER"
        recommendation (str): "TARUHAN OVER"/"TARUHAN UNDER"/"NO BET"
        rec_color (str): "a" untuk taruhan, "d" untuk NO BET
        stake (float): 0 jika NO BET

    Field evaluasi NO BET (2026-12-12): arah model, garis, odds kedua
    sisi, EV kedua sisi, probabilitas, dan alasan NO BET tetap dicatat
    walau stake=0, untuk profit hipotetis/pembelajaran. Tidak mengubah
    keputusan produksi.
    """
    def _num(value):
        try:
            x = float(value)
        except (TypeError, ValueError):
            return None
        return x if x == x else None

    p_over = _num(prob_over)
    ev_o = _num(ev_over)
    ev_u = _num(ev_under)
    line = _num(ou_line)
    o_odds = _num(over_odds)
    u_odds = _num(under_odds)
    incomplete = (
        p_over is None or ev_o is None or ev_u is None
        or line is None or o_odds is None or u_odds is None
        or o_odds <= 1.0 or u_odds <= 1.0)
    prob_under = 1.0 - p_over if p_over is not None else None
    if p_over is not None and ev_o is not None and p_over >= 0.5 and ev_o > ev_th_over:
        direction, recommendation, stake = "OVER", "TARUHAN OVER", default_stake
        reason = None
    elif prob_under is not None and ev_u is not None and prob_under >= 0.5 and ev_u > ev_th_under:
        direction, recommendation, stake = "UNDER", "TARUHAN UNDER", default_stake
        reason = None
    else:
        direction = "OVER" if (p_over is not None and p_over >= 0.5) else "UNDER"
        recommendation, stake = "NO BET", 0.0
        reason = "incomplete_data" if incomplete else "ev_threshold"
    selected_odds = o_odds if direction == "OVER" else u_odds
    selected_ev = ev_o if direction == "OVER" else ev_u
    selected_prob = p_over if direction == "OVER" else prob_under
    return {
        "ou_pred": direction,
        "recommendation": recommendation,
        "rec_color": "a" if stake > 0 else "d",
        "stake": float(stake),
        "ou_model_direction": direction,
        "ou_model_line": line,
        "ou_over_odds": o_odds,
        "ou_under_odds": u_odds,
        "ou_selected_odds": selected_odds,
        "ou_ev_over": ev_o,
        "ou_ev_under": ev_u,
        "ou_selected_ev": selected_ev,
        "ou_prob_over": p_over,
        "ou_prob_under": prob_under,
        "ou_prob_selected": selected_prob,
        "ou_no_bet_reason": reason,
        "ou_ev_threshold_over": ev_th_over,
        "ou_ev_threshold_under": ev_th_under,
    }


def compute_1x2_hybrid_and_ev(
    prob_1x2_model: Dict[str, float],
    prob_1x2_league: Dict[str, float],
    odds_1x2_dict: Optional[Dict[str, float]],
    ev_threshold: float = DEFAULT_EV_OVER,
    target_net_profit: float = 100000.0,
) -> Dict:
    """
    Hitung probabilitas hybrid 1X2, fair odds, EV, dan tentukan rekomendasi taruhan.

    Parameters
    ----------
    prob_1x2_model : dict
        Probabilitas dari model (home, draw, away).
    prob_1x2_league : dict
        Probabilitas dari profil liga (home, draw, away).
    odds_1x2_dict : dict or None
        Odds pasar saat ini {home, draw, away}. Jika None, hanya hitung hybrid tanpa EV.
    ev_threshold : float
        Threshold minimum EV untuk taruhan.
    target_net_profit : float
        Target keuntungan bersih untuk perhitungan stake.

    Returns
    -------
    dict dengan kunci:
        prob_1x2_hybrid_final, fair_odds_1x2, ev_home, ev_draw, ev_away,
        prediction_1x2, stake_1x2
    """
    # Default jika tidak ada odds pasar
    if not odds_1x2_dict:
        if prob_1x2_model and prob_1x2_league:
            hybrid = {
                'home': prob_1x2_model.get('home', 0.4) * prob_1x2_league.get('home', 0.4),
                'draw': prob_1x2_model.get('draw', 0.3) * prob_1x2_league.get('draw', 0.3),
                'away': prob_1x2_model.get('away', 0.3) * prob_1x2_league.get('away', 0.3),
            }
            total = sum(hybrid.values())
            if total > 0:
                prob_1x2_hybrid_final = {k: v / total for k, v in hybrid.items()}
            else:
                prob_1x2_hybrid_final = {'home': 0.4, 'draw': 0.3, 'away': 0.3}
        else:
            prob_1x2_hybrid_final = None

        return {
            "prob_1x2_hybrid_final": prob_1x2_hybrid_final,
            "fair_odds_1x2": None,
            "ev_home": None,
            "ev_draw": None,
            "ev_away": None,
            "prediction_1x2": None,
            "stake_1x2": 0.0,
        }

    # Ambil prob model dan liga, beri default jika tidak ada
    model = prob_1x2_model if prob_1x2_model else {'home': 0.4, 'draw': 0.3, 'away': 0.3}
    liga = prob_1x2_league if prob_1x2_league else {'home': 0.4, 'draw': 0.3, 'away': 0.3}

    # Hybrid TUNGGAL = model * league (sama dengan prob_1x2_hybrid di Predictor).
    # Odds pasar HANYA dipakai sebagai harga untuk EV (di bawah), tidak dicampur
    # ke probabilitas. Kalau pasar ikut dikalikan ke probabilitas, pasar dihitung
    # dua kali (sekali di probabilitas, sekali di odds) dan EV favorit menggelembung.
    h = model.get('home', 0.4) * liga.get('home', 0.4)
    d = model.get('draw', 0.3) * liga.get('draw', 0.3)
    a = model.get('away', 0.3) * liga.get('away', 0.3)
    total = h + d + a
    if total > 0:
        prob_1x2_hybrid_final = {
            'home': h / total,
            'draw': d / total,
            'away': a / total,
        }
        fair_odds_1x2 = {
            'home': 1.0 / prob_1x2_hybrid_final['home'] if prob_1x2_hybrid_final['home'] > 0 else None,
            'draw': 1.0 / prob_1x2_hybrid_final['draw'] if prob_1x2_hybrid_final['draw'] > 0 else None,
            'away': 1.0 / prob_1x2_hybrid_final['away'] if prob_1x2_hybrid_final['away'] > 0 else None,
        }
    else:
        prob_1x2_hybrid_final = {'home': 0.4, 'draw': 0.3, 'away': 0.3}
        fair_odds_1x2 = {'home': 2.5, 'draw': 3.333, 'away': 3.333}

    # Hitung EV untuk setiap outcome
    evs = {}
    for outcome in ['home', 'draw', 'away']:
        prob = prob_1x2_hybrid_final.get(outcome, 0)
        odds = odds_1x2_dict.get(outcome)
        if prob and odds and odds > 0:
            evs[outcome] = prob * odds - 1.0
        else:
            evs[outcome] = None

    ev_home = evs['home']
    ev_draw = evs['draw']
    ev_away = evs['away']

    # Pilih outcome dengan EV tertinggi di atas threshold
    candidates = [(outcome.upper(), evs[outcome]) for outcome in ['home', 'draw', 'away']
                  if evs[outcome] is not None and evs[outcome] > ev_threshold]
    if candidates:
        prediction_1x2, best_ev = max(candidates, key=lambda x: x[1])
        outcome_key = prediction_1x2.lower()
        market_odds = odds_1x2_dict.get(outcome_key, 0)
        # Terapkan odds floor dan hitung stake
        prediction_1x2, stake_1x2 = apply_1x2_odds_floor(
            prediction_1x2, market_odds, target_net_profit
        )
    else:
        prediction_1x2 = 'NO BET'
        stake_1x2 = 0.0

    return {
        "prob_1x2_hybrid_final": prob_1x2_hybrid_final,
        "fair_odds_1x2": fair_odds_1x2,
        "ev_home": ev_home,
        "ev_draw": ev_draw,
        "ev_away": ev_away,
        "prediction_1x2": prediction_1x2,
        "stake_1x2": stake_1x2,
    }
