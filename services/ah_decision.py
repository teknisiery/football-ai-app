# services/ah_decision.py
"""Keputusan Asian Handicap (AH) sebagai pasar sisi pengganti 1X2.

Latar: 1X2 sulit karena draw paling susah diprediksi model — 3 dari 6
kekalahan 1X2 pada evaluasi Des 2026 berakhir seri. AH adalah pasar 2 arah:
draw tidak lagi otomatis kalah (line 0 = push, ±0,25 = menang/kalah
setengah). Model tidak perlu menebak draw secara presisi, cukup memprediksi
selisih gol — yang memang sudah dihitung distribusi Poisson-nya untuk
Correct Score. Margin AH juga kira-kira setengah dari 1X2.

Aturan WAJIB (Ery, 2026-12-05): siapa yang memberi voor HARUS ditentukan
dari odds 1X2 — tim dengan odds 1X2 terkecil memberi voor. Tanda line AH
saja tidak cukup; bila line bertentangan dengan odds 1X2, odds 1X2 yang
dipakai (arah line dibalik agar cocok dengan favorit 1X2).

Konvensi line: handicap tim home. Positif = home memberi voor, negatif =
away memberi voor (home menerima). Home cover bila
(gol home − gol away) > line.
"""
from typing import Dict, List, Optional, Tuple

from utils import kelly_from_ev, split_quarter_line, round_stake

# Threshold EV default — sama seperti OU/1X2 (DEFAULT_EV_OVER).
DEFAULT_AH_EV_THRESHOLD = 0.02


def determine_voor_from_1x2(odds_1x2: Optional[Dict[str, float]]) -> Optional[str]:
    """Tentukan siapa yang memberi voor dari odds 1X2.

    Tim dengan odds 1X2 terkecil (home vs away) adalah favorit dan memberi
    voor. Odds draw diabaikan — draw tidak memberi voor.
    Mengembalikan 'home', 'away', atau None bila tidak dapat ditentukan
    (odds hilang / seri / tidak valid).
    """
    if not odds_1x2:
        return None
    try:
        home = float(odds_1x2.get('home'))
        away = float(odds_1x2.get('away'))
    except (TypeError, ValueError):
        return None
    if home <= 1.0 or away <= 1.0:
        return None
    if home < away:
        return 'home'
    if away < home:
        return 'away'
    return None


def resolve_ah_line(raw_line: float, voor: Optional[str]) -> float:
    """Bangun line AH bertanda dari arah voor (odds 1X2) + besar line.

    Arah (tanda) diambil dari voor: home memberi voor -> line positif,
    away memberi voor -> line negatif. Besarnya diambil dari |raw_line|.
    Bila voor tidak diketahui, pakai raw_line apa adanya (fallback ke
    tanda line dari data).
    """
    try:
        raw = float(raw_line)
    except (TypeError, ValueError):
        return 0.0
    mag = abs(raw)
    if voor == 'home':
        return mag
    if voor == 'away':
        return -mag
    return raw


def display_ah_line(line: float, side: Optional[str]) -> float:
    """Line AH untuk ditampilkan ke penjudi (konvensi bandar).

    Line internal adalah handicap home (positif = home memberi voor;
    home cover bila selisih gol > line). Di konvensi bandar, angka di
    samping tim adalah handicap yang DITAMBAH ke gol tim itu — positif =
    tim menerima voor, negatif = tim memberi voor.

    - Taruhan HOME: tampilkan -line (home menerima bila line negatif).
    - Taruhan AWAY: tampilkan +line (away menerima bila line positif).
    - Side tidak dikenal / line tidak valid: kembalikan line apa adanya.

    Contoh: Broadmeadow (home) menerima +1,25 dari South Melbourne —
    line internal -1,25, taruhan HOME ditampilkan "+1,25" (bukan "-1,25").
    Syunik (home memberi voor, line internal +0,25), taruhan AWAY
    ditampilkan "+0,25".
    """
    try:
        value = float(line)
    except (TypeError, ValueError):
        return 0.0
    if value != value:  # NaN
        return 0.0
    if isinstance(side, str) and side.strip().upper() == 'HOME':
        return -value
    if isinstance(side, str) and side.strip().upper() == 'AWAY':
        return value
    return value


def _display_num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def paper_ah_display_text(row, hypothetical_stake=0.0) -> str:
    """Teks kartu Paper AH dari field tersimpan, termasuk NO BET.

    prediction_ah='NO BET' bukan sisi; sisi evaluasi tetap diambil
    dari ah_model_side. Data lama yang sisi/garisnya kosong dinyatakan
    tidak tercatat, tidak dikarang dari harga atau sisi lain.
    """
    get = row.get if hasattr(row, 'get') else lambda key, default=None: default
    prediction = str(get('prediction_ah') or '').strip().upper()
    side = prediction if prediction in ('HOME', 'AWAY') else str(
        get('ah_model_side') or '').strip().upper()
    hypo = _display_num(hypothetical_stake) or 0.0
    status = (f'paper flat Rp{hypo:,.0f}' if hypo > 0
              else 'NO BET Paper')
    if side not in ('HOME', 'AWAY'):
        return f'Paper AH ({status} — sisi/garis tidak tercatat, stake nyata Rp0)'
    team = str(get('home_team' if side == 'HOME' else 'away_team')
               or '').strip()
    if not team or team.lower() in ('nan', 'none'):
        team = side
    line = _display_num(get('ah_display_line'))
    if line is None:
        internal = _display_num(get('ah_line'))
        line = display_ah_line(internal, side) if internal is not None else None
    odds = _display_num(get('ah_selected_odds'))
    if odds is None or odds <= 1:
        odds = _display_num(get(
            'ah_home_odds' if side == 'HOME' else 'ah_away_odds'))
    line_text = f' {line:+.2f}' if line is not None else ' garis tidak tercatat'
    odds_text = f' @{odds:.2f}' if odds is not None and odds > 1 else ''
    return f'Paper AH ({team}{line_text}{odds_text} — {status}, stake nyata Rp0)'


def ah_cover_probs(score_probs: List[Tuple[int, int, float]],
                   line: float) -> Tuple[float, float, float]:
    """Probabilitas cover AH dari distribusi skor model.

    score_probs: list (gol_home, gol_away, probabilitas).
    line: handicap home (home cover bila selisih gol > line).
    Menangani garis quarter (split stake) seperti OU.
    Mengembalikan (p_home_cover, p_away_cover, p_push).
    """
    if not score_probs:
        return 0.0, 0.0, 0.0
    # Distribusi selisih gol {diff: probabilitas}.
    diff_probs: Dict[int, float] = {}
    for h, a, p in score_probs:
        try:
            d = int(h) - int(a)
            diff_probs[d] = diff_probs.get(d, 0.0) + float(p)
        except (TypeError, ValueError):
            continue
    p_home = 0.0
    p_away = 0.0
    p_push = 0.0
    for sub_line, weight in split_quarter_line(float(line)):
        ph = sum(p for d, p in diff_probs.items() if d > sub_line)
        pa = sum(p for d, p in diff_probs.items() if d < sub_line)
        pp = diff_probs.get(int(sub_line), 0.0) if float(sub_line).is_integer() else 0.0
        p_home += weight * ph
        p_away += weight * pa
        p_push += weight * pp
    return p_home, p_away, p_push


def ev_ah_from_score_probs(score_probs: List[Tuple[int, int, float]],
                           line: float,
                           home_odds: float,
                           away_odds: float) -> Tuple[Optional[float], Optional[float]]:
    """EV AH (per 1 stake) dari distribusi skor.

    EV = P(cover) × odds_desimal + P(push) − 1. Push mengembalikan stake.
    Odds harus desimal (>1). Mengembalikan (ev_home, ev_away); None bila
    odds tidak valid.
    """
    try:
        ho = float(home_odds)
        ao = float(away_odds)
    except (TypeError, ValueError):
        return None, None
    if ho <= 1.0 or ao <= 1.0:
        return None, None
    p_home, p_away, p_push = ah_cover_probs(score_probs, line)
    ev_home = p_home * ho + p_push - 1.0
    ev_away = p_away * ao + p_push - 1.0
    return ev_home, ev_away


def decide_ah(score_probs: List[Tuple[int, int, float]],
              ah_odds: Optional[Dict[str, float]],
              odds_1x2: Optional[Dict[str, float]],
              ev_threshold: float = DEFAULT_AH_EV_THRESHOLD,
              target_net_profit: float = 100000.0) -> Dict:
    """Tentukan keputusan taruhan Asian Handicap.

    ah_odds: dict dari parser (current_line, current_home, current_away —
    odds sudah desimal). odds_1x2: dict odds 1X2 saat ini
    {home, draw, away} — dipakai untuk menentukan siapa memberi voor.
    Mengembalikan dict:
      prediction_ah ('HOME'/'AWAY'/'NO BET'), stake_ah,
      ev_home, ev_away, ah_line (bertanda, sudah disesuaikan dengan voor),
      ah_voor ('home'/'away'/None), ah_home_odds, ah_away_odds,
      p_home_cover, p_away_cover, p_push.

    Field evaluasi NO BET (2026-12-12, permintaan Ery): sisi model
    terbaik tetap dicatat walau prediction_ah='NO BET' dan stake_ah=0,
    agar profit hipotetis/pembelajaran bisa dihitung exact sesudah FT.
    ah_model_side, ah_display_line (konvensi bandar), ah_selected_odds,
    ah_selected_ev, ah_p_cover/ah_p_push/ah_p_lose (sisi terpilih),
    ah_no_bet_reason ('ev_threshold'/'incomplete_data'/None bila aktif),
    ah_ev_threshold. Field ini tidak mengubah keputusan produksi.
    """
    # Data AH tidak lengkap = NO BET eksplisit stake 0 (bukan None),
    # agar baris tersimpan tidak prediction_ah kosong; alasan tetap
    # incomplete_data dan keputusan/stake tidak berubah.
    empty = {
        "prediction_ah": "NO BET", "stake_ah": 0.0,
        "ev_home": None, "ev_away": None,
        "ah_line": None, "ah_voor": None,
        "ah_home_odds": None, "ah_away_odds": None,
        "p_home_cover": None, "p_away_cover": None, "p_push": None,
        "ah_model_side": None, "ah_display_line": None,
        "ah_selected_odds": None, "ah_selected_ev": None,
        "ah_p_cover": None, "ah_p_push": None, "ah_p_lose": None,
        "ah_no_bet_reason": "incomplete_data",
        "ah_ev_threshold": ev_threshold,
    }
    if not ah_odds or not score_probs:
        return empty
    try:
        raw_line = float(ah_odds.get('current_line'))
        home_odds = float(ah_odds.get('current_home'))
        away_odds = float(ah_odds.get('current_away'))
    except (TypeError, ValueError):
        return empty
    if home_odds <= 1.0 or away_odds <= 1.0:
        return empty

    # WAJIB: voor dari odds 1X2, bukan dari tanda line semata.
    voor = determine_voor_from_1x2(odds_1x2)
    line = resolve_ah_line(raw_line, voor)
    p_home, p_away, p_push = ah_cover_probs(score_probs, line)
    ev_home, ev_away = ev_ah_from_score_probs(
        score_probs, line, home_odds, away_odds)

    prediction = "NO BET"
    stake = 0.0
    if ev_home is not None and ev_away is not None:
        if ev_home > ev_threshold and ev_home >= ev_away:
            prediction = "HOME"
            stake = round_stake(target_net_profit / (home_odds - 1.0)) if home_odds > 1.0 else 0.0
        elif ev_away > ev_threshold and ev_away > ev_home:
            prediction = "AWAY"
            stake = round_stake(target_net_profit / (away_odds - 1.0)) if away_odds > 1.0 else 0.0
    # Sisi model terbaik untuk evaluasi: sisi taruhan bila aktif, sisi
    # EV tertinggi bila NO BET (seri -> HOME, konsisten ah_top_pick).
    if prediction in ("HOME", "AWAY"):
        model_side = prediction
        no_bet_reason = None
    elif ev_home is not None and ev_away is not None:
        model_side = "HOME" if ev_home >= ev_away else "AWAY"
        no_bet_reason = "ev_threshold"
    else:
        model_side = None
        no_bet_reason = "incomplete_data"
    if model_side == "HOME":
        selected_odds, selected_ev = home_odds, ev_home
        p_cover, p_lose = p_home, p_away
    elif model_side == "AWAY":
        selected_odds, selected_ev = away_odds, ev_away
        p_cover, p_lose = p_away, p_home
    else:
        selected_odds = selected_ev = p_cover = p_lose = None
    return {
        "prediction_ah": prediction, "stake_ah": float(stake),
        "ev_home": ev_home, "ev_away": ev_away,
        "ah_line": line, "ah_voor": voor,
        "ah_home_odds": home_odds, "ah_away_odds": away_odds,
        "p_home_cover": p_home, "p_away_cover": p_away, "p_push": p_push,
        "ah_model_side": model_side,
        "ah_display_line": (
            display_ah_line(line, model_side) if model_side else None),
        "ah_selected_odds": selected_odds,
        "ah_selected_ev": selected_ev,
        "ah_p_cover": p_cover,
        "ah_p_push": p_push if model_side else None,
        "ah_p_lose": p_lose,
        "ah_no_bet_reason": no_bet_reason,
        "ah_ev_threshold": ev_threshold,
    }


def settle_ah(home_goals: int, away_goals: int, line: float,
              bet_side: str, stake: float, odds: float) -> Tuple[float, str]:
    """Settlement satu taruhan AH. Mengembalikan (profit, result).

    result: 'FULL WIN' / 'HALF WIN' / 'PUSH' / 'HALF LOSE' / 'FULL LOSE' /
    'NO BET'. Quarter-line di-split seperti OU; push mengembalikan stake.
    bet_side: 'HOME' atau 'AWAY' (sisi yang dipasang).
    """
    try:
        stake = float(stake)
        odds = float(odds)
        line = float(line)
    except (TypeError, ValueError):
        return 0.0, "NO BET"
    if stake <= 0 or odds <= 1.0:
        return 0.0, "NO BET"
    side = str(bet_side).strip().upper()
    if side not in ("HOME", "AWAY"):
        return 0.0, "NO BET"
    diff = int(home_goals) - int(away_goals)
    total_profit = 0.0
    results = []
    for sub_line, weight in split_quarter_line(line):
        # Home cover bila diff > sub_line.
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
            total_profit += stake * weight * (odds - 1.0)
        elif result == "LOSE":
            total_profit -= stake * weight
        # PUSH: tidak ada perubahan profit.
    if len(results) == 1:
        if results[0] == "WIN":
            label = "FULL WIN"
        elif results[0] == "LOSE":
            label = "FULL LOSE"
        else:
            label = "PUSH"
    else:
        r1, r2 = results
        if r1 == "WIN" and r2 == "WIN":
            label = "FULL WIN"
        elif r1 == "LOSE" and r2 == "LOSE":
            label = "FULL LOSE"
        elif r1 == "PUSH" and r2 == "PUSH":
            label = "PUSH"
        elif (r1 == "WIN" and r2 == "PUSH") or (r1 == "PUSH" and r2 == "WIN"):
            label = "HALF WIN"
        elif (r1 == "LOSE" and r2 == "PUSH") or (r1 == "PUSH" and r2 == "LOSE"):
            label = "HALF LOSE"
        else:
            label = "UNKNOWN"
    return total_profit, label
