"""Akurasi NO BET — apakah prediksi model benar meski tidak dipasang.

Dipakai tab History (1X2, AH, OU, BTTS) agar riwayat tetap menilai
model walau sebuah pasar dijeda (2026-12-06, permintaan Ery).
Benar/salah dihitung dari PREDIKSI MODEL yang tersimpan vs skor FT,
bukan dari taruhan — jadi NO BET pun punya jejak benar/salah.

Tiap fungsi menerima satu baris history (dict) dan mengembalikan:
  "BENAR"  — prediksi model akan menang bila dipasang
  "SALAH"  — prediksi model akan kalah bila dipasang
  "PUSH"   — hasil seri/push (AH & OU quarter-line)
  None     — tidak bisa ditentukan (data tersimpan tidak cukup)
"""
from typing import Optional

from services.ah_decision import settle_ah
from utils import split_quarter_line


def _fnum(v):
    try:
        if v is None or v == "":
            return None
        x = float(str(v).replace(",", "."))
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def _actual_1x2(hg: int, ag: int) -> str:
    if hg > ag:
        return "HOME"
    if ag > hg:
        return "AWAY"
    return "DRAW"


def x12_top_pick(row: dict) -> Optional[str]:
    """Sisi 1X2 pilihan model (prob hybrid tertinggi, fallback prob model)."""
    probs = {}
    for side, col in (("HOME", "prob_1x2_hybrid_home"),
                      ("DRAW", "prob_1x2_hybrid_draw"),
                      ("AWAY", "prob_1x2_hybrid_away")):
        v = _fnum(row.get(col))
        if v is None:  # fallback ke prob model
            v = _fnum(row.get(f"prob_1x2_model_{side.lower()}"))
        if v is not None:
            probs[side] = v
    if not probs:
        return None
    return max(probs, key=lambda k: probs[k])


def x12_nobet(row: dict) -> Optional[str]:
    """Sisi 1X2 dengan probabilitas hybrid tertinggi vs hasil FT."""
    hg = _fnum(row.get("home_goals"))
    ag = _fnum(row.get("away_goals"))
    if hg is None or ag is None:
        return None
    top = x12_top_pick(row)
    if top is None:
        return None
    return "BENAR" if top == _actual_1x2(int(hg), int(ag)) else "SALAH"


def ah_top_pick(row: dict) -> Optional[str]:
    """Sisi AH pilihan model (field tersimpan, fallback EV tertinggi)."""
    side = str(row.get("ah_model_side") or "").strip().upper()
    if side in ("HOME", "AWAY"):
        return side
    ev_h = _fnum(row.get("ev_ah_home"))
    ev_a = _fnum(row.get("ev_ah_away"))
    if ev_h is None or ev_a is None:
        return None
    return "HOME" if ev_h >= ev_a else "AWAY"


def ah_nobet(row: dict) -> Optional[str]:
    """Sisi AH dengan EV tertinggi vs FT (settle tanpa taruhan)."""
    hg = _fnum(row.get("home_goals"))
    ag = _fnum(row.get("away_goals"))
    line = _fnum(row.get("ah_line"))
    if hg is None or ag is None or line is None:
        return None
    side = ah_top_pick(row)
    if side is None:
        return None
    odds = _fnum(row.get("ah_selected_odds"))
    if odds is None:
        odds = _fnum(row.get("ah_home_odds")) if side == "HOME" else _fnum(row.get("ah_away_odds"))
    if odds is None or odds <= 1:
        odds = 1.90  # odds tidak memengaruhi hasil settle, hanya profit
    _profit, result = settle_ah(int(hg), int(ag), line, side, 100000.0, odds)
    if result in ("FULL WIN", "HALF WIN"):
        return "BENAR"
    if result in ("FULL LOSE", "HALF LOSE"):
        return "SALAH"
    if result == "PUSH":
        return "PUSH"
    return None


def ou_nobet(row: dict) -> Optional[str]:
    """Arah OU tersimpan (kolom prediction) vs total gol FT."""
    hg = _fnum(row.get("home_goals"))
    ag = _fnum(row.get("away_goals"))
    if hg is None or ag is None:
        return None
    direction = str(row.get("ou_model_direction") or "").strip().upper()
    pred = str(row.get("prediction", "")).strip().upper()
    total = int(hg) + int(ag)
    if direction in ("OVER", "UNDER"):
        side = direction
    elif pred.startswith("OVER"):
        side = "OVER"
    elif pred.startswith("UNDER"):
        side = "UNDER"
    else:
        return None
    odds = _fnum(row.get("ou_selected_odds"))
    if odds is None:
        odds = _fnum(row.get(
            "current_over_odds" if side == "OVER" else "current_under_odds"))
    line = _fnum(row.get("ou_model_line"))
    if line is None:
        line = _fnum(row.get("current_ou"))
    if line is None:
        return None
    if odds is None or odds <= 1:
        odds = 1.90  # hanya untuk hitung tanda profit
    profit = 0.0
    for sub_line, weight in split_quarter_line(float(line)):
        s = 100000.0 * weight
        if side == "OVER":
            if total > sub_line:
                profit += s * (odds - 1)
            elif total < sub_line:
                profit -= s
        else:
            if total < sub_line:
                profit += s * (odds - 1)
            elif total > sub_line:
                profit -= s
    if profit > 0:
        return "BENAR"
    if profit < 0:
        return "SALAH"
    return "PUSH"


def count_verdicts(rows, verdict_fn) -> dict:
    """Hitung jumlah BENAR/SALAH/PUSH dari verdict tiap baris history.

    Dipakai metrik akumulasi prediksi pasar yang dijeda (1X2, BTTS):
    akumulasi bukan nominal Rp, tapi hitungan benar/salah.
    Mengembalikan dict {'BENAR': n, 'SALAH': n, 'PUSH': n, 'UNKNOWN': n}.
    """
    counts = {"BENAR": 0, "SALAH": 0, "PUSH": 0, "UNKNOWN": 0}
    for row in rows:
        v = verdict_fn(row if isinstance(row, dict) else row.to_dict())
        if v in counts:
            counts[v] += 1
        else:
            counts["UNKNOWN"] += 1
    return counts


def _prob_btts(row: dict) -> Optional[float]:
    """Probabilitas BTTS model dari baris history (dengan fallback)."""
    prob = _fnum(row.get("prob_btts"))
    if prob is None:
        # Fallback: summary_json (kartu tersimpan) menyimpan prob_btts.
        sj = row.get("summary_json")
        if sj:
            try:
                import json
                data = json.loads(sj) if isinstance(sj, str) else sj
                prob = _fnum(data.get("prob_btts"))
            except (ValueError, TypeError, AttributeError):
                prob = None
    if prob is None:
        # Fallback terakhir: turunkan prob dari EV + odds tersimpan.
        ev_yes = _fnum(row.get("ev_btts_yes"))
        o_yes = _fnum(row.get("market_odds_btts_yes"))
        if ev_yes is not None and o_yes and o_yes > 1:
            prob = (ev_yes + 1.0) / o_yes
    return prob


def btts_top_pick(row: dict) -> Optional[str]:
    """Arah BTTS pilihan model (YES bila prob_btts >= 0.5, else NO)."""
    prob = _prob_btts(row)
    if prob is None:
        return None
    return "YES" if prob >= 0.5 else "NO"


def btts_nobet(row: dict) -> Optional[str]:
    """Arah BTTS model (prob_btts) vs BTTS aktual dari FT."""
    hg = _fnum(row.get("home_goals"))
    ag = _fnum(row.get("away_goals"))
    if hg is None or ag is None:
        return None
    prob = _prob_btts(row)
    if prob is None:
        return None
    model_yes = prob >= 0.5
    actual_yes = int(hg) > 0 and int(ag) > 0
    return "BENAR" if model_yes == actual_yes else "SALAH"
