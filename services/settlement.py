# services/settlement.py
import numpy as np
from typing import Dict
from utils import settle_basic, split_quarter_line, round_stake

def pd_is_na(value):
    return value is None or (isinstance(value, float) and np.isnan(value))


CORRECT_SCORE_NET_PROFIT = 200000.0

def normalize_correct_score_stake(odds: float, target_net_profit: float = CORRECT_SCORE_NET_PROFIT) -> float:
    """Return the stake required to target a fixed net profit per winning CS leg."""
    try:
        odds = float(odds)
        target_net_profit = float(target_net_profit)
    except (TypeError, ValueError):
        return 0.0
    if odds <= 1.0 or target_net_profit <= 0.0:
        return 0.0
    return round_stake(target_net_profit / (odds - 1.0))


def _clv_same_line(bet_odds, close_odds, bet_line, close_line):
    """CLV hanya bila closing odds berada pada garis yang sama.

    Closing odds pada garis berbeda tidak sebanding langsung; garis
    closing tetap disimpan terpisah sebagai data pergerakan pasar.
    Bila garis closing tidak dicatat (data lama), CLV dihitung seperti
    sebelumnya agar riwayat lama tidak berubah.
    """
    try:
        if close_line is not None and not pd_is_na(close_line):
            if abs(float(close_line) - float(bet_line)) > 1e-9:
                return None
        from utils import compute_clv
        return compute_clv(float(bet_odds), float(close_odds))
    except (TypeError, ValueError):
        return None

class SettlementEngine:
    @staticmethod
    def evaluate(row: dict, home_goals: int, away_goals: int) -> Dict:
        """
        Menghitung seluruh hasil settlement untuk satu pertandingan.
        row: dictionary berisi data pertandingan (seperti yang disimpan di history).
        home_goals, away_goals: skor akhir.
        Return: dict dengan profit_ou, result_ou, actual_over, actual_btts, profit_cs.
        """
        total_goals = home_goals + away_goals
        ou_line = float(row.get('current_ou', 2.5))
        rec = str(row.get('recommendation', '')).strip().upper()
        stake_val = row.get('stake', 100000)

        # Baris tanpa catatan taruhan (recommendation/stake kosong/NaN)
        # BUKAN taruhan: lewati sebagai NO BET (profit 0). Jangan
        # default ke Rp100.000 — itu yang memalsukan akumulasi OU:
        # 887 baris Mar–Jul 2026 tanpa catatan terhitung sebagai
        # taruhan Rp100.000 dan menyumbang +Rp31,1jt palsu (2026-12-06).
        if rec in ('NO BET', 'NAN', '') or pd_is_na(stake_val):
            profit_ou = 0.0
            result_ou = "NO BET"
            clv = None
        elif float(stake_val) == 0:
            profit_ou = 0.0
            result_ou = "NO BET"
            clv = None
        else:
            effective_stake = float(stake_val)
            pred_str = str(row.get('prediction', '')).strip().upper()
            if pred_str.startswith('OVER'):
                bet_type = "OVER"
                odds = float(row.get('current_over_odds', 1.0))
            elif pred_str.startswith('UNDER'):
                bet_type = "UNDER"
                odds = float(row.get('current_under_odds', 1.0))
            else:
                # Tidak bisa menentukan arah taruhan, anggap NO BET
                return {
                    'profit': 0.0,
                    'result': 'UNKNOWN',
                    'actual_over': np.nan,
                    'actual_btts': 0,
                    'cs_profit': 0.0,
                    'clv': None,
                    'clv_ou': None,
                    'clv_ah': None,
                    'clv_1x2': None,
                }

            # P1-3 (CLV): bandingkan odds taruhan dengan closing odds pada
            # garis yang sama. close_*_odds diisi saat settlement; bila tidak
            # diisi, CLV = None (tidak dihitung, bukan 0).
            close_odds = row.get(
                'close_over_odds' if bet_type == "OVER"
                else 'close_under_odds')
            clv = _clv_same_line(
                odds, close_odds, ou_line, row.get('close_ou_line'))

            splits = split_quarter_line(ou_line)
            total_profit = 0.0
            results = []
            for line, weight in splits:
                result = settle_basic(total_goals, line, bet_type)
                results.append(result)
                if result == "WIN":
                    total_profit += effective_stake * weight * (odds - 1)
                elif result == "LOSE":
                    total_profit -= effective_stake * weight

            if len(results) == 1:
                if results[0] == "WIN": result_ou = "FULL WIN"
                elif results[0] == "LOSE": result_ou = "FULL LOSE"
                else: result_ou = "PUSH"
            else:
                r1, r2 = results
                if r1 == "WIN" and r2 == "WIN": result_ou = "FULL WIN"
                elif r1 == "LOSE" and r2 == "LOSE": result_ou = "FULL LOSE"
                elif r1 == "PUSH" and r2 == "PUSH": result_ou = "PUSH"
                elif (r1 == "WIN" and r2 == "PUSH") or (r1 == "PUSH" and r2 == "WIN"): result_ou = "HALF WIN"
                elif (r1 == "LOSE" and r2 == "PUSH") or (r1 == "PUSH" and r2 == "LOSE"): result_ou = "HALF LOSE"
                # Blok WIN + LOSE telah dihapus karena tidak mungkin terjadi secara matematis
                else: result_ou = "UNKNOWN"
            profit_ou = total_profit

        # Actual Over/BTTS
        if total_goals > ou_line:
            actual_over = 1
        elif total_goals < ou_line:
            actual_over = 0
        else:
            actual_over = np.nan
        actual_btts = 1 if (home_goals > 0 and away_goals > 0) else 0

        # Correct Score settlement: settle the legs that are present (1-3).
        # R1 (2026-12-05): CS kini maksimal 2 skor, jadi cs_score_3 sengaja
        # None pada baris baru — itu BUKAN baris rusak. Kumpulkan leg secara
        # berurutan dan berhenti pada celah pertama; baris legacy yang
        # leg pertamanya saja sudah hilang tetap menghasilkan 0 leg (diabaikan).
        cs_profit = 0.0
        cs_legs = []
        for i in range(1, 4):
            score_str = row.get(f'cs_score_{i}')
            odds_raw = row.get(f'cs_odds_{i}')
            if score_str is None or odds_raw is None or pd_is_na(score_str) or pd_is_na(odds_raw):
                break
            try:
                h, a = map(int, str(score_str).strip().split(':'))
                odds = float(odds_raw)
            except (TypeError, ValueError):
                break
            if not np.isfinite(odds) or odds <= 1.0:
                break
            # Stake tersimpan menentukan taruhan nyata. CS dijeda =
            # stake 0 -> profit 0, skor hanya data pembelajaran.
            # Baris legacy tanpa stake memakai stake ternormalisasi lama.
            stake_raw = row.get(f'cs_stake_{i}')
            if stake_raw is None or pd_is_na(stake_raw):
                stake = normalize_correct_score_stake(odds)
            else:
                try:
                    stake = float(stake_raw)
                except (TypeError, ValueError):
                    stake = 0.0
            cs_legs.append((h, a, odds, stake))

        for h, a, odds, stake in cs_legs:
            if stake <= 0:
                continue
            if h == home_goals and a == away_goals:
                cs_profit += stake * (odds - 1.0)
            else:
                cs_profit -= stake

        # CLV AH: sisi taruhan dari prediction_ah, hanya bila stake aktif
        # dan garis closing sama dengan garis taruhan (internal).
        clv_ah = None
        ah_side = str(row.get('prediction_ah') or '').strip().upper()
        try:
            ah_stake = float(row.get('stake_ah') or 0)
        except (TypeError, ValueError):
            ah_stake = 0.0
        if ah_side in ('HOME', 'AWAY') and ah_stake > 0:
            clv_ah = _clv_same_line(
                row.get('ah_home_odds' if ah_side == 'HOME'
                        else 'ah_away_odds'),
                row.get('close_ah_home_odds' if ah_side == 'HOME'
                        else 'close_ah_away_odds'),
                row.get('ah_line'),
                row.get('close_ah_line_internal'))

        # CLV 1X2 sebagai info (pasar ini tidak dipertaruhkan): sisi dari
        # prediction_1x2 bila HOME/DRAW/AWAY.
        clv_1x2 = None
        x12_side = str(row.get('prediction_1x2') or '').strip().upper()
        if x12_side in ('HOME', 'DRAW', 'AWAY'):
            key = x12_side.lower()
            clv_1x2 = _clv_same_line(
                row.get(f'market_odds_1x2_{key}'),
                row.get(f'close_1x2_{key}_odds'),
                0, 0)

        return {
            'profit': profit_ou,
            'result': result_ou,
            'actual_over': actual_over,
            'actual_btts': actual_btts,
            'cs_profit': cs_profit,
            'clv': clv,
            'clv_ou': clv,
            'clv_ah': clv_ah,
            'clv_1x2': clv_1x2,
        }
