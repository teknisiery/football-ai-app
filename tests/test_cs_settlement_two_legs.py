"""Settlement CS dengan 1-3 leg (R1, 2026-12-05).

Dulu settlement CS mensyaratkan set lengkap 3 leg; baris dengan leg ke-3
kosong diabaikan (cs_profit = 0). Sejak R1 CS maksimal 2 skor, jadi
cs_score_3 sengaja None pada baris baru — settlement harus tetap menghitung
2 leg itu. Baris legacy yang leg pertamanya saja hilang tetap diabaikan.
"""
import pytest
from services.settlement import SettlementEngine, CORRECT_SCORE_NET_PROFIT, normalize_correct_score_stake


def _stake(odds: float) -> float:
    """Stake per leg — memakai normalize (sudah dibulatkan ke Rp1.000)."""
    return normalize_correct_score_stake(odds)


def _row(**over):
    base = {
        'current_ou': 2.5, 'recommendation': 'NO BET', 'prediction': 'NO BET',
        'stake': 0, 'current_over_odds': 1.90, 'current_under_odds': 1.90,
    }
    base.update(over)
    return base


def test_two_legs_one_hits():
    # Zira-style: 2 leg, yang ke-2 kena (0:1), yang ke-1 kalah.
    row = _row(cs_score_1='1:1', cs_odds_1=4.86,
               cs_score_2='0:1', cs_odds_2=5.22,
               cs_score_3=None, cs_odds_3=None)
    res = SettlementEngine.evaluate(row, 0, 1)
    # Kena: stake (dibulatkan) x (odds-1); kalah: -stake leg 1 (dibulatkan).
    # Profit bersih tidak lagi persis 200rb karena pembulatan stake.
    expected = _stake(5.22) * (5.22 - 1.0) - _stake(4.86)
    assert res['cs_profit'] == pytest.approx(expected, abs=1.0)


def test_two_legs_all_miss():
    row = _row(cs_score_1='1:1', cs_odds_1=6.00,
               cs_score_2='1:2', cs_odds_2=6.60,
               cs_score_3=None, cs_odds_3=None)
    res = SettlementEngine.evaluate(row, 2, 2)
    expected = -(_stake(6.00) + _stake(6.60))
    assert res['cs_profit'] == pytest.approx(expected, abs=1.0)


def test_three_legs_still_settle():
    # Kompatibilitas mundur: baris lama 3 leg tetap dihitung.
    row = _row(cs_score_1='1:1', cs_odds_1=5.60,
               cs_score_2='2:1', cs_odds_2=6.20,
               cs_score_3='1:0', cs_odds_3=6.10)
    res = SettlementEngine.evaluate(row, 1, 1)
    # Kena: stake (dibulatkan) x (odds-1); kalah: -stake tiap leg (dibulatkan).
    expected = (_stake(5.60) * (5.60 - 1.0) - _stake(6.20) - _stake(6.10))
    assert res['cs_profit'] == pytest.approx(expected, abs=1.0)


def test_no_legs_is_zero():
    row = _row(cs_score_1=None, cs_odds_1=None,
               cs_score_2=None, cs_odds_2=None,
               cs_score_3=None, cs_odds_3=None)
    res = SettlementEngine.evaluate(row, 1, 1)
    assert res['cs_profit'] == 0.0


def test_first_leg_missing_is_ignored():
    # Baris legacy rusak: leg 1 hilang tapi leg 2 ada — tetap diabaikan.
    row = _row(cs_score_1=None, cs_odds_1=None,
               cs_score_2='0:1', cs_odds_2=5.22,
               cs_score_3='1:2', cs_odds_3=6.00)
    res = SettlementEngine.evaluate(row, 0, 1)
    assert res['cs_profit'] == 0.0


def test_paused_cs_stake_zero_profit_zero():
    # CS dijeda: skor tersimpan sebagai data, stake 0 -> profit 0,
    # menang maupun kalah (bug 2026-12-07: settlement mengabaikan
    # cs_stake dan menghitung stake ternormalisasi sehingga kerugian
    # palsu terus bertambah di tab Correct Score).
    row = _row(cs_score_1='1:1', cs_odds_1=5.60, cs_stake_1=0.0,
               cs_score_2='1:2', cs_odds_2=9.00, cs_stake_2=0.0,
               cs_score_3=None, cs_odds_3=None, cs_stake_3=None)
    assert SettlementEngine.evaluate(row, 2, 0)['cs_profit'] == 0.0
    assert SettlementEngine.evaluate(row, 1, 1)['cs_profit'] == 0.0


def test_stored_stake_is_used():
    row = _row(cs_score_1='1:1', cs_odds_1=5.60, cs_stake_1=10000.0,
               cs_score_2='1:2', cs_odds_2=9.00, cs_stake_2=5000.0,
               cs_score_3=None, cs_odds_3=None, cs_stake_3=None)
    res = SettlementEngine.evaluate(row, 1, 1)
    assert res['cs_profit'] == pytest.approx(10000.0 * 4.60 - 5000.0)
