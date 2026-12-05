"""Tes unit keputusan Asian Handicap (services/ah_decision.py).

Aturan WAJIB (Ery, 2026-12-05): siapa memberi voor HARUS dari odds 1X2
(tim odds terkecil memberi voor), bukan dari tanda line semata.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ah_decision import (
    ah_cover_probs,
    decide_ah,
    determine_voor_from_1x2,
    display_ah_line,
    ev_ah_from_score_probs,
    resolve_ah_line,
    settle_ah,
)
from utils import split_quarter_line


class TestDisplayAhLine:
    """Line untuk penjudi (konvensi bandar: + = tim menerima voor).

    Line internal adalah handicap home (positif = home memberi voor).
    Broadmeadow menerima +1,25 (line internal -1,25) harus tampil
    'HOME +1,25', bukan 'HOME -1,25' — itulah yang membingungkan Ery.
    """

    def test_broadmeadow_home_receives(self):
        # Away memberi voor -> line internal -1,25; taruhan HOME tampil +1,25.
        assert display_ah_line(-1.25, 'HOME') == 1.25
        assert display_ah_line(-1.25, 'home') == 1.25

    def test_syunik_away_receives(self):
        # Home memberi voor -> line internal +0,25; taruhan AWAY tampil +0,25.
        assert display_ah_line(0.25, 'AWAY') == 0.25

    def test_home_gives(self):
        # Home memberi voor -> line internal +1,25; taruhan HOME tampil -1,25.
        assert display_ah_line(1.25, 'HOME') == -1.25

    def test_away_gives_bet_away(self):
        # Away memberi voor -> line internal -1,25; taruhan AWAY tampil -1,25.
        assert display_ah_line(-1.25, 'AWAY') == -1.25

    def test_zero_and_invalid(self):
        assert display_ah_line(0.0, 'HOME') == 0.0
        assert display_ah_line(0.0, 'AWAY') == 0.0
        assert display_ah_line(None, 'HOME') == 0.0
        assert display_ah_line('abc', 'HOME') == 0.0
        assert display_ah_line(float('nan'), 'HOME') == 0.0
        # Side tidak dikenal: kembalikan line apa adanya.
        assert display_ah_line(-1.25, 'DRAW') == -1.25
        assert display_ah_line(-1.25, None) == -1.25


class TestSplitQuarterLineNegative:
    """Regresi bug 2026-12-05: split garis quarter NEGATIF (AH saat tim
    tandang memberi voor) dulu salah karena `% 1` dan int() — mis.
    split(-0.25) jadi [(0.5, 0.5), (1.0, 0.5)]. Harus pakai math.floor."""

    def test_negative_quarter_lines(self):
        assert split_quarter_line(-0.25) == [(-0.5, 0.5), (0.0, 0.5)]
        assert split_quarter_line(-0.75) == [(-1.0, 0.5), (-0.5, 0.5)]
        assert split_quarter_line(-1.25) == [(-1.5, 0.5), (-1.0, 0.5)]
        assert split_quarter_line(-1.75) == [(-2.0, 0.5), (-1.5, 0.5)]

    def test_negative_whole_and_half_unchanged(self):
        assert split_quarter_line(-1.0) == [(-1.0, 1.0)]
        assert split_quarter_line(-0.5) == [(-0.5, 1.0)]
        assert split_quarter_line(0.0) == [(0.0, 1.0)]

    def test_positive_lines_unchanged(self):
        # Perilaku lama untuk garis positif (OU) tidak berubah.
        assert split_quarter_line(2.75) == [(2.5, 0.5), (3.0, 0.5)]
        assert split_quarter_line(2.25) == [(2.0, 0.5), (2.5, 0.5)]
        assert split_quarter_line(2.5) == [(2.5, 1.0)]
        assert split_quarter_line(0.25) == [(0.0, 0.5), (0.5, 0.5)]
        assert split_quarter_line(0.75) == [(0.5, 0.5), (1.0, 0.5)]


# Distribusi skor sederhana (probabilitas total = 1.0).
# P(home win) = 0.50, P(draw) = 0.25, P(away win) = 0.25.
SCORES = [
    (1, 0, 0.20), (2, 0, 0.10), (2, 1, 0.15), (3, 1, 0.05),  # home win 0.50
    (0, 0, 0.10), (1, 1, 0.15),                               # draw 0.25
    (0, 1, 0.15), (1, 2, 0.10),                               # away win 0.25
]


class TestVoorFrom1x2:
    def test_home_favorite(self):
        assert determine_voor_from_1x2({'home': 1.70, 'draw': 3.50, 'away': 4.50}) == 'home'

    def test_away_favorite(self):
        # Zira vs Sabah: away 1.73 < home 3.90 -> away memberi voor.
        assert determine_voor_from_1x2({'home': 3.90, 'draw': 3.50, 'away': 1.73}) == 'away'

    def test_equal_odds(self):
        assert determine_voor_from_1x2({'home': 2.50, 'draw': 3.20, 'away': 2.50}) is None

    def test_missing(self):
        assert determine_voor_from_1x2(None) is None
        assert determine_voor_from_1x2({}) is None
        assert determine_voor_from_1x2({'home': 1.80}) is None


class TestResolveLine:
    def test_home_voor_positive(self):
        assert resolve_ah_line(0.5, 'home') == 0.5
        assert resolve_ah_line(-0.5, 'home') == 0.5  # tanda dibalik ikut 1X2

    def test_away_voor_negative(self):
        assert resolve_ah_line(0.5, 'away') == -0.5
        assert resolve_ah_line(-0.5, 'away') == -0.5

    def test_no_voor_keeps_raw(self):
        assert resolve_ah_line(-0.75, None) == -0.75
        assert resolve_ah_line(0.0, 'home') == 0.0


class TestCoverProbs:
    def test_half_line(self):
        # Line -0.5: home cover bila diff >= 0 (menang atau seri).
        ph, pa, pp = ah_cover_probs(SCORES, -0.5)
        assert abs(ph - 0.75) < 1e-9   # home win 0.50 + draw 0.25
        assert abs(pa - 0.25) < 1e-9   # away win
        assert pp == 0.0               # tidak ada push di half line

    def test_whole_line_push(self):
        # Line 0: home cover bila diff > 0; push bila diff == 0 (draw).
        ph, pa, pp = ah_cover_probs(SCORES, 0.0)
        assert abs(ph - 0.50) < 1e-9
        assert abs(pa - 0.25) < 1e-9
        assert abs(pp - 0.25) < 1e-9   # draw = push

    def test_quarter_line_split(self):
        # Line 0.25 = setengah di 0 + setengah di 0.5.
        ph, pa, pp = ah_cover_probs(SCORES, 0.25)
        # Di 0: ph 0.50, pa 0.25, pp 0.25. Di 0.5: ph 0.50, pa 0.50, pp 0.
        assert abs(ph - 0.50) < 1e-9
        assert abs(pa - (0.5 * 0.25 + 0.5 * 0.50)) < 1e-9
        assert abs(pp - (0.5 * 0.25)) < 1e-9

    def test_probs_sum_to_one(self):
        for line in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            ph, pa, pp = ah_cover_probs(SCORES, line)
            assert abs(ph + pa + pp - 1.0) < 1e-9, f"line {line}"


class TestEvAh:
    def test_ev_home_positive(self):
        # Line -0.5, P(home cover) 0.75, odds home 1.50 -> EV 0.75*1.5-1 = 0.125.
        ev_h, ev_a = ev_ah_from_score_probs(SCORES, -0.5, 1.50, 3.00)
        assert abs(ev_h - 0.125) < 1e-9
        assert abs(ev_a - (0.25 * 3.00 - 1.0)) < 1e-9

    def test_ev_invalid_odds(self):
        ev_h, ev_a = ev_ah_from_score_probs(SCORES, 0.0, 0.90, 1.80)
        assert ev_h is None and ev_a is None


class TestDecideAh:
    def test_away_favorite_line_flipped(self):
        # Line data +0.5 tapi odds 1X2 bilang AWAY favorit -> line jadi -0.5.
        ah_odds = {'current_line': 0.5, 'current_home': 2.10, 'current_away': 1.80}
        odds_1x2 = {'home': 3.90, 'draw': 3.50, 'away': 1.73}
        d = decide_ah(SCORES, ah_odds, odds_1x2)
        assert d['ah_voor'] == 'away'
        assert d['ah_line'] == -0.5
        # Line -0.5: P(home cover) 0.75, EV home 0.75*2.10-1 = 0.575 > threshold.
        assert d['prediction_ah'] == 'HOME'
        assert d['stake_ah'] > 0

    def test_no_bet_when_ev_low(self):
        ah_odds = {'current_line': 0.0, 'current_home': 1.90, 'current_away': 1.90}
        odds_1x2 = {'home': 2.00, 'draw': 3.40, 'away': 3.60}
        d = decide_ah(SCORES, ah_odds, odds_1x2)
        # Line 0: EV home = 0.50*1.90 + 0.25 - 1 = 0.20; EV away = 0.25*1.90+0.25-1 = -0.275.
        assert d['prediction_ah'] == 'HOME'
        # Odds sangat rendah -> EV negatif -> NO BET.
        ah_odds2 = {'current_line': 0.0, 'current_home': 1.40, 'current_away': 1.40}
        d2 = decide_ah(SCORES, ah_odds2, odds_1x2)
        assert d2['prediction_ah'] == 'NO BET'
        assert d2['stake_ah'] == 0.0

    def test_missing_inputs(self):
        assert decide_ah([], {'current_line': 0.0, 'current_home': 1.90, 'current_away': 1.90}, None)['prediction_ah'] is None
        assert decide_ah(SCORES, None, None)['prediction_ah'] is None


class TestSettleAh:
    def test_full_win_loss(self):
        # Home -0.5, FT 2-1 (diff 1 > -0.5): HOME menang penuh.
        profit, res = settle_ah(2, 1, -0.5, 'HOME', 50000, 1.80)
        assert res == 'FULL WIN' and abs(profit - 50000 * 0.80) < 1e-6
        # AWAY di line yang sama kalah penuh.
        profit, res = settle_ah(2, 1, -0.5, 'AWAY', 50000, 1.80)
        assert res == 'FULL LOSE' and abs(profit + 50000) < 1e-6

    def test_push_whole_line(self):
        # Home -1, FT 1-0 (diff 1 == 1): push.
        profit, res = settle_ah(1, 0, 1.0, 'HOME', 50000, 1.90)
        assert res == 'PUSH' and profit == 0.0

    def test_quarter_line_half_win(self):
        # Home +0.75 (memberi 0.75), FT 1-0 (diff 1): split +0.5 WIN + +1.0 PUSH -> HALF WIN.
        profit, res = settle_ah(1, 0, 0.75, 'HOME', 100000, 2.00)
        assert res == 'HALF WIN'
        assert abs(profit - 50000 * (2.00 - 1.0)) < 1e-6

    def test_quarter_line_half_lose(self):
        # Home +0.25 (memberi 0.25), FT 0-0 (diff 0): split 0 PUSH + 0.5 LOSE -> HALF LOSE (home).
        profit, res = settle_ah(0, 0, 0.25, 'HOME', 100000, 1.90)
        assert res == 'HALF LOSE'
        assert abs(profit + 50000) < 1e-6
        # Away di line yang sama: split 0 PUSH + 0.5 WIN -> HALF WIN.
        profit, res = settle_ah(0, 0, 0.25, 'AWAY', 100000, 1.90)
        assert res == 'HALF WIN'
        assert abs(profit - 50000 * (1.90 - 1.0)) < 1e-6

    def test_draw_line_zero(self):
        # Line 0, FT 1-1: push untuk kedua sisi.
        profit, res = settle_ah(1, 1, 0.0, 'HOME', 50000, 1.90)
        assert res == 'PUSH' and profit == 0.0
