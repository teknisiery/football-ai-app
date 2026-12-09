# tests/test_clv.py — P1-3: Closing Line Value (CLV) tracking.
import pytest
from utils import compute_clv
from services.settlement import SettlementEngine


class TestComputeClv:
    def test_positive_when_bet_beats_close(self):
        # Bet @2.00, close @1.90 -> beat the close by +5.26%.
        assert compute_clv(2.00, 1.90) == pytest.approx(2.00 / 1.90 - 1.0)

    def test_negative_when_bet_worse_than_close(self):
        assert compute_clv(1.90, 2.00) == pytest.approx(1.90 / 2.00 - 1.0)

    def test_zero_when_same_odds(self):
        assert compute_clv(2.00, 2.00) == pytest.approx(0.0)

    def test_none_when_close_missing(self):
        assert compute_clv(2.00, None) is None
        assert compute_clv(2.00, 0) is None
        assert compute_clv(2.00, 1.0) is None
        assert compute_clv(None, 1.90) is None

    def test_none_when_bet_odds_invalid(self):
        assert compute_clv(1.0, 1.90) is None
        assert compute_clv(0.5, 1.90) is None


class TestSettlementClv:
    def _row(self, **over):
        base = {
            'current_ou': 3.0, 'recommendation': 'OVER', 'prediction': 'OVER 3.0',
            'stake': 100000, 'current_over_odds': 2.04, 'current_under_odds': 1.81,
        }
        base.update(over)
        return base

    def test_clv_over_with_close_odds(self):
        row = self._row(close_over_odds=1.95, close_under_odds=1.90)
        res = SettlementEngine.evaluate(row, 3, 1)
        assert res['clv'] == pytest.approx(2.04 / 1.95 - 1.0)
        assert res['result'] == 'FULL WIN'

    def test_clv_under_uses_under_odds(self):
        row = self._row(recommendation='UNDER', prediction='UNDER 3.0',
                        close_over_odds=2.10, close_under_odds=1.70)
        res = SettlementEngine.evaluate(row, 1, 1)
        assert res['clv'] == pytest.approx(1.81 / 1.70 - 1.0)

    def test_clv_none_when_no_close_odds(self):
        res = SettlementEngine.evaluate(self._row(), 3, 1)
        assert res['clv'] is None

    def test_clv_none_for_no_bet(self):
        row = self._row(recommendation='NO BET', prediction='NO BET', stake=0,
                        close_over_odds=1.95, close_under_odds=1.90)
        res = SettlementEngine.evaluate(row, 3, 1)
        assert res['clv'] is None


class TestSettlementClvMarkets:
    def test_clv_none_when_closing_line_differs(self):
        row = {
            'current_ou': 2.5, 'recommendation': 'OVER',
            'prediction': 'OVER 2.5', 'stake': 100000,
            'current_over_odds': 2.0, 'current_under_odds': 1.8,
            'close_ou_line': 2.75, 'close_over_odds': 1.9,
            'close_under_odds': 1.9,
        }
        assert SettlementEngine.evaluate(row, 2, 1)['clv_ou'] is None

    def test_clv_ah_and_1x2(self):
        row = {
            'current_ou': 2.5, 'recommendation': 'NO BET',
            'prediction': 'OVER 2.5', 'stake': 0,
            'prediction_ah': 'AWAY', 'stake_ah': 100000,
            'ah_line': 0.75, 'ah_home_odds': 1.85, 'ah_away_odds': 1.95,
            'close_ah_line_internal': 0.75,
            'close_ah_home_odds': 1.80, 'close_ah_away_odds': 2.00,
            'prediction_1x2': 'HOME', 'market_odds_1x2_home': 2.10,
            'close_1x2_home_odds': 2.00,
        }
        res = SettlementEngine.evaluate(row, 1, 1)
        assert res['clv_ah'] == pytest.approx(1.95 / 2.00 - 1)
        assert res['clv_1x2'] == pytest.approx(2.10 / 2.00 - 1)
