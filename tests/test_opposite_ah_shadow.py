"""Regresi opposite AH shadow prospektif (2026-12-13).

Definisi dibekukan: AH aktif opposite stake sama produksi, AH NO BET
opposite stake hipotetis flat Rp100.000 terpisah. Shadow tidak
mengubah keputusan/stake/threshold AH produksi.
"""
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.opposite_ah_shadow import (
    OPPOSITE_AH_COLUMNS,
    OPPOSITE_AH_VERSION,
    compute_opposite_ah_shadow,
    evaluate_opposite_ah_shadow,
    format_opposite_ah_text,
    settle_opposite_ah,
)
import services.pending_service as pending_service
from services.pending_service import PendingService


def _summary(**overrides):
    summary = {
        'prediction_ah': 'AWAY', 'stake_ah': 111000.0,
        'ah_model_side': 'AWAY', 'ah_line': 0.75,
        'ah_display_line': 0.75, 'ah_selected_odds': 1.90,
        'ah_selected_ev': 0.08, 'ah_home_odds': 1.95,
        'ah_away_odds': 1.90, 'ah_p_cover': 0.60,
        'ah_p_push': 0.10, 'ah_p_lose': 0.30,
        'confidence_calibration_shadow': {
            'cc_ah_confidence_production': 0.65,
        },
    }
    summary.update(overrides)
    return summary


def test_snapshot_aktif_opposite_exact():
    before = _summary()
    opp = compute_opposite_ah_shadow(before)
    assert set(OPPOSITE_AH_COLUMNS) <= set(opp)
    assert opp['opp_ah_version'] == OPPOSITE_AH_VERSION
    assert opp['opp_ah_status'] == 'active'
    assert opp['opp_ah_production_side'] == 'AWAY'
    assert opp['opp_ah_side'] == 'HOME'
    assert opp['opp_ah_line'] == 0.75
    # Display opposite berlawanan: HOME memberi voor tampil -0,75.
    assert opp['opp_ah_display_line'] == -0.75
    assert opp['opp_ah_odds'] == 1.95
    assert opp['opp_ah_stake'] == 111000.0
    assert opp['opp_ah_production_ev'] == 0.08
    assert opp['opp_ah_production_confidence'] == 0.65
    assert opp['opp_ah_snapshot_at']
    # Produksi tidak disentuh.
    assert before['prediction_ah'] == 'AWAY'
    assert before['stake_ah'] == 111000.0


def test_snapshot_no_bet_hipotetis_flat_terpisah():
    opp = compute_opposite_ah_shadow(_summary(
        prediction_ah='NO BET', stake_ah=0.0,
        ah_model_side='HOME', ah_line=-0.25,
        ah_display_line=0.25, ah_home_odds=1.88,
        ah_away_odds=2.02, ah_selected_ev=-0.01,
        confidence_calibration_shadow=None))
    assert opp['opp_ah_status'] == 'no_bet_hypothetical'
    assert opp['opp_ah_production_side'] == 'HOME'
    assert opp['opp_ah_side'] == 'AWAY'
    assert opp['opp_ah_display_line'] == -0.25
    assert opp['opp_ah_odds'] == 2.02
    assert opp['opp_ah_stake'] == 100000.0
    # Confidence fallback cover + 0,5 push.
    assert abs(opp['opp_ah_production_confidence'] - 0.65) < 1e-9


def test_snapshot_tidak_lengkap_tidak_dikarang():
    for summary in (
            {},
            _summary(prediction_ah=None, ah_model_side=None),
            _summary(ah_home_odds=None),
            _summary(ah_line=None)):
        opp = compute_opposite_ah_shadow(summary)
        assert opp['opp_ah_status'] == 'incomplete'
        assert opp['opp_ah_side'] is None
        assert opp['opp_ah_odds'] is None
        assert opp['opp_ah_stake'] is None


def test_settle_half_push_full():
    # Opposite HOME -0,25 (internal +0,25), FT seri = half lose.
    profit, label = settle_opposite_ah(1, 1, 0.25, 'HOME', 100000, 2.0)
    assert label == 'HALF LOSE' and profit == -50000.0
    # Opposite AWAY +0,25, FT seri = half win.
    profit, label = settle_opposite_ah(1, 1, 0.25, 'AWAY', 100000, 2.0)
    assert label == 'HALF WIN' and profit == 50000.0
    # Garis utuh tepat selisih = push.
    profit, label = settle_opposite_ah(2, 1, 1.0, 'AWAY', 100000, 1.90)
    assert label == 'PUSH' and profit == 0.0
    # Full win/lose.
    profit, label = settle_opposite_ah(0, 1, 0.75, 'AWAY', 100000, 1.90)
    assert label == 'FULL WIN' and abs(profit - 90000.0) < 1e-9
    profit, label = settle_opposite_ah(3, 0, 0.75, 'AWAY', 100000, 1.90)
    assert label == 'FULL LOSE' and profit == -100000.0
    assert settle_opposite_ah(1, 0, None, 'HOME', 100000, 1.9) == (None, None)


def _row(uid, status='active', side='HOME', line=0.25, odds=2.0,
         stake=100000.0, **overrides):
    row = {
        'match_uid': uid, 'home_team': 'Home', 'away_team': 'Away',
        'kickoff_time': '2026-12-13 19:00:00',
        'opp_ah_version': OPPOSITE_AH_VERSION,
        'opp_ah_snapshot_at': '2026-12-13T10:00:00+00:00',
        'opp_ah_status': status,
        'opp_ah_production_side': 'AWAY' if side == 'HOME' else 'HOME',
        'opp_ah_side': side, 'opp_ah_line': line,
        'opp_ah_display_line': -line if side == 'HOME' else line,
        'opp_ah_odds': odds, 'opp_ah_stake': stake,
        'opp_ah_production_ev': 0.05,
        'opp_ah_production_confidence': 0.60,
    }
    row.update(overrides)
    return row


def test_evaluator_aktif_no_bet_dedupe_clv():
    hist = pd.DataFrame([
        # Aktif HOME -0,25 FT seri: half lose -50rb, CLV same-line.
        _row('a', home_goals=1, away_goals=1,
             close_ah_line_internal=0.25, close_ah_home_odds=1.90,
             close_ah_away_odds=1.90),
        # Aktif HOME -0,75 FT 2-0: full win +95rb, closing garis beda.
        _row('b', line=0.75, odds=1.95, home_goals=2, away_goals=0,
             close_ah_line_internal=1.0, close_ah_home_odds=1.80),
        # NO BET hipotetis AWAY +1,00 FT 2-1: push.
        _row('c', status='no_bet_hypothetical', side='AWAY', line=1.0,
             odds=1.90, home_goals=2, away_goals=1),
        # Baris lama tanpa snapshot: dilewati.
        {'match_uid': 'lama', 'home_goals': 1, 'away_goals': 0},
    ])
    dataset = hist.iloc[[0]].copy()  # duplikat history/dataset
    pending = pd.DataFrame([
        _row('d'),
        _row('a'),  # salinan Pending match settle: tidak dobel
        _row('e', status='no_bet_hypothetical', side='AWAY'),
    ])
    result = evaluate_opposite_ah_shadow(
        hist, pending_df=pending, dataset_df=dataset)

    active = result['active']
    assert active['pending_n'] == 1
    assert active['settled_n'] == 2
    assert active['half_lose'] == 1 and active['full_win'] == 1
    assert active['w'] == 1.0 and active['p'] == 0.5
    assert active['l'] == 0.5
    assert active['modal'] == 200000.0
    assert abs(active['profit'] - 45000.0) < 1e-9
    assert abs(active['roi'] - 0.225) < 1e-9
    assert active['clv_n'] == 1
    assert abs(active['clv_mean'] - (2.0 / 1.90 - 1)) < 1e-12
    assert active['clv_positive'] == 1.0

    no_bet = result['no_bet_hypothetical']
    assert no_bet['pending_n'] == 1
    assert no_bet['settled_n'] == 1
    assert no_bet['push'] == 1 and no_bet['profit'] == 0.0
    assert no_bet['roi'] == 0.0
    assert result['total_n'] == 5
    combined = result['combined']
    assert combined['pending_n'] == 2
    assert combined['settled_n'] == 3
    assert combined['w'] == 1.0 and combined['p'] == 1.5
    assert combined['l'] == 0.5
    assert combined['modal'] == 300000.0
    assert abs(combined['profit'] - 45000.0) < 1e-9
    assert abs(combined['roi'] - 0.15) < 1e-9
    assert combined['clv_n'] == 1

    kosong = evaluate_opposite_ah_shadow(pd.DataFrame())
    assert kosong['total_n'] == 0
    assert kosong['active']['roi'] is None
    assert kosong['combined']['roi'] is None


class _FakeStorage:
    def __init__(self, pending):
        self.data = {'pending': pending}

    def load_dataframe(self, resource):
        return self.data.get(resource.id, pd.DataFrame()).copy()

    def save_dataframe(self, resource, df):
        self.data[resource.id] = df.copy()


def test_settlement_membawa_opposite_ke_history_dan_dataset(monkeypatch):
    monkeypatch.setattr(
        pending_service, 'update_league_profile', lambda *a, **k: None)
    opp = compute_opposite_ah_shadow(_summary(
        prediction_ah='NO BET', stake_ah=0.0))
    row = {
        'match_uid': 'Home|Away|2026-12-13 19:00:00',
        'home_team': 'Home', 'away_team': 'Away',
        'league_name': 'Test League', 'league_code': 999,
        'kickoff_time': '2026-12-13 19:00:00',
        'prediction': 'OVER 2.75', 'recommendation': 'NO BET',
        'stake': 0.0, 'current_ou': 2.75,
        'current_over_odds': 1.90, 'current_under_odds': 1.90,
        'prediction_ah': 'NO BET', 'stake_ah': 0.0, 'ah_line': 0.75,
        'ah_home_odds': 1.95, 'ah_away_odds': 1.90,
    }
    row.update(opp)
    storage = _FakeStorage(pd.DataFrame([row]))
    ok, _message, record = PendingService.process_settlement(
        row, 1, 0, 2, 1, storage)
    assert ok
    assert record['prediction_ah'] == 'NO BET'
    assert record['stake_ah'] == 0.0
    for resource in ('history', 'dataset_with_goal'):
        saved = storage.data[resource]
        assert len(saved) == 1
        for col in OPPOSITE_AH_COLUMNS:
            assert col in saved.columns, f'{resource} kehilangan {col}'
            got = saved.iloc[0][col]
            expected = opp[col]
            if expected is None:
                assert got is None or (
                    isinstance(got, float) and math.isnan(got))
            else:
                assert got == expected, f'{resource}.{col} berubah'


def test_pending_contract_teks_kartu_dan_defensive_import():
    from unittest.mock import MagicMock
    sys.modules.setdefault('streamlit', MagicMock())
    from app import PendingContract

    for col in OPPOSITE_AH_COLUMNS:
        assert col in PendingContract.CORE_COLUMNS
    opp = compute_opposite_ah_shadow(_summary())
    assert format_opposite_ah_text(opp) == (
        'Opposite AH shadow (aktif): HOME -0.75 @1.95 - Rp111,000 '
        '(shadow, tidak memengaruhi taruhan)')
    assert format_opposite_ah_text({}) == ''
    assert format_opposite_ah_text(
        compute_opposite_ah_shadow({})) == ''

    source = (Path(__file__).resolve().parents[1] / 'app.py').read_text(
        encoding='utf-8')
    assert 'from services.opposite_ah_shadow import' in source
    assert 'except ImportError:  # redeploy sebagian: opposite AH' in source
    assert 'Opposite AH Shadow (prospektif)' in source
