"""Regresi penyimpanan AH/OU NO BET untuk evaluasi (2026-12-12).

NO BET tetap stake 0 dan tidak mengubah keputusan produksi, tetapi
sisi/arah model, garis, odds, EV, probabilitas, dan alasan harus
tersimpan agar profit hipotetis bisa dihitung exact sesudah FT.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ah_decision import decide_ah
from services.decision_engine import evaluate_ou_decision
from services.nobet_accuracy import ah_nobet, ah_top_pick, ou_nobet
from services.pending_service import PendingService
import services.pending_service as pending_service

SCORES = [
    (1, 0, 0.20), (2, 0, 0.10), (2, 1, 0.15), (3, 1, 0.05),
    (0, 0, 0.10), (1, 1, 0.15),
    (0, 1, 0.15), (1, 2, 0.10),
]


def test_ah_no_bet_field_lengkap_stake_nol():
    d = decide_ah(
        SCORES,
        {'current_line': 0.25, 'current_home': 1.40, 'current_away': 1.40},
        {'home': 2.00, 'draw': 3.40, 'away': 3.60},
    )
    assert d['prediction_ah'] == 'NO BET'
    assert d['stake_ah'] == 0.0
    assert d['ev_home'] <= 0.02 and d['ev_away'] <= 0.02
    assert d['ah_model_side'] in ('HOME', 'AWAY')
    assert d['ah_line'] == 0.25
    assert d['ah_display_line'] is not None
    assert d['ah_selected_odds'] == 1.40
    assert d['ah_selected_ev'] == max(d['ev_home'], d['ev_away'])
    assert d['ah_home_odds'] == 1.40 and d['ah_away_odds'] == 1.40
    total = d['ah_p_cover'] + d['ah_p_push'] + d['ah_p_lose']
    assert abs(total - 1.0) < 1e-9
    assert d['ah_no_bet_reason'] == 'ev_threshold'
    assert d['ah_ev_threshold'] == 0.02


def test_ah_aktif_tidak_berubah():
    d = decide_ah(
        SCORES,
        {'current_line': 0.5, 'current_home': 2.10, 'current_away': 1.80},
        {'home': 3.90, 'draw': 3.50, 'away': 1.73},
    )
    assert d['prediction_ah'] == 'HOME'
    assert d['stake_ah'] > 0
    assert d['ah_model_side'] == 'HOME'
    assert d['ah_no_bet_reason'] is None


def test_ah_data_tidak_lengkap_alasan_jelas_field_kosong_aman():
    for d in (
            decide_ah([], {'current_line': 0.0, 'current_home': 1.90,
                           'current_away': 1.90}, None),
            decide_ah(SCORES, None, None),
            decide_ah(SCORES, {'current_line': 0.0, 'current_home': 0.90,
                               'current_away': 1.90}, None)):
        assert d['prediction_ah'] is None
        assert d['stake_ah'] == 0.0
        assert d['ah_no_bet_reason'] == 'incomplete_data'
        assert d['ah_model_side'] is None
        assert d['ah_display_line'] is None
        assert d['ah_selected_odds'] is None
        assert d['ah_selected_ev'] is None
        assert d['ah_p_cover'] is None


def test_ou_no_bet_field_lengkap_stake_nol():
    d = evaluate_ou_decision(
        0.55, -0.01, -0.08, ou_line=2.5, over_odds=1.80, under_odds=2.00)
    assert d['recommendation'] == 'NO BET'
    assert d['stake'] == 0.0
    assert d['ou_model_direction'] == 'OVER'
    assert d['ou_model_line'] == 2.5
    assert d['ou_over_odds'] == 1.80 and d['ou_under_odds'] == 2.00
    assert d['ou_selected_odds'] == 1.80
    assert d['ou_ev_over'] == -0.01 and d['ou_ev_under'] == -0.08
    assert d['ou_selected_ev'] == -0.01
    assert d['ou_prob_over'] == 0.55 and abs(d['ou_prob_under'] - 0.45) < 1e-9
    assert d['ou_prob_selected'] == 0.55
    assert d['ou_no_bet_reason'] == 'ev_threshold'


def test_ou_aktif_dan_data_tidak_lengkap():
    aktif = evaluate_ou_decision(
        0.60, 0.10, -0.20, ou_line=2.5, over_odds=1.90, under_odds=1.90)
    assert aktif['recommendation'] == 'TARUHAN OVER'
    assert aktif['stake'] == 100000.0
    assert aktif['ou_no_bet_reason'] is None

    kosong = evaluate_ou_decision(0.55, -0.01, -0.08)
    assert kosong['recommendation'] == 'NO BET'
    assert kosong['stake'] == 0.0
    assert kosong['ou_no_bet_reason'] == 'incomplete_data'
    assert kosong['ou_model_line'] is None
    assert kosong['ou_selected_odds'] is None


def test_nobet_accuracy_memakai_field_tersimpan():
    ah_row = {
        'home_goals': 0, 'away_goals': 2, 'ah_line': -0.5,
        'ah_model_side': 'AWAY', 'ah_selected_odds': 1.95,
        # EV lama sengaja berlawanan: field tersimpan harus menang.
        'ev_ah_home': 0.20, 'ev_ah_away': -0.10,
    }
    assert ah_top_pick(ah_row) == 'AWAY'
    assert ah_nobet(ah_row) == 'BENAR'

    ou_row = {
        'home_goals': 0, 'away_goals': 0, 'prediction': 'OVER 2.5',
        'ou_model_direction': 'UNDER', 'ou_model_line': 2.5,
        'ou_selected_odds': 1.90,
    }
    assert ou_nobet(ou_row) == 'BENAR'


class _FakeStorage:
    def __init__(self, pending):
        self.data = {'pending': pending}

    def load_dataframe(self, resource):
        return self.data.get(resource.id, pd.DataFrame()).copy()

    def save_dataframe(self, resource, df):
        self.data[resource.id] = df.copy()


def test_settlement_membawa_field_nobet_ke_history_dan_dataset(monkeypatch):
    monkeypatch.setattr(
        pending_service, 'update_league_profile', lambda *a, **k: None)
    ah = decide_ah(
        SCORES,
        {'current_line': 0.25, 'current_home': 1.40, 'current_away': 1.40},
        {'home': 2.00, 'draw': 3.40, 'away': 3.60},
    )
    ou = evaluate_ou_decision(
        0.55, -0.01, -0.08, ou_line=2.5, over_odds=1.80, under_odds=2.00)
    row = {
        'match_uid': 'Home|Away|2026-12-12 19:00:00',
        'home_team': 'Home', 'away_team': 'Away',
        'league_name': 'Test League', 'league_code': 999,
        'kickoff_time': '2026-12-12 19:00:00',
        'prediction': 'OVER 2.5', 'recommendation': 'NO BET', 'stake': 0.0,
        'current_ou': 2.5, 'current_over_odds': 1.80,
        'current_under_odds': 2.00,
        'prediction_ah': ah['prediction_ah'], 'stake_ah': ah['stake_ah'],
        'ah_line': ah['ah_line'], 'ev_ah_home': ah['ev_home'],
        'ev_ah_away': ah['ev_away'], 'ah_home_odds': ah['ah_home_odds'],
        'ah_away_odds': ah['ah_away_odds'],
    }
    for col in ('ah_model_side', 'ah_display_line', 'ah_selected_odds',
                'ah_selected_ev', 'ah_p_cover', 'ah_p_push', 'ah_p_lose',
                'ah_no_bet_reason', 'ah_ev_threshold'):
        row[col] = ah[col]
    row['ah_p_home_cover'] = ah['p_home_cover']
    row['ah_p_away_cover'] = ah['p_away_cover']
    for col in ('ou_model_direction', 'ou_model_line', 'ou_over_odds',
                'ou_under_odds', 'ou_selected_odds', 'ou_ev_over',
                'ou_ev_under', 'ou_selected_ev', 'ou_prob_over',
                'ou_prob_under', 'ou_prob_selected', 'ou_no_bet_reason',
                'ou_ev_threshold_over', 'ou_ev_threshold_under'):
        row[col] = ou[col]

    storage = _FakeStorage(pd.DataFrame([row]))
    ok, _message, record = PendingService.process_settlement(
        row, 0, 0, 1, 0, storage)
    assert ok
    assert record['prediction_ah'] == 'NO BET' and record['stake_ah'] == 0.0
    assert record['recommendation'] == 'NO BET' and record['stake'] == 0.0

    for resource in ('history', 'dataset_with_goal'):
        saved = storage.data[resource]
        assert len(saved) == 1
        got = saved.iloc[0]
        for col in row:
            if col in ('league_name',) and resource == 'dataset_with_goal':
                continue
            assert col in saved.columns, f'{resource} kehilangan {col}'
            assert got[col] == row[col], f'{resource}.{col} berubah'
    assert storage.data['pending'].empty


def test_pending_contract_dan_teks_kartu_nobet():
    from unittest.mock import MagicMock
    sys.modules.setdefault('streamlit', MagicMock())
    from app import PendingContract, ah_no_bet_text, ou_no_bet_text

    for col in ('ah_model_side', 'ah_display_line', 'ah_selected_odds',
                'ah_selected_ev', 'ah_p_cover', 'ah_p_push', 'ah_p_lose',
                'ah_no_bet_reason', 'ou_model_direction', 'ou_model_line',
                'ou_selected_odds', 'ou_selected_ev', 'ou_prob_selected',
                'ou_no_bet_reason'):
        assert col in PendingContract.CORE_COLUMNS

    ah_text = ah_no_bet_text({
        'ah_model_side': 'AWAY', 'ah_display_line': 0.25,
        'ah_selected_odds': 1.95, 'ah_selected_ev': -0.01,
        'ah_no_bet_reason': 'ev_threshold'})
    assert ah_text == 'AH (NO BET AWAY +0.25 @1.95 EV -1.0%, stake Rp0)'

    ou_text = ou_no_bet_text({
        'ou_model_direction': 'OVER', 'ou_model_line': 2.5,
        'ou_selected_odds': 1.80, 'ou_selected_ev': -0.01,
        'ou_no_bet_reason': 'ev_threshold'})
    assert ou_text == 'OVER 2.50 (NO BET @1.80 EV -1.0%, stake Rp0)'

    assert ah_no_bet_text({'ah_no_bet_reason': 'incomplete_data'}) == \
        'AH (NO BET — data tidak lengkap, stake Rp0)'


def test_ou_decision_compat_modul_lama_redeploy_sebagian():
    """Regresi TypeError produksi 12 Des 2026 setelah commit 7ddcb8e.

    app.py baru memanggil evaluate_ou_decision(..., ou_line=...),
    tetapi services.decision_engine lama yang masih ter-cache/ter-deploy
    sebagian tidak mengenal kwarg itu:
    TypeError: got an unexpected keyword argument 'ou_line'.
    Wrapper compat harus memanggil fungsi lama tanpa kwarg baru,
    keputusan/stake persis sama, field NO BET tetap lengkap.
    """
    from unittest.mock import MagicMock
    sys.modules.setdefault('streamlit', MagicMock())
    from app import evaluate_ou_decision_compat

    def evaluate_ou_decision_lama(prob_over, ev_over, ev_under,
                                  ev_th_over=0.02, ev_th_under=0.02,
                                  default_stake=100000.0):
        if prob_over >= 0.5 and ev_over > ev_th_over:
            return {'ou_pred': 'OVER', 'recommendation': 'TARUHAN OVER',
                    'rec_color': 'a', 'stake': default_stake}
        if 1.0 - prob_over >= 0.5 and ev_under > ev_th_under:
            return {'ou_pred': 'UNDER', 'recommendation': 'TARUHAN UNDER',
                    'rec_color': 'a', 'stake': default_stake}
        return {'ou_pred': 'OVER' if prob_over >= 0.5 else 'UNDER',
                'recommendation': 'NO BET', 'rec_color': 'd', 'stake': 0.0}

    no_bet = evaluate_ou_decision_compat(
        evaluate_ou_decision_lama, 0.55, -0.01, -0.08,
        ev_th_over=0.02, ev_th_under=0.02,
        ou_line=2.5, over_odds=1.80, under_odds=2.00)
    assert no_bet['recommendation'] == 'NO BET'
    assert no_bet['stake'] == 0.0
    assert no_bet['ou_model_direction'] == 'OVER'
    assert no_bet['ou_model_line'] == 2.5
    assert no_bet['ou_selected_odds'] == 1.80
    assert no_bet['ou_selected_ev'] == -0.01
    assert no_bet['ou_prob_selected'] == 0.55
    assert no_bet['ou_no_bet_reason'] == 'ev_threshold'

    aktif = evaluate_ou_decision_compat(
        evaluate_ou_decision_lama, 0.60, 0.10, -0.20,
        ev_th_over=0.02, ev_th_under=0.02,
        ou_line=2.5, over_odds=1.90, under_odds=1.90)
    assert aktif['recommendation'] == 'TARUHAN OVER'
    assert aktif['stake'] == 100000.0
    assert aktif['ou_no_bet_reason'] is None

    # Fungsi baru tetap dipakai apa adanya.
    baru = evaluate_ou_decision_compat(
        evaluate_ou_decision, 0.55, -0.01, -0.08,
        ev_th_over=0.02, ev_th_under=0.02,
        ou_line=2.5, over_odds=1.80, under_odds=2.00)
    assert baru['recommendation'] == 'NO BET'
    assert baru['ou_selected_odds'] == 1.80
