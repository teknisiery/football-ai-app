"""Regresi kalibrasi confidence shadow AH/OU (2026-12-12).

Shadow tidak mengubah keputusan/stake/threshold produksi. Confidence
shadow v1 adalah blend pasar80/model20 yang di-logit-shrink tetap
0,75 menuju 50%, bukan kalibrator hasil fitting post-hoc.
"""
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.confidence_calibration_shadow import (
    CONFIDENCE_CALIBRATION_COLUMNS,
    CONFIDENCE_CALIBRATION_VERSION,
    compute_confidence_calibration_shadow,
    evaluate_confidence_calibration_shadow,
    fractional_outcome,
    shrink_probability_to_half,
)
import services.pending_service as pending_service
from services.pending_service import PendingService


def _summary(**overrides):
    summary = {
        'recommendation': 'TARUHAN OVER', 'stake': 100000.0,
        'ou_pred': 'OVER', 'ou_line': 2.75,
        'ou_model_direction': 'OVER', 'ou_model_line': 2.75,
        'ou_selected_odds': 1.90, 'ou_selected_ev': 0.10,
        'ou_prob_selected': 0.70, 'confidence_ou': 0.70,
        'prediction_ah': 'AWAY', 'stake_ah': 111000.0,
        'ah_model_side': 'AWAY', 'ah_line': 0.75,
        'ah_display_line': 0.75, 'ah_selected_odds': 1.90,
        'ah_selected_ev': 0.08, 'ah_p_cover': 0.60,
        'ah_p_push': 0.10, 'ah_p_lose': 0.30,
        'market_anchor_shadow': {
            'ma_market_p_over': 0.50, 'ma_market_p_under': 0.40,
            'ma_market_p_ou_push': 0.10,
            'ma_prod_p_over': 0.68, 'ma_prod_p_under': 0.22,
            'ma_prod_p_ou_push': 0.10,
            'ma_prod20_p_over': 0.54, 'ma_prod20_p_under': 0.36,
            'ma_prod20_p_ou_push': 0.10,
            'ma_market_p_ah_home': 0.35, 'ma_market_p_ah_away': 0.55,
            'ma_market_p_ah_push': 0.10,
            'ma_prod20_p_ah_home': 0.38, 'ma_prod20_p_ah_away': 0.52,
            'ma_prod20_p_ah_push': 0.10,
        },
    }
    summary.update(overrides)
    return summary


def test_snapshot_aktif_ah_ou_blend_dan_shrink():
    before = _summary()
    cc = compute_confidence_calibration_shadow(before)

    assert set(CONFIDENCE_CALIBRATION_COLUMNS) <= set(cc)
    assert cc['cc_version'] == CONFIDENCE_CALIBRATION_VERSION
    assert cc['cc_shrink_logit'] == 0.75
    # OU: raw .68+.05, pasar .50+.05, blend .54+.05.
    assert cc['cc_ou_side'] == 'OVER'
    assert cc['cc_ou_active'] is True
    assert cc['cc_ou_segment_key'] == 'OVER 2.75'
    assert abs(cc['cc_ou_p_model_raw'] - 0.73) < 1e-9
    assert abs(cc['cc_ou_p_market_devig'] - 0.55) < 1e-9
    assert abs(cc['cc_ou_p_blend80_20'] - 0.59) < 1e-9
    assert cc['cc_ou_base_source'] == 'blend80_20'
    assert abs(cc['cc_ou_confidence_shadow']
               - shrink_probability_to_half(0.59)) < 1e-12
    assert 0.50 < cc['cc_ou_confidence_shadow'] < 0.59
    # AH: raw .60+.05, pasar .55+.05, blend .52+.05.
    assert cc['cc_ah_side'] == 'AWAY'
    assert cc['cc_ah_active'] is True
    assert cc['cc_ah_segment_key'] == 'AWAY +0.75'
    assert abs(cc['cc_ah_p_model_raw'] - 0.65) < 1e-9
    assert abs(cc['cc_ah_p_market_devig'] - 0.60) < 1e-9
    assert abs(cc['cc_ah_p_blend80_20'] - 0.57) < 1e-9
    # Keputusan produksi tidak disentuh.
    assert before['recommendation'] == 'TARUHAN OVER'
    assert before['stake'] == 100000.0
    assert before['prediction_ah'] == 'AWAY'
    assert before['stake_ah'] == 111000.0


def test_snapshot_no_bet_dan_pasar_kosong():
    cc = compute_confidence_calibration_shadow(_summary(
        recommendation='NO BET', stake=0.0,
        prediction_ah='NO BET', stake_ah=0.0,
        market_anchor_shadow=None,
    ))
    assert cc['cc_ou_active'] is False
    assert cc['cc_ah_active'] is False
    assert cc['cc_ou_p_market_devig'] is None
    assert cc['cc_ou_p_blend80_20'] is None
    assert cc['cc_ou_base_source'] == 'model_only'
    assert cc['cc_ah_base_source'] == 'model_only'
    assert cc['cc_ou_confidence_shadow'] is not None
    assert cc['cc_ah_confidence_shadow'] is not None

    kosong = compute_confidence_calibration_shadow({})
    assert kosong['cc_ah_side'] is None
    assert kosong['cc_ou_side'] is None
    assert kosong['cc_ah_confidence_shadow'] is None
    assert kosong['cc_ou_confidence_shadow'] is None


def test_shrink_tetap_konservatif():
    assert shrink_probability_to_half(0.50) == 0.50
    assert 0.50 < shrink_probability_to_half(0.90) < 0.90
    assert 0.10 < shrink_probability_to_half(0.10) < 0.50
    assert shrink_probability_to_half(None) is None


def test_outcome_quarter_line_fraksional():
    # Over 2,25 total 2 = half lose 0,25; Over 2,75 total 3 = 0,75.
    assert fractional_outcome('ou', 'OVER', 2.25, 1, 1) == 0.25
    assert fractional_outcome('ou', 'OVER', 2.75, 2, 1) == 0.75
    assert fractional_outcome('ou', 'UNDER', 2.75, 2, 1) == 0.25
    # AH away +0,25 (internal home memberi 0,25), FT seri = half win.
    assert fractional_outcome('ah', 'AWAY', 0.25, 1, 1) == 0.75
    assert fractional_outcome('ah', 'HOME', 0.25, 1, 1) == 0.25
    assert fractional_outcome('ah', 'AWAY', 1.0, 2, 1) == 0.5


def _history_row(home_goals, away_goals, ou_shadow, ah_shadow):
    row = {
        'cc_version': CONFIDENCE_CALIBRATION_VERSION,
        'home_goals': home_goals, 'away_goals': away_goals,
        'cc_ou_side': 'OVER', 'cc_ou_line': 2.75,
        'cc_ou_p_model_raw': 0.73, 'cc_ou_p_market_devig': 0.55,
        'cc_ou_p_blend80_20': 0.59,
        'cc_ou_confidence_shadow': ou_shadow,
        'cc_ah_side': 'AWAY', 'cc_ah_line': 0.75,
        'cc_ah_p_model_raw': 0.65, 'cc_ah_p_market_devig': 0.60,
        'cc_ah_p_blend80_20': 0.57,
        'cc_ah_confidence_shadow': ah_shadow,
    }
    return row


def test_evaluator_metrik_bins_ece():
    hist = pd.DataFrame([
        _history_row(2, 1, 0.55, 0.85),   # OU .75, AH away +0.75 menang 1
        _history_row(1, 0, 0.65, 0.75),   # OU 0, AH menang 1
        _history_row(0, 0, 0.95, 0.55),   # OU 0, AH menang 1
        {**_history_row(3, 0, 0.55, 0.55), 'cc_version': 'lama'},
        {**_history_row(None, None, 0.55, 0.55)},
    ])
    result = evaluate_confidence_calibration_shadow(hist)

    assert result['ou']['n'] == 3
    assert result['ah']['n'] == 3
    ou_shadow = result['ou']['variants']['shadow']
    expected_brier = ((0.55 - 0.75) ** 2 + 0.65 ** 2 + 0.95 ** 2) / 3
    assert abs(ou_shadow['brier'] - expected_brier) < 1e-12
    assert ou_shadow['log_loss'] > 0
    assert abs(ou_shadow['mean_confidence'] - (0.55 + 0.65 + 0.95) / 3) < 1e-12
    assert abs(ou_shadow['accuracy'] - 0.25) < 1e-12
    bins = {b['label']: b for b in ou_shadow['bins']}
    assert bins['50-60%']['n'] == 1
    assert bins['50-60%']['accuracy'] == 0.75
    assert bins['60-70%']['n'] == 1
    assert bins['90%+']['n'] == 1
    assert ou_shadow['ece'] is not None and ou_shadow['ece'] > 0
    for market in ('ou', 'ah'):
        for variant in ('model_raw', 'market', 'blend80_20', 'shadow'):
            assert result[market]['variants'][variant]['n'] == 3

    assert evaluate_confidence_calibration_shadow(pd.DataFrame())['ou']['n'] == 0
    assert evaluate_confidence_calibration_shadow(
        pd.DataFrame([{'home_goals': 1}]))['ah']['n'] == 0


class _FakeStorage:
    def __init__(self, pending):
        self.data = {'pending': pending}

    def load_dataframe(self, resource):
        return self.data.get(resource.id, pd.DataFrame()).copy()

    def save_dataframe(self, resource, df):
        self.data[resource.id] = df.copy()


def test_settlement_membawa_kalibrasi_ke_history_dan_dataset(monkeypatch):
    monkeypatch.setattr(
        pending_service, 'update_league_profile', lambda *a, **k: None)
    cc = compute_confidence_calibration_shadow(_summary(
        recommendation='NO BET', stake=0.0,
        prediction_ah='NO BET', stake_ah=0.0))
    row = {
        'match_uid': 'Home|Away|2026-12-12 19:00:00',
        'home_team': 'Home', 'away_team': 'Away',
        'league_name': 'Test League', 'league_code': 999,
        'kickoff_time': '2026-12-12 19:00:00',
        'prediction': 'OVER 2.75', 'recommendation': 'NO BET',
        'stake': 0.0, 'current_ou': 2.75,
        'current_over_odds': 1.90, 'current_under_odds': 1.90,
        'prediction_ah': 'NO BET', 'stake_ah': 0.0, 'ah_line': 0.75,
        'ah_home_odds': 1.90, 'ah_away_odds': 1.90,
    }
    row.update(cc)
    storage = _FakeStorage(pd.DataFrame([row]))
    ok, _message, record = PendingService.process_settlement(
        row, 1, 0, 2, 1, storage)
    assert ok
    assert record['recommendation'] == 'NO BET' and record['stake'] == 0.0
    assert record['prediction_ah'] == 'NO BET' and record['stake_ah'] == 0.0
    for resource in ('history', 'dataset_with_goal'):
        saved = storage.data[resource]
        assert len(saved) == 1
        for col in CONFIDENCE_CALIBRATION_COLUMNS:
            assert col in saved.columns, f'{resource} kehilangan {col}'
            got = saved.iloc[0][col]
            expected = cc[col]
            if expected is None:
                assert got is None or (isinstance(got, float) and math.isnan(got))
            else:
                assert got == expected, f'{resource}.{col} berubah'


def test_pending_contract_dan_teks_kartu():
    from unittest.mock import MagicMock
    sys.modules.setdefault('streamlit', MagicMock())
    from app import PendingContract, confidence_calibration_text

    for col in CONFIDENCE_CALIBRATION_COLUMNS:
        assert col in PendingContract.CORE_COLUMNS
    text = confidence_calibration_text({
        'cc_ou_confidence_production': 0.70,
        'cc_ou_confidence_shadow': 0.57,
    }, 'ou')
    # Match lama: label legacy apa adanya.
    assert text == (
        'Confidence OU (legacy): 70% · shadow terkalibrasi 57%')
    # Match baru: hanya confidence R&D yang tampil.
    text_rd = confidence_calibration_text({
        'confidence_rd_version': 'confidence-rd-v1',
        'confidence_ou': 0.53,
        'confidence_ou_rd': 0.53,
        'cc_ou_confidence_production': 0.86,
        'cc_ou_confidence_shadow': 0.53,
    }, 'ou')
    assert text_rd == (
        'Confidence OU (R&D): 53% '
        '(blend pasar 80% + model 20%, disusutkan ke 50%)')
    assert '86%' not in text_rd
    assert confidence_calibration_text({}, 'ah') == ''


def _pending_row(uid='Home|Away|2026-12-12 19:00:00', **overrides):
    row = {
        'match_uid': uid,
        'home_team': 'Home', 'away_team': 'Away',
        'league_name': 'Test League',
        'kickoff_time': '2026-12-12 19:00:00',
        'cc_version': CONFIDENCE_CALIBRATION_VERSION,
        'cc_ou_side': 'OVER', 'cc_ou_line': 2.75,
        'cc_ou_display_line': 2.75, 'cc_ou_active': True,
        'cc_ou_stake': 100000.0, 'cc_ou_odds': 1.90, 'cc_ou_ev': 0.10,
        'cc_ou_confidence_production': 0.71,
        'cc_ou_confidence_shadow': 0.55,
        'cc_ah_side': 'AWAY', 'cc_ah_line': 0.75,
        'cc_ah_display_line': 0.75, 'cc_ah_active': False,
        'cc_ah_stake': 0.0, 'cc_ah_odds': 1.95, 'cc_ah_ev': -0.01,
        'cc_ah_confidence_production': 0.56,
        'cc_ah_confidence_shadow': 0.54,
    }
    row.update(overrides)
    return row


def test_evaluator_pending_only_tanpa_metrik_karangan():
    pending = pd.DataFrame([
        _pending_row(),
        _pending_row(
            uid='C|D|2026-12-12 20:00:00', home_team='C', away_team='D',
            kickoff_time='2026-12-12 20:00:00',
            cc_ou_active=False, cc_ou_stake=0.0,
            cc_ah_active=True, cc_ah_stake=105000.0),
        # Baris lama/duplikat tidak boleh menambah hitungan.
        _pending_row(),
        {**_pending_row(uid='lama'), 'cc_version': 'lama'},
    ])
    result = evaluate_confidence_calibration_shadow(
        pd.DataFrame(), pending_df=pending)

    for market in ('ou', 'ah'):
        assert result[market]['pending_n'] == 2
        assert result[market]['settled_n'] == 0
        assert result[market]['n'] == 0
        assert result[market]['total_n'] == 2
        assert result[market]['pending_active'] == 1
        assert result[market]['pending_no_bet'] == 1
        assert len(result[market]['pending_matches']) == 2
        for variant in ('model_raw', 'market', 'blend80_20', 'shadow'):
            metrics = result[market]['variants'][variant]
            assert metrics['n'] == 0
            assert metrics['brier'] is None
            assert metrics['log_loss'] is None
            assert metrics['ece'] is None
            assert metrics['bins'] == []
    assert result['ou']['pending_matches'][0]['match'] == 'Home vs Away'
    assert result['ou']['pending_matches'][0]['confidence_production'] == 0.71
    assert result['ou']['pending_matches'][0]['confidence_shadow'] == 0.55
    assert result['ah']['pending_matches'][0]['status'] == 'NO BET'


def test_evaluator_campuran_settle_pending_dedupe_dan_no_bet():
    settled = {
        **_history_row(2, 1, 0.55, 0.54),
        **_pending_row(),
        'home_goals': 2, 'away_goals': 1,
        'cc_ou_p_model_raw': 0.73, 'cc_ou_p_market_devig': 0.55,
        'cc_ou_p_blend80_20': 0.59,
        'cc_ah_p_model_raw': 0.65, 'cc_ah_p_market_devig': 0.60,
        'cc_ah_p_blend80_20': 0.57,
    }
    pending = pd.DataFrame([
        _pending_row(),  # salinan match yang sudah settle
        _pending_row(
            uid='E|F|2026-12-12 21:00:00', home_team='E', away_team='F',
            kickoff_time='2026-12-12 21:00:00'),
    ])
    result = evaluate_confidence_calibration_shadow(
        pd.DataFrame([settled]), pending_df=pending,
        dataset_df=pd.DataFrame([settled]))

    for market in ('ou', 'ah'):
        assert result[market]['settled_n'] == 1
        assert result[market]['pending_n'] == 1
        assert result[market]['total_n'] == 2
        assert result[market]['pending_matches'][0]['match'] == 'E vs F'
        assert result[market]['variants']['shadow']['n'] == 1
        assert result[market]['variants']['shadow']['brier'] is not None
    assert result['ou']['settled_active'] == 1
    assert result['ou']['settled_no_bet'] == 0
    assert result['ah']['settled_active'] == 0
    assert result['ah']['settled_no_bet'] == 1


def test_evaluator_kosong_dan_baris_lama_aman():
    for hist, pending in (
            (None, None),
            (pd.DataFrame(), pd.DataFrame()),
            (pd.DataFrame([{'home_goals': 1}]),
             pd.DataFrame([{'home_team': 'Home'}])),
            (pd.DataFrame([{'cc_version': 'lama', 'home_goals': 1,
                            'away_goals': 0}]),
             pd.DataFrame([{'cc_version': 'lama'}]))):
        result = evaluate_confidence_calibration_shadow(
            hist, pending_df=pending, dataset_df=pd.DataFrame())
        for market in ('ou', 'ah'):
            assert result[market]['pending_n'] == 0
            assert result[market]['settled_n'] == 0
            assert result[market]['total_n'] == 0
            assert result[market]['pending_matches'] == []


def test_evaluator_compat_modul_lama_tetap_hitung_pending():
    from unittest.mock import MagicMock
    sys.modules.setdefault('streamlit', MagicMock())
    from app import evaluate_confidence_calibration_shadow_compat

    def evaluator_lama(history_df):
        return {
            market: {'n': 0, 'variants': {}}
            for market in ('ah', 'ou')
        }

    result = evaluate_confidence_calibration_shadow_compat(
        evaluator_lama, pd.DataFrame(),
        pending_df=pd.DataFrame([_pending_row()]),
        dataset_df=pd.DataFrame())
    assert result['ou']['pending_n'] == 1
    assert result['ou']['pending_active'] == 1
    assert result['ah']['pending_n'] == 1
    assert result['ah']['pending_no_bet'] == 1
    assert result['ou']['pending_matches'][0]['match'] == 'Home vs Away'

    tanpa_modul = evaluate_confidence_calibration_shadow_compat(
        None, pd.DataFrame(),
        pending_df=pd.DataFrame([_pending_row()]))
    assert tanpa_modul['ou']['pending_n'] == 1
    assert tanpa_modul['ah']['settled_n'] == 0


def test_zone_roi_wajib_n_dan_se_ah_ou():
    import math
    rows = []
    # OU OVER 2.75 @1.90: FT 2-1 half win +0.45; FT 1-0 kalah -1.
    # Keduanya zona 52-55% -> ROI -27,5%, SE sd sampel/sqrt(2).
    for idx, (hg, ag) in enumerate(((2, 1), (1, 0))):
        row = _history_row(hg, ag, 0.53, 0.53)
        row['match_uid'] = f'zona-{idx}'
        row.update({'cc_ou_odds': 1.90, 'cc_ou_active': True,
                    'cc_ah_odds': 1.80, 'cc_ah_active': False})
        rows.append(row)
    # Satu match zona 48-52% OU: FT 3-0 OVER 2.75 half win +0.45, n=1 SE None.
    row = _history_row(3, 0, 0.50, 0.50)
    row['match_uid'] = 'zona-2'
    row.update({'cc_ou_odds': 1.90, 'cc_ou_active': False,
                'cc_ah_odds': 1.80, 'cc_ah_active': True})
    rows.append(row)
    result = evaluate_confidence_calibration_shadow(pd.DataFrame(rows))
    for market in ('ou', 'ah'):
        zones = {z['label']: z for z in result[market]['zone_roi']}
        assert set(zones) == {'<48%', '48-52%', '52-55%', '55-58%',
                              '58-60%', '60%+'}
        assert all('n' in z and 'roi_se' in z for z in zones.values())
    ou = {z['label']: z for z in result['ou']['zone_roi']}
    assert ou['52-55%']['n'] == 2 and ou['52-55%']['active_n'] == 2
    assert abs(ou['52-55%']['roi_flat'] - (-0.275)) < 1e-12
    expected_se = math.sqrt(((0.45 + 0.275) ** 2 + (-1 + 0.275) ** 2) / 1 / 2)
    assert abs(ou['52-55%']['roi_se'] - expected_se) < 1e-12
    assert ou['48-52%']['n'] == 1 and ou['48-52%']['no_bet_n'] == 1
    assert abs(ou['48-52%']['roi_flat'] - 0.45) < 1e-12
    assert ou['48-52%']['roi_se'] is None
    assert ou['<48%']['n'] == 0 and ou['<48%']['roi_flat'] is None
    ah = {z['label']: z for z in result['ah']['zone_roi']}
    assert ah['52-55%']['n'] == 2 and ah['52-55%']['no_bet_n'] == 2
    assert ah['52-55%']['roi_se'] is not None
