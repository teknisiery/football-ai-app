"""Regresi kendala evaluasi 12 Des 2026."""
from datetime import datetime, timedelta
from unittest.mock import MagicMock
import sys

sys.modules.setdefault('streamlit', MagicMock())

import pandas as pd
import pytest


def test_cumulative_chart_domain_follows_data_and_tooltip_rounded():
    from app import cumulative_profit_chart, cumulative_profit_series
    baseline = {'match_uids': [], 'ah': {'profit': -217495.0},
                'ou': {'profit': -95000.0}}
    history = pd.DataFrame([
        {'match_uid': 'm1', 'settlement_time': '2026-12-11 10:00:00',
         'prediction_ah': 'HOME', 'stake_ah': 100000.0, 'ah_line': 0.5,
         'ah_home_odds': 1.9, 'ah_away_odds': 1.9, 'profit_ah': 90000.0,
         'recommendation': 'NO BET', 'stake': 0.0, 'prediction': 'OVER 2.5',
         'current_ou': 2.5, 'current_over_odds': 1.9,
         'current_under_odds': 1.9, 'home_goals': 2, 'away_goals': 0},
    ])
    series = cumulative_profit_series(history, baseline)
    fig = cumulative_profit_chart(series)
    x_range = fig.layout.xaxis.range
    y_range = fig.layout.yaxis.range
    assert pd.Timestamp(x_range[0]) >= pd.Timestamp('2026-12-02')
    assert pd.Timestamp(x_range[1]) <= pd.Timestamp('2026-12-13')
    assert y_range[0] > -1000000
    assert y_range[1] < 1000000
    assert 'Rp %{y:+,.0f}' in fig.data[0].hovertemplate


def test_no_bet_labels_explicit():
    from app import format_no_bet_status
    assert format_no_bet_status('BENAR') == 'NO BET ✓ BENAR'
    assert format_no_bet_status('SALAH') == 'NO BET ✗ SALAH'
    assert format_no_bet_status('PUSH') == 'NO BET — PUSH'
    assert format_no_bet_status(None) == 'NO BET'


def test_ah_confidence_from_stored_fields_and_empty():
    from app import ah_confidence_text
    assert ah_confidence_text(
        {'ah_segment_model_prob': 0.62, 'ah_conf_segment': 0.57},
        'HOME') == 'Conf AH: 62% | Conf segmen AH: 57%'
    # Fallback EV+odds tersimpan: (0.14+1)/1.90 = 60%.
    assert ah_confidence_text(
        {'ev_ah_away': 0.14, 'ah_away_odds': 1.90},
        'AWAY') == 'Conf AH: 60%'
    assert ah_confidence_text({}, 'HOME') == 'Conf AH: -'


def test_ou_odds_stake_from_stored_fields_and_empty():
    from app import ou_odds_stake_text
    assert ou_odds_stake_text({
        'prediction': 'UNDER 2.5', 'current_over_odds': 1.80,
        'current_under_odds': 2.00, 'stake': 100000,
    }) == '@2.00 | Stake: Rp100,000'
    assert ou_odds_stake_text({'prediction': 'OVER 2.5'}) == '@- | Stake: -'


def test_ah_settlement_display_genk_etoile_cases():
    """Kasus terbaca evaluasi: label exact itu tidak mungkin menang/kalah
    seperti terbaca; settlement + display yang benar harus berlawanan.
    Ini membuktikan pembacaan/pasangan kartu yang keliru, bukan rumus AH.
    """
    from services.ah_decision import display_ah_line, settle_ah
    # Genk 0-2, internal +1 (home memberi voor): HOME tampil -1 dan kalah,
    # AWAY tampil +1 dan menang.
    assert display_ah_line(1.0, 'HOME') == -1.0
    assert settle_ah(0, 2, 1.0, 'HOME', 128000, 1.78)[1] == 'FULL LOSE'
    assert display_ah_line(1.0, 'AWAY') == 1.0
    assert settle_ah(0, 2, 1.0, 'AWAY', 102000, 1.98)[1] == 'FULL WIN'
    # Etoile Carouge 3-0, internal +0.5: HOME tampil -0.5 dan menang.
    assert display_ah_line(0.5, 'HOME') == -0.5
    assert settle_ah(3, 0, 0.5, 'HOME', 97000, 2.06)[1] == 'FULL WIN'
    assert settle_ah(3, 0, 0.5, 'AWAY', 97000, 1.88)[1] == 'FULL LOSE'


def test_pending_kickoff_always_has_date():
    from app import format_kickoff_wib
    assert format_kickoff_wib('2026-12-12 07:30') == '12 Dec 2026 07:30 WIB'


class _Expander:
    def __init__(self, recorder, label):
        self.recorder = recorder
        self.label = label

    def __enter__(self):
        self.recorder.append(f'EXPANDER: {self.label}')
        return self

    def __exit__(self, *exc):
        return False


class _FakeSt:
    def __init__(self):
        self.calls = []
        self.session_state = {}

    def subheader(self, text):
        self.calls.append(f'SUBHEADER: {text}')

    def caption(self, text):
        self.calls.append(f'CAPTION: {text}')

    def metric(self, label, value):
        self.calls.append(f'METRIC: {label} = {value}')

    def info(self, text):
        self.calls.append(f'INFO: {text}')

    def warning(self, text):
        self.calls.append(f'WARNING: {text}')

    def markdown(self, text, unsafe_allow_html=False):
        self.calls.append(f'MARKDOWN: {text}')

    def expander(self, label):
        return _Expander(self.calls, label)

    def dataframe(self, df):
        self.calls.append('DATAFRAME: ' + ','.join(df.columns))
        self.calls.append(df.to_string())


class _Storage:
    def __init__(self, df):
        self.df = df

    def load_dataframe(self, resource):
        return self.df.copy()


def _recent_history():
    now = datetime.now()
    return pd.DataFrame([
        dict(match_uid='today', home_team='A', away_team='B',
             league_name='Liga', prediction='OVER 2.5',
             recommendation='TARUHAN', stake=100000.0, current_ou=2.5,
             current_over_odds=1.90, current_under_odds=1.90,
             confidence_ou=0.60, confidence_btts=0.55,
             home_goals=2, away_goals=1,
             settlement_time=now.strftime('%Y-%m-%d %H:%M:%S')),
        dict(match_uid='yday', home_team='C', away_team='D',
             league_name='Liga', prediction='UNDER 2.5',
             recommendation='NO BET', stake=0.0, current_ou=2.5,
             current_over_odds=1.90, current_under_odds=1.90,
             confidence_ou=0.55, confidence_btts=0.50,
             home_goals=0, away_goals=0,
             settlement_time=(now - timedelta(days=1)).strftime(
                 '%Y-%m-%d %H:%M:%S')),
    ])


def test_ou_history_yesterday_metric_odds_stake_nobet(monkeypatch):
    import app as app_module
    st = _FakeSt()
    monkeypatch.setattr(app_module, 'st', st)
    app_module.render_ou_history(None, _Storage(_recent_history()))
    text = '\n'.join(st.calls)
    assert 'Profit Akumulasi OU (baseline + dataset seragam)' in text
    assert 'Total Profit Kemarin (dalam 7 Hari)' in text
    assert '@1.90 | Stake: Rp100,000' in text
    assert 'NO BET ✓ BENAR' in text


def test_history_timezone_and_nobet_status(monkeypatch):
    import app as app_module
    st = _FakeSt()
    monkeypatch.setattr(app_module, 'st', st)
    monkeypatch.setattr(app_module, 'correct_settled_score', None)
    app_module.render_history(None, _Storage(_recent_history()))
    text = '\n'.join(st.calls)
    assert 'settlement_time (UTC)' in text
    assert 'waktu server UTC' in text
    assert 'NO BET ✓ BENAR' in text
