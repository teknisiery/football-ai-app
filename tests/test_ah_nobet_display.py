import pandas as pd

from services.ah_decision import paper_ah_display_text
from services.excel_table import build_excel_table_with_metadata


def test_paper_ah_no_bet_away_tampil_nama_tim_garis_odds():
    row = {
        'home_team': 'Cartagines', 'away_team': 'Deportivo Saprissa',
        'prediction_ah': 'NO BET', 'ah_model_side': 'AWAY',
        'ah_display_line': -0.25, 'ah_selected_odds': 2.05,
    }
    assert paper_ah_display_text(row, 0) == (
        'Paper AH (Deportivo Saprissa -0.25 @2.05 — '
        'NO BET Paper, stake nyata Rp0)')


def test_paper_ah_aktif_home_tanda_garis_dari_display_line():
    row = {
        'home_team': 'Home FC', 'away_team': 'Away FC',
        'prediction_ah': 'HOME', 'ah_model_side': 'HOME',
        'ah_display_line': 0.75, 'ah_selected_odds': 1.90,
    }
    assert paper_ah_display_text(row, 100000) == (
        'Paper AH (Home FC +0.75 @1.90 — '
        'paper flat Rp100,000, stake nyata Rp0)')


def test_paper_ah_data_lama_tanpa_sisi_garis_tidak_dikarang():
    text = paper_ah_display_text(
        {'prediction_ah': 'NO BET', 'ah_model_side': None,
         'ah_display_line': float('nan')}, 0)
    assert text == (
        'Paper AH (NO BET Paper — sisi/garis tidak tercatat, '
        'stake nyata Rp0)')


def test_excel_paper_ah_no_bet_tampil_tim_garis_dan_label():
    pending = pd.DataFrame([{
        'match_uid': 'm1', 'home_team': 'Cartagines',
        'away_team': 'Deportivo Saprissa', 'league_name': 'L',
        'kickoff_time': '2026-12-31 09:00',
        'prediction': 'OVER 1.75', 'recommendation': 'NO BET',
        'stake': 0, 'current_ou': 1.75, 'ou_model_line': 1.75,
        'ou_selected_odds': 1.78, 'prediction_ah': 'NO BET',
        'ah_model_side': 'AWAY', 'ah_line': -0.25,
        'ah_display_line': -0.25, 'ah_selected_odds': 2.05,
        'stake_ah': 0, 'ah_paper_mode': True,
        'ah_paper_stake_hypothetical': 0,
    }])
    table = build_excel_table_with_metadata(
        pending_df=pending, history_df=pd.DataFrame())
    assert table.iloc[0]['Tips AH'] == (
        'Paper AH Deportivo Saprissa -0.25 @2.05 — NO BET Paper')
