"""Tampilan tabel seperti Excel (permintaan Ery 2026-12-12)."""
from pathlib import Path

import pandas as pd

from services.excel_table import (
    EXCEL_TABLE_COLUMNS,
    build_excel_table,
    build_excel_table_with_metadata,
    style_excel_table,
)


EXPECTED_COLUMNS = [
    "Tanggal", "Match", "Tips OU", "Odds OU", "Stake OU",
    "Tips AH", "Odds AH", "Stake AH", "Result HT:FT",
    "Tips Result OU", "Profit OU", "Tips Result AH", "Profit AH",
    "htbtts_status", "htbtts_btts_yes_price", "htbtts_ou_ht_line",
    "ls_status", "ls_best_over_odds",
]


def _pending_row(**overrides):
    row = {
        "match_uid": "pending-1",
        "kickoff_time": "2026-12-12 19:00:00",
        "league_name": "Indonesia Liga 1",
        "home_team": "Persija",
        "away_team": "Bali United",
        "prediction": "UNDER 3.0",
        "recommendation": "TARUHAN UNDER",
        "current_ou": 3.0,
        "current_over_odds": 1.80,
        "current_under_odds": 2.00,
        "stake": 100000,
        "prediction_ah": "AWAY",
        "ah_line": 1.25,
        "ah_home_odds": 1.70,
        "ah_away_odds": 2.10,
        "stake_ah": 91000,
    }
    row.update(overrides)
    return row


def _history_row(**overrides):
    row = {
        "match_uid": "settle-1",
        "kickoff_time": "2026-12-11 20:00:00",
        "league_name": "Australia A-League",
        "home_team": "Melbourne Victory",
        "away_team": "Newcastle Jets",
        "prediction": "UNDER 3.25",
        "recommendation": "TARUHAN UNDER",
        "current_ou": 3.25,
        "current_over_odds": 1.85,
        "current_under_odds": 1.95,
        "stake": 100000,
        "prediction_ah": "AWAY",
        "ah_line": 0.25,
        "ah_home_odds": 1.80,
        "ah_away_odds": 2.00,
        "stake_ah": 100000,
        "home_ht_goals": 1,
        "away_ht_goals": 0,
        "home_goals": 2,
        "away_goals": 1,
        "profit": 47500.0,
        "result": "HALF WIN",
        "profit_ah": 100000.0,
        "result_ah": "FULL WIN",
    }
    row.update(overrides)
    return row


def test_exact_columns_and_pending_row():
    table = build_excel_table(
        pd.DataFrame([_pending_row()]), pd.DataFrame())

    assert list(table.columns) == EXPECTED_COLUMNS == EXCEL_TABLE_COLUMNS
    row = table.iloc[0]
    assert row["Tanggal"] == "12 Des 2026 19:00"
    assert row["Match"] == "Persija vs Bali United"
    assert row["Tips OU"] == "UNDER 3.00"
    assert row["Odds OU"] == 2.00
    assert row["Stake OU"] == 100000
    assert row["Tips AH"] == "AWAY +1.25"
    assert row["Odds AH"] == 2.10
    assert row["Stake AH"] == 91000
    assert row["Result HT:FT"] == ""
    assert row["Tips Result OU"] == ""
    assert pd.isna(row["Profit OU"])
    assert row["Tips Result AH"] == ""
    assert pd.isna(row["Profit AH"])


def test_settled_half_and_full_results_exact_profit():
    table = build_excel_table(
        pd.DataFrame(), pd.DataFrame([_history_row()]))

    row = table.iloc[0]
    assert row["Result HT:FT"] == "1-0 : 2-1"
    assert row["Tips Result OU"] == "HALF WIN"
    assert row["Profit OU"] == 47500
    assert row["Tips Result AH"] == "FULL WIN"
    assert row["Profit AH"] == 100000


def test_settled_profit_computed_when_not_stored_push_and_half_lose():
    history = pd.DataFrame([_history_row(
        prediction="OVER 2.0",
        recommendation="TARUHAN OVER",
        current_ou=2.0,
        current_over_odds=1.90,
        stake=100000,
        home_goals=1,
        away_goals=1,
        profit=None,
        result=None,
        prediction_ah="HOME",
        ah_line=0.25,
        ah_home_odds=2.00,
        stake_ah=100000,
        profit_ah=None,
        result_ah=None,
    )])

    row = build_excel_table(pd.DataFrame(), history).iloc[0]
    assert row["Tips Result OU"] == "PUSH"
    assert row["Profit OU"] == 0
    assert row["Tips AH"] == "HOME -0.25"
    assert row["Tips Result AH"] == "HALF LOSE"
    assert row["Profit AH"] == -50000


def test_no_bet_tips_result_and_zero_profit():
    history = pd.DataFrame([_history_row(
        recommendation="NO BET",
        stake=0,
        ou_model_direction="UNDER",
        ou_model_line=3.25,
        ou_selected_odds=1.95,
        prediction_ah="NO BET",
        ah_model_side="AWAY",
        ah_line=1.25,
        ah_display_line=1.25,
        ah_selected_odds=2.00,
        stake_ah=0,
        profit=999999,
        result="FULL WIN",
        profit_ah=999999,
        result_ah="FULL WIN",
    )])

    row = build_excel_table(pd.DataFrame(), history).iloc[0]
    assert row["Tips OU"] == "NO BET UNDER 3.25"
    assert row["Odds OU"] == 1.95
    assert row["Stake OU"] == 0
    assert row["Tips Result OU"] == "NO BET ✓ BENAR"
    assert row["Profit OU"] == 0
    assert row["Tips AH"] == "NO BET AWAY +1.25"
    assert row["Odds AH"] == 2.00
    assert row["Stake AH"] == 0
    assert row["Tips Result AH"] == "NO BET ✓ BENAR"
    assert row["Profit AH"] == 0


def test_empty_and_unknown_data_not_invented():
    history = pd.DataFrame([{
        "match_uid": "old-1",
        "kickoff_time": "2026-04-30 20:00:00",
        "home_team": "Old Home",
        "away_team": "Old Away",
        "home_goals": 0,
        "away_goals": 0,
    }])

    row = build_excel_table(pd.DataFrame(), history).iloc[0]
    assert row["Tips OU"] == "-"
    assert pd.isna(row["Odds OU"])
    assert pd.isna(row["Stake OU"])
    assert row["Tips AH"] == "-"
    assert pd.isna(row["Odds AH"])
    assert pd.isna(row["Stake AH"])
    assert row["Result HT:FT"] == "- : 0-0"
    assert row["Tips Result OU"] == ""
    assert pd.isna(row["Profit OU"])
    assert row["Tips Result AH"] == ""
    assert pd.isna(row["Profit AH"])

    empty = build_excel_table(pd.DataFrame(), pd.DataFrame())
    assert list(empty.columns) == EXPECTED_COLUMNS
    assert empty.empty


def test_dedupe_pending_history_and_default_order():
    pending = pd.DataFrame([
        _pending_row(match_uid="later", kickoff_time="2026-12-13 20:00:00",
                     home_team="Later", away_team="Match"),
        _pending_row(match_uid="dup", kickoff_time="2026-12-12 18:00:00",
                     home_team="Dup", away_team="Match"),
        _pending_row(match_uid="soon", kickoff_time="2026-12-12 19:00:00",
                     home_team="Soon", away_team="Match"),
    ])
    history = pd.DataFrame([
        _history_row(match_uid="old", kickoff_time="2026-12-10 20:00:00",
                     home_team="Old", away_team="Settle"),
        _history_row(match_uid="dup", kickoff_time="2026-12-12 18:00:00",
                     home_team="Dup", away_team="Match"),
        _history_row(match_uid="new", kickoff_time="2026-12-11 20:00:00",
                     home_team="New", away_team="Settle"),
    ])

    table = build_excel_table_with_metadata(pending, history)

    assert table["Match"].tolist() == [
        "Soon vs Match",
        "Later vs Match",
        "Dup vs Match",
        "New vs Settle",
        "Old vs Settle",
    ]
    assert table["_status"].tolist() == [
        "Pending", "Pending", "Settle", "Settle", "Settle"]
    dup = table[table["Match"] == "Dup vs Match"].iloc[0]
    assert dup["Result HT:FT"] == "1-0 : 2-1"


def test_style_and_app_tab_defensive_import():
    table = build_excel_table(
        pd.DataFrame([_pending_row()]),
        pd.DataFrame([_history_row()]))
    html = style_excel_table(table).to_html()
    assert "rgba(22, 163, 74" in html

    app_source = Path(__file__).resolve().parents[1].joinpath(
        "app.py").read_text(encoding="utf-8")
    assert '"📋 Pending", "📊 Tabel Excel", "📝 Settlement"' in app_source
    assert "def render_excel_table" in app_source
    assert "build_excel_table_with_metadata = None" in app_source
    assert "st.download_button" in app_source


def test_float_artifacts_rounded_in_table_and_csv():
    history = pd.DataFrame([_history_row(
        profit=85000.00000000001,
        profit_ah=-0.00000000001,
        stake=100000.00000000001,
        stake_ah=99999.99999999999,
        current_under_odds=1.9500000001,
        ah_away_odds=2.0000000001,
    )])

    table = build_excel_table(pd.DataFrame(), history)
    row = table.iloc[0]
    assert row["Profit OU"] == 85000
    assert row["Profit AH"] == 0
    assert row["Stake OU"] == 100000
    assert row["Stake AH"] == 100000
    assert row["Odds OU"] == 1.95
    assert row["Odds AH"] == 2.00
    csv = table.to_csv(index=False)
    assert "85000.00000000001" not in csv
    assert "85000.0" in csv
