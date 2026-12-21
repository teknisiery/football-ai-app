import math

import pandas as pd

from services.excel_table import build_excel_table
from services.shadow_display import shadow_line

COMPLETE = {
    "htbtts_status": "complete",
    "htbtts_ou_ht_line": 1.0,
    "htbtts_ou_ht_over_price": 1.95,
    "htbtts_ou_ht_book": "singbet",
    "htbtts_btts_yes_price": 2.29,
    "htbtts_btts_book": "singbet",
    "htbtts_btts_side": "YES",
    "ls_status": "complete",
    "ls_best_over_odds": 2.02,
    "ls_best_over_bookmaker": "crown",
}


def test_complete_pending_grey_no_label():
    text, label = shadow_line(dict(COMPLETE))
    assert "OU HT sharp 1 Over 1,95 (singbet)" in text
    assert "BTTS Yes 2,29 (singbet)" in text
    assert "status complete" in text
    assert "LS best Over 2,02 (crown)" in text
    assert label is None


def test_settled_labels_half_and_btts():
    row = dict(COMPLETE, htbtts_ou_ht_line=1.25,
               home_ht_goals=1, away_ht_goals=0,
               home_goals=1, away_goals=1)
    text, label = shadow_line(row)
    assert label == "HALF LOSE"
    assert "[HALF LOSE]" in text
    assert "sisi YES [FULL WIN]" in text


def test_incomplete_shows_reason():
    text, label = shadow_line({
        "htbtts_status": "incomplete",
        "htbtts_status_reason": "missing:op_btts",
        "ls_status": "incomplete",
        "ls_status_reason": "missing:ls_crown",
    })
    assert "incomplete: missing:op_btts" in text
    assert "LS incomplete: missing:ls_crown" in text
    assert label is None


def test_old_row_missing_nan_duplicate():
    assert shadow_line({}) is None
    assert shadow_line({"htbtts_status": float("nan"),
                        "ls_status": "nan"}) is None
    assert shadow_line(None) is None
    df = pd.DataFrame([[None, "complete", 1.0, 1.95]],
                      columns=["htbtts_status", "htbtts_status",
                               "htbtts_ou_ht_line",
                               "htbtts_ou_ht_over_price"])
    text, _ = shadow_line(df.iloc[0])
    assert "OU HT sharp 1 Over 1,95" in text


def test_excel_columns_present_old_and_new():
    old = pd.DataFrame([{
        "match_uid": "A|B|2026-12-21", "home_team": "A",
        "away_team": "B", "kickoff_time": "2026-12-21 20:00",
    }])
    table = build_excel_table(old, None)
    for col in ("htbtts_status", "htbtts_btts_yes_price",
                "htbtts_ou_ht_line", "ls_status",
                "ls_best_over_odds"):
        assert col in table.columns
    assert table.iloc[0]["htbtts_status"] == ""
    new = old.copy()
    for key, value in COMPLETE.items():
        new[key] = value
    table = build_excel_table(new, None)
    assert table.iloc[0]["htbtts_status"] == "complete"
    assert table.iloc[0]["htbtts_btts_yes_price"] == 2.29
    assert table.iloc[0]["htbtts_ou_ht_line"] == 1.0
    assert table.iloc[0]["ls_best_over_odds"] == 2.02
    assert not math.isnan(table.iloc[0]["ls_best_over_odds"])
