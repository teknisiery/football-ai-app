"""Warna hasil shadow/Paper/NO BET konsisten semua permukaan."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from services.outcome_colors import (
    outcome_bg, outcome_cell_style, outcome_label, style_outcome_table)


def test_label_dan_warna_kartu():
    assert outcome_bg("FULL WIN") == "#16a34a"
    assert outcome_bg("Paper OU HALF WIN") == "#65a30d"
    assert outcome_bg("PUSH") == "#eab308"
    assert outcome_bg("NO BET — PUSH") == "#eab308"
    assert outcome_bg("HALF LOSE") == "#f97316"
    assert outcome_bg("FULL LOSE") == "#ef4444"
    assert outcome_bg("NO BET ✓ BENAR") == "#16a34a"
    assert outcome_bg("NO BET ✗ SALAH") == "#ef4444"
    assert outcome_bg("WIN") == "#16a34a"
    assert outcome_bg("LOSE") == "#ef4444"
    # Belum settle/unknown netral, bukan menang/kalah.
    for unknown in (None, "", "PENDING", "NO BET", "UNKNOWN", float("nan")):
        assert outcome_label(unknown) is None
        assert outcome_bg(unknown) == "#334155"


def test_sel_tabel_half_dibedakan():
    assert "101, 163, 13" in outcome_cell_style("HALF WIN")
    assert "249, 115, 22" in outcome_cell_style("HALF LOSE")
    assert "234, 179, 8" in outcome_cell_style("PUSH")
    assert "22, 163, 74" in outcome_cell_style("BENAR")
    assert "239, 68, 68" in outcome_cell_style("SALAH")
    # Kolom hitungan W/P/L dan profit/ROI/CLV.
    assert "22, 163, 74" in outcome_cell_style(3, "W")
    assert "234, 179, 8" in outcome_cell_style(1, "P")
    assert "239, 68, 68" in outcome_cell_style(2, "L")
    assert outcome_cell_style(0, "W") == ""
    assert "22, 163, 74" in outcome_cell_style("Rp+90,000", "Profit flat")
    assert "239, 68, 68" in outcome_cell_style(-0.04, "ROI flat")
    assert "234, 179, 8" in outcome_cell_style(0, "Profit OU")
    assert outcome_cell_style(0.21, "Brier shadow") == ""


def test_style_tabel_tidak_ubah_data():
    df = pd.DataFrame([
        {"Hasil": "FULL WIN", "W": 1, "Profit flat": 90000},
        {"Hasil": "NO BET ✗ SALAH", "W": 0, "Profit flat": -100000},
        {"Hasil": "PENDING", "W": 0, "Profit flat": 0},
    ])
    styled = style_outcome_table(df)
    html = styled.to_html()
    assert "rgba(22, 163, 74" in html
    assert "rgba(239, 68, 68" in html
    assert df.iloc[0]["Hasil"] == "FULL WIN"  # CSV mentah utuh
    # Kolom duplikat + kosong aman (fail-open tampilan).
    dup = pd.DataFrame([[1, 2]], columns=["W", "W"])
    assert style_outcome_table(dup) is not None
    assert style_outcome_table(pd.DataFrame()).empty


def test_excel_dan_pnl_warna_sama():
    from services.excel_table import style_excel_table, EXCEL_TABLE_COLUMNS
    from services.match_pnl import format_pnl_table_html

    row = {c: None for c in EXCEL_TABLE_COLUMNS}
    row.update({"Match": "A vs B", "Tips Result OU": "Paper OU HALF WIN",
                "Profit OU": 45000, "Tips Result AH": "Paper AH HALF LOSE",
                "Profit AH": -50000})
    html = style_excel_table(pd.DataFrame([row])).to_html()
    assert "rgba(101, 163, 13" in html   # HALF WIN hijau muda
    assert "rgba(249, 115, 22" in html   # HALF LOSE oranye

    pnl = format_pnl_table_html([
        {"market": "OU", "stake": 0, "odds": 1.9,
         "result": "PUSH", "pnl": 0},
        {"market": "AH", "stake": 0, "odds": 1.9,
         "result": "HALF LOSE", "pnl": -50000},
    ])
    assert "#eab308" in pnl and "#f97316" in pnl


def test_app_memakai_helper_semua_tabel_shadow():
    app = (pathlib.Path(__file__).resolve().parents[1]
           / "app.py").read_text()
    # Semua tabel Learning berwarna, CSV tetap frame mentah.
    assert app.count(
        "st.dataframe(style_outcome_table(_learning_dl_df)") >= 20
    assert "render_learning_csv_download(" in app
    assert "OUTCOME_LEGEND" in app
    # Inkonsistensi lama hilang.
    assert '"#3b82f6"' not in app
    assert '"#ca8a04"' not in app
