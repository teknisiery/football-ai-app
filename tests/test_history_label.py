"""Test label riwayat harian tanpa Rp0, grup kickoff WIB."""
import os
import sys
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.history_label import (  # noqa: E402
    daily_history_label, fmt_frac, fmt_roi, fractional_wpl,
    group_by_kickoff_wib, kickoff_wib_date)


def test_fraksional_half_masuk_push():
    cats = ["FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE"]
    assert fractional_wpl(cats) == (1.5, 2.0, 1.5)
    assert sum(fractional_wpl(cats)) == len(cats)


def test_format_ery():
    cats = (["FULL WIN"] * 13 + ["HALF WIN"] + ["FULL LOSE"] * 12
            + ["HALF LOSE"])
    label = daily_history_label("Kemarin", 27, cats, 0.0)
    assert label == ("KEMARIN (27 PERTANDINGAN) "
                     "(W:13,5 | P:1 | L:12,5) ROI: +0,00%")
    assert "Rp" not in label


def test_kemarin_ah_arsip_21_des():
    cats = (["FULL WIN"] * 11 + ["PUSH"] + ["HALF LOSE"] * 2
            + ["FULL LOSE"] * 9)
    label = daily_history_label("Kemarin", 27, cats, -17000.0)
    assert label == ("KEMARIN (27 PERTANDINGAN) "
                     "(W:11 | P:2 | L:10) ROI: -0,74%")


def test_tanpa_taruhan_roi_dash():
    assert daily_history_label("Hari Ini", 1, [], 0.0) == (
        "HARI INI (1 PERTANDINGAN) (W:0 | P:0 | L:0) ROI: —")
    assert fmt_roi(50000.0, 1) == "+50,00%"
    assert fmt_frac(0.5) == "0,5"


def test_ko_malam_settle_besok_masuk_tanggal_ko():
    # KO 21 Des 23:30 WIB, settle 22 Des pagi: masuk grup 21 Des.
    row = {"kickoff_time": "2026-12-21T23:30:00",
           "settlement_time": "2026-12-22T02:10:00"}
    assert kickoff_wib_date(row) == date(2026, 12, 21)
    groups = group_by_kickoff_wib([row])
    assert list(groups) == [date(2026, 12, 21)]


def test_kickoff_utc_dikonversi_wib():
    # 21 Des 17:30 UTC = 22 Des 00:30 WIB.
    row = {"kickoff_time": "2026-12-21T17:30:00+00:00",
           "settlement_time": "2026-12-22T05:00:00"}
    assert kickoff_wib_date(row) == date(2026, 12, 22)


def test_tanpa_kickoff_tidak_ditebak_dari_settlement():
    row = {"kickoff_time": "", "settlement_time": "2026-12-22T02:10:00"}
    assert kickoff_wib_date(row) is None
    assert group_by_kickoff_wib([row]) == {}
