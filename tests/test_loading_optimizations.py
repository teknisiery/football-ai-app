from datetime import date
from pathlib import Path

import pandas as pd

from services.loading_optimizations import (
    dataframe_fingerprint,
    excel_default_date_range,
    filter_excel_table,
    paginate,
    session_cached,
)

APP_SOURCE = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(
    encoding="utf-8")


def test_fingerprint_changes_with_relevant_data():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    first = dataframe_fingerprint(df, ["a"])
    assert first == dataframe_fingerprint(df.copy(), ["a"])
    changed = df.copy()
    changed.loc[0, "a"] = 9
    assert first != dataframe_fingerprint(changed, ["a"])
    # Kolom tak relevan tidak membatalkan cache.
    irrelevant = df.copy()
    irrelevant.loc[0, "b"] = 9
    assert first == dataframe_fingerprint(irrelevant, ["a"])


def test_session_cached_recomputes_only_on_fingerprint_change():
    state = {}
    calls = []
    factory = lambda: calls.append(1) or len(calls)
    assert session_cached(state, "k", ("f1",), factory) == 1
    assert session_cached(state, "k", ("f1",), factory) == 1
    assert session_cached(state, "k", ("f2",), factory) == 2


def test_paginate_bounds():
    df = pd.DataFrame({"x": range(126)})
    page, current, pages, total = paginate(df, 1, 30)
    assert (len(page), current, pages, total) == (30, 1, 5, 126)
    page, current, pages, total = paginate(df, 99, 30)
    assert (len(page), current) == (6, 5)
    page, current, pages, total = paginate(df, 1, 0)
    assert len(page) == 126 and pages == 1


def test_excel_default_range_14_days_plus_future():
    dates = [date(2026, 3, 7), date(2026, 11, 30), date(2026, 12, 13),
             date(2026, 12, 20)]
    start, end = excel_default_date_range(
        dates, today=date(2026, 12, 13), days=14)
    assert start == date(2026, 11, 30)
    assert end == date(2026, 12, 20)


def test_excel_filter_never_hides_pending_by_date():
    table = pd.DataFrame({
        "_status": ["Pending", "Pending", "Pending", "Settle", "Settle"],
        "_search": ["lama vs tertunda", "mendatang vs besok",
                    "tanpa tanggal", "settle lama", "settle baru"],
        "_kickoff_dt": pd.to_datetime([
            "2026-11-01 19:00", "2026-12-20 19:00", None,
            "2026-11-01 19:00", "2026-12-12 19:00"]),
    })
    date_range = (date(2026, 11, 30), date(2026, 12, 20))
    filtered = filter_excel_table(table, "Semua", "", date_range)
    # Pending lama, mendatang, dan tanpa tanggal tetap tampil;
    # hanya Settle lama yang dibatasi rentang 14 hari.
    assert list(filtered["_search"]) == [
        "lama vs tertunda", "mendatang vs besok", "tanpa tanggal",
        "settle baru"]
    # Filter status/pencarian tetap berlaku untuk Pending.
    assert len(filter_excel_table(table, "Settle", "", date_range)) == 1
    assert list(filter_excel_table(
        table, "Semua", "tertunda", date_range)["_search"]) == [
        "lama vs tertunda"]


def test_app_wires_optimizations():
    assert 'key="show_league_settings"' in APP_SOURCE
    assert '"pending_page_size"' in APP_SOURCE
    assert '"excel_table_all_dates"' in APP_SOURCE
    assert "filter_excel_table(table, status, search, date_range)" in APP_SOURCE
    assert "semua Pending selalu tampil" in APP_SOURCE
    # Key dibump agar cache sesi tabel pra-alias tidak dipakai lagi.
    assert '"excel_table_alias_v2"' in APP_SOURCE
    assert '"confidence_eval"' in APP_SOURCE
    assert '"opposite_ah_eval"' in APP_SOURCE
    assert '"market_anchor_eval"' in APP_SOURCE
    # Tab berat tetap lazy.
    assert 'on_change="rerun", key="main_tabs"' in APP_SOURCE
    assert "if tab5.open:" in APP_SOURCE
