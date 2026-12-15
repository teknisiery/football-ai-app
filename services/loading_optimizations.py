"""Helper optimasi loading Streamlit: fingerprint, cache sesi, pagination.

Tidak mengubah data/keputusan. Cache hanya hidup di session_state dan
dibatalkan otomatis bila fingerprint data relevan berubah.
"""
from __future__ import annotations

import hashlib
from datetime import date, timedelta

import pandas as pd


def dataframe_fingerprint(df, columns=None):
    """Fingerprint murah tapi sensitif perubahan isi kolom relevan."""
    if df is None:
        return ("none",)
    try:
        frame = df
        if columns is not None:
            cols = [c for c in columns if c in frame.columns]
            frame = frame[cols] if cols else frame.iloc[:, :0]
        hashed = pd.util.hash_pandas_object(frame, index=False)
        digest = hashlib.blake2b(
            hashed.to_numpy().tobytes(), digest_size=16).hexdigest()
        return (len(df), tuple(map(str, frame.columns)), digest)
    except Exception:
        return (len(df) if hasattr(df, "__len__") else 0,
                tuple(map(str, getattr(df, "columns", []))))


def session_cached(session_state, key, fingerprint, factory):
    """Ambil dari cache sesi bila fingerprint sama, selain itu hitung ulang."""
    cache = session_state.setdefault("_loading_opt_cache", {})
    entry = cache.get(key)
    if entry is not None and entry[0] == fingerprint:
        return entry[1]
    value = factory()
    cache[key] = (fingerprint, value)
    return value


def paginate(df, page=1, page_size=30):
    """Potong DataFrame untuk render bertahap. page_size<=0 = semua."""
    total = len(df)
    if page_size is None or int(page_size) <= 0:
        return df, 1, 1, total
    page_size = int(page_size)
    pages = max(1, (total + page_size - 1) // page_size)
    page = min(max(1, int(page or 1)), pages)
    start = (page - 1) * page_size
    return df.iloc[start:start + page_size], page, pages, total


def excel_default_date_range(kickoff_dates, today=None, days=14):
    """Rentang default Tabel Excel: `days` hari terakhir + semua mendatang.

    Anchor memakai tanggal hari ini (bukan kickoff terjauh) supaya match
    Pending masa depan tidak menggeser jendela settle terbaru keluar.
    """
    dates = [d for d in kickoff_dates if isinstance(d, date)]
    if not dates:
        return None
    anchor = today or date.today()
    start = max(min(dates), anchor - timedelta(days=days - 1))
    end = max(dates)
    if start > end:
        start = min(dates)
    return start, end


def excel_search_mask(search_series, search):
    """Mask pencarian Tabel Excel; query angka = token kode exact.

    Cari "848" harus menemukan grup India I-League (alias 90008 +
    kanonis 848) tanpa ikut menangkap "VfL Bochum 1848" lewat
    substring. Query bukan angka murni tetap substring biasa agar
    nama match/liga bebas dicari sebagian.
    """
    needle = str(search or "").strip().lower()
    if needle.isdigit():
        return search_series.str.contains(
            rf"(?<!\d){needle}(?!\d)", regex=True, na=False)
    return search_series.str.contains(needle, regex=False, na=False)


def filter_excel_table(table, status="Semua", search="",
                       date_range=None):
    """Filter Tabel Excel: rentang tanggal hanya membatasi Settle.

    Semua Pending selalu tampil berapa pun tanggal kickoff-nya, termasuk
    Pending lama yang tertunda/dihentikan dan Pending tanpa tanggal
    terbaca. Tanpa aturan ini default 14 hari menyembunyikan Pending
    lama sehingga jumlah Pending Tabel Excel lebih kecil daripada tab
    Pending (teramati 72 vs 73 pada 2026-12-13). Filter status dan
    pencarian tetap berlaku untuk Pending.
    """
    filtered = table
    if status and status != "Semua":
        filtered = filtered[filtered["_status"] == status]
    if search and str(search).strip():
        filtered = filtered[excel_search_mask(filtered["_search"], search)]
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_date, end_date = date_range
        dates = pd.to_datetime(
            filtered["_kickoff_dt"], errors="coerce").dt.date
        in_range = dates.notna() & (dates >= start_date) & (dates <= end_date)
        filtered = filtered[(filtered["_status"] == "Pending") | in_range]
    return filtered
