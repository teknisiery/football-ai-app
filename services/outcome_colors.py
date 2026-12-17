"""Warna indikator hasil bersama untuk semua shadow/Paper/NO BET.

Permintaan Ery 2026-12-17: walaupun shadow (stake nyata Rp0), hasil
selalu memakai indikator warna yang sama di semua permukaan
(Learning evaluator, History, Pending, Tabel Excel):

    FULL WIN / BENAR   hijau       #16a34a
    HALF WIN           hijau muda  #65a30d
    PUSH               kuning      #eab308
    HALF LOSE          oranye      #f97316
    FULL LOSE / SALAH  merah       #ef4444
    belum settle/NO BET tanpa verdict/unknown: abu-abu netral

Modul ini hanya tampilan: tidak mengubah keputusan, threshold,
stake, profit, atau data tersimpan. CSV unduhan tetap dari
DataFrame mentah tanpa styling.
"""
from __future__ import annotations

import math
import re

OUTCOME_COLORS = {
    "FULL WIN": "#16a34a",
    "BENAR": "#16a34a",
    "WIN": "#16a34a",
    "HALF WIN": "#65a30d",
    "PUSH": "#eab308",
    "HALF LOSE": "#f97316",
    "FULL LOSE": "#ef4444",
    "SALAH": "#ef4444",
    "LOSE": "#ef4444",
}
NEUTRAL_BG = "#334155"

# Tint sel tabel (transparan, aman tema terang/gelap).
OUTCOME_CELL_BG = {
    "FULL WIN": "rgba(22, 163, 74, 0.35)",
    "BENAR": "rgba(22, 163, 74, 0.35)",
    "WIN": "rgba(22, 163, 74, 0.35)",
    "HALF WIN": "rgba(101, 163, 13, 0.35)",
    "PUSH": "rgba(234, 179, 8, 0.40)",
    "HALF LOSE": "rgba(249, 115, 22, 0.40)",
    "FULL LOSE": "rgba(239, 68, 68, 0.35)",
    "SALAH": "rgba(239, 68, 68, 0.35)",
    "LOSE": "rgba(239, 68, 68, 0.35)",
}

OUTCOME_LEGEND = (
    "Warna hasil (termasuk shadow/Paper stake Rp0): "
    "🟩 FULL WIN/BENAR · 🟢 HALF WIN · 🟨 PUSH · "
    "🟧 HALF LOSE · 🟥 FULL LOSE/SALAH · "
    "belum settle/unknown abu-abu."
)

# Urutan penting: HALF sebelum FULL/WIN/LOSE generik, BENAR/SALAH
# sebelum PUSH tidak bentrok. "NO BET — PUSH" harus PUSH.
_LABEL_ORDER = (
    "HALF WIN", "HALF LOSE", "FULL WIN", "FULL LOSE",
    "BENAR", "SALAH", "PUSH",
)


def outcome_label(value):
    """Label hasil kanonis dari teks bebas, atau None bila unknown.

    Menerima "Paper OU FULL WIN", "NO BET ✓ BENAR", "NO BET — PUSH",
    "WIN"/"LOSE" persis, dan label mentah evaluator. Teks tanpa
    hasil (Pending, NO BET tanpa verdict, kosong, NaN) -> None.
    """
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip().upper()
    if not text or text in ("NAN", "NONE", "-", "PENDING", "NO BET",
                            "UNKNOWN"):
        return None
    for label in _LABEL_ORDER:
        if label in text:
            return label
    if text in ("WIN", "LOSE"):
        return text
    if text.endswith(" WIN"):
        return "WIN"
    if text.endswith(" LOSE"):
        return "LOSE"
    return None


def outcome_bg(value, default=NEUTRAL_BG):
    """Warna latar kartu untuk label hasil/verdict NO BET."""
    label = outcome_label(value)
    return OUTCOME_COLORS.get(label, default)


def _parse_number(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return None if math.isnan(number) else number
    text = str(value).strip()
    if not text or text in ("-", "nan", "None"):
        return None
    text = (text.replace("Rp", "").replace("%", "")
            .replace(",", "").strip())
    try:
        return float(text)
    except ValueError:
        return None


# Nama kolom hitungan hasil -> label warna selnya.
_COUNT_COLUMNS = {
    "w": "FULL WIN", "win": "FULL WIN", "wins": "FULL WIN",
    "full win": "FULL WIN", "full_win": "FULL WIN",
    "menang": "FULL WIN", "benar": "BENAR",
    "half win": "HALF WIN", "half_win": "HALF WIN",
    "p": "PUSH", "push": "PUSH",
    "half lose": "HALF LOSE", "half_lose": "HALF LOSE",
    "l": "FULL LOSE", "lose": "FULL LOSE", "loses": "FULL LOSE",
    "full lose": "FULL LOSE", "full_lose": "FULL LOSE",
    "kalah": "FULL LOSE", "salah": "SALAH",
    "hit": "FULL WIN",
}

_MONEY_HINTS = ("profit", "roi", "clv", "return", "yield")


def outcome_cell_style(value, column=None):
    """CSS satu sel tabel evaluator/riwayat; '' bila tidak berwarna.

    Prioritas: label hasil pada nilai, lalu kolom hitungan
    W/Half Win/P/Half Lose/L, lalu kolom profit/ROI/CLV
    (positif hijau, nol kuning/push, negatif merah).
    """
    label = outcome_label(value)
    if label:
        return (f"background-color: {OUTCOME_CELL_BG[label]}; "
                "font-weight: 600")
    col = str(column or "").strip().lower()
    if col in _COUNT_COLUMNS:
        number = _parse_number(value)
        if number is not None and number > 0:
            return (f"background-color: "
                    f"{OUTCOME_CELL_BG[_COUNT_COLUMNS[col]]}; "
                    "font-weight: 600")
        return ""
    if any(hint in col for hint in _MONEY_HINTS):
        number = _parse_number(value)
        if number is None:
            return ""
        if number > 0:
            bg = OUTCOME_CELL_BG["FULL WIN"]
        elif number < 0:
            bg = OUTCOME_CELL_BG["FULL LOSE"]
        else:
            bg = OUTCOME_CELL_BG["PUSH"]
        return f"background-color: {bg}; font-weight: 600"
    return ""


def style_outcome_table(frame):
    """Styler pandas dengan warna hasil konsisten; data tidak diubah.

    Aman untuk DataFrame kosong dan kolom duplikat (dibangun
    posisional). Bila styling gagal, kembalikan frame apa adanya
    agar tabel tetap tampil (fail-open tampilan).
    """
    try:
        import pandas as pd
        df = frame if isinstance(frame, pd.DataFrame) \
            else pd.DataFrame(frame)
        if df.empty or not len(df.columns):
            return df
        styles = pd.DataFrame("", index=df.index, columns=df.columns)
        for pos, column in enumerate(df.columns):
            styles.iloc[:, pos] = [
                outcome_cell_style(value, column)
                for value in df.iloc[:, pos]
            ]
        return df.style.apply(lambda _df: styles, axis=None)
    except Exception:
        return frame
