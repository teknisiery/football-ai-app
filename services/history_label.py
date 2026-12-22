"""Label riwayat harian tanpa Rp0 (permintaan Ery 22 Des 2026).

Format: KEMARIN (27 PERTANDINGAN) (W:11 | P:2 | L:10) ROI: -0,74%
Pengelompokan per tanggal kickoff WIB match-nya (klarifikasi Ery
10:07 WIB): ROI/W/P/L satu label hanya dari taruhan match yang
kickoff pada tanggal itu, bukan tanggal settlement. Match KO malam
yang settle besok tetap masuk tanggal KO.
W/P/L fraksional: FULL=1, HALF=0,5 W/L + 0,5 P, PUSH=P1.
ROI dari profit flat Paper Rp100.000 per taruhan.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

FLAT_STAKE = 100000.0
WIB = timezone(timedelta(hours=7))
_CATEGORY_WPL = {
    "FULL WIN": (1.0, 0.0, 0.0),
    "HALF WIN": (0.5, 0.5, 0.0),
    "PUSH": (0.0, 1.0, 0.0),
    "HALF LOSE": (0.0, 0.5, 0.5),
    "FULL LOSE": (0.0, 0.0, 1.0),
    "WIN": (1.0, 0.0, 0.0),
    "LOSE": (0.0, 0.0, 1.0),
}


def kickoff_wib_date(row):
    """Tanggal kickoff WIB dari baris history, atau None.

    kickoff_time naive dianggap WIB (konvensi aplikasi), aware
    dikonversi ke WIB. settlement_time sengaja tidak dipakai.
    """
    raw = row.get("kickoff_time") if hasattr(row, "get") else None
    if raw is None or (isinstance(raw, float) and raw != raw):
        return None
    if isinstance(raw, datetime):
        dt = raw
    else:
        try:
            dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(WIB)
    return dt.date()


def group_by_kickoff_wib(rows):
    """{tanggal_kickoff_WIB: [baris]} urut tanggal menurun.

    Baris tanpa kickoff terbaca dikecualikan dari label harian
    (tetap ada di kartu total), tidak ditebak dari settlement.
    """
    groups = {}
    for row in rows or []:
        day = kickoff_wib_date(row)
        if day is not None:
            groups.setdefault(day, []).append(row)
    return {day: groups[day] for day in sorted(groups, reverse=True)}


def fractional_wpl(categories):
    w = p = l = 0.0
    for category in categories or []:
        dw, dp, dl = _CATEGORY_WPL.get(
            str(category or "").strip().upper(), (0.0, 0.0, 0.0))
        w += dw
        p += dp
        l += dl
    return w, p, l


def fmt_frac(value):
    text = f"{float(value):.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return text.replace(".", ",")


def fmt_roi(profit_flat, n_bets):
    if not n_bets:
        return "—"
    roi = float(profit_flat) / (FLAT_STAKE * int(n_bets)) * 100
    return f"{roi:+.2f}%".replace(".", ",")


def daily_history_label(label, n_matches, categories, profit_flat):
    categories = list(categories or [])
    w, p, l = fractional_wpl(categories)
    return (
        f"{str(label).upper()} ({int(n_matches)} PERTANDINGAN) "
        f"(W:{fmt_frac(w)} | P:{fmt_frac(p)} | L:{fmt_frac(l)}) "
        f"ROI: {fmt_roi(profit_flat, len(categories))}")
