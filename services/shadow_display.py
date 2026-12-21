"""Baris ringkas shadow htbtts_*/ls_* per match untuk kartu.

Murni tampilan (persetujuan Ery 2026-12-21): menampilkan field yang
sudah tersimpan per baris di kartu Pending dan riwayat. Tidak
mengubah gate, keputusan, threshold, stake, atau definisi shadow.
Fail-open: kolom hilang/NaN/duplikat tidak menjatuhkan permukaan
lain; baris lama tanpa kolom shadow mengembalikan None.
"""
from __future__ import annotations

import math


def _num(v):
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _text(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
        if v is None:
            return None
    text = str(v).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") \
        else None


def _get(row, key):
    try:
        value = row.get(key)
    except Exception:
        return None
    # Kolom duplikat di DataFrame membuat row.get mengembalikan
    # Series; ambil nilai pertama yang terisi.
    if hasattr(value, "iloc"):
        try:
            for item in value:
                if _text(item) is not None:
                    return item
            return None
        except Exception:
            return None
    return value


def _fmt_line(v):
    return f"{v:g}".replace(".", ",")


def _fmt_price(v):
    return f"{v:.2f}".replace(".", ",")


def _over_fraction(total, line):
    parts = []
    base = math.floor(line * 2) / 2
    lines = [base, base + 0.5] if abs(line - base - 0.25) < 1e-9 \
        else [line]
    for part in lines:
        parts.append(1.0 if total > part else
                     0.5 if total == part else 0.0)
    return sum(parts) / len(parts)


def _outcome_label(fraction):
    return {1.0: "FULL WIN", 0.75: "HALF WIN", 0.5: "PUSH",
            0.25: "HALF LOSE", 0.0: "FULL LOSE"}.get(fraction)


def shadow_line(row):
    """(teks, label_hasil|None) atau None bila baris tanpa shadow.

    Label hasil untuk warna: hasil OU HT Over sesudah skor HT ada,
    selain itu hasil sisi BTTS shadow sesudah skor FT ada; sebelum
    settle None (abu-abu). Incomplete tampil dengan alasan.
    """
    try:
        status = _text(_get(row, "htbtts_status"))
        ls_status = _text(_get(row, "ls_status"))
        if status is None and ls_status is None:
            return None
        parts = []
        label = None
        if status is None:
            # Baris lama (mis. Basel): ls_* ada tetapi htbtts_* belum
            # tercatat; tampilkan alasan, jangan diam.
            parts.append(
                "shadow OU HT/BTTS incomplete: belum tercatat "
                "(baris lama)")
        elif status != "complete":
            reason = _text(_get(row, "htbtts_status_reason")) \
                or status
            parts.append(f"shadow OU HT/BTTS incomplete: {reason}")
        else:
            line = _num(_get(row, "htbtts_ou_ht_line"))
            over = _num(_get(row, "htbtts_ou_ht_over_price"))
            book = _text(_get(row, "htbtts_ou_ht_book"))
            if line is not None and over is not None:
                text = (f"OU HT sharp {_fmt_line(line)} Over "
                        f"{_fmt_price(over)}")
                if book:
                    text += f" ({book})"
                ht_h = _num(_get(row, "home_ht_goals"))
                ht_a = _num(_get(row, "away_ht_goals"))
                if ht_h is not None and ht_a is not None:
                    label = _outcome_label(
                        _over_fraction(int(ht_h) + int(ht_a), line))
                    if label:
                        text += f" [{label}]"
                parts.append(text)
            yes = _num(_get(row, "htbtts_btts_yes_price"))
            bbook = _text(_get(row, "htbtts_btts_book"))
            if yes is not None:
                text = f"BTTS Yes {_fmt_price(yes)}"
                if bbook:
                    text += f" ({bbook})"
                side = _text(_get(row, "htbtts_btts_side"))
                ft_h = _num(_get(row, "home_goals"))
                ft_a = _num(_get(row, "away_goals"))
                if side in ("YES", "NO") and ft_h is not None \
                        and ft_a is not None:
                    won = (ft_h > 0 and ft_a > 0) == (side == "YES")
                    b_label = "FULL WIN" if won else "FULL LOSE"
                    text += f" sisi {side} [{b_label}]"
                    if label is None:
                        label = b_label
                parts.append(text)
            if status is not None:
                parts.append(f"status {status}")
        if ls_status is not None:
            best = _num(_get(row, "ls_best_over_odds"))
            best_book = _text(_get(row, "ls_best_over_bookmaker"))
            if ls_status == "complete" and best is not None:
                text = f"LS best Over {_fmt_price(best)}"
                if best_book:
                    text += f" ({best_book})"
                parts.append(text)
            elif ls_status != "complete":
                reason = _text(_get(row, "ls_status_reason")) \
                    or ls_status
                parts.append(f"LS incomplete: {reason}")
        if not parts:
            return None
        return "Shadow: " + " · ".join(parts), label
    except Exception:
        return None


# Status tunda terverifikasi manual (21 Des 2026): match sah yang
# belum selesai, bukan fixture salah. Kunci tim persis + tanggal KO
# tersimpan; baris/prediksi tidak dihapus, settlement menunggu
# jadwal resmi dua sumber.
POSTPONED_LABELS = {
    ("basel", "zurich", "2026-12-20"): (
        "⏸️ DITUNDA — dihentikan menit 14–15 skor 1-0 hujan deras, "
        "lanjut 2027, tanggal belum diumumkan"),
    ("stellenbosch", "mamelodi sundowns", "2026-12-20"): (
        "⏸️ DITUNDA — insiden medis sebelum KO, "
        "tanggal baru belum diumumkan"),
}


def postponed_label(row):
    """Label tunda kartu Pending, atau None; fail-open."""
    try:
        home = str(_get(row, "home_team") or "").strip().lower()
        away = str(_get(row, "away_team") or "").strip().lower()
        ko = str(_get(row, "kickoff_time") or "")[:10]
        return POSTPONED_LABELS.get((home, away, ko))
    except Exception:
        return None
