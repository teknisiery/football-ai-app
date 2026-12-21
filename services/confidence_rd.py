"""Confidence R&D sebagai confidence utama AH/OU (Ery, 2026-12-14).

Mulai match yang masuk sesudah perubahan ini, confidence lama
(probabilitas model mentah sisi terpilih, terbukti overconfident:
>=80% outcome hanya ~55%) dihapus dari field utama, tampilan, dan
seleksi/ranking. Penggantinya confidence hasil riset yang sama dengan
confidence shadow terkalibrasi:

- basis blend pasar 80% + model 20% (fallback pasar de-vig, lalu
  model mentah; sumber basis tercatat di snapshot cc_*_base_source),
- disusutkan sigmoid(0,75 * logit(basis)) menuju 50%,
- fraksional terhadap push: P(menang) + 0,5 * P(push).

Field utama match baru: ``confidence_ou`` dan ``confidence_ah``
(plus ``confidence`` generik = OU) berisi nilai R&D, dibekukan saat
Save Pending bersama ``confidence_rd_version/source/snapshot_at``.
Nilai legacy hanya masih tersimpan internal di
``cc_*_confidence_production`` sebagai stratum pembanding evaluator
Learning; tidak ditampilkan di kartu/Pending/History dan tidak
dipakai seleksi, ranking, shortlist, atau parlay.

Match lama (tanpa ``confidence_rd_version``) tidak diubah/dihapus;
tampilannya dilabeli legacy agar era tidak tercampur.

Confidence R&D TIDAK mengubah keputusan/stake/threshold: decision
OU/AH membaca probabilitas model + EV, coherence membaca
probabilitas/distribusi skor, stake flat/target profit. Modul ini
hanya mengganti field confidence utama dan cara menampilkannya.
Conf segmen tetap pembanding terpisah; parlay tetap shadow.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

CONFIDENCE_RD_VERSION = "confidence-rd-v1"
CONFIDENCE_RD_SOURCE = (
    "confidence_calibration_shadow:"
    "blend80_20_logit_shrink_0.75_to_50_fractional_push")

CONFIDENCE_RD_COLUMNS = [
    "confidence_rd_version",
    "confidence_rd_source",
    "confidence_rd_snapshot_at",
    "confidence_ou_rd",
    "confidence_ah_rd",
    "confidence_ah",
]

CONFIDENCE_FILTER_OPTIONS = [
    "ALL",
    "Blend ≥52% (belum terbukti)",
    "Blend ≥55% (belum terbukti)",
    "Legacy >70%",
]


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _prob(value) -> Optional[float]:
    out = _num(value)
    if out is None or out < 0.0 or out > 1.0:
        return None
    return out


def _get(row, key):
    if row is None:
        return None
    try:
        value = row.get(key)
    except Exception:
        try:
            value = getattr(row, key, None)
        except Exception:
            return None
    # Kolom duplikat di history lebar membuat Series.get mengembalikan
    # Series, bukan skalar; ambil elemen pertama agar display tidak crash.
    try:
        iloc = getattr(value, "iloc", None)
        if iloc is not None and not isinstance(value, (str, bytes)):
            return iloc[0] if len(value) else None
    except Exception:
        return None
    return value


def is_confidence_rd(row) -> bool:
    """True bila baris/summary era confidence R&D."""
    try:
        return str(_get(row, "confidence_rd_version") or "").strip() == (
            CONFIDENCE_RD_VERSION)
    except Exception:
        return False


def rd_confidence(row, market) -> Optional[float]:
    """Nilai R&D satu pasar dari field utama/snapshot, tanpa karangan."""
    market = str(market or "").strip().lower()
    if market not in ("ah", "ou"):
        return None
    for key in (f"confidence_{market}_rd",
                f"cc_{market}_confidence_shadow",
                f"confidence_{market}"):
        value = _prob(_get(row, key))
        if value is not None:
            return value
    return None


def main_confidence(row, market) -> Optional[float]:
    """Confidence utama tampil: R&D untuk match baru, legacy match lama."""
    market = str(market or "").strip().lower()
    if is_confidence_rd(row):
        return rd_confidence(row, market)
    if market == "ou":
        return _prob(_get(row, "confidence_ou"))
    return None


def confidence_label(row, market) -> str:
    label = str(market or "").strip().upper()
    if is_confidence_rd(row):
        return f"Blend pasar–model {label} (belum terbukti)"
    return f"Confidence {label} (legacy)"


def apply_confidence_rd_to_summary(summary, snapshot_at=None):
    """Jadikan confidence R&D field utama summary match baru.

    Dipanggil sesudah snapshot kalibrasi confidence dihitung dan
    sesudah semua decision final. Mengubah hanya field confidence:
    ``confidence_ou``/``confidence_ah``/``confidence`` menjadi R&D,
    ``confidence_btts`` dikosongkan (probabilitas BTTS tetap ada).
    Probabilitas model mentah (prob_over, ou_prob_selected,
    ah_p_cover, EV) tidak disentuh.
    """
    if not isinstance(summary, dict):
        return summary
    cc = summary.get("confidence_calibration_shadow")
    if not isinstance(cc, dict) or "error" in cc:
        try:
            from services.confidence_calibration_shadow import (
                compute_confidence_calibration_shadow)
            cc = compute_confidence_calibration_shadow(summary)
            summary["confidence_calibration_shadow"] = cc
        except Exception:
            cc = {}
    ou_rd = _prob(cc.get("cc_ou_confidence_shadow"))
    ah_rd = _prob(cc.get("cc_ah_confidence_shadow"))
    summary["confidence_rd_version"] = CONFIDENCE_RD_VERSION
    summary["confidence_rd_source"] = CONFIDENCE_RD_SOURCE
    summary["confidence_rd_snapshot_at"] = (
        snapshot_at or cc.get("cc_snapshot_at")
        or datetime.now(timezone.utc).isoformat())
    summary["confidence_ou_rd"] = ou_rd
    summary["confidence_ah_rd"] = ah_rd
    summary["confidence_ou"] = ou_rd
    summary["confidence_ah"] = ah_rd
    summary["confidence"] = ou_rd
    summary["confidence_btts"] = None
    return summary


def apply_confidence_rd_to_row(row, summary):
    """Bekukan confidence R&D ke baris Pending match baru."""
    if not isinstance(row, dict):
        return row
    if not is_confidence_rd(summary):
        apply_confidence_rd_to_summary(summary)
    ou_rd = _prob(_get(summary, "confidence_ou_rd"))
    ah_rd = _prob(_get(summary, "confidence_ah_rd"))
    row["confidence_rd_version"] = CONFIDENCE_RD_VERSION
    row["confidence_rd_source"] = CONFIDENCE_RD_SOURCE
    row["confidence_rd_snapshot_at"] = _get(
        summary, "confidence_rd_snapshot_at")
    row["confidence_ou_rd"] = ou_rd
    row["confidence_ah_rd"] = ah_rd
    row["confidence_ou"] = ou_rd
    row["confidence_ah"] = ah_rd
    row["confidence"] = ou_rd
    row["confidence_btts"] = None
    return row


def confidence_badge_color(value, rd_era) -> str:
    """Warna badge Pending; skala R&D realistis ~48-55%, legacy lama."""
    pct = (_num(value) or 0.0) * 100.0
    if rd_era:
        # Audit 21 Des 2026 (n=334): bin tidak monoton, >=55% terbalik.
        # Satu warna netral semua bin sampai bin terbukti; hijau
        # bertingkat menyiratkan keunggulan yang belum ada.
        return "#475569"
    if pct >= 80:
        return "#16a34a"
    if pct >= 70:
        return "#65a30d"
    if pct >= 60:
        return "#eab308"
    return "#334155"


def confidence_filter_mask(df, option):
    """Mask filter Confidence Pending, sadar era.

    Opsi R&D hanya memilih match era R&D (legacy tidak ikut ranking
    confidence baru); opsi legacy hanya match lama >70%.
    """
    import pandas as pd

    if df is None or len(df) == 0 or option in (None, "ALL"):
        return pd.Series(True, index=getattr(df, "index", []))
    if "confidence_rd_version" in df.columns:
        rd = df["confidence_rd_version"].fillna("").astype(str).str.strip(
        ).eq(CONFIDENCE_RD_VERSION)
    else:
        rd = pd.Series(False, index=df.index)
    conf = pd.to_numeric(
        df.get("confidence_ou", pd.Series(index=df.index)),
        errors="coerce")
    if option in ("Blend ≥52% (belum terbukti)", "R&D ≥52%"):
        return rd & (conf >= 0.52)
    if option in ("Blend ≥55% (belum terbukti)", "R&D ≥55%"):
        return rd & (conf >= 0.55)
    if option == "Legacy >70%":
        return (~rd) & (conf > 0.70)
    return pd.Series(True, index=df.index)


CONFIDENCE_DISPLAY_VERSION = "confidence-rd-range-cap60-v1"
CONFIDENCE_DISPLAY_CAP = 0.60
NO_BET_ZONE = (0.48, 0.52)
BIN_PROOF_MIN_N = 300
BIN_PROOF_MAX_DIFF_PP = 3.0


def confidence_display_range(value) -> Optional[str]:
    """Rentang tampil blend; exact tersimpan tidak diubah, cap 60%."""
    prob = _prob(value)
    if prob is None:
        return None
    if prob < 0.48:
        return "<48%"
    if prob < 0.52:
        return "48–52%"
    if prob < 0.55:
        return "52–55%"
    # >=55% digabung: n kecil dan historis terbalik (audit 21 Des
    # 2026), jangan tampil presisi 55-58/58-60/cap seolah terbukti.
    return "≥55% (n kecil, belum terbukti)"


# Historis bin OU audit 21 Des 2026, anchor80 complete settle n=334:
# (label, n, winrate fraksional). Tampilan bukti, bukan gerbang.
BIN_HISTORY_OU = [
    ("<48%", 9, 0.361),
    ("48–52%", 235, 0.479),
    ("52–55%", 81, 0.546),
    ("≥55%", 9, 0.444),
]


def confidence_bin_history(value) -> Optional[str]:
    """n + winrate historis bin OU dari audit; kosong tidak dikarang."""
    prob = _prob(value)
    if prob is None:
        return None
    if prob < 0.48:
        label, n, win = BIN_HISTORY_OU[0]
    elif prob < 0.52:
        label, n, win = BIN_HISTORY_OU[1]
    elif prob < 0.55:
        label, n, win = BIN_HISTORY_OU[2]
    else:
        label, n, win = BIN_HISTORY_OU[3]
    return f"historis bin {label}: n={n}, winrate {win:.1%}"


def confidence_zone(value) -> Optional[str]:
    prob = _prob(value)
    if prob is None:
        return None
    return "zona NO BET 48–52% (shadow/display)" if 0.48 <= prob < 0.52 else None


def confidence_direction(row, market) -> Optional[str]:
    market = str(market or "").strip().lower()
    candidates = []
    if market == "ou":
        candidates = [_get(row, "cc_ou_side"), _get(row, "prediction"),
                      _get(row, "ou_direction")]
    elif market == "ah":
        candidates = [_get(row, "cc_ah_side"), _get(row, "ah_model_side"),
                      _get(row, "ah_side")]
    for value in candidates:
        try:
            text = str(value or "").strip().upper()
        except Exception:
            continue
        for token in ("OVER", "UNDER", "HOME", "AWAY"):
            if text.startswith(token):
                return token
    return None


def confidence_display_text(row, market) -> Optional[str]:
    """Arah + rentang + zona; display saja, bukan keputusan."""
    if not is_confidence_rd(row):
        return None
    value = rd_confidence(row, market)
    display = confidence_display_range(value)
    if display is None:
        return None
    parts = []
    direction = confidence_direction(row, market)
    if direction:
        parts.append(direction)
    parts.append(display)
    zone = confidence_zone(value)
    if zone:
        parts.append(zone)
    if value is not None and value >= 0.55:
        parts.append("model melawan pasar ekstrem — historis terbalik")
    history = confidence_bin_history(value)
    if history and str(market).lower() == "ou":
        parts.append(history)
    return " · ".join(parts)


def bin_proof(mean_confidence, accuracy, n):
    """Bukti bin: n>=300, |klaim-nyata|<=3pp, CI90 selisih (pp).

    CI memakai SE binomial outcome fraksional sebagai aproksimasi
    konservatif sederhana; bukan gerbang promosi keputusan.
    """
    mean = _prob(mean_confidence); acc = _prob(accuracy)
    try:
        count = int(float(n))
    except Exception:
        count = 0
    if mean is None or acc is None or count <= 0:
        return {"proven": False, "diff_pp": None, "ci90_pp": None}
    diff_pp = (mean - acc) * 100.0
    se_pp = 100.0 * math.sqrt(max(acc * (1.0 - acc), 0.0) / count)
    half = 1.645 * se_pp
    return {
        "proven": count >= BIN_PROOF_MIN_N and abs(diff_pp) <= BIN_PROOF_MAX_DIFF_PP,
        "diff_pp": diff_pp,
        "ci90_pp": (diff_pp - half, diff_pp + half),
    }
