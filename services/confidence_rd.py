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
    "R&D ≥52%",
    "R&D ≥55%",
    "Legacy >70%",
]


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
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
        return row.get(key)
    except AttributeError:
        return getattr(row, key, None)


def is_confidence_rd(row) -> bool:
    """True bila baris/summary era confidence R&D."""
    return str(_get(row, "confidence_rd_version") or "").strip() == (
        CONFIDENCE_RD_VERSION)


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
    era = "R&D" if is_confidence_rd(row) else "legacy"
    return f"Confidence {label} ({era})"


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
        if pct >= 55:
            return "#16a34a"
        if pct >= 52:
            return "#65a30d"
        if pct >= 50:
            return "#eab308"
        return "#334155"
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
    if option == "R&D ≥52%":
        return rd & (conf >= 0.52)
    if option == "R&D ≥55%":
        return rd & (conf >= 0.55)
    if option == "Legacy >70%":
        return (~rd) & (conf > 0.70)
    return pd.Series(True, index=df.index)
