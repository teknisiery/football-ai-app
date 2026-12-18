"""Validator provenance model produksi (Ery 2026-12-17).

Meta wajib di ``model_meta.json`` di samping ``model.pkl``:
``model_sha256``, ``trained_through_utc``, ``n_train``. Hash meta
wajib cocok dengan file model saat start; model dibekukan selama
jendela uji prospektif (latih ulang ditolak selama meta valid dan
``frozen`` true). Tiap prediksi menyimpan model_sha256 +
trained_through; evaluator prospektif hanya menghitung baris dengan
kickoff > trained_through DAN prediction_time < kickoff.

Model lama tanpa meta sah tetap bisa dipakai untuk Paper Rp0, tetapi
status provenance-nya ``invalid`` dan barisnya tidak pernah masuk
evaluator prospektif — bukan diblokir diam-diam, bukan pula
dianggap prospektif.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

MODEL_META_FILENAME = "model_meta.json"
MODEL_FILENAME = "model.pkl"
MODEL_PROVENANCE_VERSION = "model-provenance-v1-20261217"
MODEL_PROVENANCE_COLUMNS = [
    "model_sha256", "model_trained_through_utc", "model_n_train",
    "model_provenance_status", "model_provenance_version",
]
_WIB = timezone(timedelta(hours=7))
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") else None


def parse_time_utc(value, naive_timezone=_WIB):
    if isinstance(value, datetime):
        parsed = value
    else:
        text = _text(value)
        if text is None:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
            if parsed is None:
                return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=naive_timezone)
    return parsed.astimezone(timezone.utc)


def iso_utc(value, naive_timezone=_WIB):
    parsed = parse_time_utc(value, naive_timezone=naive_timezone)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if parsed else None


def sha256_file(path) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def sha256_bytes(data) -> Optional[str]:
    if data is None:
        return None
    return hashlib.sha256(bytes(data)).hexdigest()


def validate_model_meta(meta, model_path=None, model_bytes=None) -> dict:
    """Validasi meta; status valid hanya bila semua wajib + hash cocok."""
    errors = []
    meta = meta if isinstance(meta, dict) else {}
    sha = _text(meta.get("model_sha256"))
    if not sha or not _SHA256_RE.match(sha.lower()):
        errors.append("model_sha256_missing_or_invalid")
        sha = None
    else:
        sha = sha.lower()
    trained_through = parse_time_utc(meta.get("trained_through_utc"))
    if trained_through is None:
        errors.append("trained_through_utc_missing_or_invalid")
    try:
        n_train = int(meta.get("n_train"))
        if n_train <= 0:
            raise ValueError
    except (TypeError, ValueError):
        n_train = None
        errors.append("n_train_missing_or_invalid")
    actual_sha = sha256_bytes(model_bytes) if model_bytes is not None \
        else sha256_file(model_path) if model_path else None
    if model_path is not None or model_bytes is not None:
        if actual_sha is None:
            errors.append("model_file_missing")
        elif sha is not None and actual_sha != sha:
            errors.append("model_sha256_mismatch")
    return {
        "status": "valid" if not errors else "invalid",
        "errors": errors,
        "model_sha256": sha,
        "actual_model_sha256": actual_sha,
        "trained_through_utc": iso_utc(trained_through),
        "n_train": n_train,
        "frozen": bool(meta.get("frozen", True)),
        "version": MODEL_PROVENANCE_VERSION,
    }


def load_model_provenance(base_dir) -> dict:
    """Baca model_meta.json + validasi terhadap model.pkl di base_dir."""
    base = Path(base_dir)
    meta = {}
    try:
        meta = json.loads((base / MODEL_META_FILENAME).read_text())
    except Exception:
        meta = {}
    return validate_model_meta(meta, base / MODEL_FILENAME)


def build_model_meta(model_path, trained_through, n_train,
                     frozen=True, extra=None) -> dict:
    meta = {
        "model_sha256": sha256_file(model_path),
        "trained_through_utc": iso_utc(trained_through),
        "n_train": int(n_train) if n_train is not None else None,
        "frozen": bool(frozen),
        "version": MODEL_PROVENANCE_VERSION,
    }
    if extra:
        meta.update(extra)
    return meta


def build_model_meta_from_bytes(model_bytes, trained_through, n_train,
                                frozen=True, extra=None) -> dict:
    meta = {
        "model_sha256": sha256_bytes(model_bytes),
        "trained_through_utc": iso_utc(trained_through),
        "n_train": int(n_train) if n_train is not None else None,
        "frozen": bool(frozen),
        "version": MODEL_PROVENANCE_VERSION,
    }
    if extra:
        meta.update(extra)
    return meta


def write_model_meta(base_dir, meta) -> Path:
    """Tulis meta atomik di samping model.pkl."""
    base = Path(base_dir)
    target = base / MODEL_META_FILENAME
    tmp = base / (MODEL_META_FILENAME + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, target)
    return target


def retrain_blocked(provenance) -> bool:
    """Model beku: latih ulang ditolak selama meta valid + frozen."""
    return bool(provenance and provenance.get("status") == "valid"
                and provenance.get("frozen", True))


def stamp_prediction_provenance(row: dict, provenance) -> dict:
    """Cap baris prediksi dengan hash + trained_through model."""
    provenance = provenance or {}
    row["model_sha256"] = provenance.get("model_sha256")
    row["model_trained_through_utc"] = provenance.get(
        "trained_through_utc")
    row["model_n_train"] = provenance.get("n_train")
    row["model_provenance_status"] = provenance.get("status", "invalid")
    row["model_provenance_version"] = MODEL_PROVENANCE_VERSION
    return row


def is_prospective(row, trained_through=None) -> bool:
    """Prospektif hanya kickoff > trained_through dan prediksi < kickoff.

    trained_through diambil dari argumen, else kolom baris
    model_trained_through_utc. Tanpa trained_through/kickoff/
    prediction_time yang sah -> False (fail closed untuk evaluator).
    """
    if not hasattr(row, "get"):
        return False
    trained = parse_time_utc(
        trained_through or row.get("model_trained_through_utc"))
    kickoff = parse_time_utc(
        row.get("kickoff_utc") or row.get("kickoff_time"))
    predicted = parse_time_utc(
        row.get("prediction_time_utc") or row.get("prediction_time")
        or row.get("xsa_snapshot_at_utc"))
    if None in (trained, kickoff, predicted):
        return False
    return kickoff > trained and predicted < kickoff


def filter_prospective(rows, trained_through=None):
    kept, excluded = [], 0
    for row in rows:
        if is_prospective(row, trained_through=trained_through):
            kept.append(row)
        else:
            excluded += 1
    return kept, excluded
