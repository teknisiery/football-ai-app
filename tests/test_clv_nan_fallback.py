"""Fallback timestamp closing tidak boleh terhalang NaN pandas.

Baris history lama: close_ou_record_at_utc kosong terbaca pandas
sebagai float NaN (truthy), sehingga pola lama
``row.get("close_ou_record_at_utc") or row.get("close_ou_record_at")``
mengembalikan NaN dan timestamp closing asli tidak pernah dipakai.
Akibatnya di produksi 16 Des 2026 CLV disesuaikan garis OU terbaca
n=1 (satu-satunya baris yang kolom UTC-nya terisi) dan AH n=0,
padahal audit hitung ulang menemukan ratusan closing valid.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.shadow_governance import clv_adjusted, utc_fields  # noqa: E402
from services.xgb_shrink_anchor_shadow import _clv_adj as xgb_clv  # noqa: E402
from services.ou_line_up_shadow import _clv_adjusted as lineup_clv  # noqa: E402

NAN = float("nan")

# Persita vs Bhayangkara, KO 14 Des 15:30 WIB, closing OU record
# 2026-12-14T08:06:00Z = 24 menit sebelum KO (valid), kolom UTC kosong.
ROW = {
    "kickoff_time": "2026-12-14 15:30",
    "ou_model_direction": "OVER",
    "ou_selected_odds": 1.95,
    "ou_model_line": 2.75,
    "close_ou_line": 2.75,
    "close_over_odds": 1.95,
    "close_under_odds": 1.85,
    "close_ou_record_at": "2026-12-14T08:06:00Z",
    "close_ou_record_at_utc": NAN,
    "prediction_ah": "HOME",
    "ah_selected_odds": 1.90,
    "ah_line": 0.5,
    "close_ah_line_internal": 0.5,
    "close_ah_home_odds": 1.90,
    "close_ah_away_odds": 1.90,
    "close_ah_record_at": "2026-12-14T08:06:00Z",
    "close_ah_record_at_utc": NAN,
    "close_quality_ou": "unknown",
}


def test_governance_clv_adjusted_nan_utc_fallback():
    out = clv_adjusted(dict(ROW))
    assert out["close_quality_ou"] == "valid"
    assert out["close_ou_minutes_before_kickoff"] == 24.0
    assert out["clv_adj_ou"] is not None
    assert out["close_quality_ah"] == "valid"
    assert out["clv_adj_ah"] is not None


def test_governance_utc_fields_nan_fallback():
    out = utc_fields(dict(ROW))
    assert out["close_ou_record_at_utc"] == "2026-12-14T08:06:00Z"
    assert out["close_ah_record_at_utc"] == "2026-12-14T08:06:00Z"


def test_xgb_clv_nan_utc_and_nan_kickoff_fallback():
    entry = {"side": "OVER", "odds": 1.95,
             "kickoff_utc": "2026-12-14T08:30:00Z"}
    row = dict(ROW, kickoff_time=NAN)
    clv, quality, minutes = xgb_clv(entry, row)
    assert quality == "valid"
    assert minutes == 24.0
    assert clv is not None


def test_ou_line_up_clv_nan_utc_fallback():
    entry = {"side": "OVER", "odds": 1.95,
             "kickoff_utc": "2026-12-14T08:30:00Z"}
    clv, quality, minutes = lineup_clv(entry, dict(ROW))
    assert quality == "valid"
    assert minutes == 24.0
    assert clv is not None


def test_empty_closing_stays_unknown():
    row = dict(ROW, close_ou_record_at=NAN, close_ah_record_at=NAN)
    out = clv_adjusted(row)
    assert out["close_quality_ou"] == "unknown"
    assert out["close_quality_ah"] == "unknown"
    assert math.isnan(NAN)  # pengingat: NaN truthy, akar bug lama
