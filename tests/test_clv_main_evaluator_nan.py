"""Evaluator CLV utama: NaN close_*_record_at_utc tidak boleh
menghalangi fallback close_*_record_at, walau modul governance lama."""
import math

from services.other_shadow import _close_clv


def _clean_close_ts(rowd):
    # Salinan persis helper di app.py blok CLV evaluator utama.
    for m in ("ou", "ah"):
        utc = rowd.get(f"close_{m}_record_at_utc")
        if utc is None or (isinstance(utc, float) and utc != utc) or (
                isinstance(utc, str) and utc.strip().lower()
                in ("", "nan", "none", "nat")):
            rowd[f"close_{m}_record_at_utc"] = rowd.get(
                f"close_{m}_record_at")
    return rowd


def test_clean_close_ts_nan_fallback():
    row = _clean_close_ts({
        "close_ou_record_at_utc": float("nan"),
        "close_ou_record_at": "2026-12-14T08:06:00Z",
        "close_ah_record_at_utc": "nan",
        "close_ah_record_at": "2026-12-14T08:06:00Z",
    })
    assert row["close_ou_record_at_utc"] == "2026-12-14T08:06:00Z"
    assert row["close_ah_record_at_utc"] == "2026-12-14T08:06:00Z"


def test_clean_close_ts_keeps_filled_utc():
    row = _clean_close_ts({
        "close_ou_record_at_utc": "2026-12-14T08:06:00Z",
        "close_ou_record_at": "2026-12-14T09:00:00Z",
    })
    assert row["close_ou_record_at_utc"] == "2026-12-14T08:06:00Z"


def test_other_shadow_close_clv_nan_utc():
    entry = {"kickoff_utc": "2026-12-14T08:30:00Z", "odds": 1.90}
    row = {
        "close_ou_record_at_utc": float("nan"),
        "close_ou_record_at": "2026-12-14T08:06:00Z",
        "close_over_odds": 1.95, "close_under_odds": 1.85,
    }
    clv, quality, minutes = _close_clv(entry, row)
    assert quality == "valid"
    assert minutes == 24
    assert clv is not None and math.isfinite(clv)


def test_other_shadow_close_clv_empty_stays_unknown():
    entry = {"kickoff_utc": "2026-12-14T08:30:00Z", "odds": 1.90}
    clv, quality, minutes = _close_clv(entry, {
        "close_ou_record_at_utc": float("nan"),
        "close_ou_record_at": float("nan"),
    })
    assert (clv, quality, minutes) == (None, "unknown", None)
