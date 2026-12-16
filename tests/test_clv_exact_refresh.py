# tests/test_clv_exact_refresh.py
"""Regresi lubang CLV exact 16 Des 2026.

Format field meniru baris nyata history snapshot 2026-12-16 06:53:
- Persita vs Bhayangkara KO 2026-12-14 15:30 WIB, closing OU
  2026-12-14T08:06:00Z (24 menit sebelum KO), raw penuh + offset 360,
  tetapi close_quality_ou tersimpan "unknown", clv_adj_ou kosong.
- PSIM Yogyakarta vs Arema: raw popup "14-12 13:42" tanpa tahun,
  offset kosong, record_at UTC eksplisit terisi.
- Al Bukayriyah vs Jeddah (anchor80): record_at format +00:00,
  quality tersimpan unknown, 1 menit sebelum KO.
"""
import importlib.util
import sys
import types


def _stub_if_missing(name, **attrs):
    if importlib.util.find_spec(name) is None:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


_stub_if_missing("services.settlement", SettlementEngine=object)
_stub_if_missing("services.resource_registry", ResourceRegistry=object)
_stub_if_missing("services.storage", StorageProvider=object,
                 DatabaseManager=object)
_stub_if_missing("services.league_profile",
                 update_league_profile=lambda *a, **k: None)
_stub_if_missing("services.ah_decision",
                 settle_ah=lambda *a, **k: (0.0, "NO BET", 0.0))
_stub_if_missing("utils", normalize_kickoff=lambda v: v,
                 reorder_columns=lambda df: df)

from services.pending_service import refresh_clv_adjusted  # noqa: E402
from services.provenance import (  # noqa: E402
    build_ou_closing_provenance, normalize_record_time)
from services.score_correction import _refresh_clv_adjusted  # noqa: E402
from services.xgb_shrink_anchor_shadow import _clv_adj  # noqa: E402

PERSITA = {
    "home_team": "Persita", "away_team": "Bhayangkara",
    "kickoff_time": "2026-12-14 15:30:00",
    "ou_model_direction": "UNDER", "ou_model_line": 2.75,
    "ou_selected_odds": 1.85,
    "current_ou": 2.75, "current_over_odds": 1.95,
    "current_under_odds": 1.85,
    "close_ou_line": 2.75, "close_over_odds": 1.95,
    "close_under_odds": 1.85,
    "close_ou_record_at": "2026-12-14T08:06:00Z",
    "close_ou_record_at_raw": "2026-12-14 14:06",
    "close_ou_timezone_offset_minutes": 360,
    "close_ou_timezone_verified": True,
    "close_ou_record_at_utc": "2026-12-14T08:06:00Z",
    "close_ah_line_internal": 0.25, "close_ah_home_odds": 1.90,
    "close_ah_away_odds": 1.90,
    "close_ah_record_at": "2026-12-14T08:11:00Z",
    "prediction_ah": "HOME", "ah_line": 0.25,
    "ah_selected_odds": 1.90, "ah_home_odds": 1.90,
    "ah_away_odds": 1.90,
    # Nilai basi dari Save Pending:
    "close_quality_ou": "unknown", "close_quality_ah": "unknown",
    "clv_adj_ou": None, "clv_adj_ah": None,
}


def test_settlement_refresh_mengganti_unknown_basi():
    record = refresh_clv_adjusted(dict(PERSITA))
    assert record["close_quality_ou"] == "valid"
    assert record["close_ou_minutes_before_kickoff"] == 24.0
    assert record["clv_adj_ou"] is not None
    assert record["close_quality_ah"] == "valid"
    assert record["clv_adj_ah"] is not None


def test_koreksi_closing_refresh_sama():
    record = _refresh_clv_adjusted(dict(PERSITA))
    assert record["close_quality_ou"] == "valid"
    assert record["clv_adj_ou"] is not None


def test_exact_kickoff_dan_after_tetap_dipisah():
    exact = dict(PERSITA, close_ou_record_at="2026-12-14T08:30:00Z",
                 close_ou_record_at_utc="2026-12-14T08:30:00Z")
    assert refresh_clv_adjusted(exact)["close_quality_ou"] == \
        "exact_kickoff"
    after = dict(PERSITA, close_ou_record_at="2026-12-14T08:31:00Z",
                 close_ou_record_at_utc="2026-12-14T08:31:00Z")
    assert refresh_clv_adjusted(after)["close_quality_ou"] == \
        "after_kickoff"
    kosong = dict(PERSITA, close_ou_record_at=None,
                  close_ou_record_at_utc=None, close_over_odds=None,
                  close_under_odds=None)
    record = refresh_clv_adjusted(kosong)
    assert record["close_quality_ou"] == "unknown"
    assert record["clv_adj_ou"] is None


def test_raw_popup_dd_mm_dengan_offset_dan_kickoff():
    raw, offset, utc = normalize_record_time(
        "14-12 13:42", 360, reference_value="2026-12-14 15:30:00")
    assert (raw, offset, utc) == (
        "14-12 13:42", 360, "2026-12-14T07:42:00Z")
    # Tanpa offset UTC tidak dikarang.
    assert normalize_record_time(
        "14-12 13:42", None,
        reference_value="2026-12-14 15:30:00")[2] is None
    # Tanpa reference tahun tidak ditebak.
    assert normalize_record_time("14-12 13:42", 360)[2] is None


def test_provenance_utc_dari_record_at_eksplisit_bila_offset_kosong():
    out = build_ou_closing_provenance({
        "kickoff_time": "2026-12-14 15:30:00",
        "close_ou_record_at": "2026-12-14T07:42:00Z",
        "close_ou_record_at_raw": "14-12 13:42",
        "close_ou_timezone_offset_minutes": None,
        "close_ou_timezone_verified": True,
        "close_ou_source": "Goaloo",
        "close_ou_bookmaker": "Bet365",
        "close_ou_bookmaker_cid": 8,
    })
    assert out["close_ou_record_at_raw"] == "14-12 13:42"
    assert out["close_ou_timezone_offset_minutes"] is None
    assert out["close_ou_record_at_utc"] == "2026-12-14T07:42:00Z"


def test_xgb_quality_dihitung_ulang_bukan_unknown_basi():
    entry = {"side": "UNDER", "odds": 1.85,
             "kickoff_utc": "2026-12-15T12:20:00Z"}
    row = {
        "kickoff_time": "2026-12-15 19:20:00",
        "close_ou_record_at": "2026-12-15T12:19:00+00:00",
        "close_ou_record_at_utc": None,
        "close_quality_ou": "unknown",  # basi dari Save Pending
        "close_over_odds": 1.95, "close_under_odds": 1.85,
    }
    clv, quality, minutes = _clv_adj(entry, row)
    assert quality == "valid"
    assert minutes == 1.0
    assert clv is not None
    # Exact kickoff tetap di luar metrik utama walau tersimpan valid.
    row_exact = dict(row, close_ou_record_at="2026-12-15T12:20:00Z",
                     close_quality_ou="valid")
    clv, quality, minutes = _clv_adj(entry, row_exact)
    assert (clv, quality, minutes) == (None, "exact_kickoff", 0.0)
