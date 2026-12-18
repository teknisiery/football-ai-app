"""Fix tiga temuan verifikasi e-process 18 Des 2026.

1. provenance mismatch sesudah latih ulang: pasangan model+meta
   durable di storage database (bytes persis), bukan working tree.
2. anchor80 44/1300 excluded 0: baris model_provenance_status
   invalid wajib excluded (sah 36), status kosong lama tetap masuk.
3. AttributeError safe_html ou_line float di Learning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.model_provenance import (
    build_model_meta_from_bytes, validate_model_meta)
from services.resource_registry import ResourceRegistry
from services.storage import LocalStorageProvider
from services.xgb_shrink_anchor_shadow import (
    VERSION, evaluate_xgb_shrink_anchor_shadow)
from utils import safe_html


class FakeDF:
    empty = False
    columns = ["xsa_version"]

    def __init__(self, rows):
        self.rows = rows

    def iterrows(self):
        class R(dict):
            def to_dict(self):
                return dict(self)
        return enumerate([R(r) for r in self.rows])


def _row(uid, status=None):
    row = {
        "match_uid": uid, "home_team": "A", "away_team": "B",
        "xsa_version": VERSION, "xsa_status": "complete",
        "xsa_kickoff_utc": "2026-12-17T12:00:00Z",
        "xsa_snapshot_at_utc": "2026-12-17T10:00:00Z",
        "xsa_side": "OVER", "xsa_line": 2.5, "xsa_selected_odds": 1.9,
        "xsa_ev_blend": 0.03, "xsa_decision": "NO_BET",
        "xsa_p_model_over": 0.6, "xsa_p_market_over": 0.5,
        "xsa_p_blend_over": 0.52, "home_goals": 2, "away_goals": 1,
    }
    if status is not None:
        row["model_provenance_status"] = status
    return row


def test_safe_html_float_none_nan():
    assert safe_html(2.5) == "2.5"
    assert safe_html(None) == ""
    assert safe_html(float("nan")) == ""
    assert safe_html("<b>&") == "&lt;b&gt;&amp;"


def test_anchor80_excludes_invalid_provenance_rows():
    rows = [_row("legacy"), _row("valid", "valid"),
            _row("bad1", "invalid"), _row("bad2", "invalid")]
    result = evaluate_xgb_shrink_anchor_shadow(FakeDF(rows))
    assert result["settled_n"] == 2, result
    assert result["excluded_provenance_n"] == 2
    assert result["sample_progress"] == "2/1300"


def test_durable_model_meta_bytes_roundtrip(tmp_path):
    storage = LocalStorageProvider(base_dir=tmp_path)
    data = b"bundle-bytes-\x00\x01"
    meta = build_model_meta_from_bytes(
        data, "2026-12-18 03:00:00", 2169)
    storage.save_raw(ResourceRegistry.MODEL, data)
    storage.save_json(ResourceRegistry.MODEL_META, meta)
    loaded_meta = storage.load_json(ResourceRegistry.MODEL_META)
    loaded = storage.load_raw(ResourceRegistry.MODEL)
    prov = validate_model_meta(loaded_meta, model_bytes=loaded)
    assert prov["status"] == "valid", prov
    assert prov["trained_through_utc"] == "2026-12-17T20:00:00Z"
    # Working tree ter-reset (model lama) tidak mengubah pasangan
    # durable; bytes lain tetap mismatch fail-closed.
    bad = validate_model_meta(loaded_meta, model_bytes=b"old-repo-model")
    assert bad["status"] == "invalid"
    assert "model_sha256_mismatch" in bad["errors"]


def test_app_wiring_durable_and_local_helper():
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text()
    assert "_durable_model_provenance(storage)" in app
    assert "_durable_model_provenance(db_storage)" in app
    assert "storage.save_raw(ResourceRegistry.MODEL" in app
    assert "storage.save_json(ResourceRegistry.MODEL_META" in app
    assert 'row.get("model_provenance_status")) == "invalid"' in app
    assert "xgb_shrink_anchor_eval_v4_provenance_status" in app
