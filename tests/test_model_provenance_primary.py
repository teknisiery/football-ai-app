import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.model_provenance import (
    build_model_meta, filter_prospective, is_prospective,
    load_model_provenance, retrain_blocked,
    stamp_prediction_provenance, validate_model_meta, write_model_meta,
)
from services.shadow_governance import (
    PRIMARY_ALPHA, PRIMARY_SHADOW, SHADOW_REGISTRY,
    benjamini_hochberg,
)
from services.xgb_shrink_anchor_shadow import (
    VERSION, evaluate_xgb_shrink_anchor_shadow,
)


def _row(kickoff, snap, uid="a"):
    return {
        "match_uid": uid, "home_team": "A", "away_team": "B",
        "xsa_version": VERSION, "xsa_status": "complete",
        "xsa_kickoff_utc": kickoff, "xsa_snapshot_at_utc": snap,
        "xsa_side": "OVER", "xsa_line": 2.5, "xsa_selected_odds": 1.9,
        "xsa_ev_blend": 0.03, "xsa_decision": "BET",
        "xsa_p_model_over": 0.6, "xsa_p_market_over": 0.5,
        "xsa_p_blend_over": 0.52, "home_goals": 2, "away_goals": 1,
    }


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


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "model.pkl").write_bytes(b"model-bytes")
        meta = build_model_meta(
            base / "model.pkl", "2026-12-15 03:15:00", 2101)
        assert meta["trained_through_utc"] == "2026-12-14T20:15:00Z"
        write_model_meta(base, meta)
        prov = load_model_provenance(base)
        assert prov["status"] == "valid" and retrain_blocked(prov)
        # Hash berubah -> invalid, tidak beku.
        (base / "model.pkl").write_bytes(b"tampered")
        bad = load_model_provenance(base)
        assert bad["status"] == "invalid"
        assert "model_sha256_mismatch" in bad["errors"]
        assert not retrain_blocked(bad)
    # Meta kosong wajib gagal.
    assert validate_model_meta({})["status"] == "invalid"
    # Cap prediksi.
    row = stamp_prediction_provenance({}, prov)
    assert row["model_sha256"] == prov["model_sha256"]
    assert row["model_trained_through_utc"].endswith("Z")
    # Prospektif: kickoff>trained dan prediction<kickoff saja.
    assert is_prospective({
        "model_trained_through_utc": "2026-12-14T20:15:00Z",
        "kickoff_utc": "2026-12-17T12:00:00Z",
        "prediction_time_utc": "2026-12-17T10:00:00Z"})
    assert not is_prospective({
        "model_trained_through_utc": "2026-12-14T20:15:00Z",
        "kickoff_utc": "2026-07-01T12:00:00Z",
        "prediction_time_utc": "2026-07-21T10:00:00Z"})
    kept, excluded = filter_prospective([{
        "kickoff_time": "2026-12-17 19:00",
        "prediction_time": "2026-12-17 17:00",
        "model_trained_through_utc": "2026-12-14T20:15:00Z"}])
    assert len(kept) == 1 and excluded == 0
    # Registri primer + FDR.
    primary = [r for r in SHADOW_REGISTRY
               if r["shadow"] == PRIMARY_SHADOW]
    assert len(primary) == 1 and primary[0]["role"] == "primer"
    assert primary[0]["alpha"] == PRIMARY_ALPHA == 0.05
    assert all(r["role"] == "eksploratori"
               for r in SHADOW_REGISTRY
               if r["shadow"] != PRIMARY_SHADOW)
    fdr = benjamini_hochberg([0.001, 0.04, 0.5])
    assert fdr[0]["reject_fdr"] and not fdr[2]["reject_fdr"]
    # Evaluator anchor80 menyaring leakage + p primer.
    _ok2 = _row("2026-12-17T13:00:00Z", "2026-12-17T11:00:00Z", "ok2")
    _ok2["xsa_p_blend_over"] = 0.55
    rows = [
        _row("2026-12-17T12:00:00Z", "2026-12-17T10:00:00Z", "ok1"),
        _ok2,
        _row("2026-07-01T12:00:00Z", "2026-07-21T10:00:00Z", "leak"),
    ]
    result = evaluate_xgb_shrink_anchor_shadow(FakeDF(rows))
    assert result["settled_n"] == 2, result
    assert result["excluded_provenance_n"] == 1
    assert result["primary_alpha"] == 0.05
    assert result["primary_p_one_sided"] is not None
    assert result["target_n"] == 1300
    print("6/6 lulus")


if __name__ == "__main__":
    main()
