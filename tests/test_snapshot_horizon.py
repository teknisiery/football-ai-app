import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.snapshot_horizon import (
    HORIZONS, LABEL, TITLE, horizon_rows, load_manifest, recommendation_rows,
)


def test_sentinel_labels():
    assert TITLE == "Rekomendasi Pre-match — Snapshot 12/7/2 Jam (Paper)"
    assert "Paper stake nyata Rp0" in LABEL
    assert "belum terbukti" in LABEL


def test_bundled_manifest_four_horizons_denominators():
    manifest = load_manifest()
    assert manifest is not None
    rows = horizon_rows(manifest)
    assert [r["Horizon"] for r in rows] == list(HORIZONS)
    assert all(r["Gerbang"].endswith("/1300") for r in rows)
    assert all(r["Status"] == "belum_terbukti" for r in rows)


def test_recommendation_rows_no_bet_reason():
    manifest = load_manifest()
    rows = recommendation_rows(manifest)
    assert rows
    assert rows[0]["Pick"] == "NO BET"
    assert rows[0]["Alasan"]
    assert rows[0]["Hasil"] == "NO BET"
    assert "WIB" in rows[0]["Kickoff"]


def test_missing_and_broken_manifest_fail_open(tmp_path):
    assert load_manifest(tmp_path / "tidak-ada.json") is None
    broken = tmp_path / "rusak.json"
    broken.write_text("{bukan json", encoding="utf-8")
    assert load_manifest(broken) is None
    wrong = tmp_path / "salah.json"
    wrong.write_text(json.dumps({"horizons": []}), encoding="utf-8")
    assert load_manifest(wrong) is None


def test_empty_manifest_rows_still_four_horizons():
    rows = horizon_rows({})
    assert len(rows) == 4
    assert all(r["Universe"] == 0 for r in rows)
    assert recommendation_rows({}) == []
    assert recommendation_rows(None) == []


def test_prereg_criteria_text_staged():
    text = (Path(__file__).resolve().parents[1] / "services" / "snapshot_horizon.py").read_text()
    assert "Pra-registrasi primer h12/h07/h02/close" in text
    assert "fixed-sequence" in text
    manifest = load_manifest()
    assert manifest["primary"]["pilot"]["excluded_from_primary"] == 36
