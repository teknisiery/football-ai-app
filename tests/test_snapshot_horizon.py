import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.snapshot_horizon import (
    CRITERIA_CAPTION, HORIZONS, LABEL, TITLE, horizon_rows, load_manifest,
    recommendation_rows, render_snapshot_horizon,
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


class _FakeSt:
    """Tangkap yang benar-benar dirender, bukan teks sumber."""

    def __init__(self):
        self.captions = []
        self.markdowns = []
        self.infos = []
        self.frames = 0

    def caption(self, text):
        self.captions.append(str(text))

    def markdown(self, text):
        self.markdowns.append(str(text))

    def info(self, text):
        self.infos.append(str(text))

    def dataframe(self, frame, hide_index=True):
        self.frames += 1


def test_rendered_caption_contains_amendment():
    st = _FakeSt()
    render_snapshot_horizon(st)
    assert st.captions, "tidak ada caption dirender"
    caption = st.captions[0]
    for unsur in ("toleransi sempit", "Bet365", "sampel berpasangan",
                  "pilot", "dikeluarkan dari sampel primer",
                  "fixed-sequence", "Fase A", "Paper stake nyata Rp0"):
        assert unsur in caption, unsur
    manifest = load_manifest()
    assert manifest["caption"] == caption == CRITERIA_CAPTION
    assert manifest["primary"]["pilot"]["excluded_from_primary"] >= 36


def test_segment_split_and_no_bet_probability():
    from services.snapshot_horizon import primary_rows
    manifest = load_manifest()
    rows = recommendation_rows(manifest)
    assert {r["Segmen"] for r in rows} <= {
        "Primer prereg", "Pilot Fase A (dikeluarkan dari primer)"}
    assert any(r["Segmen"] == "Primer prereg" for r in rows)
    assert any(r["Segmen"].startswith("Pilot") for r in rows)
    no_bet = [r for r in rows if r["Pick"] == "NO BET"]
    assert all(r["Hasil"] == "NO BET" and r["Warna hasil"] == "abu-abu"
               for r in no_bet)
    assert any(r["Prob. anchor"] != "-" and r["EV anchor"] != "-"
               for r in no_bet)
    prim = primary_rows(manifest)
    assert [r["Horizon"] for r in prim] == [
        "h12", "h07", "h02", "close", "berpasangan 4 snapshot"]
