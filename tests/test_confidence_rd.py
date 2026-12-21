"""Confidence R&D menggantikan confidence lama match baru (2026-12-14)."""
import pathlib

import pandas as pd

from services.confidence_rd import (
    CONFIDENCE_RD_COLUMNS,
    CONFIDENCE_RD_VERSION,
    apply_confidence_rd_to_row,
    apply_confidence_rd_to_summary,
    confidence_badge_color,
    confidence_filter_mask,
    confidence_label,
    is_confidence_rd,
    main_confidence,
)
from utils import reconstruct_summary_from_row

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _summary():
    return {
        "confidence_ou": 0.86,          # legacy overconfident
        "confidence_btts": 0.78,
        "ou_prob_selected": 0.86,
        "ah_p_cover": 0.81,
        "recommendation": "TARUHAN",
        "stake": 100000.0,
        "prediction_ah": "HOME",
        "stake_ah": 111000.0,
        "confidence_calibration_shadow": {
            "cc_snapshot_at": "2026-12-14T00:00:00+00:00",
            "cc_ou_confidence_production": 0.86,
            "cc_ou_confidence_shadow": 0.53,
            "cc_ah_confidence_production": 0.81,
            "cc_ah_confidence_shadow": 0.52,
        },
    }


def test_summary_main_confidence_becomes_rd_legacy_not_displayed():
    summary = apply_confidence_rd_to_summary(_summary())
    assert summary["confidence_ou"] == 0.53
    assert summary["confidence_ah"] == 0.52
    assert summary["confidence"] == 0.53
    assert summary["confidence_ou_rd"] == 0.53
    assert summary["confidence_ah_rd"] == 0.52
    assert summary["confidence_btts"] is None
    assert summary["confidence_rd_version"] == CONFIDENCE_RD_VERSION
    assert summary["confidence_rd_source"]
    assert summary["confidence_rd_snapshot_at"]
    # Probabilitas model mentah + decision/stake tidak disentuh.
    assert summary["ou_prob_selected"] == 0.86
    assert summary["ah_p_cover"] == 0.81
    assert summary["recommendation"] == "TARUHAN"
    assert summary["stake"] == 100000.0
    assert summary["stake_ah"] == 111000.0
    # Legacy hanya internal evaluator.
    cc = summary["confidence_calibration_shadow"]
    assert cc["cc_ou_confidence_production"] == 0.86


def test_row_freezes_rd_and_overwrites_serialized_legacy():
    summary = apply_confidence_rd_to_summary(_summary())
    row = {"confidence_ou": 0.86, "confidence_btts": 0.78}
    apply_confidence_rd_to_row(row, summary)
    assert row["confidence_ou"] == 0.53
    assert row["confidence_ah"] == 0.52
    assert row["confidence"] == 0.53
    assert row["confidence_btts"] is None
    for col in CONFIDENCE_RD_COLUMNS:
        assert col in row
    assert is_confidence_rd(row)
    assert main_confidence(row, "ou") == 0.53
    assert main_confidence(row, "ah") == 0.52
    assert confidence_label(row, "ou") == "Blend pasar–model OU (belum terbukti)"


def test_old_row_unchanged_and_labeled_legacy():
    old = {"confidence_ou": 0.86, "confidence_btts": 0.78}
    assert not is_confidence_rd(old)
    assert main_confidence(old, "ou") == 0.86
    assert main_confidence(old, "ah") is None
    assert confidence_label(old, "ah") == "Confidence AH (legacy)"


def test_filter_era_aware_legacy_not_ranked_as_rd():
    df = pd.DataFrame([
        {"confidence_ou": 0.86, "confidence_rd_version": None},
        {"confidence_ou": 0.53,
         "confidence_rd_version": CONFIDENCE_RD_VERSION},
        {"confidence_ou": 0.56,
         "confidence_rd_version": CONFIDENCE_RD_VERSION},
        {"confidence_ou": 0.49,
         "confidence_rd_version": CONFIDENCE_RD_VERSION},
    ])
    assert list(confidence_filter_mask(df, "R&D ≥52%")) == [
        False, True, True, False]
    assert list(confidence_filter_mask(df, "R&D ≥55%")) == [
        False, False, True, False]
    assert list(confidence_filter_mask(df, "Legacy >70%")) == [
        True, False, False, False]
    assert list(confidence_filter_mask(df, "ALL")) == [True] * 4


def test_badge_color_rd_scale():
    # Audit 21 Des 2026: semua bin R&D netral, tanpa hijau bertingkat.
    assert confidence_badge_color(0.56, True) == "#475569"
    assert confidence_badge_color(0.53, True) == "#475569"
    assert confidence_badge_color(0.50, True) == "#475569"
    assert confidence_badge_color(0.53, False) == "#334155"
    assert confidence_badge_color(0.86, False) == "#16a34a"


def test_reconstruct_summary_rd_and_legacy():
    base = {
        "home_team": "A", "away_team": "B", "league_name": "L",
        "prediction": "OVER 2.5", "current_ou": 2.5,
        "recommendation": "TARUHAN", "stake": 100000,
    }
    rd = reconstruct_summary_from_row({
        **base, "confidence_ou": 0.53, "confidence_ah": 0.52,
        "confidence_ou_rd": 0.53, "confidence_ah_rd": 0.52,
        "confidence_rd_version": CONFIDENCE_RD_VERSION,
        "confidence_btts": 0.78,
        "cc_ou_confidence_shadow": 0.53,
        "cc_ah_confidence_shadow": 0.52,
    })
    assert rd["confidence_ou"] == 0.53
    assert rd["confidence_ah"] == 0.52
    assert rd["confidence_rd_version"] == CONFIDENCE_RD_VERSION
    assert rd["confidence_btts"] is None

    old = reconstruct_summary_from_row({
        **base, "confidence_ou": 0.86, "confidence_btts": 0.78})
    assert old["confidence_ou"] == 0.86
    assert old["confidence_rd_version"] is None
    assert old["confidence_btts"] == 0.78


def test_app_wiring_no_legacy_display_for_new_matches():
    app = (ROOT / "app.py").read_text()
    ui = (ROOT / "ui" / "components.py").read_text()
    # Save Pending + summary memakai R&D; kontrak kolom terdaftar.
    assert "apply_confidence_rd_to_summary(summary)" in app
    assert "apply_confidence_rd_to_row(row, summary)" in app
    assert "CONFIDENCE_RD_COLUMNS" in app
    # Filter/badge Pending sadar era, bukan >70/80/90 legacy.
    assert "CONFIDENCE_FILTER_OPTIONS" in app
    assert '">90%"' not in app
    # Kartu: label R&D/legacy, legacy tidak tampil match baru.
    assert "Blend pasar–model OU (belum terbukti)" in ui
    assert "Confidence OU (legacy)" in ui
    assert "Confidence produksi" not in app
    assert "Confidence shadow" not in app
    # Conf segmen memakai probabilitas model mentah, bukan R&D.
    assert "ou_prob_selected" in app
    # Decision tidak membaca field confidence.
    decision = (ROOT / "services" / "decision_engine.py")
    if decision.exists():
        assert "confidence" not in decision.read_text()


def test_confidence_display_range_cap_and_zone():
    from services.confidence_rd import (
        confidence_display_range, confidence_display_text)
    assert confidence_display_range(0.535) == "52–55%"
    assert confidence_display_range(0.50) == "48–52%"
    assert confidence_display_range(0.72) == "≥55% (n kecil, belum terbukti)"
    assert confidence_display_range(0.565) == "≥55% (n kecil, belum terbukti)"
    row = {"confidence_rd_version": "confidence-rd-v1",
           "confidence_ou_rd": 0.50, "cc_ou_side": "UNDER"}
    assert confidence_display_text(row, "ou") == (
        "UNDER · 48–52% · zona NO BET 48–52% (shadow/display) · "
        "historis bin 48–52%: n=235, winrate 47.9%")
    legacy = {"confidence_ou": 0.82, "prediction": "OVER"}
    assert confidence_display_text(legacy, "ou") is None


def test_bin_proof_definition():
    from services.confidence_rd import bin_proof
    assert bin_proof(0.53, 0.51, 300)["proven"] is True
    assert bin_proof(0.53, 0.51, 299)["proven"] is False
    assert bin_proof(0.60, 0.55, 500)["proven"] is False
    assert bin_proof(0.53, 0.51, 300)["ci90_pp"] is not None


def test_confidence_display_tahan_nilai_duplikat_dan_aneh():
    import pandas as pd
    from services.confidence_rd import (
        bin_proof, confidence_display_range, confidence_display_text,
        is_confidence_rd)
    # Kolom duplikat: row.get mengembalikan Series.
    row = pd.Series(
        ["confidence-rd-v1", "confidence-rd-v1", 0.535, 0.535],
        index=["confidence_rd_version", "confidence_rd_version",
               "confidence_ou_rd", "confidence_ou_rd"])
    assert is_confidence_rd(row) is True
    assert confidence_display_text(row, "ou") == (
        "52–55% · historis bin 52–55%: n=81, winrate 54.6%")
    assert confidence_display_range("bukan angka") is None
    assert confidence_display_range(float("nan")) is None
    assert bin_proof(0.53, 0.51, "300")["proven"] is True
    assert bin_proof(None, None, None)["proven"] is False


def test_shadow_display_baris_lama_belum_tercatat():
    from services.shadow_display import shadow_line
    found = shadow_line({"ls_status": "complete",
                         "ls_best_over_odds": 2.08,
                         "ls_best_over_bookmaker": "Sbobet"})
    assert found is not None
    assert "belum tercatat (baris lama)" in found[0]


def test_postponed_label_basel_stellenbosch():
    from services.shadow_display import postponed_label
    basel = postponed_label({"home_team": "Basel", "away_team": "Zurich",
                             "kickoff_time": "2026-12-20 02:30:00"})
    assert basel and "DITUNDA" in basel and "2027" in basel
    stel = postponed_label({"home_team": "Stellenbosch",
                            "away_team": "Mamelodi Sundowns",
                            "kickoff_time": "2026-12-20 20:30:00"})
    assert stel and "insiden medis" in stel
    assert postponed_label({"home_team": "Basel", "away_team": "Zurich",
                            "kickoff_time": "2027-02-01"}) is None
