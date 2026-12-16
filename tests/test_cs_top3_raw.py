"""Top-3 CS harus dari distribusi skor mentah, tanpa pembobotan BTTS.

Regresi 2026-12-16: pembobotan p*prob_btts / p*(1-prob_btts) tanpa
renormalisasi membuat probabilitas top-3 bukan probabilitas dan
mengangkat skor BTTS (1-1/2-1/1-2) secara artifisial.
"""
import os

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


def _source():
    with open(APP, encoding="utf-8") as fh:
        return fh.read()


def test_no_btts_weighting_of_top3():
    src = _source()
    assert "weight = prob_btts if is_btts" not in src
    assert "weighted_scores.append((h, a, p * weight))" not in src


def test_top3_from_raw_scores():
    src = _source()
    assert "top3 = sorted(scores, key=lambda x: x[2], reverse=True)[:3]" in src


def test_prob_btts_still_computed_for_btts_market():
    src = _source()
    assert "prob_btts = self.btts_calibrator.predict_proba" in src
    assert "prob_btts=prob_btts" in src
