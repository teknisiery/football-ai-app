"""Ringkasan opposite AH shadow harus jelas di tab AH, bukan hanya Learning."""
from pathlib import Path

APP = (Path(__file__).resolve().parents[1] / 'app.py').read_text()


def test_tab_ah_menampilkan_roi_profit_opposite_shadow():
    assert 'def render_opposite_ah_shadow_summary' in APP
    assert 'render_opposite_ah_shadow_summary(storage, raw)' in APP
    assert 'Opposite AH Shadow (prospektif)' in APP
    assert 'Tampilkan ROI/profit Opposite AH Shadow' in APP
    assert 'Gabungan aktif + NO BET hipotetis' in APP
    assert 'ROI Opposite AH Shadow (gabungan settle)' in APP
    assert 'Shadow pencatatan saja, bukan rekomendasi taruhan' in APP
    # Lazy/cache: tab AH render hanya bila terbuka, evaluator ber-cache.
    assert 'opposite_ah_eval_tab_ah' in APP
    assert '_cached_by_data' in APP
    # Evaluator Learning existing tetap ada.
    assert APP.count('evaluate_opposite_ah_shadow(') >= 2
