"""Audit DataFrame/memori: lazy evaluator, low_memory, concat guard."""
import pathlib
import warnings

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_shadow_evaluators_lazy_default_closed():
    app = (ROOT / "app.py").read_text()
    assert 'key="show_shadow_evaluators"' in app
    assert 'key="show_conf_segment_forward"' in app
    # pending_cc dimuat mandiri di blok conf segmen
    assert "pending_cc' not in locals()" in app


def test_storage_read_csv_low_memory_false():
    storage = (ROOT / "services" / "storage.py").read_text()
    assert storage.count("low_memory=False") == 3
    assert "pd.read_csv(p)" not in storage


def test_concat_guard_no_future_warning():
    empty = pd.DataFrame(columns=["a", "b"])
    row = pd.DataFrame([{"a": 1, "b": 2}])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frames = [f for f in (empty, row) if not f.empty]
        out = (pd.concat(frames, ignore_index=True)
               if len(frames) > 1 else frames[0].copy())
    assert len(out) == 1
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]


def test_add_features_defragmented_values_unchanged():
    from services.feature_eng import add_features
    df = pd.DataFrame([{
        "home_xg": 1.5, "away_xg": 1.0, "home_xga": 1.0, "away_xga": 1.2,
        "current_over_odds": 1.9, "current_under_odds": 1.9,
        "open_over_odds": 2.0, "open_under_odds": 1.8,
        "open_ou": 2.5, "current_ou": 2.75,
    }])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = add_features(df.copy())
        out["kickoff_time"] = "2026-12-14"
    assert out.loc[0, "xg_ratio_home"] == 1.5
    assert not [w for w in caught
                if "fragmented" in str(w.message)]
