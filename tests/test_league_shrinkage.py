# tests/test_league_shrinkage.py — P1-1: shrinkage baseline liga.
import pandas as pd
import pytest
from services.league_profile import (
    compute_global_baseline, shrink_league_profile, SHRUNK_COLUMNS, SHRINKAGE_K,
)


def _profile():
    # 1 liga besar (n=300) + 1 liga kecil (n=1) + 1 liga kosong (n=0).
    return pd.DataFrame([
        {'league_code': 1, 'league_name': 'Besar', 'total_matches': 300,
         'league_avg_goals': 2.60, 'league_over25_pct': 0.50, 'league_btts_pct': 0.55,
         'league_under35_pct': 0.70, 'home_win_pct': 0.45, 'draw_pct': 0.25,
         'away_win_pct': 0.30, 'home_avg_goals': 1.40, 'away_avg_goals': 1.20},
        {'league_code': 2, 'league_name': 'Kecil', 'total_matches': 1,
         'league_avg_goals': 1.00, 'league_over25_pct': 0.00, 'league_btts_pct': 0.00,
         'league_under35_pct': 1.00, 'home_win_pct': 0.00, 'draw_pct': 1.00,
         'away_win_pct': 0.00, 'home_avg_goals': 0.00, 'away_avg_goals': 1.00},
        {'league_code': 3, 'league_name': 'Kosong', 'total_matches': 0,
         'league_avg_goals': 2.50, 'league_over25_pct': 0.50, 'league_btts_pct': 0.50,
         'league_under35_pct': 0.70, 'home_win_pct': 0.40, 'draw_pct': 0.30,
         'away_win_pct': 0.30, 'home_avg_goals': 1.20, 'away_avg_goals': 0.90},
    ])


class TestShrinkage:
    def test_empty_league_is_fully_global(self):
        shr = shrink_league_profile(_profile())
        g = compute_global_baseline(_profile())
        kosong = shr[shr['league_code'] == 3].iloc[0]
        assert kosong['league_shrinkage_weight'] == pytest.approx(0.0)
        for col in SHRUNK_COLUMNS:
            assert kosong[col] == pytest.approx(g[col])

    def test_tiny_league_pulled_mostly_to_global(self):
        shr = shrink_league_profile(_profile())
        g = compute_global_baseline(_profile())
        kecil = shr[shr['league_code'] == 2].iloc[0]
        # n=1, k=30 -> bobot liga sendiri 1/31 ~ 0.032.
        assert kecil['league_shrinkage_weight'] == pytest.approx(1 / 31)
        # avg gol mentah 1.00 harus mendekati global (~2.6), bukan 1.00.
        assert abs(kecil['league_avg_goals'] - g['league_avg_goals']) < 0.1
        assert kecil['league_avg_goals'] > 2.4

    def test_large_league_barely_changes(self):
        shr = shrink_league_profile(_profile())
        besar = shr[shr['league_code'] == 1].iloc[0]
        # n=300, k=30 -> bobot 300/330 ~ 0.909.
        assert besar['league_shrinkage_weight'] == pytest.approx(300 / 330)
        assert besar['league_avg_goals'] == pytest.approx(2.60, abs=0.03)

    def test_raw_profile_not_modified(self):
        df = _profile()
        before = df.copy()
        shrink_league_profile(df)
        pd.testing.assert_frame_equal(df, before)

    def test_shrinkage_weight_column_present(self):
        shr = shrink_league_profile(_profile())
        assert 'league_shrinkage_weight' in shr.columns
        assert ((shr['league_shrinkage_weight'] >= 0) &
                (shr['league_shrinkage_weight'] <= 1)).all()
