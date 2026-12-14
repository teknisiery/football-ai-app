"""Alias kode liga lama digabung ke kanonis tanpa mengubah data lama."""
import pandas as pd

from services.league_alias import (
    canonical_league_code, canonical_league_name, dedupe_league_profile,
    league_code_mask, league_group_key, preferred_league_row)
from services.league_stats_fetcher import league_display_name
from ui.league_editor import build_league_options


def test_registry_alias_map():
    assert canonical_league_code(90003) == 229
    assert canonical_league_code("90003.0") == 229
    assert canonical_league_code(229) == 229
    assert canonical_league_code(None) is None
    assert canonical_league_name(90003, "I Liga") == "Poland 1. Liga"
    assert league_display_name(90003, "I Liga") == "Poland 1. Liga"
    assert league_group_key(90003, "I Liga") == league_group_key(
        229, "Poland 1. Liga")


def test_dashboard_options_no_separate_alias():
    df = pd.DataFrame([
        {"league_code": 90003, "league_name": "I Liga"},
        {"league_code": 229, "league_name": "Poland 1. Liga"},
        {"league_code": 90007, "league_name": "Premier League"},
        {"league_code": 629, "league_name": "Premier League"},
        {"league_code": 17, "league_name": "Premier League"},
    ])
    options = build_league_options(df)
    assert "[229] Poland 1. Liga" in options
    assert "[629] Malta Premier League" in options
    assert not any("[90003]" in o or "[90007]" in o for o in options)
    assert len(options) == 3
    # Data asal tidak diubah.
    assert df["league_code"].tolist() == [90003, 229, 90007, 629, 17]


def test_dedupe_only_alias_row_shows_canonical_keeps_source():
    df = pd.DataFrame([{"league_code": 90003, "league_name": "I Liga",
                        "btts_threshold": 0.31}])
    out = dedupe_league_profile(df)
    assert out.iloc[0]["league_code"] == 229
    assert out.iloc[0]["league_name"] == "Poland 1. Liga"
    assert out.iloc[0]["_source_league_codes"] == [90003]
    assert df.iloc[0]["league_code"] == 90003


def test_mask_and_preferred_row():
    df = pd.DataFrame([
        {"league_code": 90003, "btts_threshold": 0.31},
        {"league_code": 229, "btts_threshold": 0.27},
        {"league_code": 17, "btts_threshold": 0.22},
    ])
    assert league_code_mask(df, 90003).tolist() == [True, True, False]
    _idx, row = preferred_league_row(df, 90003)
    assert row["league_code"] == 229
    assert row["btts_threshold"] == 0.27


def test_btts_threshold_alias_canonical_same():
    from services.resource_registry import ResourceRegistry
    from services.threshold_service import ThresholdService

    class Storage:
        def exists(self, _resource):
            return True

        def load_dataframe(self, _resource):
            return pd.DataFrame([
                {"league_code": 90003, "btts_threshold": 0.31}])

    assert ThresholdService.get_btts_threshold(Storage(), 229) == 0.31
    assert ThresholdService.get_btts_threshold(Storage(), 90003) == 0.31


def test_profit_by_league_merges_alias(monkeypatch, tmp_path):
    import services.profit_analyzer as pa
    monkeypatch.setattr(pa, "PROFIT_SUMMARY_FILE", tmp_path / "p.json")
    history = pd.DataFrame([
        {"league_code": 90003, "league_name": "I Liga",
         "kickoff_time": "2026-12-01 20:00", "prediction": "OVER",
         "home_goals": 2, "away_goals": 1},
        {"league_code": 229, "league_name": "Poland 1. Liga",
         "kickoff_time": "2026-12-02 20:00", "prediction": "OVER",
         "home_goals": 2, "away_goals": 1},
    ])
    # ProfitCalculator asli butuh kolom taruhan lengkap; pakai stub
    # deterministik agar uji fokus pada pengelompokan liga.
    class Stub:
        def calculate(self, row, stake):
            return 1000.0, "FULL WIN"
    monkeypatch.setattr(pa, "ProfitCalculator", Stub)
    result = pa.compute_profits_by_league(history)
    assert list(result) == ["Poland 1. Liga"]
    assert result["Poland 1. Liga"]["summary"]["total_bets"] == 2
    assert history["league_code"].tolist() == [90003, 229]
