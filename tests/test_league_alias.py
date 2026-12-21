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


def test_excel_search_alias_and_canonical_one_group():
    """Kasus Ery 14 Des: Poland 1. Liga 0, I Liga 12 settle,
    1. Liga 1 pending. Pencarian nama mana pun harus menemukan
    alias + kanonis sebagai satu grup, data lama tidak diubah."""
    from services.excel_table import build_excel_table_with_metadata
    from services.loading_optimizations import filter_excel_table
    history = pd.DataFrame([
        {"home_team": f"Home{i}", "away_team": "Away",
         "league_code": 90003.0, "league_name": "I Liga",
         "kickoff_time": "2026-12-10 19:00"} for i in range(12)])
    pending = pd.DataFrame([
        {"home_team": "Next", "away_team": "Team",
         "league_code": 229, "league_name": "Poland 1. Liga",
         "kickoff_time": "2026-12-15 19:00"}])
    table = build_excel_table_with_metadata(pending, history)
    for query in ("Poland 1. Liga", "Poland 1 Liga", "I Liga",
                  "1. Liga", "90003", "229"):
        found = filter_excel_table(table, "Semua", query, None)
        assert len(found) == 13, query
        assert int((found["_status"] == "Settle").sum()) == 12, query
        assert int((found["_status"] == "Pending").sum()) == 1, query
    assert history["league_code"].tolist() == [90003.0] * 12
    assert history["league_name"].tolist() == ["I Liga"] * 12


def test_excel_search_sofascore_code_exact_token_not_substring():
    """Cari 848 dan 90008 = grup India I-League sama; token kode
    exact tidak boleh menangkap VfL Bochum 1848 lewat substring."""
    from services.excel_table import build_excel_table_with_metadata
    from services.loading_optimizations import filter_excel_table
    history = pd.DataFrame([
        {"home_team": "Chanmari", "away_team": "Gokulam",
         "league_code": 90008.0, "league_name": "I-League",
         "kickoff_time": "2026-12-15 16:30"},
        {"home_team": "VfL Bochum 1848", "away_team": "Hannover",
         "league_code": 44, "league_name": "2. Bundesliga",
         "kickoff_time": "2026-12-15 18:30"},
    ])
    pending = pd.DataFrame([
        {"home_team": "Real Kashmir", "away_team": "Rajasthan",
         "league_code": 848, "league_name": "India I-League",
         "kickoff_time": "2026-12-20 16:30"}])
    table = build_excel_table_with_metadata(pending, history)
    for query in ("848", "90008", "India I-League"):
        found = filter_excel_table(table, "Semua", query, None)
        assert sorted(found["Match"].tolist()) == [
            "Chanmari vs Gokulam", "Real Kashmir vs Rajasthan"], query
    found = filter_excel_table(table, "Semua", "1848", None)
    assert found["Match"].tolist() == ["VfL Bochum 1848 vs Hannover"]
    assert history["league_code"].tolist() == [90008.0, 44]


def test_app_hist_loaded_defensively_in_lazy_evaluators():
    """Evaluator Forward Conf Segmen tidak boleh error local
    variable 'hist' bila blok evaluator lazy lain tertutup."""
    import pathlib
    source = pathlib.Path("app.py").read_text()
    assert source.count(
        "if 'hist' not in locals() or not isinstance(hist, pd.DataFrame):"
    ) >= 2
    assert '"excel_table_alias_v3"' in source


def test_sofascore_canonical_aliases_20261215():
    """Audit Sofascore 15 Des: 90008-90067 digabung ke kanonis,
    termasuk Apertura El Salvador/Guatemala dan Georgia play-offs."""
    from services.league_alias import LEAGUE_CODE_ALIASES
    assert len(LEAGUE_CODE_ALIASES) == 66
    assert canonical_league_code(90008) == 848
    assert canonical_league_name(90008) == "India I-League"
    assert canonical_league_code(90010) == 24
    assert canonical_league_code(90012) == 1900
    assert canonical_league_code(90046) == 11537
    assert canonical_league_code(90047) == 11619
    assert canonical_league_code(90067) == 704
    assert league_group_key(90010, "League One") == league_group_key(
        24, "England League One")
    df = pd.DataFrame([
        {"league_code": 90010, "league_name": "League One"},
        {"league_code": 24, "league_name": "England League One"},
        {"league_code": 25, "league_name": "England League Two"},
    ])
    assert league_code_mask(df, 24).tolist() == [True, True, False]
    out = dedupe_league_profile(df)
    assert sorted(out["league_code"].tolist()) == [24, 25]


def test_source_mappings_keyed_canonical_no_temp_codes():
    import json
    import pathlib
    base = pathlib.Path(__file__).resolve().parent.parent
    for fn in ("league_sources.json", "futbol24_sources.json",
               "goaloo_sources.json"):
        data = json.loads((base / fn).read_text())
        # Satu-satunya pengecualian: 90069 Spain RFEF Group 2 adalah
        # kode kanonis sendiri (tidak ada kode Sofascore khusus grup).
        assert [k for k in data if str(k).startswith("900")] in (
            [], ["90069"]), fn
    league = json.loads((base / "league_sources.json").read_text())
    assert league["848"]["makeyourstats_id"] == 1010
    assert league["24"]["makeyourstats_id"] is not None
    assert league["11537"]["makeyourstats_id"] == 702
    futbol24 = json.loads((base / "futbol24_sources.json").read_text())
    assert futbol24["848"]["futbol24_id"] == 88944
    # Wales Premier League 254 terpetakan futbol24 sejak 2026-12-16.
    assert futbol24["254"]["futbol24_id"] == 87183
    assert futbol24["254"]["futbol24_slug"] == "national/Wales/Premier/2026-2027"
    # South Africa Premier League 358 lengkap tiga sumber sejak 2026-12-16.
    assert league["358"]["makeyourstats_id"] == 806
    assert futbol24["358"]["futbol24_id"] == 87785
    goaloo = json.loads((base / "goaloo_sources.json").read_text())
    assert goaloo["358"]["goaloo_id"] == 308
    # Tunisia Ligue 1 984 + Honduras 925 terpetakan sejak 2026-12-17.
    assert league["984"]["makeyourstats_id"] == 956
    assert futbol24["984"]["futbol24_id"] == 87904
    assert futbol24["984"]["futbol24_slug"] == "national/Tunisia/Ligue-Professionnelle-1/2026-2027"
    assert "984" not in goaloo  # id goaloo TUN D1 belum terbukti
    assert futbol24["925"]["futbol24_id"] == 87659
    assert futbol24["925"]["futbol24_slug"] == "national/Honduras/Liga-Nacional-de-Futbol/2026-2027"
    assert goaloo["925"]["goaloo_id"] == 577
    # Spain Primera Division RFEF Group 1: 90068 alias ke Sofascore
    # 17073 sejak 2026-12-20; sumber Group 1 saja, goaloo kosong.
    assert canonical_league_code(90068) == 17073
    assert canonical_league_name(90068) == "Spain Primera Division RFEF Group 1"
    assert league["17073"]["makeyourstats_id"] == 2333
    assert futbol24["17073"]["futbol24_id"] == 88244
    assert futbol24["17073"]["futbol24_slug"].endswith("/Grupo-1")
    assert "17073" not in goaloo
    # Anti-duplikat: ID sumber Group 1 hanya muncul sekali.
    assert [k for k, v in league.items()
            if v.get("makeyourstats_id") == 2333] == ["17073"]
    assert [k for k, v in futbol24.items()
            if v.get("futbol24_id") == 88244] == ["17073"]
    # Spain RFEF Group 2: 90069 kanonis sendiri, BUKAN alias 17073.
    from services.league_alias import LEAGUE_CODE_ALIASES
    assert 90069 not in LEAGUE_CODE_ALIASES
    assert canonical_league_code(90069) == 90069
    assert canonical_league_name(90069) == \
        "Spain Primera Division RFEF Group 2"
    assert league["90069"]["makeyourstats_id"] == 2334
    assert futbol24["90069"]["futbol24_id"] == 88245
    assert futbol24["90069"]["futbol24_slug"].endswith("/Grupo-2")
    assert "90069" not in goaloo
    assert [k for k, v in league.items()
            if v.get("makeyourstats_id") == 2334] == ["90069"]
    assert [k for k, v in futbol24.items()
            if v.get("futbol24_id") == 88245] == ["90069"]


def test_fetch_entry_stats_id_only(monkeypatch):
    import services.league_stats_fetcher as fetcher
    seen = {}
    monkeypatch.setattr(
        fetcher, "fetch_league_stats_api",
        lambda league_id, session=None: seen.update(id=league_id) or {"ok": 1})
    assert fetcher.fetch_entry_stats({"makeyourstats_id": 1010}) == {"ok": 1}
    assert seen["id"] == 1010


def test_spain_rfef_group1_alias_exact_token_and_dedupe():
    """Profil/match lama 90068 dan kanonis 17073 satu grup Group 1;
    Group 2 (90069) tidak ikut, token kode exact bukan substring,
    data asal tidak diubah."""
    from services.excel_table import build_excel_table_with_metadata
    from services.loading_optimizations import filter_excel_table
    history = pd.DataFrame([
        {"home_team": "Lugo", "away_team": "Barakaldo",
         "league_code": 90068.0,
         "league_name": "Spain Primera Division RFEF Group 1",
         "kickoff_time": "2026-12-20 20:00"},
        {"home_team": "CE Europa", "away_team": "Gimnastic",
         "league_code": 90069.0,
         "league_name": "Spain Primera Division RFEF Group 2",
         "kickoff_time": "2026-12-20 22:00"},
        {"home_team": "Team 117073", "away_team": "Other",
         "league_code": 44, "league_name": "2. Bundesliga",
         "kickoff_time": "2026-12-20 18:30"},
    ])
    pending = pd.DataFrame([
        {"home_team": "Next", "away_team": "Match",
         "league_code": 17073,
         "league_name": "Spain Primera Division RFEF Group 1",
         "kickoff_time": "2026-12-27 20:00"}])
    table = build_excel_table_with_metadata(pending, history)
    for query in ("17073", "90068", "Spain Primera Division RFEF Group 1"):
        found = filter_excel_table(table, "Semua", query, None)
        assert sorted(found["Match"].tolist()) == [
            "Lugo vs Barakaldo", "Next vs Match"], query
    found = filter_excel_table(table, "Semua", "117073", None)
    assert found["Match"].tolist() == ["Team 117073 vs Other"]
    assert league_code_mask(history, 17073).tolist() == [True, False, False]
    profiles = pd.DataFrame([
        {"league_code": 90068,
         "league_name": "Spain Primera Division RFEF Group 1"},
        {"league_code": 17073,
         "league_name": "Spain Primera Division RFEF Group 1"},
        {"league_code": 90069,
         "league_name": "Spain Primera Division RFEF Group 2"},
    ])
    out = dedupe_league_profile(profiles)
    assert sorted(out["league_code"].tolist()) == [17073, 90069]
    assert profiles["league_code"].tolist() == [90068, 17073, 90069]


def test_spain_rfef_group2_own_code_exact_token_separate():
    """90069 Group 2 terpisah dari 17073/90068 Group 1 di pencarian
    Tabel Excel exact-token, mask, dan dedupe; data asal utuh."""
    from services.excel_table import build_excel_table_with_metadata
    from services.loading_optimizations import filter_excel_table
    history = pd.DataFrame([
        {"home_team": "Lugo", "away_team": "Barakaldo",
         "league_code": 90068.0,
         "league_name": "Spain Primera Division RFEF Group 1",
         "kickoff_time": "2026-12-20 20:00"},
        {"home_team": "CE Europa", "away_team": "Gimnastic",
         "league_code": 90069.0,
         "league_name": "Spain Primera Division RFEF Group 2",
         "kickoff_time": "2026-12-21 00:00"},
        {"home_team": "Team 190069", "away_team": "Other",
         "league_code": 44, "league_name": "2. Bundesliga",
         "kickoff_time": "2026-12-20 18:30"},
    ])
    pending = pd.DataFrame([
        {"home_team": "Next", "away_team": "Group1",
         "league_code": 17073,
         "league_name": "Spain Primera Division RFEF Group 1",
         "kickoff_time": "2026-12-27 20:00"}])
    table = build_excel_table_with_metadata(pending, history)
    for query in ("90069", "Spain Primera Division RFEF Group 2"):
        found = filter_excel_table(table, "Semua", query, None)
        assert found["Match"].tolist() == ["CE Europa vs Gimnastic"], query
    for query in ("17073", "90068"):
        found = filter_excel_table(table, "Semua", query, None)
        assert sorted(found["Match"].tolist()) == [
            "Lugo vs Barakaldo", "Next vs Group1"], query
    found = filter_excel_table(table, "Semua", "190069", None)
    assert found["Match"].tolist() == ["Team 190069 vs Other"]
    assert league_code_mask(history, 90069).tolist() == [False, True, False]
    assert league_code_mask(history, 17073).tolist() == [True, False, False]
    assert league_group_key(90069, "Spain Primera Division RFEF Group 2") != \
        league_group_key(17073, "Spain Primera Division RFEF Group 1")
    profiles = pd.DataFrame([
        {"league_code": 90068,
         "league_name": "Spain Primera Division RFEF Group 1"},
        {"league_code": 17073,
         "league_name": "Spain Primera Division RFEF Group 1"},
        {"league_code": 90069,
         "league_name": "Spain Primera Division RFEF Group 2"},
    ])
    out = dedupe_league_profile(profiles)
    assert sorted(out["league_code"].tolist()) == [17073, 90069]
    assert profiles["league_code"].tolist() == [90068, 17073, 90069]
