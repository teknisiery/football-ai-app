"""Test helper editor liga: bersihkan state + laporan refresh per liga."""
from ui.league_editor import (
    clear_editor_state, editor_key, format_refresh_report,
    sync_editor_league)


def test_clear_editor_state():
    state = {
        "edit_avg": 9.9, "edit_over25": 0.9, "edit_total_matches": 999,
        "edit_comb_1_1": 50, "edit_comb_Other": 3,
        "parsed_score_counts": {"1:1": 50}, "paste_score_dist": "teks",
        "edit_league_code": 11539, "edit_league_select": "[11539] Liga",
        "lainnya": "tetap",
    }
    clear_editor_state(state)
    assert state == {
        "edit_league_code": 11539,
        "edit_league_select": "[11539] Liga",
        "lainnya": "tetap",
    }


def test_sync_editor_league_clears_previous_league_fields():
    state = {
        "edit_league_code": 11539, "edit_avg": 2.48,
        "edit_total_matches": 411, "edit_comb_1_1": 50,
        "edit_league_select": "[17] England Premier League",
    }
    assert sync_editor_league(state, 17) is True
    assert state == {
        "edit_league_code": 17,
        "edit_league_select": "[17] England Premier League",
    }
    # Liga yang sama tidak menghapus edit yang sedang berjalan.
    state["edit_avg"] = 2.76
    assert sync_editor_league(state, 17) is False
    assert state["edit_avg"] == 2.76


def test_format_refresh_report_updated():
    lines = format_refresh_report({
        "status": "refreshed", "total_matches": 411,
        "league_avg_goals": 2.55,
        "extra_stats": {
            "correct_score": "updated", "cs_total": 413,
            "cs_top": "1:0 18.6%", "round_avg": "updated",
            "last_round_avg_goals": 1.7, "prev_round_avg_goals": 3.1,
        },
    })
    assert lines[0] == "Utama: statistik utama terupdate (411 match, avg gol 2.55)"
    assert "Correct Score: terupdate" in lines[1]
    assert "Round avg goal: terupdate" in lines[2]


def test_format_refresh_report_failures_reported():
    lines = format_refresh_report({
        "status": "fetch_failed", "detail": "ConnectionError: 403",
        "extra_stats": {"correct_score": "no_mapping",
                        "round_avg": "fetch_failed",
                        "detail": "Round avg goal: gagal (goaloo: HTTP 403)"},
    })
    assert "gagal" in lines[0] and "403" in lines[0]
    assert "belum terpetakan" in lines[1]
    assert "gagal fetch" in lines[2]
    assert "Detail kendala" in lines[3] and "HTTP 403" in lines[3]


def test_build_league_options_sorted_country_then_league():
    import pandas as pd
    from ui.league_editor import build_league_options
    df = pd.DataFrame([
        {"league_code": 17, "league_name": "Premier League"},
        {"league_code": 198, "league_name": "Lithuania ALyga"},
        {"league_code": 8, "league_name": "La Liga"},
        {"league_code": 90001, "league_name": "Parva Liga"},
    ])
    options = build_league_options(df)
    assert options == [
        "[247] Bulgaria Parva Liga",
        "[17] England Premier League",
        "[198] Lithuania A Lyga",
        "[8] Spain La Liga",
    ]


def test_editor_key_is_league_specific_and_cleared():
    assert editor_key("edit_avg", 925) == "edit_avg_925"
    assert editor_key("edit_avg", 155) != editor_key("edit_avg", 925)
    state = {
        "edit_avg_155": 2.19, "edit_avg_925": 2.74,
        "edit_total_matches_11535": 90, "edit_comb_1_0_925": 15,
        "paste_score_dist_925": "teks",
        "edit_league_code": 925, "edit_league_select": "[925] Honduras",
    }
    clear_editor_state(state)
    assert state == {
        "edit_league_code": 925,
        "edit_league_select": "[925] Honduras",
    }


def test_editor_fields_follow_selected_league():
    """Regresi bug editor: field tetap nilai Argentina [155] untuk
    liga mana pun yang dipilih. Ganti dropdown harus menampilkan
    nilai liga terpilih, meski ada state widget lama yang basi."""
    from streamlit.testing.v1 import AppTest

    rows = [
        dict(league_code=155, league_name="Argentina Primera",
             league_avg_goals=2.19, league_over25_pct=0.44,
             league_btts_pct=0.50, league_under35_pct=0.78,
             home_win_pct=0.43, draw_pct=0.30, away_win_pct=0.28,
             home_avg_goals=1.25, away_avg_goals=0.94,
             prev_round_avg_goals=2.10, last_round_avg_goals=2.30,
             total_matches=509,
             score_combination_distribution='{"1:0": 0.15}'),
        dict(league_code=925, league_name="Honduras Liga Nacional",
             league_avg_goals=2.74, league_over25_pct=0.52,
             league_btts_pct=0.55, league_under35_pct=0.73,
             home_win_pct=0.52, draw_pct=0.25, away_win_pct=0.23,
             home_avg_goals=1.63, away_avg_goals=1.11,
             prev_round_avg_goals=1.83, last_round_avg_goals=3.33,
             total_matches=100,
             score_combination_distribution='{"2:1": 0.20}'),
        dict(league_code=11535, league_name="Costa Rica Primera Division",
             league_avg_goals=2.81, league_over25_pct=0.51,
             league_btts_pct=0.59, league_under35_pct=0.71,
             home_win_pct=0.48, draw_pct=0.20, away_win_pct=0.32,
             home_avg_goals=1.52, away_avg_goals=1.29,
             prev_round_avg_goals=4.00, last_round_avg_goals=2.80,
             total_matches=90,
             score_combination_distribution='{"1:0": 0.18}'),
    ]
    script = (
        "import pandas as pd\n"
        "from ui.league_editor import render_league_editor\n"
        f"ROWS = {rows!r}\n"
        "class DB:\n"
        "    def load_dataframe(self, _r):\n"
        "        return pd.DataFrame(ROWS)\n"
        "    def save_dataframe(self, _r, df):\n"
        "        pass\n"
        "class Sess:\n"
        "    def invalidate_league_profile_cache(self):\n"
        "        pass\n"
        "render_league_editor(DB(), Sess())\n"
    )
    at = AppTest.from_string(script, default_timeout=30)
    # State widget generik basi dari liga sebelumnya (bug lama).
    at.session_state["edit_avg"] = 2.19
    at.session_state["edit_total_matches"] = 509
    at.run()
    assert not at.exception

    def fields():
        return {w.label: w.value for w in at.number_input}

    def select(code):
        option = [o for o in at.selectbox[0].options
                  if o.startswith(f"[{code}]")][0]
        at.selectbox[0].set_value(option).run()
        assert not at.exception

    select(925)
    assert fields()["Avg Goals"] == 2.74
    assert fields()["Total Matches"] == 100
    assert fields()["Home Win %"] == 0.52
    assert fields()["Draw %"] == 0.25
    assert fields()["Away Win %"] == 0.23

    select(11535)
    assert fields()["Avg Goals"] == 2.81
    assert fields()["Total Matches"] == 90
    assert fields()["Home Win %"] == 0.48

    # Edit yang belum disimpan di satu liga tidak bocor ke liga lain.
    avg = [w for w in at.number_input if w.label == "Avg Goals"][0]
    avg.set_value(9.9).run()
    select(925)
    assert fields()["Avg Goals"] == 2.74


def test_format_refresh_report_round_source_actual():
    # Regresi 2026-12-23: label menghardcode "goaloo" padahal sumber
    # sebenarnya makeyourstats-mingguan (MLS dkk).
    for source in ("goaloo", "makeyourstats", "makeyourstats-mingguan",
                   "manual"):
        lines = format_refresh_report({
            "status": "unchanged", "total_matches": 522,
            "extra_stats": {
                "correct_score": "updated", "cs_total": 522,
                "cs_top": "1:0 15.0%", "round_avg": "updated",
                "round_avg_source": source,
                "last_round_avg_goals": 3.2857,
                "prev_round_avg_goals": 2.8182,
            },
        })
        assert f"Round avg goal: terupdate dari {source} " in lines[2]
    # Laporan lama tanpa sumber: jangan mengarang goaloo.
    lines = format_refresh_report({
        "status": "unchanged", "total_matches": 522,
        "extra_stats": {"round_avg": "updated",
                        "last_round_avg_goals": 3.29,
                        "prev_round_avg_goals": 2.82},
    })
    assert "sumber tidak tercatat" in lines[1]
    assert "goaloo" not in lines[1]
