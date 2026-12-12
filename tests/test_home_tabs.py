from pathlib import Path


APP_SOURCE = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(
    encoding="utf-8")


def test_home_tabs_render_before_upload_requirement():
    main_source = APP_SOURCE[APP_SOURCE.index("def main():"):]
    tabs_at = main_source.index('key="main_tabs"')
    upload_at = main_source.index("render_upload_section(session)")
    pending_at = main_source.index("render_pending(session, db_storage)")

    # Semua tab dibuat di home sebelum upload CSV; upload hanya isi
    # tab Prediksi Baru, sedangkan Pending tetap bisa dibuka langsung.
    assert tabs_at < upload_at
    assert tabs_at < pending_at
    assert '"📋 Pending", "📊 Tabel Excel", "📝 Settlement", "🎯 1X2"' in main_source
    assert '"🗄️ Database", "📋 Trans Log", "🐞 Debug", "📊 Perf"' in main_source


def test_combined_odds_survive_tab_switch():
    assert 'elif st.session_state.get("_combined_odds_cache"):' in APP_SOURCE
    assert 'st.session_state["_manual_btts_odds"] = session.btts_odds' in APP_SOURCE
