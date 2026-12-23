# ui/league_editor.py
"""Editor statistik liga untuk sidebar."""
import streamlit as st
import pandas as pd
import json
import re

from services.resource_registry import ResourceRegistry
from services.league_profile import update_league_profile
from services.league_stats_fetcher import (
    refresh_league_profile, league_display_name)
try:  # modul lama tertahan cache saat redeploy sebagian
    from services.league_stats_fetcher import (
        round_source_label, stamp_league_provenance)
except Exception:
    def round_source_label(source):
        key = str(source or "").strip()
        return key if key.lower() not in ("", "nan", "none", "nat") \
            else "sumber tidak tercatat"

    def stamp_league_provenance(*args, **kwargs):
        return False
from services.league_alias import (
    dedupe_league_profile, league_code_mask, preferred_league_row)

# Kunci session_state form editor. Wajib dibersihkan saat ganti liga /
# setelah refresh: number_input ber-key tetap akan menampilkan nilai
# session lama dan menimpa nilai profil terbaru bila tidak dibersihkan.
EDITOR_STATE_KEYS = [
    "edit_avg", "edit_over25", "edit_btts", "edit_under35",
    "edit_home_win", "edit_draw", "edit_away_win",
    "edit_home_avg_goals", "edit_away_avg_goals",
    "edit_prev_round_avg_goals", "edit_last_round_avg_goals",
    "edit_total_matches", "parsed_score_counts", "paste_score_dist",
]


def editor_key(name: str, league_code: int) -> str:
    """Key widget editor yang spesifik per liga.

    Key generik (mis. "edit_avg") membuat field bergantung penuh pada
    pembersihan session_state saat ganti liga; bila pembersihan itu
    terlewat (state widget lama bertahan), field menampilkan nilai
    liga sebelumnya dan nilai itu ikut tersimpan ke liga terpilih
    (bug editor berulang: field tetap nilai Argentina [155] untuk
    liga mana pun). Dengan key per liga, nilai liga lain secara
    struktural tidak bisa tampil di form liga ini.
    """
    return f"{name}_{int(league_code)}"


def clear_editor_state(state) -> None:
    """Bersihkan nilai form editor liga dari session_state."""
    prefixes = tuple(f"{name}_" for name in EDITOR_STATE_KEYS)
    for key in list(state.keys()):
        if (key in EDITOR_STATE_KEYS or key.startswith("edit_comb_")
                or key.startswith(prefixes)):
            state.pop(key, None)


def sync_editor_league(state, dropdown_code: int) -> bool:
    """Selaraskan form editor dengan liga terpilih di dropdown.

    Mengganti dropdown langsung memuat liga baru: state widget liga lama
    dibersihkan sebelum form dirender, sehingga field tidak lagi
    menampilkan nilai liga sebelumnya sampai halaman di-reload / Load
    diklik. Mengembalikan True bila liga aktif berubah.
    """
    if state.get("edit_league_code") == dropdown_code:
        return False
    clear_editor_state(state)
    state["edit_league_code"] = dropdown_code
    return True


def build_league_options(profil_league) -> list:
    """Opsi dropdown liga urut abjad: negara, lalu nama liga.

    Alias lama tidak tampil terpisah: 90003 tampil satu entri kanonis
    [229] Poland 1. Liga, dan duplikat alias+kanonis digabung.
    """
    profil_league = dedupe_league_profile(profil_league)
    options = [
        f"[{int(row['league_code'])}] "
        f"{league_display_name(int(row['league_code']), row.get('league_name'))}"
        for _, row in profil_league.iterrows()
    ]
    return sorted(options, key=lambda s: s.split('] ', 1)[-1].lower())


def format_refresh_report(result: dict) -> list:
    """Baris laporan hasil refresh satu liga, apa adanya per sumber."""
    status = result.get("status")
    if status in ("refreshed", "added"):
        main = (f"statistik utama terupdate ({result.get('total_matches')} "
                f"match, avg gol {result.get('league_avg_goals')})")
    elif status == "unchanged":
        main = f"statistik utama sudah terbaru ({result.get('total_matches')} match)"
    elif status == "no_mapping":
        main = "statistik utama belum terpetakan di makeyourstats"
    else:
        main = f"statistik utama gagal ({result.get('detail', 'error')})"
    lines = [f"Utama: {main}"]
    extra = result.get("extra_stats") or {}
    cs = extra.get("correct_score")
    if cs == "updated":
        lines.append(
            f"Correct Score: terupdate dari futbol24 "
            f"({extra.get('cs_total')} match, teratas {extra.get('cs_top')})")
    elif cs == "no_mapping":
        lines.append("Correct Score: belum terpetakan di futbol24")
    elif cs:
        lines.append("Correct Score: gagal fetch — memakai nilai tersimpan")
    ra = extra.get("round_avg")
    if ra == "updated":
        # Sumber sebenarnya dari round_avg_source; label lama yang
        # menghardcode "goaloo" salah untuk makeyourstats/mingguan.
        lines.append(
            f"Round avg goal: terupdate dari "
            f"{round_source_label(extra.get('round_avg_source'))} "
            f"(last {extra.get('last_round_avg_goals')}, "
            f"prev {extra.get('prev_round_avg_goals')})")
    elif ra == "no_mapping":
        lines.append(
            "Round avg goal: belum terpetakan di makeyourstats/goaloo")
    elif ra:
        lines.append("Round avg goal: gagal fetch — memakai nilai tersimpan")
    # Kendala wajib dilaporkan apa adanya, termasuk alasan gagalnya
    # (mis. goaloo HTTP 403), bukan hanya status gagalnya.
    detail = (extra.get("detail") or "").strip()
    if detail and (cs not in (None, "updated") or ra not in (None, "updated")):
        lines.append(f"Detail kendala: {detail}")
    return lines


def parse_score_distribution_text(raw_text: str, total_matches: int = 0) -> dict:
    """Parse teks distribusi skor dari sumber eksternal."""
    categories = [
        "0:0", "1:0", "1:1", "2:0", "2:1", "2:2",
        "3:0", "3:1", "3:2", "3:3",
        "4:0", "4:1", "4:2", "4:3", "4:4",
    ]
    counts = {cat: 0 for cat in categories}
    counts["Other"] = 0

    text = raw_text.replace(',', ' ')
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    for line in lines:
        m_score = re.search(r'(\d{1,2})-(\d{1,2})', line)
        if not m_score:
            continue

        h = int(m_score.group(1))
        a = int(m_score.group(2))

        numbers = re.findall(r'\d+', line)
        if len(numbers) < 2:
            continue
        count = int(numbers[-1])

        if h >= 5 or a >= 5:
            key = "Other"
        elif h > a:
            key = f"{h}:{a}"
        elif h < a:
            key = f"{a}:{h}"
        else:
            key = f"{h}:{a}"

        if key in counts:
            counts[key] += count
        else:
            counts["Other"] += count

    if sum(counts.values()) == 0:
        return {}

    return counts


def render_league_editor(db_storage, session):
    """Render seluruh UI edit statistik liga di sidebar."""
    with st.expander("✏️ Edit Statistik Liga"):
        try:
            profil_league = db_storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        except Exception:
            profil_league = pd.DataFrame()

        for col, default in [('home_win_pct', 0.40), ('away_win_pct', 0.30), ('draw_pct', 0.30)]:
            if col not in profil_league.columns:
                profil_league[col] = default

        if profil_league.empty:
            st.info("File profil liga tidak tersedia.")
            return

        league_options = build_league_options(profil_league)
        selected_league_str = st.selectbox("Pilih Liga", league_options, key="edit_league_select")
        dropdown_code = int(selected_league_str.split(']')[0].replace('[', ''))
        # Ganti dropdown = ganti form pada run yang sama. Tanpa ini form
        # mengikuti edit_league_code lama dan field liga sebelumnya tetap
        # tampil (bug editor 2026-12-08).
        sync_editor_league(st.session_state, dropdown_code)

        col_load, col_refresh = st.columns(2)
        with col_load:
            if st.button("📂 Load Data Liga"):
                clear_editor_state(st.session_state)
                st.session_state['edit_league_code'] = dropdown_code
                st.rerun()
        with col_refresh:
            if st.button("🔄 Refresh Liga Ini"):
                # Refresh satu liga terpilih kapan pun, tanpa upload match:
                # statistik utama + Correct Score + prev/last round.
                with st.spinner("Me-refresh statistik liga ini..."):
                    _result = refresh_league_profile(
                        db_storage, dropdown_code, session)
                st.session_state['league_refresh_report'] = (dropdown_code, _result)
                clear_editor_state(st.session_state)
                st.session_state['edit_league_code'] = dropdown_code
                # JANGAN rerun di sini: terverifikasi di produksi
                # 2026-12-07 laporan refresh + form editor hilang setelah
                # rerun (session ke-reset, kemungkinan redeploy akibat
                # simpan profil ke GitHub), sehingga Ery harus Load ulang
                # dan tidak melihat laporan per sumber. Muat ulang profil
                # lalu lanjut render laporan + form di run yang sama.
                try:
                    _fresh = db_storage.load_dataframe(
                        ResourceRegistry.LEAGUE_PROFILE)
                    if _fresh is not None and not _fresh.empty:
                        for _col, _default in [
                                ('home_win_pct', 0.40),
                                ('away_win_pct', 0.30),
                                ('draw_pct', 0.30)]:
                            if _col not in _fresh.columns:
                                _fresh[_col] = _default
                        profil_league = _fresh.sort_values(
                            'league_name', ascending=True)
                except Exception:
                    pass  # pakai profil yang sudah dimuat

        _report = st.session_state.get('league_refresh_report')
        if _report and _report[0] == dropdown_code:
            for _line in format_refresh_report(_report[1]):
                st.caption(f"🔄 {_line}")

        if 'edit_league_code' not in st.session_state or st.session_state['edit_league_code'] is None:
            st.info("Pilih liga dari dropdown, lalu klik 'Load Data Liga' untuk mengedit.")
            return

        selected_code = st.session_state['edit_league_code']
        # Kode terpilih kanonis; baris profil lama bisa berkode alias.
        mask = league_code_mask(profil_league, selected_code)
        if not mask.any():
            st.error("Kode liga tidak ditemukan di profil.")
            st.session_state.pop('edit_league_code', None)
            return

        _idx, liga_row = preferred_league_row(profil_league, selected_code)

        # --- Statistik Dasar ---
        col_a, col_b = st.columns(2)
        with col_a:
            new_avg = st.number_input("Avg Goals", min_value=0.0, value=float(liga_row.get('league_avg_goals', 2.5)), step=0.1, key=editor_key("edit_avg", selected_code))
        with col_b:
            new_over25 = st.number_input("Over 2.5 %", min_value=0.0, max_value=1.0, value=float(liga_row.get('league_over25_pct', 0.5)), step=0.01, key=editor_key("edit_over25", selected_code))

        col_c, col_d = st.columns(2)
        with col_c:
            new_btts_pct = st.number_input("BTTS %", min_value=0.0, max_value=1.0, value=float(liga_row.get('league_btts_pct', 0.5)), step=0.01, key=editor_key("edit_btts", selected_code))
        with col_d:
            new_under35 = st.number_input("Under 3.5 %", min_value=0.0, max_value=1.0, value=float(liga_row.get('league_under35_pct', 0.7)), step=0.01, key=editor_key("edit_under35", selected_code))

        col_e, col_f = st.columns(2)
        with col_e:
            new_home_win = st.number_input("Home Win %", min_value=0.0, max_value=1.0, value=float(liga_row.get('home_win_pct', 0.40)), step=0.01, key=editor_key("edit_home_win", selected_code))
        with col_f:
            new_draw = st.number_input("Draw %", min_value=0.0, max_value=1.0, value=float(liga_row.get('draw_pct', 0.30)), step=0.01, key=editor_key("edit_draw", selected_code))

        new_away_win = st.number_input("Away Win %", min_value=0.0, max_value=1.0, value=float(liga_row.get('away_win_pct', 0.30)), step=0.01, key=editor_key("edit_away_win", selected_code))

        # --- Home/Away Avg Goals ---
        new_home_avg_goals = st.number_input(
            "Home Avg Goals",
            min_value=0.0,
            value=float(liga_row.get('home_avg_goals', 1.20) or 1.20),
            step=0.01,
            key=editor_key("edit_home_avg_goals", selected_code)
        )

        new_away_avg_goals = st.number_input(
            "Away Avg Goals",
            min_value=0.0,
            value=float(liga_row.get('away_avg_goals', 0.90) or 0.90),
            step=0.01,
            key=editor_key("edit_away_avg_goals", selected_code)
        )

        # --- Prev/Last Round Avg Goals ---
        new_prev_round_avg_goals = st.number_input(
            "Prev Round Avg Goals",
            min_value=0.0,
            value=float(liga_row.get('prev_round_avg_goals', 2.5) or 2.5),
            step=0.01,
            key=editor_key("edit_prev_round_avg_goals", selected_code)
        )

        new_last_round_avg_goals = st.number_input(
            "Last Round Avg Goals",
            min_value=0.0,
            value=float(liga_row.get('last_round_avg_goals', 2.5) or 2.5),
            step=0.01,
            key=editor_key("edit_last_round_avg_goals", selected_code)
        )

        _round_source = liga_row.get('league_stats_round_source')
        _round_status = liga_row.get('league_stats_round_status')
        _round_at = liga_row.get('league_stats_round_updated_at')
        if _round_source or _round_status:
            st.caption(
                "Provenance round avg tersimpan: sumber "
                f"{round_source_label(_round_source)}"
                + (f", status {_round_status}" if _round_status else "")
                + (f", diperbarui {_round_at}" if _round_at else "")
                + ".")

        # --- Total Matches ---
        new_total_matches = st.number_input(
            "Total Matches",
            min_value=0,
            value=int(liga_row.get('total_matches', 0) or 0),
            step=1,
            key=editor_key("edit_total_matches", selected_code)
        )
        # P1-1: peringatan data tipis — baseline liga ini di-shrink ke
        # rata-rata global saat dipakai model (bobot n/(n+30)).
        _n = int(liga_row.get('total_matches', 0) or 0)
        if _n < 30:
            _w = _n / (_n + 30)
            st.warning(
                f"⚠️ Data tipis: liga ini baru {_n} match. Baseline-nya di-shrink "
                f"ke rata-rata global saat dipakai model (bobot data liga sendiri "
                f"hanya {_w:.0%}). Tambah data atau edit manual dengan hati-hati."
            )
        else:
            st.caption(f"Total matches: {_n} (bobot data liga sendiri {_n / (_n + 30):.0%}).")

        # --- Distribusi Skor Kombinasi ---
        with st.expander("⚽ Distribusi Skor Kombinasi"):
            st.caption("Isi jumlah kejadian untuk setiap kategori. Sisa otomatis menjadi 'Other' (termasuk skor 5+).")

            if 'parsed_score_counts' not in st.session_state:
                st.session_state['parsed_score_counts'] = {}

            st.markdown("**📥 Paste Distribusi Skor (hanya untuk mengisi input di atas)**")
            raw_paste = st.text_area(
                "Tempel teks distribusi skor",
                height=150,
                key=editor_key("paste_score_dist", selected_code)
            )

            categories = [
                "0:0", "1:0", "1:1", "2:0", "2:1", "2:2",
                "3:0", "3:1", "3:2", "3:3",
                "4:0", "4:1", "4:2", "4:3", "4:4"
            ]

            if st.button("📥 Parse Teks", key="parse_score_dist_btn"):
                parsed = parse_score_distribution_text(raw_paste, int(new_total_matches))
                if parsed:
                    st.session_state['parsed_score_counts'] = parsed
                    for cat in categories:
                        state_key = editor_key(f"edit_comb_{cat.replace(':', '_')}", selected_code)
                        st.session_state[state_key] = int(parsed.get(cat, 0))
                    st.success("Teks berhasil diparse. Silakan periksa input di atas.")
                else:
                    st.warning("Tidak dapat memparse teks. Pastikan format mengandung skor dan jumlah.")

            st.markdown("---")
            raw_dist = liga_row.get('score_combination_distribution', '{}')
            try:
                current_dist = json.loads(raw_dist) if raw_dist else {}
            except Exception:
                current_dist = {}

            current_total = int(liga_row.get('total_matches', 0) or 0)
            score_counts = {}

            for cat in categories:
                state_key = editor_key(f"edit_comb_{cat.replace(':', '_')}", selected_code)
                default_count = int(round(current_dist.get(cat, 0.0) * current_total)) if current_total else 0
                if state_key not in st.session_state:
                    st.session_state[state_key] = default_count

                score_counts[cat] = st.number_input(
                    f"Skor {cat}",
                    min_value=0,
                    step=1,
                    key=state_key
                )

            sum_input = sum(score_counts.values())
            remaining = new_total_matches - sum_input
            if remaining < 0:
                st.error(f"Jumlah seluruh skor melebihi Total Matches. Selisih: {remaining}")
            else:
                st.info(f"Sisa {remaining} otomatis masuk kategori 'Other' (termasuk skor 5+).")

        # --- Tambah Hasil Terlewat ---
        with st.expander("➕ Tambah Hasil Terlewat"):
            st.caption("Tambahkan hasil pertandingan yang terlewat. Hanya update statistik liga, tidak masuk history prediksi.")

            col_ht_h, col_ht_a = st.columns(2)
            with col_ht_h:
                missed_ht_home = st.number_input("HT Home", min_value=0, step=1, key="missed_ht_home")
            with col_ht_a:
                missed_ht_away = st.number_input("HT Away", min_value=0, step=1, key="missed_ht_away")

            col_ft_h, col_ft_a = st.columns(2)
            with col_ft_h:
                missed_ft_home = st.number_input("FT Home", min_value=0, step=1, key="missed_ft_home")
            with col_ft_a:
                missed_ft_away = st.number_input("FT Away", min_value=0, step=1, key="missed_ft_away")

            if st.button("➕ Tambahkan ke Statistik"):
                ht_total = missed_ht_home + missed_ht_away
                ft_total = missed_ft_home + missed_ft_away

                if ht_total > ft_total:
                    st.warning("Skor HT tidak boleh lebih besar dari FT.")
                else:
                    match_data = {
                        'home_goals': int(missed_ft_home),
                        'away_goals': int(missed_ft_away),
                        'totalgol_ft': int(ft_total),
                        'home_ht_goals': int(missed_ht_home),
                        'away_ht_goals': int(missed_ht_away),
                        'totalgol_ht': int(ht_total),
                    }
                    update_league_profile(db_storage, selected_code, match_data, session)
                    clear_editor_state(st.session_state)
                    st.success("Statistik liga berhasil diperbarui.")
                    st.rerun()

        # --- Simpan ---
        if st.button("💾 Simpan Statistik"):
            profil_league.loc[mask, 'league_avg_goals'] = new_avg
            profil_league.loc[mask, 'league_over25_pct'] = new_over25
            profil_league.loc[mask, 'league_btts_pct'] = new_btts_pct
            profil_league.loc[mask, 'league_under35_pct'] = new_under35
            profil_league.loc[mask, 'home_win_pct'] = new_home_win
            profil_league.loc[mask, 'away_win_pct'] = new_away_win
            profil_league.loc[mask, 'draw_pct'] = new_draw

            profil_league.loc[mask, 'home_avg_goals'] = new_home_avg_goals
            profil_league.loc[mask, 'away_avg_goals'] = new_away_avg_goals
            profil_league.loc[mask, 'prev_round_avg_goals'] = new_prev_round_avg_goals
            profil_league.loc[mask, 'last_round_avg_goals'] = new_last_round_avg_goals

            profil_league.loc[mask, 'total_matches'] = new_total_matches

            # Edit manual prev/last = sumber "manual"; tanpa ini
            # provenance lama (goaloo/makeyourstats/mingguan) tetap
            # menempel pada angka yang sudah diganti tangan.
            try:
                _old_prev = float(liga_row.get('prev_round_avg_goals') or 2.5)
                _old_last = float(liga_row.get('last_round_avg_goals') or 2.5)
            except (TypeError, ValueError):
                _old_prev = _old_last = None
            if _old_prev is None or abs(new_prev_round_avg_goals - _old_prev) > 1e-9 \
                    or abs(new_last_round_avg_goals - _old_last) > 1e-9:
                stamp_league_provenance(
                    profil_league, mask, "round_avg", "updated",
                    source="manual")

            final_dist = {}
            if new_total_matches > 0:
                for cat, count in score_counts.items():
                    if count > 0:
                        final_dist[cat] = count / new_total_matches
                if remaining > 0:
                    final_dist["Other"] = remaining / new_total_matches

            profil_league.loc[mask, 'score_combination_distribution'] = json.dumps(final_dist)

            db_storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profil_league)
            st.session_state.pop('cached_profil', None)
            st.session_state.pop('parsed_score_counts', None)
            session.invalidate_league_profile_cache()
            st.cache_resource.clear()
            st.success("Statistik liga berhasil diperbarui.")
            st.rerun()
