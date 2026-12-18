# services/league_profile.py
"""Manajemen profil liga: load, attach, update inkremental, dan penambahan liga baru."""
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import pandas as pd

import config
from config import BASE_DIR, load_league_round_config
from services.resource_registry import ResourceRegistry
from services.storage import StorageProvider
# P0-7: default threshold liga baru memakai satu sumber kebenaran.
from services.threshold_service import DEFAULT_EV_OVER, DEFAULT_EV_UNDER
from services.league_alias import (
    canonical_league_code, canonicalize_league_columns,
    dedupe_league_profile, league_code_mask, preferred_league_row)


# P1-1: Shrinkage baseline liga.
# Liga dengan sampel kecil (n kecil) punya baseline yang noise — contoh Ettan
# South n=1 (avg gol 1,00 dari satu match) atau Estonia D2 n=2 (Over 2.5%
# 1,00 dari dua match). Dipakai mentah sebagai fitur, noise itu menyesatkan
# model. Shrinkage menarik nilai liga ke rata-rata global (tertimbang jumlah
# match) dengan bobot n/(n+k): n=0 -> 100% global; n=30 -> 50/50; n besar ->
# hampir murni nilai liga. k=30 mengikuti ambang "n < 30" di laporan review.
SHRINKAGE_K = 30
SHRUNK_COLUMNS = [
    'league_avg_goals', 'league_over25_pct', 'league_btts_pct',
    'league_under35_pct', 'home_win_pct', 'draw_pct', 'away_win_pct',
    'home_avg_goals', 'away_avg_goals',
]
SHRINKAGE_MIN_SAMPLES = 30


def compute_global_baseline(profile_df: pd.DataFrame) -> Dict[str, float]:
    """Rata-rata global tiap kolom baseline, tertimbang total_matches.
    Dipakai sebagai prior (tujuan shrinkage) untuk liga sampel kecil."""
    global_baseline: Dict[str, float] = {}
    if profile_df is None or profile_df.empty:
        return global_baseline
    weights = pd.to_numeric(profile_df.get('total_matches', 0), errors='coerce').fillna(0).clip(lower=0)
    # Liga tanpa match tetap dihitung (bobot minimum 1) supaya tidak hilang.
    weights = weights.clip(lower=1)
    for col in SHRUNK_COLUMNS:
        if col not in profile_df.columns:
            continue
        vals = pd.to_numeric(profile_df[col], errors='coerce')
        mask = vals.notna() & (weights > 0)
        if mask.any():
            global_baseline[col] = float((vals[mask] * weights[mask]).sum() / weights[mask].sum())
    return global_baseline


def shrink_league_profile(profile_df: pd.DataFrame, k: int = SHRINKAGE_K) -> pd.DataFrame:
    """Kembalikan salinan profil dengan kolom baseline di-shrink ke global.
    Profil tersimpan TIDAK diubah (nilai mentah tetap tersimpan); shrinkage
    hanya diterapkan saat attach ke fitur model. Menambah kolom
    'league_shrinkage_weight' = n/(n+k) (seberapa besar nilai liga sendiri
    dipercaya) dan 'total_matches' tetap apa adanya."""
    if profile_df is None or profile_df.empty:
        return profile_df
    out = profile_df.copy()
    global_baseline = compute_global_baseline(profile_df)
    n = pd.to_numeric(out.get('total_matches', 0), errors='coerce').fillna(0).clip(lower=0)
    weight = n / (n + float(k))
    out['league_shrinkage_weight'] = weight
    for col in SHRUNK_COLUMNS:
        if col not in out.columns or col not in global_baseline:
            continue
        vals = pd.to_numeric(out[col], errors='coerce')
        shrunk = weight * vals + (1.0 - weight) * global_baseline[col]
        out[col] = shrunk.where(vals.notna(), vals)
    return out


def get_league_profile(
    storage: StorageProvider,
    session: 'SessionManager',  # type: ignore[name-defined] # forward ref
) -> pd.DataFrame:
    """Ambil profil liga dari storage, dengan cache di session."""
    state = session.state
    if state.league_profile_cache is not None:
        return state.league_profile_cache
    if storage.exists(ResourceRegistry.LEAGUE_PROFILE):
        state.league_profile_cache = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        # Pastikan kolom default selalu ada
        for col, default in [
            ('home_win_pct', 0.40),
            ('away_win_pct', 0.30),
            ('draw_pct', 0.30),
            ('home_avg_goals', 1.20),
            ('away_avg_goals', 0.90),
            ('prev_round_avg_goals', 2.5),
            ('last_round_avg_goals', 2.5),
            ('score_combination_distribution', '{}'),
            ('league_stats_updated_at', ''),
            ('league_stats_main_status', ''),
            ('league_stats_main_updated_at', ''),
            ('league_stats_cs_status', ''),
            ('league_stats_cs_updated_at', ''),
            ('league_stats_round_status', ''),
            ('league_stats_round_updated_at', ''),
            ('league_stats_round_source', ''),
        ]:
            if col not in state.league_profile_cache.columns:
                state.league_profile_cache[col] = default
    else:
        state.league_profile_cache = pd.DataFrame()
    return state.league_profile_cache


def attach_league_profile(
    storage: StorageProvider,
    df: pd.DataFrame,
    session: 'SessionManager',
) -> pd.DataFrame:
    """Gabungkan DataFrame pertandingan dengan profil liga.
    P1-1: profil yang digabung adalah versi SHRUNK (baseline liga kecil
    ditarik ke rata-rata global). Nilai mentah di storage tidak berubah;
    kolom 'league_shrinkage_weight' menunjukkan seberapa besar nilai liga
    sendiri dipercaya (n/(n+30))."""
    profile = get_league_profile(storage, session)
    if not profile.empty and 'league_code' in profile.columns and 'league_code' in df.columns:
        # P1-1: shrink sebelum merge supaya fitur model memakai baseline stabil.
        # Alias lama (90003) dan kanonis (229) liga sama: merge memakai
        # kunci kanonis di salinan; league_code/nama match asal tidak
        # diubah, profil duplikat alias+kanonis tidak menggandakan baris.
        profile = dedupe_league_profile(shrink_league_profile(profile))
        profile = profile.drop(columns=[c for c in (
            '_canonical_league_code', '_source_league_codes')
            if c in profile.columns])
        df = df.copy()
        df['_canonical_league_code'] = df['league_code'].apply(
            lambda v: canonical_league_code(v, default=v))
        profile['_canonical_league_code'] = profile['league_code'].apply(
            lambda v: canonical_league_code(v, default=v))
        profile = profile.drop(columns=['league_code'])
        df = df.merge(profile, on='_canonical_league_code', how='left',
                      suffixes=('', '_profile'))
        df = df.drop(columns=['_canonical_league_code'])
    defaults = {
        'league_avg_goals': 2.5, 'league_over25_pct': 0.5, 'league_btts_pct': 0.5,
        'league_under35_pct': 0.7, 'league_name': 'Unknown League',
        'home_win_pct': 0.40, 'away_win_pct': 0.30, 'draw_pct': 0.30,
        'home_avg_goals': 1.20, 'away_avg_goals': 0.90,
        'prev_round_avg_goals': 2.5, 'last_round_avg_goals': 2.5,
        'score_combination_distribution': '{}',
        'league_stats_updated_at': '',
        'league_stats_main_status': '',
        'league_stats_main_updated_at': '',
        'league_stats_cs_status': '',
        'league_stats_cs_updated_at': '',
        'league_stats_round_status': '',
        'league_stats_round_updated_at': '',
        'league_stats_round_source': '',
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
        else:
            df[col] = df[col].fillna(val)
    return df


def _apply_league_profile_update(profile_df, league_code, match_data):
    """Terapkan satu match ke salinan profil di memori.

    Mengembalikan (profile_df, history_row) atau (profile_df, None)
    bila liga tidak terdaftar. Tidak menyentuh storage: pemanggil
    bulk dapat menerapkan banyak match lalu menyimpan sekali.
    """
    mask = league_code_mask(profile_df, league_code)
    if not mask.any():
        return profile_df, None

    idx, row = preferred_league_row(profile_df, league_code)

    total_matches = int(row.get('total_matches', 0) or 0)
    avg_goals = float(row.get('league_avg_goals', 2.5) or 2.5)
    over25_pct = float(row.get('league_over25_pct', 0.5) or 0.5)
    btts_pct = float(row.get('league_btts_pct', 0.5) or 0.5)
    under35_pct = float(row.get('league_under35_pct', 0.7) or 0.7)
    home_win_pct = float(row.get('home_win_pct', 0.40) or 0.40)
    draw_pct = float(row.get('draw_pct', 0.30) or 0.30)
    away_win_pct = float(row.get('away_win_pct', 0.30) or 0.30)
    home_avg_goals = float(row.get('home_avg_goals', 1.20) or 1.20)
    away_avg_goals = float(row.get('away_avg_goals', 0.90) or 0.90)

    # Distribusi kombinasi skor
    raw_comb_dist = row.get('score_combination_distribution', '{}')
    if pd.isna(raw_comb_dist) or raw_comb_dist is None:
        raw_comb_dist = '{}'
    try:
        comb_dist = json.loads(raw_comb_dist)
    except Exception:
        comb_dist = {}

    home_goals = int(match_data.get('home_goals', 0) or 0)
    away_goals = int(match_data.get('away_goals', 0) or 0)
    totalgol_ft = int(match_data.get('totalgol_ft', home_goals + away_goals) or 0)

    is_over25 = 1 if totalgol_ft > 2.5 else 0
    is_btts = 1 if home_goals > 0 and away_goals > 0 else 0
    is_under35 = 1 if totalgol_ft < 3.5 else 0
    is_home_win = 1 if home_goals > away_goals else 0
    is_draw = 1 if home_goals == away_goals else 0
    is_away_win = 1 if home_goals < away_goals else 0

    new_total_matches = total_matches + 1

    new_avg_goals = (avg_goals * total_matches + totalgol_ft) / new_total_matches
    new_over25_pct = (over25_pct * total_matches + is_over25) / new_total_matches
    new_btts_pct = (btts_pct * total_matches + is_btts) / new_total_matches
    new_under35_pct = (under35_pct * total_matches + is_under35) / new_total_matches
    new_home_win_pct = (home_win_pct * total_matches + is_home_win) / new_total_matches
    new_draw_pct = (draw_pct * total_matches + is_draw) / new_total_matches
    new_away_win_pct = (away_win_pct * total_matches + is_away_win) / new_total_matches
    new_home_avg_goals = (home_avg_goals * total_matches + home_goals) / new_total_matches
    new_away_avg_goals = (away_avg_goals * total_matches + away_goals) / new_total_matches

    # Tentukan kunci kombinasi; gabungkan skor 5+ ke "Other"
    if home_goals >= 5 or away_goals >= 5:
        comb_key = "Other"
    elif home_goals > away_goals:
        comb_key = f"{home_goals}:{away_goals}"
    elif home_goals < away_goals:
        comb_key = f"{away_goals}:{home_goals}"
    else:
        comb_key = f"{home_goals}:{away_goals}"

    # Skalakan semua probabilitas lama
    scale_factor = total_matches / new_total_matches
    for key in comb_dist.keys():
        comb_dist[key] = comb_dist[key] * scale_factor

    # Tambahkan kunci baru
    comb_dist[comb_key] = comb_dist.get(comb_key, 0.0) + (1.0 / new_total_matches)

    # Update baris liga
    profile_df.loc[mask, 'total_matches'] = new_total_matches
    profile_df.loc[mask, 'league_avg_goals'] = new_avg_goals
    profile_df.loc[mask, 'league_over25_pct'] = new_over25_pct
    profile_df.loc[mask, 'league_btts_pct'] = new_btts_pct
    profile_df.loc[mask, 'league_under35_pct'] = new_under35_pct
    profile_df.loc[mask, 'home_win_pct'] = new_home_win_pct
    profile_df.loc[mask, 'draw_pct'] = new_draw_pct
    profile_df.loc[mask, 'away_win_pct'] = new_away_win_pct
    profile_df.loc[mask, 'home_avg_goals'] = new_home_avg_goals
    profile_df.loc[mask, 'away_avg_goals'] = new_away_avg_goals
    profile_df.loc[mask, 'score_combination_distribution'] = json.dumps(comb_dist)

    history_row = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'league_code': canonical_league_code(league_code, default=league_code),
        'league_name': row.get('league_name', 'Unknown'),
        'league_avg_goals': new_avg_goals,
        'league_over25_pct': new_over25_pct,
        'league_btts_pct': new_btts_pct,
        'league_under35_pct': new_under35_pct,
        'total_matches': new_total_matches,
    }
    return profile_df, history_row


def _save_league_profile_updates(storage, profile_df, history_rows, session=None):
    storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
    if session:
        session.invalidate_league_profile_cache()
    if not history_rows:
        return
    history_df = pd.DataFrame(history_rows)
    if storage.exists(ResourceRegistry.LEAGUE_PROFILE_HISTORY):
        existing_hist = storage.load_dataframe(
            ResourceRegistry.LEAGUE_PROFILE_HISTORY)
        history_df = pd.concat(
            [existing_hist, history_df], ignore_index=True)
    storage.save_dataframe(
        ResourceRegistry.LEAGUE_PROFILE_HISTORY, history_df)


def update_league_profile(
    storage: StorageProvider,
    league_code: int,
    match_data: Dict[str, Any],
    session: Optional['SessionManager'] = None,
) -> None:
    """
    Perbarui profil liga secara inkremental berdasarkan satu pertandingan yang baru selesai.
    Tidak menghitung ulang prev_round_avg_goals & last_round_avg_goals; dibiarkan manual.
    """
    if not storage.exists(ResourceRegistry.LEAGUE_PROFILE):
        return
    profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
    profile_df, history_row = _apply_league_profile_update(
        profile_df, league_code, match_data)
    if history_row is None:
        return
    _save_league_profile_updates(
        storage, profile_df, [history_row], session)


def update_league_profiles_bulk(storage, records, session=None) -> int:
    """Perbarui profil liga banyak match, simpan profil sekali.

    records: iterable dict settled record (league_code + skor FT).
    Mengembalikan jumlah match yang profil liganya terdaftar dan
    diterapkan. Urutan records dipertahankan agar rata-rata
    inkremental identik dengan settlement satu-satu.
    """
    records = list(records or [])
    if not records or not storage.exists(ResourceRegistry.LEAGUE_PROFILE):
        return 0
    profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
    history_rows = []
    for record in records:
        try:
            league_code = int(float(record.get('league_code', 0) or 0))
        except (TypeError, ValueError):
            continue
        profile_df, history_row = _apply_league_profile_update(
            profile_df, league_code, record)
        if history_row is not None:
            history_rows.append(history_row)
    if history_rows:
        _save_league_profile_updates(
            storage, profile_df, history_rows, session)
    return len(history_rows)


def _save_league_round_config(league_code: int, teams: int, matches_per_round: int) -> None:
    """Simpan konfigurasi round liga (UPSERT via dict — kode yang sudah
    ada ditimpa nilainya, bukan diduplikasi)."""
    config_file = BASE_DIR / "league_round_config.json"
    config_dict = {}
    if config_file.exists():
        try:
            with open(config_file) as f:
                config_dict = json.load(f)
        except json.JSONDecodeError:
            config_dict = {}

    config_dict[str(league_code)] = {'teams': teams, 'matches_per_round': matches_per_round}
    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=2)

    import config as cfg
    cfg.LEAGUE_ROUND_CONFIG = load_league_round_config()


def add_new_league(
    league_code: int,
    league_name: str,
    avg_goals: float,
    over25_pct: float,
    btts_pct: float,
    under35_pct: float,
    teams: int,
    matches_per_round: int,
    db_storage: StorageProvider,
    app_storage: StorageProvider,
) -> Tuple[bool, str]:
    """Tambahkan liga baru ke profil dan konfigurasi round.
    UPSERT berdasarkan league_code (kode Sofascore): bila kode sudah ada
    di profil, baris lama DIPERBARUI dengan nilai baru — BUKAN ditambah
    baris kedua. Hanya kolom yang diisi form yang diperbarui (nama,
    avg goals, Over 2.5%, BTTS%, Under 3.5%); data akumulasi
    (total_matches, distribusi skor, prev/last round, threshold)
    dipertahankan supaya statistik yang sudah terkumpul tidak terhapus.
    Menolak mentah akan menghalangi koreksi data liga, dan auto-refresh
    saat upload juga sudah memperbarui (bukan menduplikasi) liga yang
    ada — perilaku ini konsisten dengan itu."""
    try:
        profil = db_storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
    except Exception:
        profil = pd.DataFrame()

    canonical_code = canonical_league_code(league_code, default=league_code)
    if (
        not profil.empty
        and "league_code" in profil.columns
        and league_code_mask(profil, league_code).any()
    ):
        # Liga sudah ada (kode alias lama maupun kanonis) — UPSERT semua
        # baris ekuivalen; jangan tampil/buat duplikat alias terpisah.
        mask = league_code_mask(profil, league_code)
        profil.loc[mask, "league_name"] = league_name
        profil.loc[mask, "league_avg_goals"] = avg_goals
        profil.loc[mask, "league_over25_pct"] = over25_pct
        profil.loc[mask, "league_btts_pct"] = btts_pct
        profil.loc[mask, "league_under35_pct"] = under35_pct
        # Duplikat kode persis sama dibuang; baris alias+kanonis yang
        # kodenya berbeda dipertahankan (data lama tidak dihapus).
        exact_dup = profil[profil["league_code"] == league_code].index[1:]
        if len(exact_dup):
            profil = profil.drop(index=exact_dup)
        db_storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profil)
        _save_league_round_config(canonical_code, teams, matches_per_round)
        return True, (
            f"Liga [{canonical_code}] {league_name} sudah ada — "
            "data diperbarui (bukan duplikat)."
        )

    new_row = {
        'league_code': canonical_code,
        'league_name': league_name,
        'league_avg_goals': avg_goals,
        'league_over25_pct': over25_pct,
        'league_btts_pct': btts_pct,
        'league_under35_pct': under35_pct,
        'eg_p25': 0.0, 'eg_p75': 0.0,
        'btts_p25': 0.0, 'btts_p75': 0.0,
        'ht0_p25': 0.0, 'ht0_p75': 0.0,
        'ev_over_threshold': DEFAULT_EV_OVER, 'ev_under_threshold': DEFAULT_EV_UNDER,
        'total_matches': 0,
        'btts_threshold': 0.22,
        'home_win_pct': 0.40,
        'away_win_pct': 0.30,
        'draw_pct': 0.30,
        'home_avg_goals': 1.20,
        'away_avg_goals': 0.90,
        'prev_round_avg_goals': 2.5,
        'last_round_avg_goals': 2.5,
        'score_combination_distribution': '{}',
        'league_stats_updated_at': '',
        'league_stats_main_status': '',
        'league_stats_main_updated_at': '',
        'league_stats_cs_status': '',
        'league_stats_cs_updated_at': '',
        'league_stats_round_status': '',
        'league_stats_round_updated_at': '',
        'league_stats_round_source': '',
    }
    profil = pd.concat([profil, pd.DataFrame([new_row])], ignore_index=True)
    db_storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profil)

    _save_league_round_config(league_code, teams, matches_per_round)

    return True, "Liga baru berhasil ditambahkan."
