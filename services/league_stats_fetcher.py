# services/league_stats_fetcher.py
"""Auto-refresh statistik liga dari makeyourstats.com (tanpa browser).

Latar: Ery lelah menginput manual statistik liga ke editor sebelum upload
match. Fitur ini mengambil Overall Stats liga dari makeyourstats saat
upload match, lalu memperbarui profil liga — jadi editor manual tidak lagi
wajib disentuh.

Cara kerja (diperbarui 2026-12-07):
- Jalur utama: API makeyourstats — GET https://api.makeyourstats.com/
  api/v2/leagues/<id-numerik> dengan header accesstoken (UUID acak) +
  referer. Respons JSON memuat dict "stats" dengan kunci yang sama
  seperti Overall Stats halaman liga (total_games, avg_goals, o25, o35,
  btts, home_win, draw, away_win, home_avg_goals, away_avg_goals).
- Scrape halaman liga (Nuxt SSR __NUXT_DATA__) kini membalas 403
  Forbidden (terverifikasi 2026-12-07 dari VM dan dari Streamlit),
  jadi scrape hanya fallback bila API gagal.
- URL liga: https://makeyourstats.com/football/league/<negara>/<slug>/<id-numerik>
- Pemetaan kode liga Sofascore -> URL makeyourstats ada di
  league_sources.json (dibangun sekali dari direktori /leagues, 2234 liga).
- robots.txt tidak melarang halaman liga.

Keamanan/gagal-aman (non-blocking):
- Timeout 30 detik (konsisten P0-5). Kegagalan apa pun (tidak ada pemetaan,
  network error, parse error) mengembalikan status, TIDAK raise — prediksi
  tetap jalan dengan profil tersimpan + peringatan di UI.
"""
import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests

from config import BASE_DIR

# P0-5: semua request HTTP memakai timeout.
REQUEST_TIMEOUT = 30
MYS_BASE = "https://makeyourstats.com"
MYS_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}
MAPPING_FILE = BASE_DIR / "league_sources.json"
MYS_API_BASE = "https://api.makeyourstats.com/api/v2"
# Negara liga kode sementara untuk nama tampil saja.
TEMP_LEAGUE_COUNTRIES = {
    90001: "Bulgaria", 90002: "Germany", 90003: "Poland",
    90004: "Cyprus", 90005: "Hungary", 90006: "Israel", 90007: "Malta",
}
# Kode sementara 9000x yang terlanjur tersimpan di profil produksi ->
# kode Sofascore asli yang kini menjadi kunci pemetaan sumber. Alias ini
# membuat profil lama tetap bisa di-refresh tanpa mengganti league_code
# yang dirujuk riwayat/dataset, dan tanpa membuat profil duplikat.
from services.league_alias import (
    LEAGUE_CODE_ALIASES as TEMP_LEAGUE_CODE_ALIASES,
    canonical_league_code as _canonical_league_code,
    canonical_league_name as _canonical_league_name,
    league_code_mask as _league_code_mask,
)


def resolve_league_code(league_code) -> int:
    """Kode kanonis untuk lookup pemetaan sumber (alias 9000x -> asli)."""
    return _canonical_league_code(league_code)

# Kunci statistik mentah makeyourstats -> kolom profil_league.csv.
FIELD_MAP = {
    "total_games": "total_matches",
    "avg_goals": "league_avg_goals",
    "home_avg_goals": "home_avg_goals",
    "away_avg_goals": "away_avg_goals",
    "home_win": "home_win_pct",
    "away_win": "away_win_pct",
    "draw": "draw_pct",
    "btts": "league_btts_pct",
}
PROFILE_STAT_COLUMNS = [
    "total_matches", "league_avg_goals", "league_over25_pct",
    "league_btts_pct", "league_under35_pct", "home_win_pct", "draw_pct",
    "away_win_pct", "home_avg_goals", "away_avg_goals",
]


def _load_nuxt_data(html: str):
    m = re.search(
        r'<script type="application/json" data-nuxt-data="nuxt-app" '
        r'data-ssr="true" id="__NUXT_DATA__">(.*?)</script>', html, re.S)
    return json.loads(m.group(1)) if m else None


def _resolve_devalue(data):
    """Resolver format devalue Nuxt: integer di dalam container = referensi
    indeks ke array datar; primitif di array datar = nilai literal."""
    memo = {}

    def resolve(idx, depth=0):
        if idx in memo:
            return memo[idx]
        if depth > 60:
            return None
        v = data[idx]
        if isinstance(v, dict):
            out = {}
            memo[idx] = out
            for k, val in v.items():
                out[k] = _ref(val, depth + 1)
            return out
        if isinstance(v, list):
            out = []
            memo[idx] = out
            for val in v:
                out.append(_ref(val, depth + 1))
            return out
        return v

    def _ref(val, depth=0):
        if isinstance(val, int):
            return resolve(val, depth)
        if isinstance(val, dict):
            return {k: _ref(x, depth + 1) for k, x in val.items()}
        if isinstance(val, list):
            return [_ref(x, depth + 1) for x in val]
        return val

    return resolve


def extract_stats_from_html(html: str) -> Dict[str, Any]:
    """Ekstrak Overall Stats liga dari HTML halaman makeyourstats.
    Jalur utama: __NUXT_DATA__ (terstruktur). Fallback: regex HTML."""
    data = _load_nuxt_data(html)
    if data:
        try:
            resolve = _resolve_devalue(data)
            root = resolve(1)
            leagues = root["data"][1]
            lk = next(k for k in leagues if k.startswith("league-"))
            lg = leagues[lk]
            st = dict(lg["stats"])
            st["_league_name"] = lg["name"]
            st["_league_id"] = lg["id"]
            st["_season"] = lg["season_name"]
            st["_country"] = (lg["country"]["name"]
                              if isinstance(lg.get("country"), dict) else None)
            return st
        except Exception:
            pass
    # Fallback: regex pada HTML yang di-render server-side.
    pairs = dict(re.findall(
        r'<span class="font-weight-bolder font-14 mr-auto"[^>]*>([^<]+)</span>'
        r'<span[^>]*>([^<]+)</span>', html))
    ou = dict((a, (int(b), int(c))) for a, b, c in re.findall(
        r'Over/Under (0\.5|1\.5|2\.5) Goals</span><!--\[--><span[^>]*>(\d+)%</span>'
        r' / <span[^>]*>(\d+)%</span>', html))

    def num(label):
        v = pairs.get(label)
        return float(v.replace("%", "")) if v else None

    return {
        "total_games": num("Games played"),
        "home_win": num("Home Win"),
        "away_win": num("Away Win"),
        "draw": num("Draw"),
        "avg_goals": num("Avg. Goals"),
        "home_avg_goals": num("Home Avg. Goals"),
        "away_avg_goals": num("Away Avg. Goals"),
        "btts": num("Both Teams to Score (BTTS)"),
        "o05": ou.get("0.5", (None, None))[0],
        "o15": ou.get("1.5", (None, None))[0],
        "o25": ou.get("2.5", (None, None))[0],
    }


def to_profile_row(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Petakan statistik mentah ke kolom profil_league.csv.
    Persen (0-100) -> pecahan (0-1). Under 3.5% = 100 - Over 3.5%."""
    row: Dict[str, Any] = {}
    for raw_key, col in FIELD_MAP.items():
        v = stats.get(raw_key)
        if v is None:
            row[col] = None
        elif raw_key == "total_games":
            row[col] = int(v)
        elif raw_key in ("avg_goals", "home_avg_goals", "away_avg_goals"):
            row[col] = float(v)
        else:
            row[col] = float(v) / 100.0
    o25 = stats.get("o25")
    row["league_over25_pct"] = float(o25) / 100.0 if o25 is not None else None
    o35 = stats.get("o35")
    row["league_under35_pct"] = (100.0 - float(o35)) / 100.0 if o35 is not None else None
    return row


def fetch_league_stats_api(league_id: int,
                           session: Optional[requests.Session] = None) -> Dict[str, Any]:
    """Fetch Overall Stats liga dari API makeyourstats.

    GET /api/v2/leagues/<id> butuh header accesstoken (UUID acak) +
    referer makeyourstats. Dict "stats" pada respons memakai kunci yang
    sama dengan Overall Stats halaman liga, jadi to_profile_row berlaku
    apa adanya. Melempar exception bila HTTP gagal atau stats kosong."""
    s = session or requests.Session()
    headers = dict(MYS_HEADERS)
    headers["accesstoken"] = str(uuid.uuid4())
    headers["referer"] = MYS_BASE + "/"
    r = s.get(f"{MYS_API_BASE}/leagues/{int(league_id)}",
              headers=headers, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    stats = data.get("stats") if isinstance(data, dict) else None
    if not isinstance(stats, dict) or not stats:
        raise ValueError("respons API makeyourstats tanpa stats liga")
    st = dict(stats)
    st["_league_name"] = data.get("name")
    st["_league_id"] = data.get("id", league_id)
    st["_season"] = data.get("season_name")
    country = data.get("country")
    st["_country"] = country.get("name") if isinstance(country, dict) else None
    st["_source"] = "api"
    return st


def fetch_league_stats(url: str, session: Optional[requests.Session] = None) -> Dict[str, Any]:
    """Fetch + parse Overall Stats satu liga dari URL makeyourstats.

    Jalur utama API (id numerik diambil dari ujung URL); scrape halaman
    liga hanya fallback karena kini membalas 403. Bila keduanya gagal,
    exception scrape yang diteruskan ke pemanggil."""
    s = session or requests.Session()
    m = re.search(r"/(\d+)/?$", url or "")
    api_error = None
    if m:
        try:
            return fetch_league_stats_api(int(m.group(1)), session=s)
        except Exception as exc:
            api_error = exc  # lanjut ke fallback scrape di bawah
    s.headers.update(MYS_HEADERS)
    try:
        r = s.get(url, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
    except Exception as exc:
        if api_error is not None:
            raise RuntimeError(
                f"API makeyourstats gagal ({api_error}); "
                f"scrape halaman liga gagal ({exc})") from exc
        raise
    return extract_stats_from_html(r.text)


def load_league_sources(mapping_file: Path = MAPPING_FILE) -> Dict[str, Dict[str, Any]]:
    """Muat pemetaan kode liga Sofascore -> sumber makeyourstats.
    Kunci JSON adalah string; dikembalikan apa adanya (pemanggil memakai
    str(league_code)). File tidak ada -> pemetaan kosong."""
    try:
        with open(mapping_file, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def league_display_name(league_code, fallback: Optional[str] = None,
                        sources: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """Nama tampil liga: negara dulu, baru nama liga (aturan Ery
    2026-12-07) agar daftar liga urut abjad per negara. Liga tanpa
    pemetaan memakai nama profil apa adanya."""
    canonical_name = _canonical_league_name(league_code, fallback)
    if canonical_name and _canonical_league_code(league_code) in \
            TEMP_LEAGUE_CODE_ALIASES.values():
        return canonical_name
    if sources is None:
        sources = load_league_sources()
    entry = sources.get(str(resolve_league_code(league_code))) or {}
    country = (entry.get("country") or "").strip()
    name = (entry.get("league_name") or "").strip()
    if not country:
        # Liga kode sementara 9000x belum terpetakan, tapi negaranya
        # diketahui — hanya untuk nama tampil/urutan, bukan pemetaan.
        country = TEMP_LEAGUE_COUNTRIES.get(int(league_code), "") \
            if str(league_code).isdigit() else ""
        name = name or (fallback or "").strip()
    if country and name:
        if name.lower().startswith(country.lower()):
            return name
        return f"{country} {name}"
    return (fallback or name or f"liga {league_code}").strip()


def find_league_in_directory(country: str, name: str,
                             session: Optional[requests.Session] = None) -> Optional[Tuple[str, int]]:
    """Cari liga di direktori /leagues berdasarkan negara + nama liga.
    Mengembalikan (url, makeyourstats_id) atau None. Direktori ~4 MB — hanya
    dipakai untuk membangun pemetaan, BUKAN saat upload (pemetaan sudah
    tersimpan di league_sources.json)."""
    s = session or requests.Session()
    s.headers.update(MYS_HEADERS)
    r = s.get(f"{MYS_BASE}/leagues", timeout=REQUEST_TIMEOUT)
    r.raise_for_status()

    def norm(x: str) -> str:
        x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode()
        return re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()

    for m in re.finditer(
            r'<a href="(/football/league/[^"]+)"[^>]*>([^<]+)</a>\s*'
            r'<small[^>]*>([^<]+)</small>', r.text):
        url, league_name, country_name = m.groups()
        if (norm(country) in norm(country_name)
                and norm(name) in norm(league_name)):
            league_id = int(url.rstrip("/").split("/")[-1])
            return MYS_BASE + url, league_id
    return None


def fetch_entry_stats(entry, session=None) -> Dict[str, Any]:
    """Statistik liga dari entri pemetaan: URL lama atau id saja.

    Entri kode kanonis baru (audit Sofascore 2026-12-15) hanya membawa
    makeyourstats_id terverifikasi dari registry, tanpa URL karangan;
    API makeyourstats memang hanya butuh id numerik itu.
    """
    if entry.get("makeyourstats_url"):
        if session is None:
            return fetch_league_stats(entry["makeyourstats_url"])
        return fetch_league_stats(entry["makeyourstats_url"],
                                  session=session)
    if session is None:
        return fetch_league_stats_api(int(entry["makeyourstats_id"]))
    return fetch_league_stats_api(int(entry["makeyourstats_id"]),
                                  session=session)


def refresh_league_profile(storage, league_code, session=None,
                           mapping_file: Path = MAPPING_FILE) -> Dict[str, Any]:
    """Auto-refresh statistik satu liga dari makeyourstats lalu update profil.

    - Liga sudah ada di profil: kolom statistik di-update dengan nilai
      terbaru; bila sama persis -> 'unchanged'.
    - Liga belum ada di profil (mis. Paraguay): baris baru ditambahkan
      dengan statistik hasil fetch + default untuk kolom lain.
    - Gagal apa pun -> status gagal, TIDAK raise; pemanggil tetap memakai
      profil tersimpan.

    Setelah statistik utama, Correct Score (futbol24) dan round avg goal
    (goaloo) ikut di-refresh lewat refresh_league_extra_stats; hasilnya
    ada di kunci 'extra_stats' (gagal-aman, tidak memblokir prediksi).
    Extra-stats TETAP dicoba meski statistik utama gagal / liga belum
    terpetakan di makeyourstats — kegagalan satu sumber tidak boleh
    membatalkan sumber lain (perbaikan 2026-12-07).

    Mengembalikan dict status: 'refreshed' | 'added' | 'unchanged' |
    'no_league_code' | 'no_mapping' | 'fetch_failed' (+ 'detail' bila ada).
    """
    if league_code is None or (isinstance(league_code, float) and pd.isna(league_code)):
        return {"status": "no_league_code"}
    try:
        league_code = int(league_code)
    except (TypeError, ValueError):
        return {"status": "no_league_code"}

    def _with_extra(result: Dict[str, Any]) -> Dict[str, Any]:
        # Statistik tambahan (Correct Score futbol24 + round avg goal
        # goaloo) — selalu dicoba, apa pun hasil statistik utama.
        # Gagal-aman: refresh_league_extra_stats tidak pernah raise.
        from services.league_extra_stats_fetcher import refresh_league_extra_stats
        result["extra_stats"] = refresh_league_extra_stats(
            storage, league_code, session)
        return result

    sources = load_league_sources(mapping_file)
    entry = sources.get(str(resolve_league_code(league_code)))
    if not entry or not (entry.get("makeyourstats_url")
                         or entry.get("makeyourstats_id")):
        return _with_extra({"status": "no_mapping", "league_code": league_code})

    try:
        stats = fetch_entry_stats(entry)
        row = to_profile_row(stats)
    except Exception as exc:  # network / HTTP / parse — jangan blokir prediksi
        return _with_extra({"status": "fetch_failed", "league_code": league_code,
                            "detail": f"{type(exc).__name__}: {exc}"})

    # Hanya kolom yang berhasil di-fetch yang di-update.
    row = {k: v for k, v in row.items() if v is not None}
    if not row:
        return _with_extra({"status": "fetch_failed", "league_code": league_code,
                            "detail": "tidak ada statistik yang berhasil di-parse"})

    from services.resource_registry import ResourceRegistry
    from services.threshold_service import DEFAULT_EV_OVER, DEFAULT_EV_UNDER

    if not storage.exists(ResourceRegistry.LEAGUE_PROFILE):
        return _with_extra({"status": "fetch_failed", "league_code": league_code,
                            "detail": "profil liga tidak ditemukan di storage"})
    profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
    if profile_df is None or profile_df.empty or "league_code" not in profile_df.columns:
        return _with_extra({"status": "fetch_failed", "league_code": league_code,
                            "detail": "profil liga kosong/rusak"})

    # Alias lama dan kanonis adalah liga sama: perbarui semua baris
    # ekuivalen yang sudah ada, jangan buat profil duplikat terpisah.
    mask = _league_code_mask(profile_df, league_code)
    if mask.any():
        changed = False
        for idx in profile_df[mask].index:
            for col, val in row.items():
                if col in profile_df.columns:
                    old = profile_df.at[idx, col]
                    try:
                        same = old is not None and abs(float(old) - float(val)) < 1e-9
                    except (TypeError, ValueError):
                        same = old == val
                    if not same:
                        profile_df.at[idx, col] = val
                        changed = True
        if not changed:
            result = {"status": "unchanged", "league_code": resolve_league_code(league_code),
                      "league_name": entry.get("league_name"),
                      "total_matches": row.get("total_matches")}
        else:
            storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
            if session:
                session.invalidate_league_profile_cache()
            result = {"status": "refreshed", "league_code": resolve_league_code(league_code),
                      "league_name": entry.get("league_name"),
                      "total_matches": row.get("total_matches"),
                      "league_avg_goals": row.get("league_avg_goals")}
    else:
        # Liga baru — tambah baris dengan statistik hasil fetch + default.
        new_row = {
            "league_code": resolve_league_code(league_code),
            "league_name": entry.get("league_name") or entry.get("profile_name") or "Unknown League",
            "league_avg_goals": row.get("league_avg_goals", 2.5),
            "league_over25_pct": row.get("league_over25_pct", 0.5),
            "league_btts_pct": row.get("league_btts_pct", 0.5),
            "league_under35_pct": row.get("league_under35_pct", 0.7),
            "eg_p25": 0.0, "eg_p75": 0.0,
            "btts_p25": 0.0, "btts_p75": 0.0,
            "ht0_p25": 0.0, "ht0_p75": 0.0,
            "ev_over_threshold": DEFAULT_EV_OVER,
            "ev_under_threshold": DEFAULT_EV_UNDER,
            "total_matches": row.get("total_matches", 0),
            "btts_threshold": 0.22,
            "home_win_pct": row.get("home_win_pct", 0.40),
            "away_win_pct": row.get("away_win_pct", 0.30),
            "draw_pct": row.get("draw_pct", 0.30),
            "score_combination_distribution": "{}",
            "home_avg_goals": row.get("home_avg_goals", 1.20),
            "away_avg_goals": row.get("away_avg_goals", 0.90),
            "prev_round_avg_goals": 2.5,
            "last_round_avg_goals": 2.5,
        }
        profile_df = pd.concat([profile_df, pd.DataFrame([new_row])], ignore_index=True)
        storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
        if session:
            session.invalidate_league_profile_cache()
        result = {"status": "added", "league_code": resolve_league_code(league_code),
                  "league_name": new_row["league_name"],
                  "total_matches": new_row["total_matches"],
                  "league_avg_goals": new_row["league_avg_goals"]}

    return _with_extra(result)


def _new_profile_row(league_code: int, league_name: str,
                     row: Dict[str, Any]) -> Dict[str, Any]:
    """Baris profil baru untuk liga yang belum terdaftar (default aman)."""
    from services.threshold_service import DEFAULT_EV_OVER, DEFAULT_EV_UNDER
    return {
        "league_code": league_code,
        "league_name": league_name or "Unknown League",
        "league_avg_goals": row.get("league_avg_goals", 2.5),
        "league_over25_pct": row.get("league_over25_pct", 0.5),
        "league_btts_pct": row.get("league_btts_pct", 0.5),
        "league_under35_pct": row.get("league_under35_pct", 0.7),
        "eg_p25": 0.0, "eg_p75": 0.0,
        "btts_p25": 0.0, "btts_p75": 0.0,
        "ht0_p25": 0.0, "ht0_p75": 0.0,
        "ev_over_threshold": DEFAULT_EV_OVER,
        "ev_under_threshold": DEFAULT_EV_UNDER,
        "total_matches": row.get("total_matches", 0),
        "btts_threshold": 0.22,
        "home_win_pct": row.get("home_win_pct", 0.40),
        "away_win_pct": row.get("away_win_pct", 0.30),
        "draw_pct": row.get("draw_pct", 0.30),
        "score_combination_distribution": "{}",
        "home_avg_goals": row.get("home_avg_goals", 1.20),
        "away_avg_goals": row.get("away_avg_goals", 0.90),
        "prev_round_avg_goals": 2.5,
        "last_round_avg_goals": 2.5,
    }


def refresh_all_league_profiles(storage, session=None, progress_callback=None,
                                mapping_file: Path = MAPPING_FILE,
                                sources: Optional[Dict[str, Any]] = None,
                                futbol24_sources: Optional[Dict[str, Any]] = None,
                                goaloo_sources: Optional[Dict[str, Any]] = None,
                                save_every: int = 15) -> Dict[str, Any]:
    """Update SEMUA statistik liga sekaligus (tugas harian Ery 10:00-14:00).

    Mengiterasi gabungan liga di profil + pemetaan makeyourstats. Per liga
    memperbarui ketiganya: statistik utama (API makeyourstats), distribusi
    Correct Score (futbol24), prev/last round avg goal (makeyourstats, fallback goaloo).
    Gagal-aman per liga DAN per sumber: satu kegagalan tidak menghentikan
    liga/sumber lain. Profil dimuat sekali, disimpan berkala (tiap
    `save_every` liga bila ada perubahan) dan di akhir — bukan simpan
    per liga, agar tidak membanjiri storage GitHub dengan ratusan commit.

    Mengembalikan ringkasan + laporan per liga:
    {"status": "done"|"error", "total": int, "main_updated": int,
     "main_unchanged": int, "cs_updated": int, "round_updated": int,
     "failed": [hasil liga bermasalah], "results": [semua hasil]}
    Status per sumber: "updated" | "unchanged" | "no_mapping" |
    "fetch_failed".
    """
    from services.league_extra_stats_fetcher import (
        fetch_correct_score_distribution, fetch_round_avg_goals,
        fetch_round_avg_goals_mys,
        load_futbol24_sources, load_goaloo_sources)
    from services.resource_registry import ResourceRegistry

    if sources is None:
        sources = load_league_sources(mapping_file)
    if futbol24_sources is None:
        futbol24_sources = load_futbol24_sources()
    if goaloo_sources is None:
        goaloo_sources = load_goaloo_sources()

    if not storage.exists(ResourceRegistry.LEAGUE_PROFILE):
        return {"status": "error", "detail": "profil liga tidak ditemukan",
                "total": 0, "results": [], "failed": []}
    profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
    if profile_df is None or "league_code" not in getattr(profile_df, "columns", []):
        return {"status": "error", "detail": "profil liga kosong/rusak",
                "total": 0, "results": [], "failed": []}

    # Satu liga satu entri: alias lama 9000x digabung ke kode kanonis,
    # laporan/dashboard tidak menampilkan alias terpisah. Baris profil
    # lama berkode alias tetap diperbarui lewat mask ekuivalen di bawah
    # dan tidak dibuatkan duplikat kanonis.
    codes = set()
    for c in list(profile_df["league_code"].dropna().tolist()) + \
            list(sources.keys()):
        canonical = _canonical_league_code(c)
        if canonical is not None:
            codes.add(canonical)
    codes = sorted(codes)

    results = []
    dirty = False
    since_save = 0

    def _save():
        nonlocal dirty, since_save
        if dirty:
            storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
            if session:
                session.invalidate_league_profile_cache()
            dirty = False
        since_save = 0

    for done, code in enumerate(codes, start=1):
        entry = sources.get(str(resolve_league_code(code))) or {}
        mask = _league_code_mask(profile_df, code)
        name = league_display_name(
            code,
            str(profile_df[mask].iloc[0].get("league_name")) if mask.any() else None,
            sources)
        res: Dict[str, Any] = {
            "league_code": code, "league_name": name,
            "main": "no_mapping", "correct_score": "no_mapping",
            "round_avg": "no_mapping", "detail": "",
        }
        details = []

        # --- Statistik utama (API makeyourstats) ---
        if entry.get("makeyourstats_url") or entry.get("makeyourstats_id"):
            try:
                stats = fetch_entry_stats(entry)
                row = {k: v for k, v in to_profile_row(stats).items()
                       if v is not None}
                if not row:
                    raise ValueError("tidak ada statistik yang berhasil di-parse")
                if not mask.any():
                    profile_df = pd.concat(
                        [profile_df, pd.DataFrame([_new_profile_row(
                            code, entry.get("league_name")
                            or entry.get("profile_name"), row)])],
                        ignore_index=True)
                    mask = _league_code_mask(profile_df, code)
                    dirty = True
                    res["main"] = "updated"
                    details.append("liga ditambahkan ke profil")
                else:
                    changed = False
                    for idx in profile_df[mask].index:
                        for col, val in row.items():
                            if col in profile_df.columns:
                                old = profile_df.at[idx, col]
                                try:
                                    same = old is not None and abs(float(old) - float(val)) < 1e-9
                                except (TypeError, ValueError):
                                    same = old == val
                                if not same:
                                    profile_df.at[idx, col] = val
                                    changed = True
                    res["main"] = "updated" if changed else "unchanged"
                    dirty = dirty or changed
                res["total_matches"] = row.get("total_matches")
            except Exception as exc:
                res["main"] = "fetch_failed"
                details.append(f"statistik utama gagal: {type(exc).__name__}: {exc}")
        else:
            details.append("belum terpetakan di makeyourstats")

        mask = _league_code_mask(profile_df, code)
        idx = profile_df[mask].index[0] if mask.any() else None

        # --- Correct Score (futbol24) ---
        fentry = futbol24_sources.get(str(resolve_league_code(code)))
        if fentry and idx is not None:
            try:
                dist, total, _fid = fetch_correct_score_distribution(
                    fentry["futbol24_slug"])
                new_val = json.dumps(dist)
                if (profile_df.loc[mask, "score_combination_distribution"]
                        != new_val).any():
                    profile_df.loc[mask, "score_combination_distribution"] = new_val
                    dirty = True
                    res["correct_score"] = "updated"
                else:
                    res["correct_score"] = "unchanged"
                res["cs_total"] = total
            except Exception as exc:
                res["correct_score"] = "fetch_failed"
                details.append(f"Correct Score gagal: {exc}")
        elif fentry:
            res["correct_score"] = "fetch_failed"
            details.append("Correct Score: profil liga tidak ditemukan")

        # --- Prev/last round avg goal (makeyourstats, fallback goaloo) ---
        gentry = goaloo_sources.get(str(resolve_league_code(code)))
        mys_id = entry.get("makeyourstats_id")
        if idx is not None and (mys_id or gentry):
            rres = None
            source = None
            mys_error = None
            if mys_id:
                try:
                    rres = fetch_round_avg_goals_mys(int(mys_id))
                    source = "makeyourstats"
                except Exception as exc:
                    mys_error = exc
            if rres is None and gentry:
                try:
                    rres = fetch_round_avg_goals(
                        int(gentry["goaloo_id"]), str(gentry["season"]),
                        sub_league_name=gentry.get("sub_league_name"))
                    source = "goaloo"
                except Exception as exc:
                    res["round_avg"] = "fetch_failed"
                    details.append(
                        f"round avg goal gagal (makeyourstats: {mys_error}; "
                        f"goaloo: {exc})" if mys_error else
                        f"round avg goal gagal: {exc}")
            if rres is not None:
                last, prev = rres.get("last_round"), rres.get("prev_round")
                if last is None:
                    res["round_avg"] = "fetch_failed"
                    details.append(
                        f"round avg goal: tidak ada round lengkap di {source}")
                else:
                    changed = False
                    for col, val in (("last_round_avg_goals", float(last["avg_goals"])),
                                     ("prev_round_avg_goals",
                                      float(prev["avg_goals"]) if prev else None)):
                        if val is None:
                            continue
                        olds = profile_df.loc[mask, col]
                        try:
                            same = bool((abs(olds.astype(float) - val) < 1e-9).all())
                        except (TypeError, ValueError):
                            same = False
                        if not same:
                            profile_df.loc[mask, col] = val
                            changed = True
                    res["round_avg"] = "updated" if changed else "unchanged"
                    res["round_avg_source"] = source
                    dirty = dirty or changed
                    res["last_round_avg_goals"] = float(last["avg_goals"])
                    res["prev_round_avg_goals"] = (
                        float(prev["avg_goals"]) if prev else None)
                    if source == "goaloo" and mys_error:
                        details.append(
                            f"round avg goal dari goaloo "
                            f"(makeyourstats gagal: {mys_error})")
            elif res["round_avg"] != "fetch_failed":
                if mys_error is not None and "cup" in str(mys_error):
                    details.append("round avg goal: kompetisi cup, dilewati")
                else:
                    res["round_avg"] = "fetch_failed"
                    details.append(
                        f"round avg goal gagal dari makeyourstats: {mys_error}")
        elif mys_id or gentry:
            res["round_avg"] = "fetch_failed"
            details.append("round avg goal: profil liga tidak ditemukan")

        res["detail"] = "; ".join(details)
        results.append(res)
        since_save += 1
        if save_every and since_save >= save_every:
            _save()
        if progress_callback:
            try:
                progress_callback(done, len(codes), name)
            except Exception:
                pass

    _save()
    failed = [r for r in results
              if "fetch_failed" in (r["main"], r["correct_score"], r["round_avg"])
              or "no_mapping" in (r["main"], r["correct_score"], r["round_avg"])]
    return {
        "status": "done",
        "total": len(results),
        "main_updated": sum(r["main"] == "updated" for r in results),
        "main_unchanged": sum(r["main"] == "unchanged" for r in results),
        "cs_updated": sum(r["correct_score"] == "updated" for r in results),
        "round_updated": sum(r["round_avg"] == "updated" for r in results),
        "failed": failed,
        "results": results,
    }
