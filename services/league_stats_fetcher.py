# services/league_stats_fetcher.py
"""Auto-refresh statistik liga dari makeyourstats.com (tanpa browser).

Latar: Ery lelah menginput manual statistik liga ke editor sebelum upload
match. Fitur ini mengambil Overall Stats liga dari makeyourstats saat
upload match, lalu memperbarui profil liga — jadi editor manual tidak lagi
wajib disentuh.

Cara kerja (terverifikasi 2026-12-04):
- URL liga: https://makeyourstats.com/football/league/<negara>/<slug>/<id-numerik>
- Halaman di-render server-side (Nuxt SSR); data ada di __NUXT_DATA__
  (format devalue) — bisa di-parse dengan requests + json, tanpa JavaScript.
  Fallback: regex pada HTML yang di-render.
- Pemetaan kode liga Sofascore -> URL makeyourstats ada di
  league_sources.json (dibangun sekali dari direktori /leagues, 2234 liga).
- Tidak ada API publik (401/404), jadi scraping HTML adalah jalurnya.
  robots.txt tidak melarang halaman liga.

Keamanan/gagal-aman (non-blocking):
- Timeout 30 detik (konsisten P0-5). Kegagalan apa pun (tidak ada pemetaan,
  network error, parse error) mengembalikan status, TIDAK raise — prediksi
  tetap jalan dengan profil tersimpan + peringatan di UI.
"""
import json
import re
import unicodedata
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


def fetch_league_stats(url: str, session: Optional[requests.Session] = None) -> Dict[str, Any]:
    """Fetch + parse Overall Stats satu liga dari URL makeyourstats."""
    s = session or requests.Session()
    s.headers.update(MYS_HEADERS)
    r = s.get(url, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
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

    Mengembalikan dict status: 'refreshed' | 'added' | 'unchanged' |
    'no_league_code' | 'no_mapping' | 'fetch_failed' (+ 'detail' bila ada).
    """
    if league_code is None or (isinstance(league_code, float) and pd.isna(league_code)):
        return {"status": "no_league_code"}
    try:
        league_code = int(league_code)
    except (TypeError, ValueError):
        return {"status": "no_league_code"}

    sources = load_league_sources(mapping_file)
    entry = sources.get(str(league_code))
    if not entry or not entry.get("makeyourstats_url"):
        return {"status": "no_mapping", "league_code": league_code}

    try:
        stats = fetch_league_stats(entry["makeyourstats_url"])
        row = to_profile_row(stats)
    except Exception as exc:  # network / HTTP / parse — jangan blokir prediksi
        return {"status": "fetch_failed", "league_code": league_code,
                "detail": f"{type(exc).__name__}: {exc}"}

    # Hanya kolom yang berhasil di-fetch yang di-update.
    row = {k: v for k, v in row.items() if v is not None}
    if not row:
        return {"status": "fetch_failed", "league_code": league_code,
                "detail": "tidak ada statistik yang berhasil di-parse"}

    from services.resource_registry import ResourceRegistry
    from services.threshold_service import DEFAULT_EV_OVER, DEFAULT_EV_UNDER

    if not storage.exists(ResourceRegistry.LEAGUE_PROFILE):
        return {"status": "fetch_failed", "league_code": league_code,
                "detail": "profil liga tidak ditemukan di storage"}
    profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
    if profile_df is None or profile_df.empty or "league_code" not in profile_df.columns:
        return {"status": "fetch_failed", "league_code": league_code,
                "detail": "profil liga kosong/rusak"}

    mask = profile_df["league_code"] == league_code
    if mask.any():
        idx = profile_df[mask].index[0]
        changed = False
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
            result = {"status": "unchanged", "league_code": league_code,
                      "league_name": entry.get("league_name"),
                      "total_matches": row.get("total_matches")}
        else:
            storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
            if session:
                session.invalidate_league_profile_cache()
            result = {"status": "refreshed", "league_code": league_code,
                      "league_name": entry.get("league_name"),
                      "total_matches": row.get("total_matches"),
                      "league_avg_goals": row.get("league_avg_goals")}
    else:
        # Liga baru — tambah baris dengan statistik hasil fetch + default.
        new_row = {
            "league_code": league_code,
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
        result = {"status": "added", "league_code": league_code,
                  "league_name": new_row["league_name"],
                  "total_matches": new_row["total_matches"],
                  "league_avg_goals": new_row["league_avg_goals"]}

    # Statistik tambahan (Correct Score futbol24 + round avg goal goaloo).
    # Gagal-aman: bila sumber ini gagal, profil utama tetap tersimpan dan
    # prediksi jalan dengan kolom lama + peringatan di UI.
    from services.league_extra_stats_fetcher import refresh_league_extra_stats
    result["extra_stats"] = refresh_league_extra_stats(storage, league_code, session)
    return result
