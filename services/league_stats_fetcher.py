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
import inspect
import json
import re
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests

from config import BASE_DIR

# P0-5: semua request HTTP memakai timeout.
REQUEST_TIMEOUT = 30
# Jalur massal memakai timeout lebih pendek dan deadline total agar satu
# sumber lambat tidak menghabiskan jendela harian. Refresh satu liga lama
# tetap memakai REQUEST_TIMEOUT kecuali pemanggil menentukan lain.
BULK_REQUEST_TIMEOUT = 10
DEFAULT_BULK_DEADLINE_SECONDS = 45 * 60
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

# Provenance refresh per liga. Kolom ini aditif: konsumen model lama hanya
# membaca kolom statistik yang sudah dikenal, sedangkan laporan/audit bisa
# membuktikan kapan tiap komponen terakhir berhasil di-fetch. Timestamp
# komponen TIDAK diisi untuk no_mapping/fetch_failed.
LEAGUE_PROVENANCE_COLUMNS = [
    "league_stats_updated_at",
    "league_stats_main_status",
    "league_stats_main_updated_at",
    "league_stats_cs_status",
    "league_stats_cs_updated_at",
    "league_stats_round_status",
    "league_stats_round_updated_at",
    "league_stats_round_source",
]
_PROVENANCE_COMPONENT_COLUMNS = {
    "main": ("league_stats_main_status", "league_stats_main_updated_at"),
    "correct_score": ("league_stats_cs_status", "league_stats_cs_updated_at"),
    "cs": ("league_stats_cs_status", "league_stats_cs_updated_at"),
    "round_avg": ("league_stats_round_status",
                  "league_stats_round_updated_at"),
    "round": ("league_stats_round_status", "league_stats_round_updated_at"),
}
_PROVENANCE_SUCCESS_STATUSES = {"updated", "unchanged", "refreshed", "added"}

# Sumber round avg yang sah untuk label UI + provenance tersimpan.
# UI TIDAK boleh mengarang "goaloo": sumber sebenarnya dibawa
# round_avg_source (refresh) / league_stats_round_source (profil).
ROUND_SOURCE_LABELS = {
    "goaloo": "goaloo",
    "makeyourstats": "makeyourstats",
    "makeyourstats-mingguan": "makeyourstats-mingguan",
    "manual": "manual",
}


def round_source_label(source) -> str:
    """Label sumber round avg apa adanya; kosong = tidak tercatat."""
    key = str(source or "").strip()
    if key.lower() in ("nan", "none", "nat"):
        key = ""
    return ROUND_SOURCE_LABELS.get(key, key or "sumber tidak tercatat")


def _utc_now_iso() -> str:
    """Timestamp UTC ISO-8601 eksplisit, mis. 2026-12-15T09:00:00Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z")


def ensure_league_provenance_columns(profile_df) -> bool:
    """Tambahkan kolom provenance kosong ke profil lama. True bila berubah."""
    if profile_df is None or not hasattr(profile_df, "columns"):
        return False
    changed = False
    for col in LEAGUE_PROVENANCE_COLUMNS:
        if col not in profile_df.columns:
            profile_df[col] = ""
            changed = True
    return changed


def _provenance_value_is_empty(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) \
        or str(value).strip().lower() in ("", "nan", "none", "nat")


def stamp_league_provenance(profile_df, mask, component: str, status: str,
                            timestamp: Optional[str] = None,
                            source: Optional[str] = None) -> bool:
    """Catat status komponen pada semua baris alias/kanonis yang ekuivalen.

    Timestamp komponen dan overall hanya diperbarui bila fetch sukses
    (updated/unchanged). Kegagalan mengubah status terakhir, tetapi tidak
    mengarang kesegaran: timestamp sukses sebelumnya dipertahankan.
    Mengembalikan True bila DataFrame berubah.
    """
    if profile_df is None or mask is None:
        return False
    try:
        if not bool(mask.any()):
            return False
    except Exception:
        return False
    changed = ensure_league_provenance_columns(profile_df)
    status_col, updated_col = _PROVENANCE_COMPONENT_COLUMNS[component]
    status = str(status or "")
    old_status = profile_df.loc[mask, status_col]
    if not bool((old_status.astype(str) == status).all()):
        profile_df.loc[mask, status_col] = status
        changed = True
    if status in _PROVENANCE_SUCCESS_STATUSES:
        stamp = timestamp or _utc_now_iso()
        for col in (updated_col, "league_stats_updated_at"):
            old = profile_df.loc[mask, col]
            if not bool((old.astype(str) == stamp).all()):
                profile_df.loc[mask, col] = stamp
                changed = True
        if component in ("round_avg", "round") and source:
            old_source = profile_df.loc[mask, "league_stats_round_source"]
            if not bool((old_source.astype(str) == str(source)).all()):
                profile_df.loc[mask, "league_stats_round_source"] = str(source)
                changed = True
    return changed


def stamp_league_profile_component(storage, league_code, component: str,
                                   status: str, session=None,
                                   source: Optional[str] = None) -> bool:
    """Simpan status provenance satu komponen ke profil bila berubah.

    Dipakai jalur refresh satu liga untuk no_mapping/fetch_failed. Gagal
    aman pada storage lama/fake: kegagalan mencatat provenance tidak boleh
    memblokir prediksi. Timestamp hanya diisi stamp_league_provenance
    untuk status sukses.
    """
    try:
        from services.resource_registry import ResourceRegistry
        exists = getattr(storage, "exists", None)
        if callable(exists) and not exists(ResourceRegistry.LEAGUE_PROFILE):
            return False
        profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        if profile_df is None or "league_code" not in getattr(
                profile_df, "columns", []):
            return False
        mask = _league_code_mask(profile_df, league_code)
        changed = stamp_league_provenance(
            profile_df, mask, component, status, source=source)
        if changed:
            storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
            if session:
                session.invalidate_league_profile_cache()
        return changed
    except Exception:
        return False


def _call_with_supported_kwargs(func, *args, **kwargs):
    """Panggil func dengan kwargs yang didukung tandatangannya.

    Ini menjaga monkeypatch/pemanggil lama berbentuk ``fetch(url)`` tetap
    bekerja ketika jalur baru menawarkan timeout opsional, tanpa menelan
    TypeError yang berasal dari isi fungsi produksi.
    """
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func(*args, **kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return func(*args, **kwargs)
    supported = {k: v for k, v in kwargs.items() if k in params}
    return func(*args, **supported)


def _json_safe(value):
    """Ubah hasil laporan menjadi struktur yang aman disimpan sebagai JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    return value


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
                           session: Optional[requests.Session] = None,
                           timeout: Optional[float] = None) -> Dict[str, Any]:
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
              headers=headers,
              timeout=REQUEST_TIMEOUT if timeout is None else timeout)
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


def fetch_league_stats(url: str, session: Optional[requests.Session] = None,
                       timeout: Optional[float] = None,
                       allow_scrape_fallback: bool = True) -> Dict[str, Any]:
    """Fetch + parse Overall Stats satu liga dari URL makeyourstats.

    Jalur utama API (id numerik diambil dari ujung URL); scrape halaman
    liga hanya fallback karena kini membalas 403. Jalur massal mematikan
    fallback itu agar kegagalan API tidak menambah request sia-sia.
    Refresh satu liga lama tetap memakai fallback secara default."""
    s = session or requests.Session()
    m = re.search(r"/(\d+)/?$", url or "")
    api_error = None
    if m:
        try:
            return _call_with_supported_kwargs(
                fetch_league_stats_api, int(m.group(1)), session=s,
                timeout=timeout)
        except Exception as exc:
            api_error = exc  # lanjut ke fallback scrape bila diizinkan
    if not allow_scrape_fallback:
        if api_error is not None:
            raise RuntimeError(
                f"API makeyourstats gagal ({api_error}); "
                "fallback scrape dilewati pada jalur massal") from api_error
        raise ValueError(
            "URL makeyourstats tanpa id numerik; fallback scrape dilewati "
            "pada jalur massal")
    s.headers.update(MYS_HEADERS)
    try:
        r = s.get(url, timeout=REQUEST_TIMEOUT if timeout is None else timeout)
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


def fetch_entry_stats(entry, session=None, timeout: Optional[float] = None,
                      allow_scrape_fallback: bool = True) -> Dict[str, Any]:
    """Statistik liga dari entri pemetaan: URL lama atau id saja.

    Entri kode kanonis baru (audit Sofascore 2026-12-15) hanya membawa
    makeyourstats_id terverifikasi dari registry, tanpa URL karangan;
    API makeyourstats memang hanya butuh id numerik itu.
    """
    if entry.get("makeyourstats_url"):
        kwargs = {"timeout": timeout,
                  "allow_scrape_fallback": allow_scrape_fallback}
        if session is not None:
            kwargs["session"] = session
        return _call_with_supported_kwargs(
            fetch_league_stats, entry["makeyourstats_url"], **kwargs)
    kwargs = {"timeout": timeout}
    if session is not None:
        kwargs["session"] = session
    return _call_with_supported_kwargs(
        fetch_league_stats_api, int(entry["makeyourstats_id"]), **kwargs)


def refresh_league_profile(storage, league_code, session=None,
                           mapping_file: Path = MAPPING_FILE,
                           request_timeout: Optional[float] = None,
                           allow_scrape_fallback: bool = True) -> Dict[str, Any]:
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
        result["extra_stats"] = _call_with_supported_kwargs(
            refresh_league_extra_stats, storage, league_code, session,
            request_timeout=request_timeout)
        return result

    sources = load_league_sources(mapping_file)
    entry = sources.get(str(resolve_league_code(league_code)))
    if not entry or not (entry.get("makeyourstats_url")
                         or entry.get("makeyourstats_id")):
        stamp_league_profile_component(
            storage, league_code, "main", "no_mapping", session=session)
        return _with_extra({"status": "no_mapping", "league_code": league_code})

    try:
        stats = fetch_entry_stats(
            entry, timeout=request_timeout,
            allow_scrape_fallback=allow_scrape_fallback)
        row = to_profile_row(stats)
    except Exception as exc:  # network / HTTP / parse — jangan blokir prediksi
        stamp_league_profile_component(
            storage, league_code, "main", "fetch_failed", session=session)
        return _with_extra({"status": "fetch_failed", "league_code": league_code,
                            "detail": f"{type(exc).__name__}: {exc}"})

    # Hanya kolom yang berhasil di-fetch yang di-update.
    row = {k: v for k, v in row.items() if v is not None}
    if not row:
        stamp_league_profile_component(
            storage, league_code, "main", "fetch_failed", session=session)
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
    ensure_league_provenance_columns(profile_df)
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
        provenance_changed = stamp_league_provenance(
            profile_df, mask, "main", "updated" if changed else "unchanged")
        if changed or provenance_changed:
            storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
            if session:
                session.invalidate_league_profile_cache()
        if not changed:
            result = {"status": "unchanged", "league_code": resolve_league_code(league_code),
                      "league_name": entry.get("league_name"),
                      "total_matches": row.get("total_matches")}
        else:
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
            **{col: "" for col in LEAGUE_PROVENANCE_COLUMNS},
        }
        profile_df = pd.concat([profile_df, pd.DataFrame([new_row])], ignore_index=True)
        stamp_league_provenance(
            profile_df, _league_code_mask(profile_df, league_code),
            "main", "updated")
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
        **{col: "" for col in LEAGUE_PROVENANCE_COLUMNS},
    }




def _league_refresh_checkpoint_resource():
    """Resource checkpoint bila registry baru tersedia; None pada modul lama."""
    try:
        from services.resource_registry import ResourceRegistry
        return getattr(ResourceRegistry, "LEAGUE_REFRESH_CHECKPOINT", None)
    except Exception:
        return None


def _load_league_refresh_checkpoint(storage) -> Dict[str, Any]:
    """Baca checkpoint secara defensif untuk storage lama/fake storage."""
    resource = _league_refresh_checkpoint_resource()
    load_json = getattr(storage, "load_json", None)
    if resource is None or not callable(load_json):
        return {}
    exists = getattr(storage, "exists", None)
    try:
        if callable(exists) and not exists(resource):
            return {}
        data = load_json(resource)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _save_league_refresh_checkpoint(storage, payload: Dict[str, Any]):
    """Simpan checkpoint; kembalikan (tersimpan, pesan_error_atau_None).

    Storage lama tanpa resource/method JSON bukan kegagalan fatal: fungsi
    mengembalikan (False, None) agar refresh tetap berjalan seperti dulu.
    """
    resource = _league_refresh_checkpoint_resource()
    save_json = getattr(storage, "save_json", None)
    if resource is None or not callable(save_json):
        return False, None
    try:
        save_json(resource, _json_safe(payload))
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _failed_refresh_results(results):
    return [r for r in results
            if "fetch_failed" in (r.get("main"), r.get("correct_score"),
                                  r.get("round_avg"))
            or "no_mapping" in (r.get("main"), r.get("correct_score"),
                                r.get("round_avg"))]


def _refresh_summary(results, total: int, remaining_codes) -> Dict[str, Any]:
    return {
        "total": int(total),
        "processed": len(results),
        "remaining": len(remaining_codes),
        "main_updated": sum(r.get("main") == "updated" for r in results),
        "main_unchanged": sum(r.get("main") == "unchanged" for r in results),
        "cs_updated": sum(r.get("correct_score") == "updated" for r in results),
        "cs_unchanged": sum(
            r.get("correct_score") == "unchanged" for r in results),
        "round_updated": sum(r.get("round_avg") == "updated" for r in results),
        "round_unchanged": sum(
            r.get("round_avg") == "unchanged" for r in results),
        "failed_count": len(_failed_refresh_results(results)),
    }


def refresh_all_league_profiles(storage, session=None, progress_callback=None,
                                mapping_file: Path = MAPPING_FILE,
                                sources: Optional[Dict[str, Any]] = None,
                                futbol24_sources: Optional[Dict[str, Any]] = None,
                                goaloo_sources: Optional[Dict[str, Any]] = None,
                                save_every: int = 15,
                                deadline_seconds: Optional[float] = (
                                    DEFAULT_BULK_DEADLINE_SECONDS),
                                request_timeout: Optional[float] = (
                                    BULK_REQUEST_TIMEOUT)) -> Dict[str, Any]:
    """Update SEMUA statistik liga sekaligus (tugas harian Ery 10:00-14:00).

    Mengiterasi gabungan liga di profil + pemetaan makeyourstats. Per liga
    memperbarui ketiganya: statistik utama (API makeyourstats), distribusi
    Correct Score (futbol24), prev/last round avg goal (makeyourstats,
    fallback goaloo). Gagal-aman per liga DAN per sumber.

    Keandalan jalur massal:
    - deadline total default 45 menit; berhenti rapi sebagai ``partial``
      dengan ``remaining_codes`` eksplisit, bukan menggantung berjam-jam;
    - checkpoint JSON persisten disimpan sebelum mulai, tiap batch
      ``save_every`` liga (default 15, selaras simpan profil agar storage
      GitHub tidak dibanjiri commit), saat deadline, dan saat selesai;
    - checkpoint ``partial``/``running`` lama dilanjutkan dari sisa liga
      saja pada run berikutnya;
    - timeout request default 10 detik dan fallback scrape makeyourstats
      dilewati (API saja), karena scrape sudah diketahui membalas 403;
    - provenance status/waktu per komponen dicatat di profil, timestamp
      hanya untuk fetch sukses.

    Status per sumber: "updated" | "unchanged" | "no_mapping" |
    "fetch_failed". Status run: "done" | "partial" | "error".
    """
    from services.league_extra_stats_fetcher import (
        fetch_correct_score_distribution, fetch_round_avg_goals,
        fetch_round_avg_goals_mys,
        load_futbol24_sources, load_goaloo_sources)
    try:
        from services.league_extra_stats_fetcher import (
            WEEKLY_ROUND_FALLBACK_CODES,
            fetch_round_avg_goals_mys_weekly)
    except Exception:  # modul lama tertahan cache: tanpa fallback mingguan
        WEEKLY_ROUND_FALLBACK_CODES = set()
        fetch_round_avg_goals_mys_weekly = None
    from services.resource_registry import ResourceRegistry

    run_id = str(uuid.uuid4())
    started_at = _utc_now_iso()
    started_monotonic = time.monotonic()

    def _deadline_exceeded() -> bool:
        return (deadline_seconds is not None
                and time.monotonic() - started_monotonic
                >= float(deadline_seconds))

    def _error_report(detail: str) -> Dict[str, Any]:
        finished_at = _utc_now_iso()
        payload = {
            "run_id": run_id, "started_at": started_at,
            "updated_at": finished_at, "finished_at": finished_at,
            "status": "error", "total": 0, "processed_codes": [],
            "remaining_codes": [], "results": [],
            "summary": _refresh_summary([], 0, []),
            "resumed": False, "detail": detail,
            "deadline_seconds": deadline_seconds,
            "request_timeout": request_timeout,
        }
        saved, checkpoint_error = _save_league_refresh_checkpoint(
            storage, payload)
        return {
            **payload, "processed": 0, "remaining": 0,
            "main_updated": 0, "main_unchanged": 0, "cs_updated": 0,
            "round_updated": 0, "failed": [],
            "checkpoint_saved": saved, "checkpoint_error": checkpoint_error,
        }

    if sources is None:
        sources = load_league_sources(mapping_file)
    if futbol24_sources is None:
        futbol24_sources = load_futbol24_sources()
    if goaloo_sources is None:
        goaloo_sources = load_goaloo_sources()

    try:
        profile_exists = storage.exists(ResourceRegistry.LEAGUE_PROFILE)
    except Exception:
        profile_exists = False
    if not profile_exists:
        return _error_report("profil liga tidak ditemukan")
    profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
    if profile_df is None or "league_code" not in getattr(
            profile_df, "columns", []):
        return _error_report("profil liga kosong/rusak")

    dirty = ensure_league_provenance_columns(profile_df)

    # Satu liga satu entri: alias lama digabung ke kode kanonis. Baris
    # profil lama berkode alias tetap diperbarui lewat mask ekuivalen dan
    # tidak dibuatkan duplikat kanonis.
    all_codes_set = set()
    for c in list(profile_df["league_code"].dropna().tolist()) + \
            list(sources.keys()):
        canonical = _canonical_league_code(c)
        if canonical is not None:
            all_codes_set.add(canonical)
    all_codes = sorted(all_codes_set)

    previous = _load_league_refresh_checkpoint(storage)
    previous_remaining = []
    if previous.get("status") in ("partial", "running"):
        seen = set()
        for c in previous.get("remaining_codes") or []:
            canonical = _canonical_league_code(c)
            if (canonical is not None and canonical in all_codes_set
                    and canonical not in seen):
                previous_remaining.append(canonical)
                seen.add(canonical)

    resumed = bool(previous_remaining)
    target_codes = list(previous_remaining if resumed else all_codes)
    remaining_codes = list(target_codes)

    results_by_code: Dict[int, Dict[str, Any]] = {}
    if resumed:
        target_set = set(target_codes)
        for old in previous.get("results") or []:
            if not isinstance(old, dict):
                continue
            canonical = _canonical_league_code(old.get("league_code"))
            if (canonical is None or canonical not in all_codes_set
                    or canonical in target_set
                    or canonical in results_by_code):
                continue
            result = dict(old)
            result["league_code"] = canonical
            result.setdefault("league_name", f"liga {canonical}")
            result.setdefault("main", "no_mapping")
            result.setdefault("correct_score", "no_mapping")
            result.setdefault("round_avg", "no_mapping")
            result.setdefault("detail", "")
            results_by_code[canonical] = result

    if resumed:
        try:
            previous_total = int(previous.get("total") or 0)
        except (TypeError, ValueError):
            previous_total = 0
        total = max(previous_total,
                    len(results_by_code) + len(target_codes))
    else:
        total = len(all_codes)

    checkpoint_saved = False
    checkpoint_error = None
    since_save = 0

    def _results_list():
        return list(results_by_code.values())

    def _checkpoint_payload(status: str, detail: str = "") -> Dict[str, Any]:
        results = _results_list()
        updated_at = _utc_now_iso()
        payload = {
            "run_id": run_id,
            "started_at": started_at,
            "updated_at": updated_at,
            "status": status,
            "total": total,
            "processed_codes": [r["league_code"] for r in results],
            "remaining_codes": list(remaining_codes),
            "results": results,
            "summary": _refresh_summary(results, total, remaining_codes),
            "resumed": resumed,
            "resumed_from_run_id": previous.get("run_id") if resumed else None,
            "resumed_remaining": len(target_codes) if resumed else 0,
            "deadline_seconds": deadline_seconds,
            "request_timeout": request_timeout,
            "detail": detail,
        }
        if status in ("done", "partial", "error"):
            payload["finished_at"] = updated_at
        return payload

    def _save_checkpoint(status: str, detail: str = "") -> Dict[str, Any]:
        nonlocal checkpoint_saved, checkpoint_error
        payload = _checkpoint_payload(status, detail)
        saved, error = _save_league_refresh_checkpoint(storage, payload)
        checkpoint_saved = saved
        checkpoint_error = error
        return payload

    def _save_profile():
        nonlocal dirty
        if dirty:
            storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
            if session:
                session.invalidate_league_profile_cache()
            dirty = False

    def _save_batch(status: str, detail: str = "") -> Dict[str, Any]:
        nonlocal since_save
        # Profil dulu, baru checkpoint: checkpoint tidak boleh menyatakan
        # liga selesai bila perubahan profilnya belum persisten.
        _save_profile()
        payload = _save_checkpoint(status, detail)
        since_save = 0
        return payload

    def _report(status: str, payload: Dict[str, Any],
                detail: str = "") -> Dict[str, Any]:
        results = _results_list()
        summary = _refresh_summary(results, total, remaining_codes)
        return {
            "status": status,
            "run_id": run_id,
            "started_at": started_at,
            "updated_at": payload.get("updated_at"),
            "finished_at": payload.get("finished_at"),
            "total": total,
            "processed": len(results),
            "remaining": len(remaining_codes),
            "processed_codes": [r["league_code"] for r in results],
            "remaining_codes": list(remaining_codes),
            "resumed": resumed,
            "resumed_from_run_id": previous.get("run_id") if resumed else None,
            "resumed_remaining": len(target_codes) if resumed else 0,
            "deadline_seconds": deadline_seconds,
            "request_timeout": request_timeout,
            "main_updated": summary["main_updated"],
            "main_unchanged": summary["main_unchanged"],
            "cs_updated": summary["cs_updated"],
            "cs_unchanged": summary["cs_unchanged"],
            "round_updated": summary["round_updated"],
            "round_unchanged": summary["round_unchanged"],
            "summary": summary,
            "failed": _failed_refresh_results(results),
            "results": results,
            "detail": detail,
            "checkpoint_saved": checkpoint_saved,
            "checkpoint_error": checkpoint_error,
        }

    # Checkpoint awal: bila sesi reset sebelum batch pertama, sisa liga
    # tetap tercatat dan bisa di-resume.
    try:
        _save_batch("running")
    except Exception as exc:
        detail = f"gagal menyimpan profil/checkpoint awal: {exc}"
        return _report("error", _checkpoint_payload("error", detail), detail)

    status = "done"
    detail = ""
    while remaining_codes:
        if _deadline_exceeded():
            status = "partial"
            detail = "deadline update massal tercapai"
            break

        code = remaining_codes[0]
        completed_current = False
        try:
            entry = sources.get(str(resolve_league_code(code))) or {}
            mask = _league_code_mask(profile_df, code)
            name = league_display_name(
                code,
                str(profile_df[mask].iloc[0].get("league_name"))
                if mask.any() else None,
                sources)
            res: Dict[str, Any] = {
                "league_code": code, "league_name": name,
                "main": "no_mapping", "correct_score": "no_mapping",
                "round_avg": "no_mapping", "detail": "",
            }
            details = []

            # --- Statistik utama (API makeyourstats, tanpa scrape) ---
            if entry.get("makeyourstats_url") or entry.get("makeyourstats_id"):
                try:
                    stats = fetch_entry_stats(
                        entry, timeout=request_timeout,
                        allow_scrape_fallback=False)
                    row = {k: v for k, v in to_profile_row(stats).items()
                           if v is not None}
                    if not row:
                        raise ValueError(
                            "tidak ada statistik yang berhasil di-parse")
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
                                        same = old is not None and abs(
                                            float(old) - float(val)) < 1e-9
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
                    details.append(
                        f"statistik utama gagal: {type(exc).__name__}: {exc}")
            else:
                details.append("belum terpetakan di makeyourstats")

            mask = _league_code_mask(profile_df, code)
            dirty = stamp_league_provenance(
                profile_df, mask, "main", res["main"]) or dirty
            idx = profile_df[mask].index[0] if mask.any() else None

            # Deadline sebelum sumber mahal berikutnya: liga ini tetap di
            # remaining agar resume mengerjakan ulang secara utuh.
            fentry = futbol24_sources.get(str(resolve_league_code(code)))
            if fentry and idx is not None and _deadline_exceeded():
                status = "partial"
                detail = "deadline update massal tercapai"
                break

            # --- Correct Score (futbol24) ---
            if fentry and idx is not None:
                try:
                    dist, total_cs, _fid = _call_with_supported_kwargs(
                        fetch_correct_score_distribution,
                        fentry["futbol24_slug"], timeout=request_timeout)
                    new_val = json.dumps(dist)
                    if (profile_df.loc[mask, "score_combination_distribution"]
                            != new_val).any():
                        profile_df.loc[
                            mask, "score_combination_distribution"] = new_val
                        dirty = True
                        res["correct_score"] = "updated"
                    else:
                        res["correct_score"] = "unchanged"
                    res["cs_total"] = total_cs
                except Exception as exc:
                    res["correct_score"] = "fetch_failed"
                    details.append(f"Correct Score gagal: {exc}")
            elif fentry:
                res["correct_score"] = "fetch_failed"
                details.append("Correct Score: profil liga tidak ditemukan")

            mask = _league_code_mask(profile_df, code)
            dirty = stamp_league_provenance(
                profile_df, mask, "correct_score",
                res["correct_score"]) or dirty
            idx = profile_df[mask].index[0] if mask.any() else None

            gentry = goaloo_sources.get(str(resolve_league_code(code)))
            mys_id = entry.get("makeyourstats_id")
            if idx is not None and (mys_id or gentry) \
                    and _deadline_exceeded():
                status = "partial"
                detail = "deadline update massal tercapai"
                break

            # --- Prev/last round avg (makeyourstats, fallback goaloo) ---
            if idx is not None and (mys_id or gentry):
                rres = None
                source = None
                mys_error = None
                goaloo_error = None
                if mys_id:
                    try:
                        rres = _call_with_supported_kwargs(
                            fetch_round_avg_goals_mys, int(mys_id),
                            timeout=request_timeout)
                        source = "makeyourstats"
                    except Exception as exc:
                        mys_error = exc
                if rres is None and gentry:
                    try:
                        rres = _call_with_supported_kwargs(
                            fetch_round_avg_goals, int(gentry["goaloo_id"]),
                            str(gentry["season"]),
                            sub_league_name=gentry.get("sub_league_name"),
                            timeout=request_timeout)
                        source = "goaloo"
                    except Exception as exc:
                        goaloo_error = exc
                if rres is None and mys_id and \
                        str(resolve_league_code(code)) in \
                        WEEKLY_ROUND_FALLBACK_CODES and \
                        fetch_round_avg_goals_mys_weekly is not None:
                    # Fallback mingguan khusus empat liga (Ery 2026-12-23),
                    # sama seperti refresh satu liga; jalur massal sebelumnya
                    # melewatkannya sehingga empat liga tetap gagal di sini.
                    try:
                        rres = _call_with_supported_kwargs(
                            fetch_round_avg_goals_mys_weekly, int(mys_id),
                            timeout=request_timeout)
                        source = "makeyourstats-mingguan"
                    except Exception as exc:
                        res["round_avg"] = "fetch_failed"
                        details.append(
                            f"round avg goal gagal (makeyourstats: "
                            f"{mys_error}; goaloo: {goaloo_error}; "
                            f"mingguan: {exc})")
                if rres is None and goaloo_error is not None \
                        and res["round_avg"] != "fetch_failed":
                    res["round_avg"] = "fetch_failed"
                    details.append(
                        f"round avg goal gagal (makeyourstats: "
                        f"{mys_error}; goaloo: {goaloo_error})"
                        if mys_error else
                        f"round avg goal gagal: {goaloo_error}")
                if rres is not None:
                    last = rres.get("last_round")
                    prev = rres.get("prev_round")
                    if last is None:
                        res["round_avg"] = "fetch_failed"
                        details.append(
                            f"round avg goal: tidak ada round lengkap di "
                            f"{source}")
                    else:
                        changed = False
                        for col, val in (
                                ("last_round_avg_goals",
                                 float(last["avg_goals"])),
                                ("prev_round_avg_goals",
                                 float(prev["avg_goals"]) if prev else None)):
                            if val is None:
                                continue
                            olds = profile_df.loc[mask, col]
                            try:
                                same = bool(
                                    (abs(olds.astype(float) - val) < 1e-9).all())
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
                        if source == "makeyourstats-mingguan":
                            details.append(
                                "round avg goal dari makeyourstats-mingguan "
                                "[fallback mingguan; round resmi gagal: "
                                f"{mys_error}; goaloo: {goaloo_error}]")
                elif res["round_avg"] != "fetch_failed":
                    if mys_error is not None and "cup" in str(mys_error):
                        details.append(
                            "round avg goal: kompetisi cup, dilewati")
                    else:
                        res["round_avg"] = "fetch_failed"
                        details.append(
                            f"round avg goal gagal dari makeyourstats: "
                            f"{mys_error}")
            elif mys_id or gentry:
                res["round_avg"] = "fetch_failed"
                details.append("round avg goal: profil liga tidak ditemukan")

            mask = _league_code_mask(profile_df, code)
            dirty = stamp_league_provenance(
                profile_df, mask, "round_avg", res["round_avg"],
                source=res.get("round_avg_source")) or dirty

            res["detail"] = "; ".join(details)
            results_by_code[code] = res
            remaining_codes.pop(0)
            completed_current = True
            since_save += 1
            if progress_callback:
                try:
                    progress_callback(len(results_by_code), total, name)
                except Exception:
                    pass
            if save_every and since_save >= save_every:
                _save_batch("running")
        except Exception as exc:
            # Kegagalan tak terduga di luar fetch per sumber. Liga yang
            # belum persisten dikembalikan ke remaining agar tidak hilang.
            if completed_current and code not in remaining_codes:
                results_by_code.pop(code, None)
                remaining_codes.insert(0, code)
            status = "error"
            detail = f"{type(exc).__name__}: {exc}"
            try:
                payload = _save_batch("error", detail)
            except Exception:
                # Profil gagal disimpan: jangan timpa checkpoint lama yang
                # masih menunjuk sisa yang benar.
                payload = _checkpoint_payload("error", detail)
                checkpoint_saved = False
                checkpoint_error = detail
            return _report(status, payload, detail)

    if remaining_codes and status == "done":
        status = "partial"
        detail = detail or "update massal belum selesai"
    try:
        payload = _save_batch(status, detail)
    except Exception as exc:
        detail = f"gagal menyimpan profil akhir: {exc}"
        payload = _checkpoint_payload("error", detail)
        checkpoint_saved = False
        checkpoint_error = detail
        return _report("error", payload, detail)
    return _report(status, payload, detail)
