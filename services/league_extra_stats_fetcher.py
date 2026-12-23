"""Pengambilan otomatis statistik tambahan liga saat upload match.

Dua sumber, keduanya bisa diakses TANPA browser (HTTP biasa):

1. futbol24 (Correct Score) — API publik yang dipakai frontend-nya sendiri:
   - GET https://api.futbol24.com/api/stats/league/meta?slug=<slug>
     -> {"id": ..., "expire": ..., "sign": ...}
   - GET https://api.futbol24.com/api/stats/league/correct_scores
     ?expire=...&id=...&sign=...   (parameter HARUS urutan alfabetis,
     kalau tidak server menolak 422 "Wrong param order")
     -> [{"score": "1-0", "value": 54}, ...]
   Skor sudah ternormalisasi "besar:kecil" (mis. "1-0" mencakup 1-0 kandang
   DAN 0-1 tandang) — persis format score_combination_distribution aplikasi.
   Skor dengan salah satu sisi >= 5 digabung ke "Other".
   Pemetaan kode Sofascore -> slug ada di futbol24_sources.json.

2. makeyourstats (last/prev round avg goal, sumber utama sejak
   2026-12-10) — endpoint yang sama dengan statistik utama:
   GET https://api.makeyourstats.com/api/v2/leagues/<id> (header
   accesstoken UUID acak + referer makeyourstats). fixtures[] punya
   round_id (ID opak; urutan round dari tanggal median fixture, bukan
   ID), state (FT/NS/AWARDED), scores.localteam_score/visitorteam_score.
   Fixture playoff round_id-nya null sehingga otomatis terlewat.
   Pemetaan kode -> makeyourstats_id ada di league_sources.json.

3. goaloo (last/prev round avg goal, fallback bila makeyourstats
   gagal/belum terpetakan) — file JSON statis per liga:
   - https://football.goaloo.com/jsData/matchResult/json/<musim>/s<id>_en.json
   - ID liga + musim ada di football.goaloo.com/jsData/infoHeaderEn.js
   - Isi: ScheduleList = {sub_<id>: {R_<n>: [[match_id, liga, -1,
     datetime, home_id, away_id, 'FT-score', 'HT-score', ...]]}}
   "Last round" = round bernomor tertinggi yang SEMUA match-nya punya skor
   FT (round yang masih berjalan dilewati); "prev round" = round lengkap
   sebelumnya di sub-liga yang sama. Sub-liga aktif = yang match
   terakhirnya paling baru, kecuali pemetaan menentukan sub_league_name
   (mis. Ettan South -> "South", karena file goaloo Division 1 berisi
   grup North dan South).
   Pemetaan kode Sofascore -> (goaloo_id, musim) ada di goaloo_sources.json.

4. Fallback mingguan khusus MLS 242, South Africa 358, Australia
   Capital Territory 1260, Australian Championship 29010 (Ery
   2026-12-23): bila round resmi makeyourstats dan goaloo gagal,
   last/prev dihitung dari semua fixture selesai makeyourstats per
   pekan kalender Senin-Minggu (UTC), pekan berjalan dan pekan
   <4 match dilewati. Provenance/status menyebut
   "makeyourstats-mingguan". Liga lain tidak berubah.

Semua fungsi di sini TIDAK PERNAH melempar exception ke pemanggil
(gagal-aman: bila satu sumber gagal, kolom itu dibiarkan dari profil
tersimpan dan status mencatat kegagalannya).
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

import requests
import uuid

# Direktori root repo (folder yang berisi app.py).
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FUTBOL24_API = "https://api.futbol24.com/api"
GOALOO_BASE = "https://football.goaloo.com"
MYS_API_BASE = "https://api.makeyourstats.com/api/v2"
MYS_BASE = "https://makeyourstats.com"

REQUEST_TIMEOUT = 30

# Fallback round avg mingguan (keputusan Ery 2026-12-23): hanya untuk
# empat liga ini, yang round resminya tidak terbaca (round_id
# makeyourstats kosong/tidak lengkap dan goaloo 403/belum terpetakan).
# Australia Capital Territory 1260 dan Australian Championship 29010
# berlabel cup di makeyourstats; Ery eksplisit meminta keduanya dicoba
# dengan rentang mingguan — aturan cup umum TIDAK berubah, liga cup
# lain tetap dilewati.
WEEKLY_ROUND_FALLBACK_CODES = frozenset({"242", "358", "1260", "29010"})

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# Pemetaan sumber
# ---------------------------------------------------------------------------

def load_futbol24_sources() -> Dict[str, Dict[str, Any]]:
    """Muat pemetaan kode Sofascore -> slug futbol24.

    Mengembalikan {} bila file tidak ada / rusak (bukan error fatal).
    """
    path = os.path.join(BASE_DIR, "futbol24_sources.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_goaloo_sources() -> Dict[str, Dict[str, Any]]:
    """Muat pemetaan kode Sofascore -> (goaloo_id, musim[, sub_league_name]).

    Mengembalikan {} bila file tidak ada / rusak (bukan error fatal).
    """
    path = os.path.join(BASE_DIR, "goaloo_sources.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# futbol24 — Correct Score
# ---------------------------------------------------------------------------

def fetch_correct_score_distribution(
    slug: str, session: Optional[requests.Session] = None,
    timeout: Optional[float] = None
) -> Tuple[Dict[str, float], int, Optional[int]]:
    """Ambil distribusi Correct Score sebuah liga dari futbol24.

    Mengembalikan (distribusi, total_match, futbol24_id) dengan distribusi
    berupa dict kunci "H:A" (angka besar dulu) / "Other" -> probabilitas
    0..1 yang jumlahnya 1.0. Melempar exception bila gagal (ditangkap oleh
    refresh_league_extra_stats).
    """
    s = session or requests.Session()
    s.headers.update(_HEADERS)

    meta = s.get(
        f"{FUTBOL24_API}/stats/league/meta",
        params={"slug": slug},
        timeout=REQUEST_TIMEOUT if timeout is None else timeout,
    ).json()
    if not isinstance(meta, dict) or "id" not in meta:
        raise ValueError(f"meta futbol24 gagal untuk slug {slug!r}: {meta}")

    # Parameter HARUS urutan alfabetis (expire, id, sign), kalau tidak 422.
    params = OrderedDict(
        [
            ("expire", meta["expire"]),
            ("id", meta["id"]),
            ("sign", meta["sign"]),
        ]
    )
    r = s.get(
        f"{FUTBOL24_API}/stats/league/correct_scores",
        params=params,
        timeout=REQUEST_TIMEOUT if timeout is None else timeout,
    )
    r.raise_for_status()
    cs_list = r.json()

    counts: Dict[str, int] = {}
    for item in cs_list:
        try:
            h, a = map(int, str(item["score"]).split("-"))
            value = int(item["value"])
        except (KeyError, TypeError, ValueError):
            continue
        # Sama seperti update_league_profile: skor 5+ -> "Other",
        # sisanya kunci "besar:kecil" (skor futbol24 sudah ternormalisasi).
        key = "Other" if (h >= 5 or a >= 5) else f"{h}:{a}"
        counts[key] = counts.get(key, 0) + value

    total = sum(counts.values())
    if total <= 0:
        raise ValueError(f"correct_scores kosong untuk slug {slug!r}")
    dist = {k: v / total for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}
    return dist, total, int(meta["id"])


# ---------------------------------------------------------------------------
# goaloo — last/prev round avg goal
# ---------------------------------------------------------------------------

def _round_avg_goals(matches) -> Tuple[Optional[float], int, int, int]:
    """Rata-rata gol satu round. Mengembalikan (avg, selesai, total, gol).

    avg None bila tidak ada match selesai di round itu.
    """
    goals = 0
    done = 0
    countable = 0
    for m in matches:
        ft = m[6] if len(m) > 6 else ""
        # Match dibatalkan (mis. tim mundur, Lithuania A Lyga 2026: 35
        # match Cancel) tidak dihitung sebagai match round — kalau
        # dihitung, tidak ada round yang pernah "lengkap".
        if "cancel" in str(ft).lower() or (len(m) > 2 and m[2] == -10):
            continue
        countable += 1
        if ft and "-" in ft:
            try:
                h, a = ft.split("-")
                goals += int(h) + int(a)
                done += 1
            except ValueError:
                pass
    if done == 0:
        return None, 0, countable, 0
    return goals / done, done, countable, goals


def fetch_round_avg_goals(
    goaloo_id: int,
    season: str,
    sub_league_name: Optional[str] = None,
    session: Optional[requests.Session] = None,
    min_matches_per_round: int = 4,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Hitung last/prev round avg goal sebuah liga dari goaloo.

    Mengembalikan dict:
    {"sub_league": str, "last_round": {"round", "avg_goals", "matches",
     "total_goals"} | None, "prev_round": ... | None}
    Melempar exception bila gagal (ditangkap oleh refresh_league_extra_stats).

    Pemilihan sub-liga: bila sub_league_name ditentukan, pakai itu
    (mis. Ettan South -> "South"). Kalau tidak, pakai sub-liga yang
    match terakhirnya paling baru — TAPI bila round lengkapnya rata-rata
    kurang dari min_matches_per_round match (mis. grup playoff yang hanya
    2 match/round), fallback ke sub-liga dengan rata-rata match per round
    lengkap terbanyak (biasanya stage reguler), karena rata-rata dari
    2 match terlalu berisik untuk sinyal tren.
    """
    s = session or requests.Session()
    s.headers.update(_HEADERS)
    url = f"{GOALOO_BASE}/jsData/matchResult/json/{season}/s{goaloo_id}_en.json"
    r = s.get(url, timeout=REQUEST_TIMEOUT if timeout is None else timeout)
    r.raise_for_status()
    data = json.loads(r.content.decode("utf-8-sig"))

    sched = data.get("ScheduleList", {}) or {}
    # Liga satu stage (mis. La Liga, Ligue 1, Bundesliga): ScheduleList
    # langsung {R_<n>: [...]} tanpa bungkus sub_<id>/SubLeagueInfo.
    if sched and all(str(k).startswith("R_") for k in sched):
        sched = {"sub_0": sched}
    subs = {f"sub_{row[0]}": row[1] for row in data.get("SubLeagueInfo", []) or []}
    if not sched:
        raise ValueError(f"goaloo: ScheduleList kosong (id={goaloo_id}, musim={season})")

    # Round lengkap per sub-liga + tanggal match terakhir.
    def _completed_rounds(rounds):
        out = []
        for rk, matches in rounds.items():
            try:
                n = int(str(rk).split("_")[1])
            except (IndexError, ValueError):
                continue
            avg, done, total, goals = _round_avg_goals(matches)
            if avg is not None and done == total and total > 0:
                out.append((n, avg, done, goals))
        out.sort()
        return out

    def _latest_dt(rounds):
        latest: Optional[datetime] = None
        for matches in rounds.values():
            for m in matches:
                ft = m[6] if len(m) > 6 else ""
                if ft and "-" in ft:
                    try:
                        dt = datetime.strptime(m[3], "%Y-%m-%d %H:%M")
                    except (ValueError, IndexError):
                        continue
                    if latest is None or dt > latest:
                        latest = dt
        return latest

    info = {}
    for key, rounds in sched.items():
        comp = _completed_rounds(rounds)
        if not comp:
            continue
        avg_matches = sum(c[2] for c in comp) / len(comp)
        info[key] = {
            "completed": comp,
            "avg_matches": avg_matches,
            "latest": _latest_dt(rounds),
        }
    if not info:
        raise ValueError(f"goaloo: tidak ada round lengkap (id={goaloo_id})")

    # Pilih sub-liga.
    chosen_key: Optional[str] = None
    if sub_league_name:
        needle = sub_league_name.strip().lower()
        for key, name in subs.items():
            if key in info and needle in str(name).lower():
                chosen_key = key
                break
    if chosen_key is None:
        # Sub-liga dengan match terakhir paling baru.
        def _key_latest(item):
            dt = item[1]["latest"]
            return dt if dt is not None else datetime.min

        latest_key = max(info.items(), key=_key_latest)[0]
        # Bila round-nya terlalu kecil (mis. grup playoff 2 match),
        # fallback ke sub-liga dengan rata-rata match/round terbanyak.
        if info[latest_key]["avg_matches"] < min_matches_per_round:
            def _key_full(item):
                dt = item[1]["latest"]
                return (item[1]["avg_matches"], dt if dt is not None else datetime.min)

            chosen_key = max(info.items(), key=_key_full)[0]
        else:
            chosen_key = latest_key
    if chosen_key is None:
        raise ValueError(f"goaloo: tidak ada sub-liga bermatch selesai (id={goaloo_id})")

    completed = info[chosen_key]["completed"]

    def _fmt(entry):
        if entry is None:
            return None
        n, avg, done, goals = entry
        return {
            "round": n,
            "avg_goals": round(avg, 4),
            "matches": done,
            "total_goals": goals,
        }

    last = completed[-1] if completed else None
    prev = completed[-2] if len(completed) >= 2 else None
    return {
        "sub_league": subs.get(chosen_key, chosen_key),
        "last_round": _fmt(last),
        "prev_round": _fmt(prev),
    }



# ---------------------------------------------------------------------------
# makeyourstats — last/prev round avg goal (sumber utama)
# ---------------------------------------------------------------------------

def round_avg_from_mys_fixtures(fixtures, min_matches_per_round: int = 4):
    """Hitung last/prev round avg goal dari fixtures[] API makeyourstats.

    Round dikelompokkan per round_id (fixture playoff round_id null
    dilewati). Round "lengkap" = semua fixture-nya state FT dan jumlah
    match >= min_matches_per_round; round berjalan dilewati. Urutan
    round dari tanggal median fixture-nya (round_id opak, tidak
    berurutan kronologis). Mengembalikan dict berbentuk sama dengan
    fetch_round_avg_goals goaloo, atau None bila tidak ada round
    lengkap. State non-FT (NS/AWARDED/dll.) membuat round tidak
    lengkap, sama seperti match belum selesai di goaloo.
    """
    rounds: Dict[Any, list] = {}
    for fx in fixtures or []:
        if not isinstance(fx, dict) or fx.get("round_id") is None:
            continue
        rounds.setdefault(fx["round_id"], []).append(fx)

    completed = []
    for round_id, matches in rounds.items():
        if len(matches) < min_matches_per_round:
            continue
        if any(str(m.get("state", "")).upper() != "FT" for m in matches):
            continue
        goals = 0
        ok = True
        for m in matches:
            scores = m.get("scores") or {}
            try:
                goals += int(scores["localteam_score"]) + int(
                    scores["visitorteam_score"])
            except (KeyError, TypeError, ValueError):
                ok = False
                break
        if not ok:
            continue
        dates = sorted(
            str(m.get("starting_at") or m.get("date_time") or "")
            for m in matches)
        median_date = dates[len(dates) // 2] if dates else ""
        completed.append({
            "round": round_id,
            "avg_goals": round(goals / len(matches), 4),
            "matches": len(matches),
            "total_goals": goals,
            "_median_date": median_date,
        })
    if not completed:
        return None
    completed.sort(key=lambda e: e["_median_date"])
    for entry in completed:
        entry.pop("_median_date", None)
    return {
        "sub_league": "makeyourstats",
        "source": "makeyourstats",
        "last_round": completed[-1],
        "prev_round": completed[-2] if len(completed) >= 2 else None,
    }


def fetch_round_avg_goals_mys(
    mys_id: int,
    session: Optional[requests.Session] = None,
    min_matches_per_round: int = 4,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Ambil last/prev round avg goal dari API makeyourstats.

    Melempar exception bila gagal / kompetisi cup / tidak ada round
    lengkap (ditangkap pemanggil, yang lalu fallback ke goaloo).
    """
    s = session or requests.Session()
    headers = dict(_HEADERS)
    headers["accesstoken"] = str(uuid.uuid4())
    headers["referer"] = MYS_BASE + "/"
    r = s.get(f"{MYS_API_BASE}/leagues/{int(mys_id)}",
              headers=headers,
              timeout=REQUEST_TIMEOUT if timeout is None else timeout)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict):
        raise ValueError("respons API makeyourstats tidak valid")
    if data.get("is_cup"):
        raise ValueError("kompetisi cup di makeyourstats, round avg dilewati")
    res = round_avg_from_mys_fixtures(
        data.get("fixtures"), min_matches_per_round=min_matches_per_round)
    if res is None:
        raise ValueError(
            f"makeyourstats: tidak ada round lengkap (id={mys_id})")
    return res

def weekly_round_avg_from_mys_fixtures(
    fixtures, min_matches_per_round: int = 4,
    today: Optional[date] = None,
):
    """Hitung last/prev round avg dari rentang mingguan kalender.

    Semua fixture selesai (FT/FT_PEN) dikelompokkan per pekan kalender
    Senin-Minggu menurut tanggal starting_at sumber (UTC). Pekan
    berjalan (Senin pekan ini dan sesudahnya) dilewati karena belum
    lengkap. Pekan dengan match selesai kurang dari
    min_matches_per_round dilewati juga — ambang yang sama dengan
    round resmi, supaya pekan final playoff 1-2 match tidak menjadi
    "round avg" yang sangat berisik. Last = pekan layak terakhir,
    prev = pekan layak sebelumnya. Mengembalikan dict berbentuk sama
    dengan round_avg_from_mys_fixtures, atau None bila tidak ada pekan
    layak. Playoff/final ikut terhitung (semua match mingguan, sesuai
    keputusan Ery), berbeda dari round resmi yang melewati playoff.
    """
    if today is None:
        today = datetime.now(timezone.utc).date()
    current_week_start = today - timedelta(days=today.weekday())
    weeks: Dict[date, list] = {}
    for fx in fixtures or []:
        if not isinstance(fx, dict):
            continue
        if str(fx.get("state", "")).upper() not in ("FT", "FT_PEN"):
            continue
        raw = str(fx.get("starting_at") or fx.get("date_time") or "")
        try:
            day = datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
        except ValueError:
            continue
        week_start = day - timedelta(days=day.weekday())
        if week_start >= current_week_start:
            continue
        weeks.setdefault(week_start, []).append(fx)

    completed = []
    for week_start in sorted(weeks):
        matches = weeks[week_start]
        if len(matches) < min_matches_per_round:
            continue
        goals = 0
        ok = True
        for m in matches:
            scores = m.get("scores") or {}
            try:
                goals += int(scores["localteam_score"]) + int(
                    scores["visitorteam_score"])
            except (KeyError, TypeError, ValueError):
                ok = False
                break
        if not ok:
            continue
        completed.append({
            "round": week_start.isoformat(),
            "week_start": week_start.isoformat(),
            "week_end": (week_start + timedelta(days=6)).isoformat(),
            "avg_goals": round(goals / len(matches), 4),
            "matches": len(matches),
            "total_goals": goals,
        })
    if not completed:
        return None
    return {
        "sub_league": "mingguan Senin-Minggu (UTC)",
        "source": "makeyourstats-mingguan",
        "last_round": completed[-1],
        "prev_round": completed[-2] if len(completed) >= 2 else None,
    }


def fetch_round_avg_goals_mys_weekly(
    mys_id: int,
    session: Optional[requests.Session] = None,
    min_matches_per_round: int = 4,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Fallback mingguan: last/prev dari fixture selesai makeyourstats.

    Hanya dipanggil refresh_league_extra_stats untuk kode di
    WEEKLY_ROUND_FALLBACK_CODES sesudah round resmi makeyourstats dan
    goaloo gagal. Label cup makeyourstats sengaja tidak menolak di
    sini karena dua dari empat liga itu berlabel cup dan Ery eksplisit
    memintanya; pemanggil yang membatasi cakupannya per kode liga.
    Melempar exception bila gagal / tidak ada pekan layak.
    """
    s = session or requests.Session()
    headers = dict(_HEADERS)
    headers["accesstoken"] = str(uuid.uuid4())
    headers["referer"] = MYS_BASE + "/"
    r = s.get(f"{MYS_API_BASE}/leagues/{int(mys_id)}",
              headers=headers,
              timeout=REQUEST_TIMEOUT if timeout is None else timeout)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict):
        raise ValueError("respons API makeyourstats tidak valid")
    res = weekly_round_avg_from_mys_fixtures(
        data.get("fixtures"), min_matches_per_round=min_matches_per_round)
    if res is None:
        raise ValueError(
            f"makeyourstats mingguan: tidak ada pekan layak (id={mys_id})")
    return res

# ---------------------------------------------------------------------------
# Refresh gabungan ke profil liga
# ---------------------------------------------------------------------------

def refresh_league_extra_stats(
    storage, league_code, session: Optional[Any] = None,
    request_timeout: Optional[float] = None
) -> Dict[str, Any]:
    """Perbarui kolom Correct Score + round avg goal profil liga.

    Dipanggil SETELAH refresh statistik utama (makeyourstats) — profil liga
    sudah ada di titik ini (dibuat bila liga baru). Mengembalikan status:
    {
      "correct_score": "updated" | "no_mapping" | "fetch_failed",
      "round_avg": "updated" | "no_mapping" | "fetch_failed",
      "cs_total": int | None, "cs_top": str | None,
      "last_round_avg_goals": float | None, "prev_round_avg_goals": float | None,
      "detail": str,
    }
    Tidak pernah melempar exception; kegagalan satu sumber tidak memblokir
    sumber lain maupun prediksi.
    """
    from services.storage import ResourceRegistry

    status: Dict[str, Any] = {
        "correct_score": "no_mapping",
        "round_avg": "no_mapping",
        "cs_total": None,
        "cs_top": None,
        "last_round_avg_goals": None,
        "prev_round_avg_goals": None,
        "round_avg_source": None,
        "detail": "",
    }
    if league_code is None:
        status["detail"] = "tanpa league_code"
        return status

    # Profil lama berkode sementara 9000x memakai pemetaan berkunci kode
    # Sofascore asli; baris profil yang diperbarui tetap kode aslinya.
    from services.league_alias import league_code_mask
    from services.league_stats_fetcher import (
        _call_with_supported_kwargs, resolve_league_code,
        stamp_league_profile_component, stamp_league_provenance)
    code = str(resolve_league_code(league_code))
    details = []

    # --- Correct Score (futbol24) ---
    f24_sources = load_futbol24_sources()
    entry = f24_sources.get(code)
    if not entry:
        details.append("Correct Score: liga belum terpetakan di futbol24")
    else:
        try:
            dist, total, _fid = _call_with_supported_kwargs(
                fetch_correct_score_distribution, entry["futbol24_slug"],
                timeout=request_timeout)
            profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
            mask = league_code_mask(profile_df, league_code)
            if mask.any():
                profile_df.loc[mask, "score_combination_distribution"] = json.dumps(dist)
                stamp_league_provenance(
                    profile_df, mask, "correct_score", "updated")
                storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
                if session is not None:
                    session.invalidate_league_profile_cache()
                status["correct_score"] = "updated"
                status["cs_total"] = total
                top_key = next(iter(dist))
                status["cs_top"] = f"{top_key} {dist[top_key]:.1%}"
                details.append(
                    f"Correct Score: diperbarui dari futbol24 ({total} match, "
                    f"teratas {top_key} {dist[top_key]:.1%})"
                )
            else:
                status["correct_score"] = "fetch_failed"
                details.append("Correct Score: profil liga tidak ditemukan")
        except Exception as e:
            status["correct_score"] = "fetch_failed"
            details.append(f"Correct Score: gagal ({e})")

    if status["correct_score"] != "updated":
        stamp_league_profile_component(
            storage, league_code, "correct_score",
            status["correct_score"], session=session)

    # --- Round avg goal (makeyourstats utama, goaloo fallback) ---
    from services.league_stats_fetcher import load_league_sources
    mys_entry = load_league_sources().get(code) or {}
    mys_id = mys_entry.get("makeyourstats_id")
    g_sources = load_goaloo_sources()
    gentry = g_sources.get(code)
    res = None
    source = None
    mys_error = None
    goaloo_error = None
    if mys_id:
        try:
            res = _call_with_supported_kwargs(
                fetch_round_avg_goals_mys, int(mys_id),
                timeout=request_timeout)
            source = "makeyourstats"
        except Exception as e:
            mys_error = e
    if res is None and gentry:
        try:
            res = _call_with_supported_kwargs(
                fetch_round_avg_goals, int(gentry["goaloo_id"]),
                str(gentry["season"]),
                sub_league_name=gentry.get("sub_league_name"),
                timeout=request_timeout)
            source = "goaloo"
        except Exception as e:
            goaloo_error = e
    if res is None and mys_id and code in WEEKLY_ROUND_FALLBACK_CODES:
        # Fallback mingguan khusus empat liga (Ery 2026-12-23), hanya
        # sesudah round resmi makeyourstats + goaloo gagal/tidak ada.
        try:
            res = _call_with_supported_kwargs(
                fetch_round_avg_goals_mys_weekly, int(mys_id),
                timeout=request_timeout)
            source = "makeyourstats-mingguan"
        except Exception as e:
            status["round_avg"] = "fetch_failed"
            details.append(
                f"Round avg goal: gagal (makeyourstats: {mys_error}; "
                f"goaloo: {goaloo_error}; mingguan: {e})")
    if res is None and goaloo_error is not None \
            and status["round_avg"] != "fetch_failed":
        status["round_avg"] = "fetch_failed"
        details.append(
            f"Round avg goal: gagal (makeyourstats: {mys_error}; "
            f"goaloo: {goaloo_error})" if mys_error else
            f"Round avg goal: gagal ({goaloo_error})")
    if res is not None:
        last = res.get("last_round")
        prev = res.get("prev_round")
        if last is None:
            status["round_avg"] = "fetch_failed"
            details.append(
                f"Round avg goal: tidak ada round lengkap di {source}")
        else:
            profile_df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
            mask = league_code_mask(profile_df, league_code)
            if mask.any():
                profile_df.loc[mask, "last_round_avg_goals"] = float(last["avg_goals"])
                if prev is not None:
                    profile_df.loc[mask, "prev_round_avg_goals"] = float(prev["avg_goals"])
                stamp_league_provenance(
                    profile_df, mask, "round_avg", "updated", source=source)
                storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profile_df)
                if session is not None:
                    session.invalidate_league_profile_cache()
                status["round_avg"] = "updated"
                status["round_avg_source"] = source
                status["last_round_avg_goals"] = float(last["avg_goals"])
                if prev is not None:
                    status["prev_round_avg_goals"] = float(prev["avg_goals"])
                sub = res.get("sub_league", "")
                details.append(
                    f"Round avg goal: diperbarui dari {source} ({sub} — "
                    f"last avg {last['avg_goals']}"
                    + (
                        f", prev avg {prev['avg_goals']}"
                        if prev is not None
                        else ""
                    )
                    + ")"
                    + (f" [makeyourstats gagal: {mys_error}]"
                       if source == "goaloo" and mys_error else "")
                    + (f" [fallback mingguan; round resmi gagal: "
                       f"{mys_error}; goaloo: {goaloo_error}]"
                       if source == "makeyourstats-mingguan" else "")
                )
            else:
                status["round_avg"] = "fetch_failed"
                details.append("Round avg goal: profil liga tidak ditemukan")
    elif status["round_avg"] != "fetch_failed":
        if mys_id and mys_error is not None and "cup" in str(mys_error):
            details.append("Round avg goal: kompetisi cup, dilewati")
        elif mys_id and mys_error is not None:
            status["round_avg"] = "fetch_failed"
            details.append(
                f"Round avg goal: gagal dari makeyourstats ({mys_error}); "
                "liga belum terpetakan di goaloo")
        else:
            details.append(
                "Round avg goal: liga belum terpetakan di "
                "makeyourstats/goaloo")

    if status["round_avg"] != "updated":
        stamp_league_profile_component(
            storage, league_code, "round_avg", status["round_avg"],
            session=session)

    status["detail"] = "; ".join(details)
    return status
