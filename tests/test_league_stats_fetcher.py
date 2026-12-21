# tests/test_league_stats_fetcher.py — Auto-refresh statistik liga (makeyourstats).
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from services.league_stats_fetcher import (
    extract_stats_from_html, to_profile_row, refresh_league_profile,
    load_league_sources, fetch_league_stats, fetch_league_stats_api,
    refresh_all_league_profiles, resolve_league_code,
)
from services.storage import LocalStorageProvider
from services.resource_registry import ResourceRegistry

# Payload __NUXT_DATA__ minimal (format devalue) untuk Paraguay Division 1.
# PENTING: dalam devalue, nilai literal (angka/string) di dalam objek TIDAK
# ditulis inline — melainkan disimpan sebagai elemen array dan dirujuk lewat
# indeksnya. Jadi "id": 755 harus ditulis sebagai "id": <indeks-elemen-755>.
NUXT_HTML = (
    '<script type="application/json" data-nuxt-data="nuxt-app" data-ssr="true" '
    'id="__NUXT_DATA__">'
    '[null,{"data":2},[0,3],{"league-755":4},'
    '{"name":10,"id":11,"season_name":12,"country":5,"stats":6},'
    '{"name":13},'
    '{"total_games":14,"home_win":15,"away_win":16,"draw":17,"avg_goals":18,'
    '"home_avg_goals":19,"away_avg_goals":20,"btts":21,"o05":22,"o15":23,'
    '"o25":24,"o35":25},'
    'null,null,null,'
    '"Division 1",755,"2026","Paraguay",'
    '251,41,32,27,2.46,1.33,1.13,51,91,71,47,22]</script>'
)

# HTML fallback: baris statistik server-rendered.
FALLBACK_HTML = """
<span class="font-weight-bolder font-14 mr-auto">Games played</span><span>251</span>
<span class="font-weight-bolder font-14 mr-auto">Home Win</span><span>41%</span>
<span class="font-weight-bolder font-14 mr-auto">Away Win</span><span>32%</span>
<span class="font-weight-bolder font-14 mr-auto">Draw</span><span>27%</span>
<span class="font-weight-bolder font-14 mr-auto">Avg. Goals</span><span>2.46</span>
<span class="font-weight-bolder font-14 mr-auto">Home Avg. Goals</span><span>1.33</span>
<span class="font-weight-bolder font-14 mr-auto">Away Avg. Goals</span><span>1.13</span>
<span class="font-weight-bolder font-14 mr-auto">Both Teams to Score (BTTS)</span><span>51%</span>
Over/Under 2.5 Goals</span><!--[--><span>47%</span> / <span>53%</span>
"""

PARAGUAY_STATS = {
    "total_games": 251, "home_win": 41, "away_win": 32, "draw": 27,
    "avg_goals": 2.46, "home_avg_goals": 1.33, "away_avg_goals": 1.13,
    "btts": 51, "o05": 91, "o15": 71, "o25": 47, "o35": 22,
}


class FakeSession:
    def __init__(self):
        self.invalidated = False

    def invalidate_league_profile_cache(self):
        self.invalidated = True


@pytest.fixture(autouse=True)
def _stub_extra_stats(monkeypatch):
    """Extra-stats (futbol24/goaloo) di-stub agar test tidak menyentuh
    jaringan; test khusus extra-stats menimpanya dengan pencatat panggilan."""
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.refresh_league_extra_stats",
        lambda storage, league_code, session=None: {
            "correct_score": "updated", "round_avg": "updated",
            "cs_total": 100, "cs_top": "1-1 12.0%",
            "last_round_avg_goals": 2.5, "prev_round_avg_goals": 2.4,
            "detail": "stub"})


def _provider_with_profile(tmp: Path):
    shutil.copy(
        "/home/hatch/workspace/football-ai-db-review/football-ai-db-main/profil_league.csv",
        tmp / "profil_league.csv")
    return LocalStorageProvider(tmp)


class TestExtract:
    def test_nuxt_data_paraguay(self):
        st = extract_stats_from_html(NUXT_HTML)
        assert st["total_games"] == 251
        assert st["home_win"] == 41
        assert st["avg_goals"] == 2.46
        assert st["btts"] == 51
        assert st["o25"] == 47
        assert st["o35"] == 22
        assert st["_league_id"] == 755
        assert st["_season"] == "2026"

    def test_regex_fallback(self):
        st = extract_stats_from_html(FALLBACK_HTML)
        assert st["total_games"] == 251
        assert st["home_win"] == 41
        assert st["avg_goals"] == 2.46
        assert st["btts"] == 51
        assert st["o25"] == 47

    def test_to_profile_row(self):
        row = to_profile_row(PARAGUAY_STATS)
        assert row["total_matches"] == 251
        assert row["league_avg_goals"] == 2.46
        assert row["home_win_pct"] == pytest.approx(0.41)
        assert row["draw_pct"] == pytest.approx(0.27)
        assert row["league_btts_pct"] == pytest.approx(0.51)
        assert row["league_over25_pct"] == pytest.approx(0.47)
        # Under 3.5% = 100 - Over 3.5% (22%) = 78%.
        assert row["league_under35_pct"] == pytest.approx(0.78)


class TestRefresh:
    def test_refresh_existing_league(self, tmp_path, monkeypatch):
        prov = _provider_with_profile(tmp_path)
        sess = FakeSession()
        monkeypatch.setattr(
            "services.league_stats_fetcher.fetch_league_stats",
            lambda url: dict(PARAGUAY_STATS))
        # Pakai mapping uji: kode 11539 -> Paraguay (isinya yang penting
        # fungsi fetch-nya; URL tidak dipakai karena di-monkeypatch).
        mapping = {"11539": {"makeyourstats_url": "https://example.invalid/x",
                             "league_name": "Liga BetPlay"}}
        mp = tmp_path / "map.json"
        mp.write_text(json.dumps(mapping))
        res = refresh_league_profile(prov, 11539, sess, mapping_file=mp)
        assert res["status"] == "refreshed"
        assert sess.invalidated is True
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        row = df[df["league_code"] == 11539].iloc[0]
        assert int(row["total_matches"]) == 251
        assert float(row["league_avg_goals"]) == pytest.approx(2.46)
        # Refresh kedua -> unchanged.
        res2 = refresh_league_profile(prov, 11539, sess, mapping_file=mp)
        assert res2["status"] == "unchanged"

    def test_add_new_league(self, tmp_path, monkeypatch):
        prov = _provider_with_profile(tmp_path)
        sess = FakeSession()
        # Jangan hardcode jumlah baris: fixture profil bisa bertambah
        # (liga baru terdaftar) — yang diuji adalah "satu baris ditambah".
        before = len(prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE))
        monkeypatch.setattr(
            "services.league_stats_fetcher.fetch_league_stats",
            lambda url: dict(PARAGUAY_STATS))
        mapping = {"777001": {"makeyourstats_url": "https://example.invalid/x",
                              "league_name": "Division 1"}}
        mp = tmp_path / "map.json"
        mp.write_text(json.dumps(mapping))
        res = refresh_league_profile(prov, 777001, sess, mapping_file=mp)
        assert res["status"] == "added"
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        assert len(df) == before + 1
        row = df[df["league_code"] == 777001].iloc[0]
        assert int(row["total_matches"]) == 251
        assert float(row["league_under35_pct"]) == pytest.approx(0.78)

    def test_no_mapping_and_fetch_failure(self, tmp_path, monkeypatch):
        prov = _provider_with_profile(tmp_path)
        sess = FakeSession()
        mp = tmp_path / "map.json"
        mp.write_text(json.dumps({}))
        res = refresh_league_profile(prov, 11539, sess, mapping_file=mp)
        assert res["status"] == "no_mapping"
        # Fetch gagal -> status gagal, tidak raise, profil tidak berubah.
        mapping = {"11539": {"makeyourstats_url": "https://example.invalid/x",
                             "league_name": "Liga BetPlay"}}
        mp.write_text(json.dumps(mapping))

        def _boom(url):
            raise ConnectionError("network down")

        monkeypatch.setattr(
            "services.league_stats_fetcher.fetch_league_stats", _boom)
        res = refresh_league_profile(prov, 11539, sess, mapping_file=mp)
        assert res["status"] == "fetch_failed"
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        row = df[df["league_code"] == 11539].iloc[0]
        assert int(row["total_matches"]) == 191  # nilai lama, tidak berubah

    def test_no_league_code(self, tmp_path):
        prov = _provider_with_profile(tmp_path)
        assert refresh_league_profile(prov, None, None)["status"] == "no_league_code"

    def test_mapping_file_loads(self):
        sources = load_league_sources()
        assert len(sources) == 137  # + Spain RFEF Group 2 90069 (makeyourstats 2334) 2026-12-21
        assert sources["11539"]["makeyourstats_id"] == 672
        assert sources["278"]["makeyourstats_id"] == 770
        assert sources["11541"]["makeyourstats_id"] == 755
        assert sources["1015"]["makeyourstats_id"] == 1019
        assert sources["709"]["makeyourstats_id"] == 190
        assert sources["955"]["makeyourstats_id"] == 944
        assert sources["825"]["makeyourstats_id"] == 938
        assert sources["971"]["makeyourstats_id"] == 959
        assert sources["44"]["makeyourstats_id"] == 85
        # Austria (45) diperbaiki: dulu salah menunjuk Bundesliga Jerman (82), kini 181
        assert sources["45"]["makeyourstats_id"] == 181
        assert sources["45"]["country"] == "Austria"
        # Bundesliga Jerman (35) tetap 82 — jangan tertukar dengan Austria
        assert sources["35"]["makeyourstats_id"] == 82
        # 9 liga Eropa baru
        assert sources["34"]["makeyourstats_id"] == 301
        assert sources["182"]["makeyourstats_id"] == 304
        assert sources["37"]["makeyourstats_id"] == 72
        assert sources["23"]["makeyourstats_id"] == 384
        assert sources["53"]["makeyourstats_id"] == 387
        assert sources["18"]["makeyourstats_id"] == 9
        assert sources["8"]["makeyourstats_id"] == 564
        assert sources["238"]["makeyourstats_id"] == 462
        # Peru Liga 1 (406), J1 (196), J2 (402)
        assert sources["406"]["makeyourstats_id"] == 764
        assert sources["406"]["country"] == "Peru"
        # J1 (196) = 968, J2 (402) = 1022 — jangan tertukar
        assert sources["196"]["makeyourstats_id"] == 968
        assert sources["196"]["country"] == "Japan"
        assert sources["402"]["makeyourstats_id"] == 1022
        assert sources["402"]["country"] == "Japan"
        # Scotland Premiership (29), Segunda Division (54)
        assert sources["29"]["makeyourstats_id"] == 501
        assert sources["29"]["country"] == "Scotland"
        assert sources["54"]["makeyourstats_id"] == 567
        assert sources["54"]["country"] == "Spain"
        # Turkey Süper Lig (52), Australian Championship (29010), Denmark Superliga (39)
        assert sources["52"]["makeyourstats_id"] == 600
        assert sources["52"]["country"] == "Turkey"
        assert sources["29010"]["makeyourstats_id"] == 3526
        assert sources["29010"]["country"] == "Australia"
        assert sources["39"]["makeyourstats_id"] == 271
        assert sources["39"]["country"] == "Denmark"
        # A-League Men (175)
        assert sources["175"]["makeyourstats_id"] == 1356
        assert sources["175"]["country"] == "Australia"
        # Premier League Inggris (17) — jangan tertukar dengan Championship (18)
        assert sources["17"]["makeyourstats_id"] == 8
        assert sources["17"]["country"] == "England"
        # South Africa Premier League (358) — makeyourstats 806, musim 2026/2027
        assert sources["358"]["makeyourstats_id"] == 806
        assert sources["358"]["country"] == "South Africa"
        assert sources["358"]["profile_name"] == "South Africa Premier League"
        assert resolve_league_code(358) == 358
        # Wales Premier League (254) utama tetap makeyourstats 624
        assert sources["254"]["makeyourstats_id"] == 624
        assert resolve_league_code(254) == 254
        assert resolve_league_code(90044) == 254  # alias lama, tanpa entri duplikat
        assert "90044" not in sources
        # Tunisia Ligue 1 (984) — makeyourstats 956, musim 2026/2027
        assert sources["984"]["makeyourstats_id"] == 956
        assert sources["984"]["country"] == "Tunisia"
        assert sources["984"]["profile_name"] == "Tunisia Ligue 1"
        assert resolve_league_code(984) == 984
        # Honduras (925) + Costa Rica (11535)
        assert sources["925"]["makeyourstats_id"] == 734
        assert sources["925"]["country"] == "Honduras"
        assert resolve_league_code(925) == 925
        assert sources["11535"]["makeyourstats_id"] == 687
        assert sources["11535"]["country"] == "Costa Rica"
        # Spain Primera Division RFEF Group 1: kode Sofascore 17073,
        # makeyourstats 2333 (Group 1, bukan Group 2 = 2334); profil
        # lama 90068 terhubung lewat alias, tanpa kunci sementara.
        assert sources["17073"]["makeyourstats_id"] == 2333
        assert sources["17073"]["country"] == "Spain"
        assert sources["17073"]["profile_name"] == "Spain Primera Division RFEF Group 1"
        assert resolve_league_code(90068) == 17073
        assert resolve_league_code(17073) == 17073
        assert "90068" not in sources
        # Spain RFEF Group 2: tidak ada kode Sofascore khusus grup
        # (17073 dua grup, khusus Group 1), jadi 90069 kode kanonis
        # sendiri berkunci sumber; bukan alias ke 17073.
        assert sources["90069"]["makeyourstats_id"] == 2334
        assert sources["90069"]["country"] == "Spain"
        assert sources["90069"]["profile_name"] == \
            "Spain Primera Division RFEF Group 2"
        assert resolve_league_code(90069) == 90069
        # Bekas kode sementara 90001-90007: kunci kanonis Sofascore asli,
        # profil lama tetap terhubung lewat alias.
        expected = {
            90001: (247, 229), 90002: (491, 88), 90003: (229, 456),
            90004: (171, 253), 90005: (187, 334), 90006: (266, 372),
            90007: (629, 420),
        }
        for temp_code, (canonical_code, mys_id) in expected.items():
            assert resolve_league_code(temp_code) == canonical_code
            assert sources[str(canonical_code)]["makeyourstats_id"] == mys_id
            assert str(temp_code) not in sources


class _FakeResponse:
    def __init__(self, payload=None, text="", status=200):
        self._payload = payload
        self.text = text
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeHttpSession:
    """Sesi HTTP palsu: respons ditentukan dari URL (api vs halaman)."""

    def __init__(self, api_response=None, page_response=None):
        self.headers = {}
        self.api_response = api_response
        self.page_response = page_response
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers or {}))
        if "api.makeyourstats.com" in url:
            if isinstance(self.api_response, Exception):
                raise self.api_response
            return self.api_response
        if isinstance(self.page_response, Exception):
            raise self.page_response
        return self.page_response


API_PAYLOAD = {
    "id": 743, "name": "Liga MX", "season_name": "2026/2027",
    "country": {"name": "Mexico"},
    "stats": {"total_games": 161, "avg_goals": 2.93,
              "home_avg_goals": 1.52, "away_avg_goals": 1.40,
              "home_win": 38, "draw": 27, "away_win": 35,
              "btts": 58, "o25": 52, "o35": 33},
}


class TestApiFetch:
    def test_api_stats_mapping(self):
        sess = _FakeHttpSession(api_response=_FakeResponse(API_PAYLOAD))
        st = fetch_league_stats_api(743, session=sess)
        assert st["total_games"] == 161
        assert st["_league_name"] == "Liga MX"
        assert st["_source"] == "api"
        url, headers = sess.calls[0]
        assert url.endswith("/api/v2/leagues/743")
        assert headers.get("accesstoken")
        assert headers.get("referer") == "https://makeyourstats.com/"
        row = to_profile_row(st)
        assert row["total_matches"] == 161
        assert row["league_avg_goals"] == 2.93
        assert row["league_over25_pct"] == pytest.approx(0.52)
        assert row["league_under35_pct"] == pytest.approx(0.67)

    def test_fetch_prefers_api_over_scrape(self):
        sess = _FakeHttpSession(
            api_response=_FakeResponse(API_PAYLOAD),
            page_response=_FakeResponse(text=FALLBACK_HTML))
        st = fetch_league_stats(
            "https://makeyourstats.com/football/league/mexico/liga-mx/743",
            session=sess)
        assert st["total_games"] == 161  # dari API, bukan scrape (251)
        assert len(sess.calls) == 1

    def test_fetch_falls_back_to_scrape_when_api_fails(self):
        sess = _FakeHttpSession(
            api_response=_FakeResponse(status=403),
            page_response=_FakeResponse(text=FALLBACK_HTML))
        st = fetch_league_stats(
            "https://makeyourstats.com/football/league/paraguay/division-1/755",
            session=sess)
        assert st["total_games"] == 251

    def test_fetch_raises_with_both_errors(self):
        sess = _FakeHttpSession(
            api_response=_FakeResponse(status=500),
            page_response=_FakeResponse(status=403))
        with pytest.raises(RuntimeError, match="API makeyourstats gagal"):
            fetch_league_stats(
                "https://makeyourstats.com/football/league/mexico/liga-mx/743",
                session=sess)


class TestExtraStatsDecoupled:
    """Perbaikan 2026-12-07: extra-stats tetap jalan meski statistik
    utama gagal / liga belum terpetakan di makeyourstats."""

    def _recorder(self, monkeypatch):
        calls = []

        def _fake(storage, league_code, session=None):
            calls.append(league_code)
            return {"correct_score": "updated", "round_avg": "updated",
                    "cs_total": 100, "cs_top": "1-1 12.0%",
                    "last_round_avg_goals": 2.5,
                    "prev_round_avg_goals": 2.4, "detail": "ok"}

        monkeypatch.setattr(
            "services.league_extra_stats_fetcher.refresh_league_extra_stats",
            _fake)
        return calls

    def test_extra_runs_when_main_fetch_fails(self, tmp_path, monkeypatch):
        prov = _provider_with_profile(tmp_path)
        calls = self._recorder(monkeypatch)

        def _boom(url):
            raise ConnectionError("403 Forbidden")

        monkeypatch.setattr(
            "services.league_stats_fetcher.fetch_league_stats", _boom)
        mapping = {"11539": {"makeyourstats_url": "https://example.invalid/x",
                             "league_name": "Liga BetPlay"}}
        mp = tmp_path / "map.json"
        mp.write_text(json.dumps(mapping))
        res = refresh_league_profile(prov, 11539, FakeSession(), mapping_file=mp)
        assert res["status"] == "fetch_failed"
        assert calls == [11539]
        assert res["extra_stats"]["correct_score"] == "updated"
        assert res["extra_stats"]["round_avg"] == "updated"

    def test_extra_runs_when_no_mapping(self, tmp_path, monkeypatch):
        prov = _provider_with_profile(tmp_path)
        calls = self._recorder(monkeypatch)
        mp = tmp_path / "map.json"
        mp.write_text(json.dumps({}))
        res = refresh_league_profile(prov, 11539, FakeSession(), mapping_file=mp)
        assert res["status"] == "no_mapping"
        assert calls == [11539]
        assert res["extra_stats"]["correct_score"] == "updated"


class TestRefreshAll:
    """Update semua statistik liga sekaligus (tugas harian Ery)."""

    def _stub_sources(self, monkeypatch, fail_codes=()):
        def _main(url):
            if any(str(c) in url for c in fail_codes):
                raise ConnectionError("403 Forbidden")
            return dict(PARAGUAY_STATS)

        monkeypatch.setattr(
            "services.league_stats_fetcher.fetch_league_stats", _main)
        monkeypatch.setattr(
            "services.league_extra_stats_fetcher.fetch_correct_score_distribution",
            lambda slug: ({"1:1": 0.5, "1:0": 0.5}, 200, 123))
        monkeypatch.setattr(
            "services.league_extra_stats_fetcher.fetch_round_avg_goals",
            lambda gid, season, sub_league_name=None: {
                "sub_league": "League",
                "last_round": {"round": 10, "avg_goals": 2.9,
                               "matches": 10, "total_goals": 29},
                "prev_round": {"round": 9, "avg_goals": 2.4,
                               "matches": 10, "total_goals": 24}})

    def test_iterates_all_and_is_fail_safe(self, tmp_path, monkeypatch):
        prov = _provider_with_profile(tmp_path)
        self._stub_sources(monkeypatch, fail_codes=(777003,))
        sources = {
            "11539": {"makeyourstats_url": "https://example.invalid/11539",
                      "league_name": "Liga BetPlay"},
            "777002": {"makeyourstats_url": "https://example.invalid/777002",
                       "league_name": "Liga Baru Uji"},
            "777003": {"makeyourstats_url": "https://example.invalid/777003",
                       "league_name": "Liga Gagal Uji"},
        }
        f24 = {"11539": {"futbol24_slug": "x/y"}}
        goaloo = {"11539": {"goaloo_id": 1, "season": "2026-2027"}}
        progress = []
        res = refresh_all_league_profiles(
            prov, FakeSession(),
            progress_callback=lambda d, t, n: progress.append((d, t)),
            sources=sources, futbol24_sources=f24, goaloo_sources=goaloo)
        assert res["status"] == "done"
        by_code = {r["league_code"]: r for r in res["results"]}
        # Liga terpetakan lengkap: ketiganya terupdate.
        assert by_code[11539]["main"] == "updated"
        assert by_code[11539]["correct_score"] == "updated"
        assert by_code[11539]["round_avg"] == "updated"
        # Liga baru dari pemetaan ditambahkan ke profil.
        assert by_code[777002]["main"] == "updated"
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        assert (df["league_code"] == 777002).any()
        row = df[df["league_code"] == 11539].iloc[0]
        assert int(row["total_matches"]) == 251
        assert float(row["last_round_avg_goals"]) == pytest.approx(2.9)
        # Liga yang fetch utamanya gagal tidak menghentikan yang lain.
        assert by_code[777003]["main"] == "fetch_failed"
        assert any(r["league_code"] == 777003 for r in res["failed"])
        # Liga profil tanpa pemetaan dilaporkan apa adanya.
        unmapped = [r for r in res["results"]
                    if r["league_code"] not in (11539, 777002, 777003)]
        assert unmapped and all(r["main"] == "no_mapping" for r in unmapped)
        # Progres dilaporkan sampai selesai.
        assert progress and progress[-1][0] == progress[-1][1] == res["total"]
        assert res["main_updated"] >= 2
        assert res["cs_updated"] == 1
        assert res["round_updated"] == 1

    def test_temp_code_profile_uses_canonical_mapping_without_duplicate(
            self, tmp_path, monkeypatch):
        prov = _provider_with_profile(tmp_path)
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        temp_row = df.iloc[0].copy()
        temp_row["league_code"] = 90001
        temp_row["league_name"] = "Parva Liga"
        df = pd.concat([df, pd.DataFrame([temp_row])], ignore_index=True)
        prov.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, df)
        self._stub_sources(monkeypatch)
        res = refresh_all_league_profiles(
            prov, FakeSession(),
            sources={"247": {
                "makeyourstats_url": "https://example.invalid/247",
                "country": "Bulgaria", "league_name": "Parva Liga"}},
            futbol24_sources={"247": {"futbol24_slug": "x/y"}},
            goaloo_sources={"247": {"goaloo_id": 131,
                                     "season": "2026-2027"}})
        by_code = {r["league_code"]: r for r in res["results"]}
        # Laporan kanonis: alias 90001 tidak tampil terpisah.
        assert by_code[247]["main"] == "updated"
        assert by_code[247]["correct_score"] == "updated"
        assert by_code[247]["round_avg"] == "updated"
        assert 90001 not in by_code
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        assert (df["league_code"] == 90001).sum() == 1
        assert not (df["league_code"] == 247).any()
