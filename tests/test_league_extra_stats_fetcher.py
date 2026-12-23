"""Test fetcher statistik tambahan liga: futbol24 (Correct Score) +
goaloo (last/prev round avg goal).

Catatan: test live (network) TIDAK ada di sini — verifikasi live dilakukan
manual saat pengembangan (Paraguay + Colombia, cocok dengan screenshot Ery).
Semua test di bawah memakai fixture lokal / mock.
"""

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from services.league_extra_stats_fetcher import (
    fetch_correct_score_distribution,
    fetch_round_avg_goals,
    load_futbol24_sources,
    load_goaloo_sources,
    refresh_league_extra_stats,
)
from services.storage import ResourceRegistry


# --- futbol24: konversi skor ke distribusi aplikasi -----------------------

class _FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")


def _fake_session(meta, cs):
    sess = MagicMock()
    calls = {"n": 0}

    def get(url, params=None, timeout=None):
        calls["n"] += 1
        if "meta" in url:
            return _FakeResp(meta)
        return _FakeResp(cs)

    sess.get.side_effect = get
    return sess


def test_f24_distribution_matches_app_format():
    """Skor ternormalisasi besar:kecil; 5+ -> Other; probabilitas jumlah 1."""
    meta = {"id": 84493, "expire": 1796374800, "sign": "abc"}
    cs = [
        {"score": "1-0", "value": 54},
        {"score": "2-1", "value": 46},
        {"score": "1-1", "value": 38},
        {"score": "3-2", "value": 16},
        {"score": "5-0", "value": 4},
        {"score": "5-1", "value": 1},
        {"score": "7-0", "value": 1},
    ]
    dist, total, fid = fetch_correct_score_distribution(
        "national/Paraguay/Division-Profesional/2026",
        session=_fake_session(meta, cs),
    )
    assert total == 160
    assert fid == 84493
    # 1-0 = 54/160, 3-2 = 16/160 (BUKAN 32 — duplikat tampilan futbol24)
    assert abs(dist["1:0"] - 54 / 160) < 1e-9
    assert abs(dist["3:2"] - 16 / 160) < 1e-9
    # 5-0, 5-1, 7-0 -> Other = 6/160
    assert abs(dist["Other"] - 6 / 160) < 1e-9
    assert abs(sum(dist.values()) - 1.0) < 1e-9
    # tidak ada kunci "0:1" / skor tandang-menang (sudah ternormalisasi)
    assert "0:1" not in dist and "1:2" not in dist


def test_f24_meta_gagal_raise():
    sess = _fake_session({"error": "not found"}, [])
    with pytest.raises(ValueError):
        fetch_correct_score_distribution("national/X/Y/2026", session=sess)


# --- goaloo: hitung round avg dari JSON statis ------------------------------

def _goaloo_json():
    # Clausura: R20 lengkap (6 match), R21 lengkap (6 match),
    # R22 baru 2/6 selesai -> harus dilewati.
    def m(mid, dt, ft):
        return [mid, "PAR D1", -1, dt, 1, 2, ft, "1-0", "", "", ""]
    return {
        "LeagueInfo": [354, "Paraguay Division 1", "2026"],
        "SubLeagueInfo": [[57, "Clausura", 1, 22, 22, 0, 1, 22, 0, 0, 0]],
        "ScheduleList": {
            "sub_57": {
                "R_20": [
                    m(1, "2026-11-21 20:00", "1-0"), m(2, "2026-11-21 22:00", "2-2"),
                    m(3, "2026-11-22 20:00", "2-1"), m(4, "2026-11-23 20:00", "1-2"),
                    m(5, "2026-11-24 20:00", "1-1"), m(6, "2026-11-24 22:00", "2-0"),
                ],
                "R_21": [
                    m(7, "2026-11-28 20:00", "3-1"), m(8, "2026-11-29 20:00", "1-2"),
                    m(9, "2026-11-29 22:00", "1-2"), m(10, "2026-11-30 20:00", "0-2"),
                    m(11, "2026-11-30 22:00", "3-1"), m(12, "2026-11-30 23:00", "4-1"),
                ],
                "R_22": [
                    m(13, "2026-12-03 20:00", "1-3"), m(14, "2026-12-03 22:00", "2-3"),
                    m(15, "2026-12-04 20:00", ""), m(16, "2026-12-04 22:00", ""),
                ],
            }
        },
    }


def _goaloo_session(payload):
    sess = MagicMock()
    resp = MagicMock()
    resp.content = json.dumps(payload).encode("utf-8-sig")
    resp.raise_for_status.return_value = None
    sess.get.return_value = resp
    return sess


def test_goaloo_last_prev_round():
    res = fetch_round_avg_goals(354, "2026", session=_goaloo_session(_goaloo_json()))
    assert res["sub_league"] == "Clausura"
    # R21: 21 gol / 6 match = 3.5 ; R20: 15 gol / 6 match = 2.5
    assert res["last_round"]["round"] == 21
    assert res["last_round"]["avg_goals"] == 3.5
    assert res["last_round"]["matches"] == 6
    assert res["prev_round"]["round"] == 20
    assert res["prev_round"]["avg_goals"] == 2.5


def test_goaloo_single_stage_schedule():
    """Liga satu stage (La Liga dll): ScheduleList langsung {R_n: [...]}
    tanpa sub_<id> — dulu gagal 'list' object has no attribute 'items'."""
    def m(mid, dt, ft):
        return [mid, "SPA D1", -1, dt, 1, 2, ft, "1-0", "", "", ""]
    data = {
        "LeagueInfo": [31, "La Liga", "2026-2027"],
        "ScheduleList": {
            "R_1": [m(i, "2026-08-15 20:00", "2-1") for i in range(10)],
            "R_2": [m(10 + i, "2026-08-22 20:00", "1-0") for i in range(10)],
        },
    }
    res = fetch_round_avg_goals(31, "2026-2027", session=_goaloo_session(data))
    assert res["last_round"]["round"] == 2
    assert res["last_round"]["avg_goals"] == 1.0
    assert res["prev_round"]["round"] == 1
    assert res["prev_round"]["avg_goals"] == 3.0


def test_goaloo_cancelled_matches_do_not_block_round():
    """Tim mundur (Lithuania A Lyga): match Cancel tiap round tidak boleh
    membuat round tidak pernah lengkap."""
    def m(mid, dt, ft, status=-1):
        return [mid, "LTU D1", status, dt, 1, 2, ft, "1-0", "", "", ""]
    data = {
        "LeagueInfo": [217, "Lithuania A Lyga", "2026"],
        "SubLeagueInfo": [[1684, "League", 1, 36, 36, 0, 1, 36, 1, 0, 0]],
        "ScheduleList": {"sub_1684": {
            "R_35": [m(i, "2026-11-01 20:00", "3-0") for i in range(4)]
                    + [m(99, "2026-11-01 20:00", "取消|取消|Cancel", -10)],
            "R_36": [m(10 + i, "2026-11-08 20:00", "2-1") for i in range(4)]
                    + [m(98, "2026-11-08 20:00", "取消|取消|Cancel", -10)],
        }},
    }
    res = fetch_round_avg_goals(217, "2026", session=_goaloo_session(data))
    assert res["last_round"]["round"] == 36
    assert res["last_round"]["avg_goals"] == 3.0
    assert res["last_round"]["matches"] == 4
    assert res["prev_round"]["round"] == 35


def test_goaloo_sub_league_name_override():
    """Ettan South: pilih sub-liga 'South', bukan yang match-nya terbaru."""
    data = _goaloo_json()
    data["SubLeagueInfo"] = [[1449, "North", 1, 1, 1, 0, 1, 1, 0, 0, 0],
                             [1448, "South", 1, 1, 1, 0, 1, 1, 0, 0, 0]]
    data["ScheduleList"] = {
        "sub_1449": {"R_1": [[1, "SWE D1", -1, "2026-11-08 20:00", 1, 2, "2-0", "", "", "", ""]]},
        "sub_1448": {"R_1": [[2, "SWE D1", -1, "2026-11-07 20:00", 1, 2, "1-1", "", "", "", ""]]},
    }
    res = fetch_round_avg_goals(218, "2026", sub_league_name="South",
                                session=_goaloo_session(data))
    assert res["sub_league"] == "South"
    assert res["last_round"]["avg_goals"] == 2.0


def test_goaloo_playoff_fallback_to_full_rounds():
    """Grup playoff (2 match/round) dilewati -> pakai stage reguler."""
    def m(mid, dt, ft):
        return [mid, "COL D1", -1, dt, 1, 2, ft, "1-0", "", "", ""]
    data = {
        "LeagueInfo": [250, "Colombia Liga BetPlay", "2026"],
        "SubLeagueInfo": [[10, "Finalizacion", 1, 20, 20, 0, 1, 20, 0, 0, 0],
                          [11, "Playoffs Group A", 1, 4, 4, 0, 1, 4, 0, 0, 0]],
        "ScheduleList": {
            # Stage reguler: 10 match/round, terakhir Nov.
            "sub_10": {
                "R_19": [m(i, "2026-11-15 20:00", "1-0") for i in range(10)],
                "R_20": [m(10 + i, "2026-11-22 20:00", "2-1") for i in range(10)],
            },
            # Playoff: 2 match/round, lebih baru (Des) tapi terlalu kecil.
            "sub_11": {
                "R_3": [m(30, "2026-12-01 20:00", "1-0"), m(31, "2026-12-01 22:00", "0-1")],
                "R_4": [m(32, "2026-12-03 20:00", "2-1"), m(33, "2026-12-03 22:00", "1-1")],
            },
        },
    }
    res = fetch_round_avg_goals(250, "2026", session=_goaloo_session(data))
    # Bukan playoff (2 match/round) — pakai Finalizacion (10 match/round).
    assert res["sub_league"] == "Finalizacion"
    assert res["last_round"]["round"] == 20
    assert res["last_round"]["avg_goals"] == 3.0
    assert res["prev_round"]["round"] == 19
    assert res["prev_round"]["avg_goals"] == 1.0


# --- pemetaan ---------------------------------------------------------------

def test_mapping_files_load():
    f24 = load_futbol24_sources()
    g = load_goaloo_sources()
    # Paraguay + Colombia harus ada di kedua pemetaan
    assert f24["11541"]["futbol24_slug"] == "national/Paraguay/Division-Profesional/2026"
    assert f24["11539"]["futbol24_slug"] == "national/Colombia/Primera-A/2026"
    assert g["11541"]["goaloo_id"] == 354
    assert g["11539"]["goaloo_id"] == 250
    # Indonesia Liga 1 (1015) harus ada di ketiga pemetaan
    assert f24["1015"]["futbol24_slug"] == "national/Indonesia/Super-League/2026-2027"
    assert f24["1015"]["futbol24_id"] == 87141
    assert g["1015"]["goaloo_id"] == 1122
    assert g["1015"]["season"] == "2026-2027"
    # Azerbaijan Premier League (709) harus ada di kedua pemetaan
    assert f24["709"]["futbol24_slug"] == "national/Azerbaijan/Premier-League/2026-2027"
    assert f24["709"]["futbol24_id"] == 87704
    assert g["709"]["goaloo_id"] == 613
    assert g["709"]["season"] == "2026-2027"
    # Saudi Pro League (955) dan Qatar Stars League (825) harus ada di kedua pemetaan
    assert f24["955"]["futbol24_slug"] == "national/Saudi-Arabia/Saudi-Professional-League/2026-2027"
    assert f24["955"]["futbol24_id"] == 86562
    assert g["955"]["goaloo_id"] == 292
    assert g["955"]["season"] == "2026-2027"
    assert f24["825"]["futbol24_slug"] == "national/Qatar/Qatar-Stars-League/2026-2027"
    assert f24["825"]["futbol24_id"] == 86942
    assert g["825"]["goaloo_id"] == 313
    assert g["825"]["season"] == "2026-2027"
    # UAE Pro League (971) harus ada di kedua pemetaan
    assert f24["971"]["futbol24_slug"] == "national/UAE/UAE-Football-League/2026-2027"
    assert f24["971"]["futbol24_id"] == 86922
    assert g["971"]["goaloo_id"] == 301
    assert g["971"]["season"] == "2026-2027"
    # 2. Bundesliga (44) harus ada di kedua pemetaan
    assert f24["44"]["futbol24_slug"] == "national/Germany/2-Bundesliga/2026-2027"
    assert f24["44"]["futbol24_id"] == 87096
    assert g["44"]["goaloo_id"] == 9
    assert g["44"]["season"] == "2026-2027"
    # 9 liga Eropa baru harus ada di kedua pemetaan
    assert f24["34"]["futbol24_slug"] == "national/France/Ligue-1/2026-2027"
    assert f24["34"]["futbol24_id"] == 86807
    assert g["34"]["goaloo_id"] == 11
    assert g["34"]["season"] == "2026-2027"
    assert f24["182"]["futbol24_slug"] == "national/France/Ligue-2/2026-2027"
    assert f24["182"]["futbol24_id"] == 86809
    assert g["182"]["goaloo_id"] == 12
    assert g["182"]["season"] == "2026-2027"
    assert f24["37"]["futbol24_slug"] == "national/Netherlands/Eredivisie/2026-2027"
    assert f24["37"]["futbol24_id"] == 86740
    assert g["37"]["goaloo_id"] == 16
    assert g["37"]["season"] == "2026-2027"
    assert f24["35"]["futbol24_slug"] == "national/Germany/Bundesliga/2026-2027"
    assert f24["35"]["futbol24_id"] == 87084
    assert g["35"]["goaloo_id"] == 8
    assert g["35"]["season"] == "2026-2027"
    assert f24["23"]["futbol24_slug"] == "national/Italy/Serie-A/2026-2027"
    assert f24["23"]["futbol24_id"] == 86646
    assert g["23"]["goaloo_id"] == 34
    assert g["23"]["season"] == "2026-2027"
    assert f24["53"]["futbol24_slug"] == "national/Italy/Serie-B/2026-2027"
    assert f24["53"]["futbol24_id"] == 87719
    assert g["53"]["goaloo_id"] == 40
    assert g["53"]["season"] == "2026-2027"
    assert f24["18"]["futbol24_slug"] == "national/England/Championship/2026-2027"
    assert f24["18"]["futbol24_id"] == 87021
    assert g["18"]["goaloo_id"] == 37
    assert g["18"]["season"] == "2026-2027"
    assert f24["8"]["futbol24_slug"] == "national/Spain/Primera-Division/2026-2027"
    assert f24["8"]["futbol24_id"] == 87086
    assert g["8"]["goaloo_id"] == 31
    assert g["8"]["season"] == "2026-2027"
    assert f24["238"]["futbol24_slug"] == "national/Portugal/Primeira-Liga/2026-2027"
    assert f24["238"]["futbol24_id"] == 87538
    assert g["238"]["goaloo_id"] == 23
    assert g["238"]["season"] == "2026-2027"
    # Peru Liga 1 (406), J1 (196), J2 (402) harus ada di kedua pemetaan
    # J1 memakai slug "J-League", BUKAN "J1-League" (meta "J1-League" kosong)
    assert f24["406"]["futbol24_slug"] == "national/Peru/Liga-1/2026"
    assert f24["406"]["futbol24_id"] == 85068
    assert g["406"]["goaloo_id"] == 242
    assert g["406"]["season"] == "2026"
    assert f24["196"]["futbol24_slug"] == "national/Japan/J-League/2026-2027"
    assert f24["196"]["futbol24_id"] == 86901
    assert g["196"]["goaloo_id"] == 25
    assert g["196"]["season"] == "2026-2027"
    assert f24["402"]["futbol24_slug"] == "national/Japan/J2-League/2026-2027"
    assert f24["402"]["futbol24_id"] == 86902
    assert g["402"]["goaloo_id"] == 284
    assert g["402"]["season"] == "2026-2027"
    # Scotland Premiership (29), Segunda Division (54)
    assert f24["29"]["futbol24_slug"] == "national/Scotland/Premiership/2026-2027"
    assert f24["29"]["futbol24_id"] == 86589
    assert g["29"]["goaloo_id"] == 29
    assert g["29"]["season"] == "2026-2027"
    assert f24["54"]["futbol24_slug"] == "national/Spain/Segunda-Division/2026-2027"
    assert f24["54"]["futbol24_id"] == 87634
    assert g["54"]["goaloo_id"] == 33
    assert g["54"]["season"] == "2026-2027"
    # Turkey Süper Lig (52), Australian Championship (29010), Denmark Superliga (39)
    assert f24["52"]["futbol24_slug"] == "national/Turkiye/Super-Lig/2026-2027"
    assert f24["52"]["futbol24_id"] == 87646
    assert g["52"]["goaloo_id"] == 30
    assert g["52"]["season"] == "2026-2027"
    assert f24["29010"]["futbol24_slug"] == "national/Australia/Australian-Championship/2026"
    assert f24["29010"]["futbol24_id"] == 88813
    assert f24["39"]["futbol24_slug"] == "national/Denmark/Superligaen/2026-2027"
    assert f24["39"]["futbol24_id"] == 86648
    assert g["39"]["goaloo_id"] == 7
    assert g["39"]["season"] == "2026-2027"
    # A-League Men (175)
    assert f24["175"]["futbol24_slug"] == "national/Australia/A-League/2026-2027"
    assert f24["175"]["futbol24_id"] == 87795
    assert g["175"]["goaloo_id"] == 273
    assert g["175"]["season"] == "2026-2027"
    # Premier League Inggris (17) — jangan tertukar dengan Championship (18)
    assert f24["17"]["futbol24_slug"] == "national/England/Premier-League/2026-2027"
    assert f24["17"]["futbol24_id"] == 86959
    assert g["17"]["goaloo_id"] == 36
    assert g["17"]["season"] == "2026-2027"
    assert g["17"]["goaloo_name"] == "ENG PR"
    # Iceland + Australia yang dulu kosong Correct Score/round avg
    assert f24["675"]["futbol24_slug"] == "national/Iceland/1-Division/2026"
    assert f24["675"]["futbol24_id"] == 86096
    assert f24["1260"]["futbol24_slug"] == "national/Australia/NPL-ACT/2026"
    assert f24["1260"]["futbol24_id"] == 85712
    assert g["1260"]["goaloo_id"] == 1063
    assert f24["1268"]["futbol24_slug"] == "national/Australia/NPL-Queensland/2026"
    assert f24["1268"]["futbol24_id"] == 85248
    assert g["1268"]["goaloo_id"] == 1068
    assert f24["1274"]["futbol24_slug"] == "national/Australia/NPL-NNSW/2026"
    assert f24["1274"]["futbol24_id"] == 85239
    # 616 adalah NSW Premier League; Northern NSW yang benar 1453.
    assert g["1274"]["goaloo_id"] == 1453
    assert g["1274"]["goaloo_name"] == "NSW-N TPL"
    # Bekas kode sementara 90001-90007 berkunci kode Sofascore asli
    expected_extra = {
        "247": (86694, 131), "491": (87098, 693), "229": (87004, 221),
        "171": (86774, 159), "187": (87296, 136), "266": (87018, 118),
        "629": (87647, 533),
    }
    for code, (f24_id, goaloo_id) in expected_extra.items():
        assert f24[code]["futbol24_id"] == f24_id
        assert g[code]["goaloo_id"] == goaloo_id
        assert g[code]["season"] == "2026-2027"
    # Honduras (925): futbol24 sejak 2026-12-17 + goaloo; Costa Rica (11535) lengkap
    assert f24["925"]["futbol24_slug"] == "national/Honduras/Liga-Nacional-de-Futbol/2026-2027"
    assert f24["925"]["futbol24_id"] == 87659
    assert g["925"]["goaloo_id"] == 577
    assert g["925"]["season"] == "2026-2027"
    assert f24["11535"]["futbol24_id"] == 86980
    assert g["11535"]["goaloo_id"] == 504
    assert g["11535"]["season"] == "2026-2027"
    assert len(f24) == 136  # + Spain RFEF Group 2 90069 (2026-12-21)
    assert len(g) == 82  # Tunisia/Spain RFEF G1+G2 goaloo belum terverifikasi
    # Tunisia Ligue 1 (984): Correct Score futbol24; round dari makeyourstats,
    # goaloo TUN D1 id belum terbukti sehingga tanpa entri goaloo.
    assert f24["984"]["futbol24_slug"] == "national/Tunisia/Ligue-Professionnelle-1/2026-2027"
    assert f24["984"]["futbol24_id"] == 87904
    assert "984" not in g
    # South Africa Premier League (358): futbol24 + goaloo fallback round
    # (round makeyourstats tidak tersedia: semua fixture round_id null)
    assert f24["358"]["futbol24_slug"] == "national/South-Africa/Premier-Soccer-League/2026-2027"
    assert f24["358"]["futbol24_id"] == 87785
    assert g["358"]["goaloo_id"] == 308
    assert g["358"]["season"] == "2026-2027"
    assert g["358"]["goaloo_name"] == "SAPL D1"
    # Wales Premier League (254): Correct Score futbol24 (slug "Premier",
    # bukan "Premier-League"/"Cymru-Premier" yang 404)
    assert f24["254"]["futbol24_slug"] == "national/Wales/Premier/2026-2027"
    assert f24["254"]["futbol24_id"] == 87183
    # Spain Primera Division RFEF Group 1 (17073): Correct Score
    # futbol24 Grupo-1; round dari makeyourstats. ID/sub-liga goaloo
    # SPA D3 belum terbukti sehingga tanpa entri goaloo.
    assert f24["17073"]["futbol24_slug"] == "national/Spain/Primera-Division-RFEF/2026-2027/Grupo-1"
    assert f24["17073"]["futbol24_id"] == 88244
    assert "17073" not in g
    assert "90068" not in f24 and "90068" not in g
    # Spain RFEF Group 2 (90069 kode kanonis sendiri): CS Grupo-2;
    # round dari makeyourstats, goaloo SPA D3 belum terbukti per grup.
    assert f24["90069"]["futbol24_slug"] == "national/Spain/Primera-Division-RFEF/2026-2027/Grupo-2"
    assert f24["90069"]["futbol24_id"] == 88245
    assert "90069" not in g
    assert "90044" not in f24  # alias lama Wales, tanpa entri duplikat
    # Ettan South punya sub_league_name
    assert g["68"].get("sub_league_name") == "South"
    # tidak ada duplikat id di masing-masing pemetaan
    assert len({v["futbol24_id"] for v in f24.values()}) == len(f24)
    assert len({v["goaloo_id"] for v in g.values()}) == len(g)


# --- refresh gabungan (mock storage + mock fetch) ----------------------------

def _profile_df():
    return pd.DataFrame([{
        "league_code": 11541, "league_name": "Paraguay Division 1",
        "score_combination_distribution": "{}",
        "last_round_avg_goals": 2.5, "prev_round_avg_goals": 2.5,
    }])


def test_refresh_extra_stats_updates_profile():
    storage = MagicMock()
    storage.load_dataframe.return_value = _profile_df()
    saved = {}

    def save(name, df):
        saved["df"] = df.copy()

    storage.save_dataframe.side_effect = save

    fake_dist = {"1:0": 0.2077, "2:1": 0.1769, "Other": 0.0231}
    fake_rounds = {"sub_league": "Clausura",
                   "last_round": {"round": 21, "avg_goals": 3.5, "matches": 6, "total_goals": 21},
                   "prev_round": {"round": 20, "avg_goals": 2.5, "matches": 6, "total_goals": 15}}
    with patch("services.league_extra_stats_fetcher.fetch_correct_score_distribution",
               return_value=(fake_dist, 260, 84493)), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
               side_effect=RuntimeError("mys down")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals",
               return_value=fake_rounds):
        st = refresh_league_extra_stats(storage, 11541)
    assert st["correct_score"] == "updated"
    assert st["cs_total"] == 260
    assert st["round_avg"] == "updated"
    assert st["last_round_avg_goals"] == 3.5
    assert st["prev_round_avg_goals"] == 2.5
    df = saved["df"]
    row = df.iloc[0]
    assert json.loads(row["score_combination_distribution"]) == fake_dist
    assert float(row["last_round_avg_goals"]) == 3.5
    assert float(row["prev_round_avg_goals"]) == 2.5


def test_refresh_extra_stats_no_mapping_is_fail_safe():
    """Liga tanpa pemetaan -> status no_mapping, profil tidak disentuh."""
    storage = MagicMock()
    with patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
               side_effect=ValueError("kompetisi cup")):
        st = refresh_league_extra_stats(storage, 480)  # Copa Sudamericana
    assert st["correct_score"] == "no_mapping"
    assert st["round_avg"] == "no_mapping"
    storage.save_dataframe.assert_not_called()


def test_refresh_extra_stats_fetch_failure_is_fail_safe():
    """Fetch gagal -> status fetch_failed, tidak raise."""
    storage = MagicMock()
    storage.load_dataframe.return_value = _profile_df()
    with patch("services.league_extra_stats_fetcher.fetch_correct_score_distribution",
               side_effect=RuntimeError("boom")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
               side_effect=RuntimeError("boom")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals",
               side_effect=RuntimeError("boom")):
        st = refresh_league_extra_stats(storage, 11541)
    assert st["correct_score"] == "fetch_failed"
    assert st["round_avg"] == "fetch_failed"


# --- makeyourstats round avg (sumber utama sejak 2026-12-10) ----------------

from services.league_extra_stats_fetcher import (
    fetch_round_avg_goals_mys,
    round_avg_from_mys_fixtures,
)


def _mys_fx(round_id, date, h, a, state="FT"):
    return {"round_id": round_id, "starting_at": date, "state": state,
            "scores": {"localteam_score": h, "visitorteam_score": a}}


def test_mys_round_avg_skips_running_playoff_and_small_rounds():
    fixtures = []
    # prev round: 4 match, 10 gol -> 2.5 (round_id lebih besar dari last:
    # urutan harus dari tanggal, bukan ID)
    for i in range(4):
        fixtures.append(_mys_fx(999, f"2026-12-01T1{i}:00:00", 2, 1))
    fixtures[-1]["scores"] = {"localteam_score": 0, "visitorteam_score": 1}
    # last round lengkap: 4 match, 14 gol -> 3.5
    for i in range(4):
        fixtures.append(_mys_fx(111, f"2026-12-08T1{i}:00:00", 3, 1))
    fixtures[-1]["scores"] = {"localteam_score": 1, "visitorteam_score": 1}
    # round berjalan (ada NS) dilewati
    for i in range(4):
        fixtures.append(_mys_fx(222, f"2026-12-15T1{i}:00:00", 5, 5,
                                state="FT" if i else "NS"))
    # playoff round_id null dilewati
    fixtures.append(_mys_fx(None, "2026-12-16T10:00:00", 9, 9))
    # round kecil <4 match dilewati
    for i in range(2):
        fixtures.append(_mys_fx(333, f"2026-12-17T1{i}:00:00", 9, 9))
    res = round_avg_from_mys_fixtures(fixtures)
    assert res["source"] == "makeyourstats"
    assert res["last_round"]["round"] == 111
    assert res["last_round"]["avg_goals"] == 3.5
    assert res["prev_round"]["round"] == 999
    assert res["prev_round"]["avg_goals"] == 2.5


def test_mys_round_avg_none_when_no_complete_round():
    fixtures = [_mys_fx(1, "2026-12-01T10:00:00", 1, 0, state="AWARDED")
                for _ in range(4)]
    assert round_avg_from_mys_fixtures(fixtures) is None


def test_fetch_mys_round_avg_rejects_cup():
    sess = MagicMock()
    sess.get.return_value = _FakeResp({"is_cup": True, "fixtures": []})
    with pytest.raises(ValueError):
        fetch_round_avg_goals_mys(1116, session=sess)


def test_refresh_extra_stats_prefers_mys_over_goaloo():
    storage = MagicMock()
    storage.load_dataframe.return_value = _profile_df()
    saved = {}
    storage.save_dataframe.side_effect = lambda n, df: saved.update(df=df.copy())
    fake_rounds = {"sub_league": "makeyourstats", "source": "makeyourstats",
                   "last_round": {"round": 414018, "avg_goals": 3.4444,
                                  "matches": 9, "total_goals": 31},
                   "prev_round": {"round": 414017, "avg_goals": 2.3333,
                                  "matches": 9, "total_goals": 21}}
    with patch("services.league_extra_stats_fetcher.fetch_correct_score_distribution",
               return_value=({"1:0": 1.0}, 100, 1)), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
               return_value=fake_rounds) as mys, \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals") as goaloo:
        st = refresh_league_extra_stats(storage, 11541)
    mys.assert_called_once()
    goaloo.assert_not_called()
    assert st["round_avg"] == "updated"
    assert st["round_avg_source"] == "makeyourstats"
    assert st["last_round_avg_goals"] == 3.4444
    assert "makeyourstats" in st["detail"]


def test_refresh_extra_stats_falls_back_to_goaloo_when_mys_fails():
    storage = MagicMock()
    storage.load_dataframe.return_value = _profile_df()
    storage.save_dataframe.side_effect = lambda n, df: None
    fake_rounds = {"sub_league": "Clausura",
                   "last_round": {"round": 21, "avg_goals": 3.5,
                                  "matches": 6, "total_goals": 21},
                   "prev_round": {"round": 20, "avg_goals": 2.5,
                                  "matches": 6, "total_goals": 15}}
    with patch("services.league_extra_stats_fetcher.fetch_correct_score_distribution",
               return_value=({"1:0": 1.0}, 100, 1)), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
               side_effect=RuntimeError("mys down")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals",
               return_value=fake_rounds):
        st = refresh_league_extra_stats(storage, 11541)
    assert st["round_avg"] == "updated"
    assert st["round_avg_source"] == "goaloo"
    assert "goaloo" in st["detail"] and "mys down" in st["detail"]


# --- fallback round avg mingguan (Ery 2026-12-23) ---------------------------

from datetime import date as _date

from services.league_extra_stats_fetcher import (
    WEEKLY_ROUND_FALLBACK_CODES,
    fetch_round_avg_goals_mys_weekly,
    weekly_round_avg_from_mys_fixtures,
)


def test_weekly_round_avg_calendar_weeks_skip_thin_and_current():
    fixtures = []
    # prev pekan layak Senin 2026-11-23: 4 match, 10 gol -> 2.5
    for i in range(4):
        fixtures.append(_mys_fx(None, f"2026-11-2{3+i}T10:00:00", 2, 1))
    fixtures[-1]["scores"] = {"localteam_score": 0, "visitorteam_score": 1}
    # last pekan layak Senin 2026-11-30: 5 match (termasuk FT_PEN), 15 gol
    for i in range(5):
        fixtures.append(_mys_fx(None, f"2026-12-0{1+i}T10:00:00", 2, 1,
                                state="FT_PEN" if i == 0 else "FT"))
    # pekan final tipis 1 match sesudahnya dilewati (<4)
    fixtures.append(_mys_fx(None, "2026-12-12T10:00:00", 1, 0))
    # pekan berjalan (today Rabu 2026-12-23, Senin 2026-12-21) dilewati
    for i in range(4):
        fixtures.append(_mys_fx(None, f"2026-12-2{1+i}T10:00:00", 9, 9))
    # belum selesai tidak dihitung
    fixtures.append(_mys_fx(None, "2026-12-03T10:00:00", 9, 9,
                            state="POSTPONED"))
    res = weekly_round_avg_from_mys_fixtures(
        fixtures, today=_date(2026, 12, 23))
    assert res["source"] == "makeyourstats-mingguan"
    assert res["last_round"]["week_start"] == "2026-11-30"
    assert res["last_round"]["week_end"] == "2026-12-06"
    assert res["last_round"]["matches"] == 5
    assert res["last_round"]["avg_goals"] == 3.0
    assert res["prev_round"]["week_start"] == "2026-11-23"
    assert res["prev_round"]["avg_goals"] == 2.5


def test_weekly_round_avg_none_when_only_thin_weeks():
    fixtures = [_mys_fx(None, "2026-12-12T10:00:00", 1, 0),
                _mys_fx(None, "2026-12-05T10:00:00", 2, 0)]
    assert weekly_round_avg_from_mys_fixtures(
        fixtures, today=_date(2026, 12, 23)) is None


def test_weekly_fallback_codes_exactly_four_leagues():
    assert WEEKLY_ROUND_FALLBACK_CODES == frozenset(
        {"242", "358", "1260", "29010"})


def test_fetch_weekly_does_not_reject_cup_label():
    # 1260/29010 berlabel cup di MYS; Ery eksplisit meminta dicoba.
    fixtures = [_mys_fx(None, f"2026-11-2{3+i}T10:00:00", 2, 1)
                for i in range(4)]
    sess = MagicMock()
    sess.get.return_value = _FakeResp(
        {"is_cup": True, "fixtures": fixtures})
    res = fetch_round_avg_goals_mys_weekly(3526, session=sess)
    assert res["source"] == "makeyourstats-mingguan"
    assert res["last_round"]["matches"] == 4


def test_refresh_weekly_fallback_only_for_listed_league():
    storage = MagicMock()
    df = _profile_df()
    df.loc[0, "league_code"] = 242
    storage.load_dataframe.return_value = df
    storage.save_dataframe.side_effect = lambda n, d: None
    fake_weekly = {"sub_league": "mingguan Senin-Minggu (UTC)",
                   "source": "makeyourstats-mingguan",
                   "last_round": {"round": "2026-11-30", "avg_goals": 3.2857,
                                  "matches": 7, "total_goals": 23},
                   "prev_round": {"round": "2026-11-23", "avg_goals": 2.8182,
                                  "matches": 11, "total_goals": 31}}
    with patch("services.league_extra_stats_fetcher.fetch_correct_score_distribution",
               return_value=({"1:0": 1.0}, 100, 1)), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
               side_effect=RuntimeError("tidak ada round lengkap")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals",
               side_effect=RuntimeError("403")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys_weekly",
               return_value=fake_weekly) as weekly:
        st = refresh_league_extra_stats(storage, 242)
    weekly.assert_called_once()
    assert st["round_avg"] == "updated"
    assert st["round_avg_source"] == "makeyourstats-mingguan"
    assert st["last_round_avg_goals"] == 3.2857
    assert st["prev_round_avg_goals"] == 2.8182
    assert "mingguan" in st["detail"]


def test_refresh_weekly_fallback_not_used_for_other_leagues():
    storage = MagicMock()
    storage.load_dataframe.return_value = _profile_df()
    storage.save_dataframe.side_effect = lambda n, d: None
    with patch("services.league_extra_stats_fetcher.fetch_correct_score_distribution",
               return_value=({"1:0": 1.0}, 100, 1)), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
               side_effect=RuntimeError("mys down")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals",
               side_effect=RuntimeError("403")), \
         patch("services.league_extra_stats_fetcher.fetch_round_avg_goals_mys_weekly") as weekly:
        st = refresh_league_extra_stats(storage, 11541)
    weekly.assert_not_called()
    assert st["round_avg"] == "fetch_failed"
