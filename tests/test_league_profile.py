# tests/test_league_profile.py — Anti-duplikat kode liga (upsert) di add_new_league.
#
# Aturan: kode liga (Sofascore) unik di profil. Bila "Tambah Liga Baru"
# dipanggil dengan kode yang sudah ada, baris lama DIPERBARUI dengan nilai
# baru (bukan ditambah baris kedua) — konsisten dengan auto-refresh saat
# upload yang sudah memperbarui liga yang ada. Data akumulasi
# (total_matches, distribusi skor, prev/last round) dipertahankan.
import json
import shutil

import pandas as pd
import pytest

from services.league_profile import add_new_league
from services.league_stats_fetcher import refresh_league_profile
from services.resource_registry import ResourceRegistry
from services.storage import LocalStorageProvider

PROFILE_COLUMNS = [
    "league_code", "league_name", "league_avg_goals", "league_over25_pct",
    "league_btts_pct", "league_under35_pct", "eg_p25", "eg_p75",
    "btts_p25", "btts_p75", "ht0_p25", "ht0_p75",
    "ev_over_threshold", "ev_under_threshold", "total_matches",
    "btts_threshold", "home_win_pct", "away_win_pct", "draw_pct",
    "score_combination_distribution", "home_avg_goals", "away_avg_goals",
    "prev_round_avg_goals", "last_round_avg_goals",
]

# Statistik fetch (bentuk yang sama dengan PARAGUAY_STATS di
# test_league_stats_fetcher.py) untuk uji upsert jalur auto-refresh.
STATS = {
    "total_games": 251, "home_win": 41, "away_win": 32, "draw": 27,
    "avg_goals": 2.46, "home_avg_goals": 1.33, "away_avg_goals": 1.13,
    "btts": 51, "o05": 91, "o15": 71, "o25": 47, "o35": 22,
}


class FakeSession:
    def __init__(self):
        self.invalidated = False

    def invalidate_league_profile_cache(self):
        self.invalidated = True


def _row(code, name, avg=2.5, over25=0.5, btts=0.5, under35=0.7,
         total=100, cs='{"1:0": 0.15, "Other": 0.85}',
         home_avg=1.3, away_avg=1.2, prev=2.0, last=3.0):
    return {
        "league_code": code, "league_name": name,
        "league_avg_goals": avg, "league_over25_pct": over25,
        "league_btts_pct": btts, "league_under35_pct": under35,
        "eg_p25": 0.0, "eg_p75": 0.0, "btts_p25": 0.0, "btts_p75": 0.0,
        "ht0_p25": 0.0, "ht0_p75": 0.0,
        "ev_over_threshold": 0.01, "ev_under_threshold": 0.02,
        "total_matches": total, "btts_threshold": 0.22,
        "home_win_pct": 0.44, "away_win_pct": 0.32, "draw_pct": 0.24,
        "score_combination_distribution": cs,
        "home_avg_goals": home_avg, "away_avg_goals": away_avg,
        "prev_round_avg_goals": prev, "last_round_avg_goals": last,
    }


def _provider(tmp_path, rows):
    prov = LocalStorageProvider(tmp_path)
    prov.save_dataframe(
        ResourceRegistry.LEAGUE_PROFILE,
        pd.DataFrame(rows, columns=PROFILE_COLUMNS))
    return prov


def _redirect_round_config(tmp_path, monkeypatch):
    # add_new_league menulis league_round_config.json ke BASE_DIR;
    # arahkan ke tmp supaya tidak menyentuh file repo.
    monkeypatch.setattr("services.league_profile.BASE_DIR", tmp_path)


class TestAddNewLeagueUpsert:
    def test_add_existing_code_updates_in_place(self, tmp_path, monkeypatch):
        _redirect_round_config(tmp_path, monkeypatch)
        prov = _provider(tmp_path, [
            _row(955, "Pro League", avg=2.97, over25=0.56, btts=0.53,
                 under35=0.62, total=117),
            _row(825, "Stars League", avg=3.60, total=68),
        ])
        ok, msg = add_new_league(
            955, "Saudi Pro League", 3.10, 0.60, 0.55, 0.58,
            18, 9, prov, prov)
        assert ok is True
        assert "sudah ada" in msg and "diperbarui" in msg
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        # Jumlah baris tetap — tidak ada baris duplikat.
        assert len(df) == 2
        assert (df["league_code"] == 955).sum() == 1
        row = df[df["league_code"] == 955].iloc[0]
        # Kolom yang diisi form diperbarui ke nilai baru.
        assert row["league_name"] == "Saudi Pro League"
        assert float(row["league_avg_goals"]) == pytest.approx(3.10)
        assert float(row["league_over25_pct"]) == pytest.approx(0.60)
        assert float(row["league_btts_pct"]) == pytest.approx(0.55)
        assert float(row["league_under35_pct"]) == pytest.approx(0.58)
        # Data akumulasi dipertahankan, bukan direset.
        assert int(row["total_matches"]) == 117
        assert row["score_combination_distribution"] == '{"1:0": 0.15, "Other": 0.85}'
        assert float(row["last_round_avg_goals"]) == pytest.approx(3.0)
        assert float(row["home_avg_goals"]) == pytest.approx(1.3)
        # Liga lain tidak tersentuh.
        other = df[df["league_code"] == 825].iloc[0]
        assert float(other["league_avg_goals"]) == pytest.approx(3.60)
        # Round config ikut ter-update (upsert).
        cfg = json.loads((tmp_path / "league_round_config.json").read_text())
        assert cfg["955"] == {"teams": 18, "matches_per_round": 9}

    def test_add_new_code_appends_one_row(self, tmp_path, monkeypatch):
        _redirect_round_config(tmp_path, monkeypatch)
        prov = _provider(tmp_path, [_row(955, "Pro League")])
        ok, msg = add_new_league(
            825, "Stars League", 3.60, 0.71, 0.63, 0.46,
            12, 6, prov, prov)
        assert ok is True
        assert msg == "Liga baru berhasil ditambahkan."
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        assert len(df) == 2
        row = df[df["league_code"] == 825].iloc[0]
        assert row["league_name"] == "Stars League"
        assert float(row["league_avg_goals"]) == pytest.approx(3.60)
        assert int(row["total_matches"]) == 0  # liga baru mulai dari 0
        cfg = json.loads((tmp_path / "league_round_config.json").read_text())
        assert cfg["825"] == {"teams": 12, "matches_per_round": 6}

    def test_add_existing_code_removes_preexisting_duplicate(
            self, tmp_path, monkeypatch):
        _redirect_round_config(tmp_path, monkeypatch)
        # Profil rusak: dua baris dengan kode yang sama (dari sebelum
        # aturan upsert). Sekali tambah ulang, hanya satu baris tersisa.
        prov = _provider(tmp_path, [
            _row(955, "Pro League", avg=2.97, total=117),
            _row(955, "Pro League (duplikat)", avg=2.50, total=50),
        ])
        ok, _ = add_new_league(
            955, "Saudi Pro League", 3.10, 0.60, 0.55, 0.58,
            18, 9, prov, prov)
        assert ok is True
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        assert len(df) == 1
        assert (df["league_code"] == 955).sum() == 1
        assert float(df.iloc[0]["league_avg_goals"]) == pytest.approx(3.10)
        assert int(df.iloc[0]["total_matches"]) == 117


class TestAutoRefreshUpsert:
    def test_refresh_existing_league_does_not_duplicate(
            self, tmp_path, monkeypatch):
        # Regresi untuk nyaris-duplikat 955/825: refresh liga yang sudah
        # ada tidak boleh menambah baris kedua.
        shutil.copy(
            "/home/hatch/workspace/football-ai-db-review/football-ai-db-main/profil_league.csv",
            tmp_path / "profil_league.csv")
        prov = LocalStorageProvider(tmp_path)
        sess = FakeSession()
        before = len(prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE))
        monkeypatch.setattr(
            "services.league_stats_fetcher.fetch_league_stats",
            lambda url: dict(STATS))
        monkeypatch.setattr(
            "services.league_extra_stats_fetcher.refresh_league_extra_stats",
            lambda storage, code, session=None: {"status": "skipped"})
        mapping = {"11539": {"makeyourstats_url": "https://example.invalid/x",
                             "league_name": "Liga BetPlay"}}
        mp = tmp_path / "map.json"
        mp.write_text(json.dumps(mapping))
        res = refresh_league_profile(prov, 11539, sess, mapping_file=mp)
        assert res["status"] in ("refreshed", "unchanged")
        df = prov.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
        assert len(df) == before
        assert (df["league_code"] == 11539).sum() == 1
