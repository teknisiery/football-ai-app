"""Checkpoint, deadline/resume, provenance, dan timeout update liga massal."""
import copy
import json
import time
from pathlib import Path

import pandas as pd
import pytest

from services.league_stats_fetcher import (
    fetch_league_stats, refresh_all_league_profiles, refresh_league_profile)
from services.resource_registry import OPTIONAL_RESOURCES, ResourceRegistry


STATS = {
    "total_games": 100, "home_win": 40, "away_win": 30, "draw": 30,
    "avg_goals": 2.5, "home_avg_goals": 1.4, "away_avg_goals": 1.1,
    "btts": 50, "o25": 50, "o35": 25,
}


def _profile(codes):
    return pd.DataFrame([{
        "league_code": code,
        "league_name": f"Liga {code}",
        "total_matches": 90,
        "league_avg_goals": 2.4,
        "league_over25_pct": 0.45,
        "league_btts_pct": 0.45,
        "league_under35_pct": 0.7,
        "home_win_pct": 0.4,
        "draw_pct": 0.3,
        "away_win_pct": 0.3,
        "home_avg_goals": 1.3,
        "away_avg_goals": 1.1,
        "score_combination_distribution": "{}",
        "prev_round_avg_goals": 2.4,
        "last_round_avg_goals": 2.4,
    } for code in codes])


class FakeStorage:
    def __init__(self, profile):
        self.profile = profile.copy()
        self.checkpoint = {}
        self.checkpoint_saves = []

    def exists(self, resource):
        if resource == ResourceRegistry.LEAGUE_PROFILE:
            return True
        if resource == ResourceRegistry.LEAGUE_REFRESH_CHECKPOINT:
            return bool(self.checkpoint)
        return False

    def load_dataframe(self, resource):
        assert resource == ResourceRegistry.LEAGUE_PROFILE
        return self.profile.copy()

    def save_dataframe(self, resource, df):
        assert resource == ResourceRegistry.LEAGUE_PROFILE
        self.profile = df.copy()

    def load_json(self, resource):
        assert resource == ResourceRegistry.LEAGUE_REFRESH_CHECKPOINT
        return copy.deepcopy(self.checkpoint)

    def save_json(self, resource, data):
        assert resource == ResourceRegistry.LEAGUE_REFRESH_CHECKPOINT
        self.checkpoint = copy.deepcopy(data)
        self.checkpoint_saves.append(copy.deepcopy(data))


class LegacyStorage:
    """Storage lama tanpa resource/method JSON checkpoint."""

    def __init__(self, profile):
        self.profile = profile.copy()

    def exists(self, resource):
        return resource == ResourceRegistry.LEAGUE_PROFILE

    def load_dataframe(self, resource):
        return self.profile.copy()

    def save_dataframe(self, resource, df):
        self.profile = df.copy()


def _stub_main(monkeypatch, calls, fail_ids=(), delay=0.0):
    def fake(entry, timeout=None, allow_scrape_fallback=True):
        calls.append({
            "id": entry.get("makeyourstats_id"),
            "timeout": timeout,
            "allow_scrape_fallback": allow_scrape_fallback,
        })
        if delay:
            time.sleep(delay)
        if entry.get("makeyourstats_id") in fail_ids:
            raise ConnectionError("main down")
        return dict(STATS)

    monkeypatch.setattr(
        "services.league_stats_fetcher.fetch_entry_stats", fake)


def test_checkpoint_partial_deadline_then_resume_only_remaining(monkeypatch):
    storage = FakeStorage(_profile([101, 102, 103]))
    calls = []
    fake_clock = [0.0]

    def fake_main(entry, timeout=None, allow_scrape_fallback=True):
        calls.append({"id": entry.get("makeyourstats_id")})
        fake_clock[0] += 0.02
        return dict(STATS)

    monkeypatch.setattr(
        "services.league_stats_fetcher.fetch_entry_stats", fake_main)
    monkeypatch.setattr(
        "services.league_stats_fetcher.time.monotonic",
        lambda: fake_clock[0])
    sources = {str(code): {"makeyourstats_id": code, "league_name": f"L{code}"}
               for code in (101, 102, 103)}

    first = refresh_all_league_profiles(
        storage, sources=sources, futbol24_sources={}, goaloo_sources={},
        save_every=1, deadline_seconds=0.05)

    assert first["status"] == "partial"
    assert first["processed_codes"] == [101, 102]
    assert first["remaining_codes"] == [103]
    assert first["checkpoint_saved"] is True
    assert storage.checkpoint["status"] == "partial"
    assert storage.checkpoint["remaining_codes"] == [103]
    assert storage.checkpoint["summary"]["processed"] == 2
    assert storage.checkpoint["summary"]["remaining"] == 1
    assert any(save["status"] == "running"
               and save["processed_codes"] == [101]
               for save in storage.checkpoint_saves)

    calls.clear()
    second = refresh_all_league_profiles(
        storage, sources=sources, futbol24_sources={}, goaloo_sources={},
        save_every=1, deadline_seconds=None)

    assert second["status"] == "done"
    assert second["resumed"] is True
    assert second["resumed_remaining"] == 1
    assert second["total"] == 3
    assert second["processed_codes"] == [101, 102, 103]
    assert second["remaining_codes"] == []
    assert [call["id"] for call in calls] == [103]
    assert storage.checkpoint["status"] == "done"
    assert storage.checkpoint["remaining_codes"] == []


def test_provenance_only_for_successful_components(monkeypatch):
    storage = FakeStorage(_profile([201, 202, 203]))
    calls = []
    _stub_main(monkeypatch, calls, fail_ids=(202,))
    sources = {
        "201": {"makeyourstats_id": 201, "league_name": "Liga 201"},
        "202": {"makeyourstats_id": 202, "league_name": "Liga 202"},
    }
    futbol24 = {"201": {"futbol24_slug": "a/b"},
                "202": {"futbol24_slug": "c/d"}}
    goaloo = {"201": {"goaloo_id": 1, "season": "2026"},
              "202": {"goaloo_id": 2, "season": "2026"}}

    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.fetch_correct_score_distribution",
        lambda slug, timeout=None: ({"1:0": 1.0}, 100, 9))

    def round_mys(mys_id, timeout=None):
        if mys_id == 202:
            raise ConnectionError("mys round down")
        return {"last_round": {"avg_goals": 2.8},
                "prev_round": {"avg_goals": 2.6}}

    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
        round_mys)
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.fetch_round_avg_goals",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ConnectionError("goaloo down")))

    report = refresh_all_league_profiles(
        storage, sources=sources, futbol24_sources=futbol24,
        goaloo_sources=goaloo, deadline_seconds=None)
    assert report["status"] == "done"

    rows = {int(row.league_code): row
            for row in storage.profile.itertuples()}
    assert rows[201].league_stats_main_status == "updated"
    assert rows[201].league_stats_main_updated_at.endswith("Z")
    assert rows[201].league_stats_cs_status == "updated"
    assert rows[201].league_stats_cs_updated_at.endswith("Z")
    assert rows[201].league_stats_round_status == "updated"
    assert rows[201].league_stats_round_updated_at.endswith("Z")
    assert rows[201].league_stats_round_source == "makeyourstats"
    assert rows[201].league_stats_updated_at.endswith("Z")

    assert rows[202].league_stats_main_status == "fetch_failed"
    assert rows[202].league_stats_main_updated_at == ""
    assert rows[202].league_stats_cs_status == "updated"
    assert rows[202].league_stats_cs_updated_at.endswith("Z")
    assert rows[202].league_stats_round_status == "fetch_failed"
    assert rows[202].league_stats_round_updated_at == ""
    assert rows[202].league_stats_round_source == ""
    assert rows[202].league_stats_updated_at.endswith("Z")

    assert rows[203].league_stats_main_status == "no_mapping"
    assert rows[203].league_stats_cs_status == "no_mapping"
    assert rows[203].league_stats_round_status == "no_mapping"
    assert rows[203].league_stats_main_updated_at == ""
    assert rows[203].league_stats_cs_updated_at == ""
    assert rows[203].league_stats_round_updated_at == ""
    assert rows[203].league_stats_updated_at == ""


def test_bulk_timeout_10_and_no_scrape_fallback(monkeypatch):
    storage = FakeStorage(_profile([301]))
    main_calls = []
    _stub_main(monkeypatch, main_calls)
    extra_calls = []

    def cs(slug, timeout=None):
        extra_calls.append(("cs", timeout))
        return {"1:0": 1.0}, 100, 9

    def round_mys(mys_id, timeout=None):
        extra_calls.append(("round_mys", timeout))
        return {"last_round": {"avg_goals": 2.8},
                "prev_round": {"avg_goals": 2.6}}

    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.fetch_correct_score_distribution",
        cs)
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
        round_mys)

    report = refresh_all_league_profiles(
        storage,
        sources={"301": {"makeyourstats_id": 301, "league_name": "Liga 301"}},
        futbol24_sources={"301": {"futbol24_slug": "a/b"}},
        goaloo_sources={"301": {"goaloo_id": 1, "season": "2026"}},
        deadline_seconds=None)

    assert report["status"] == "done"
    assert main_calls == [{
        "id": 301, "timeout": 10, "allow_scrape_fallback": False}]
    assert extra_calls == [("cs", 10), ("round_mys", 10)]


class _Response:
    def __init__(self, payload=None, status=200):
        self._payload = payload
        self.status_code = status
        self.text = "<html>scrape</html>"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _HttpSession:
    def __init__(self):
        self.headers = {}
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, timeout))
        if "api.makeyourstats.com" in url:
            return _Response(status=403)
        return _Response(status=200)


def test_fetch_league_stats_bulk_never_scrapes():
    session = _HttpSession()
    with pytest.raises(RuntimeError, match="fallback scrape dilewati"):
        fetch_league_stats(
            "https://makeyourstats.com/football/league/x/y/123",
            session=session, timeout=10, allow_scrape_fallback=False)
    assert session.calls == [
        ("https://api.makeyourstats.com/api/v2/leagues/123", 10)]


def test_extra_fetch_functions_forward_timeout():
    from services.league_extra_stats_fetcher import (
        fetch_correct_score_distribution, fetch_round_avg_goals,
        fetch_round_avg_goals_mys)

    class Session:
        def __init__(self, responses):
            self.headers = {}
            self.responses = list(responses)
            self.timeouts = []

        def get(self, url, params=None, headers=None, timeout=None):
            self.timeouts.append(timeout)
            return self.responses.pop(0)

    cs_session = Session([
        _Response({"id": 1, "expire": 2, "sign": "x"}),
        _Response([{"score": "1-0", "value": 1}]),
    ])
    fetch_correct_score_distribution("a/b", session=cs_session, timeout=10)
    assert cs_session.timeouts == [10, 10]

    goaloo_payload = {
        "SubLeagueInfo": [[1, "League", 1, 1, 1, 0, 1, 1, 0, 0, 0]],
        "ScheduleList": {"sub_1": {"R_1": [
            [i, "L", -1, "2026-12-01 20:00", 1, 2, "1-0", "0-0"]
            for i in range(4)]}},
    }

    class GoalooResponse(_Response):
        content = json.dumps(goaloo_payload).encode()

    goaloo_session = Session([GoalooResponse()])
    fetch_round_avg_goals(1, "2026", session=goaloo_session, timeout=10)
    assert goaloo_session.timeouts == [10]

    fixtures = [{
        "round_id": 1, "starting_at": "2026-12-01T20:00:00",
        "state": "FT",
        "scores": {"localteam_score": 1, "visitorteam_score": 0},
    } for _ in range(4)]
    mys_session = Session([_Response({"fixtures": fixtures})])
    fetch_round_avg_goals_mys(123, session=mys_session, timeout=10)
    assert mys_session.timeouts == [10]


def test_legacy_storage_without_checkpoint_json_does_not_crash(monkeypatch):
    storage = LegacyStorage(_profile([401]))
    calls = []
    _stub_main(monkeypatch, calls)
    report = refresh_all_league_profiles(
        storage,
        sources={"401": {"makeyourstats_id": 401, "league_name": "Liga 401"}},
        futbol24_sources={}, goaloo_sources={}, deadline_seconds=None)
    assert report["status"] == "done"
    assert report["checkpoint_saved"] is False
    assert report["checkpoint_error"] is None


def test_checkpoint_resource_is_optional_json():
    resource = ResourceRegistry.LEAGUE_REFRESH_CHECKPOINT
    assert resource.id in OPTIONAL_RESOURCES
    assert resource.serializer == "json"
    assert resource.default_filename == "league_refresh_checkpoint.json"


def test_alias_row_is_stamped_without_canonical_duplicate(monkeypatch):
    storage = FakeStorage(_profile([90001]))
    calls = []
    _stub_main(monkeypatch, calls)
    report = refresh_all_league_profiles(
        storage,
        sources={"247": {"makeyourstats_id": 229,
                         "country": "Bulgaria", "league_name": "Parva Liga"}},
        futbol24_sources={}, goaloo_sources={}, deadline_seconds=None)
    assert [r["league_code"] for r in report["results"]] == [247]
    assert (storage.profile["league_code"] == 90001).sum() == 1
    assert not (storage.profile["league_code"] == 247).any()
    row = storage.profile.iloc[0]
    assert row["league_stats_main_status"] == "updated"
    assert str(row["league_stats_main_updated_at"]).endswith("Z")


def test_single_refresh_records_main_provenance(monkeypatch, tmp_path):
    storage = FakeStorage(_profile([501]))
    calls = []
    _stub_main(monkeypatch, calls)
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.refresh_league_extra_stats",
        lambda storage, league_code, session=None, request_timeout=None: {
            "correct_score": "no_mapping", "round_avg": "no_mapping",
            "detail": "stub"})
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({
        "501": {"makeyourstats_id": 501, "league_name": "Liga 501"}}))
    result = refresh_league_profile(
        storage, 501, mapping_file=mapping, request_timeout=10,
        allow_scrape_fallback=False)
    assert result["status"] == "refreshed"
    assert calls[0]["timeout"] == 10
    assert calls[0]["allow_scrape_fallback"] is False
    row = storage.profile.iloc[0]
    assert row["league_stats_main_status"] == "updated"
    assert str(row["league_stats_main_updated_at"]).endswith("Z")
    assert str(row["league_stats_updated_at"]).endswith("Z")


def test_single_refresh_failure_records_status_without_timestamp(
        monkeypatch, tmp_path):
    storage = FakeStorage(_profile([502]))
    calls = []
    _stub_main(monkeypatch, calls, fail_ids=(502,))
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.refresh_league_extra_stats",
        lambda storage, league_code, session=None, request_timeout=None: {
            "correct_score": "no_mapping", "round_avg": "fetch_failed",
            "detail": "stub"})
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({
        "502": {"makeyourstats_id": 502, "league_name": "Liga 502"}}))
    result = refresh_league_profile(storage, 502, mapping_file=mapping)
    assert result["status"] == "fetch_failed"
    row = storage.profile.iloc[0]
    assert row["league_stats_main_status"] == "fetch_failed"
    assert row["league_stats_main_updated_at"] == ""
    assert row["league_stats_updated_at"] == ""


def test_ui_reports_partial_not_done():
    app_text = Path("app.py").read_text(encoding="utf-8")
    assert "Deadline total 45 menit" in app_text
    assert "checkpoint laporan" in app_text
    assert "Update parsial (belum selesai)" in app_text
    assert "Sisa {_remaining} liga tercatat di checkpoint" in app_text
    assert "Prosesnya beberapa menit" not in app_text


def test_bulk_weekly_fallback_source_and_provenance(monkeypatch):
    # Regresi 2026-12-23: jalur massal melewatkan fallback mingguan
    # empat liga dan laporan tidak membawa sumber round sebenarnya.
    storage = FakeStorage(_profile([242]))
    calls = []
    _stub_main(monkeypatch, calls)
    sources = {"242": {"makeyourstats_id": 779, "league_name": "MLS"}}
    goaloo = {"242": {"goaloo_id": 21, "season": "2026"}}
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.fetch_round_avg_goals_mys",
        lambda mys_id, timeout=None: (_ for _ in ()).throw(
            ValueError("tidak ada round lengkap")))
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher.fetch_round_avg_goals",
        lambda *a, **k: (_ for _ in ()).throw(ConnectionError("403")))
    monkeypatch.setattr(
        "services.league_extra_stats_fetcher."
        "fetch_round_avg_goals_mys_weekly",
        lambda mys_id, timeout=None: {
            "last_round": {"avg_goals": 3.2857},
            "prev_round": {"avg_goals": 2.8182},
            "source": "makeyourstats-mingguan"})
    report = refresh_all_league_profiles(
        storage, sources=sources, futbol24_sources={},
        goaloo_sources=goaloo, deadline_seconds=None)
    res = report["results"][0]
    assert res["round_avg"] == "updated"
    assert res["round_avg_source"] == "makeyourstats-mingguan"
    assert "makeyourstats-mingguan" in res["detail"]
    row = storage.profile.iloc[0]
    assert row["league_stats_round_source"] == "makeyourstats-mingguan"
    assert row["league_stats_round_status"] == "updated"
    assert abs(row["last_round_avg_goals"] - 3.2857) < 1e-9
    assert abs(row["prev_round_avg_goals"] - 2.8182) < 1e-9
    assert storage.checkpoint["results"][0]["round_avg_source"] == \
        "makeyourstats-mingguan"


def test_manual_round_provenance_label():
    from services.league_stats_fetcher import (
        round_source_label, stamp_league_provenance)
    df = _profile([242])
    mask = df["league_code"] == 242
    stamp_league_provenance(df, mask, "round_avg", "updated",
                            source="makeyourstats-mingguan")
    assert df.iloc[0]["league_stats_round_source"] == \
        "makeyourstats-mingguan"
    stamp_league_provenance(df, mask, "round_avg", "updated",
                            source="manual")
    assert df.iloc[0]["league_stats_round_source"] == "manual"
    assert round_source_label("manual") == "manual"
    assert round_source_label("") == "sumber tidak tercatat"
    assert round_source_label(float("nan")) == "sumber tidak tercatat"
