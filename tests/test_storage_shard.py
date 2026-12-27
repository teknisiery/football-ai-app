import base64
import json

import pandas as pd
import pytest

from services.resource_registry import Resource
from services.storage import GitHubStorageProvider, LocalStorageProvider

HISTORY = Resource("history", "dataframe", "csv", "history_ou.csv")


def _provider(tmp_path):
    provider = LocalStorageProvider(base_dir=tmp_path)
    provider.SHARD_THRESHOLD_BYTES = 200
    provider.SHARD_MAX_PART_BYTES = 500
    provider.SHARD_ROWS_PER_PART = 2
    return provider


def test_shard_roundtrip_manifest_dan_legacy_beku(tmp_path):
    provider = _provider(tmp_path)
    legacy = pd.DataFrame({"match_uid": ["old"], "summary_json": ["{}"]})
    legacy.to_csv(tmp_path / "history_ou.csv", index=False)
    df = pd.DataFrame({
        "match_uid": [f"m{i}" for i in range(5)],
        "summary_json": [json.dumps({"x": "y" * 80})] * 5,
    })
    provider.save_dataframe(HISTORY, df)
    manifest = json.loads((tmp_path / "history_ou.parts.json").read_text())
    assert manifest["rows"] == 5
    assert len(manifest["parts"]) == 3
    assert all(p["bytes"] <= 500 for p in manifest["parts"])
    pd.testing.assert_frame_equal(provider.load_dataframe(HISTORY), df)
    # File legacy tidak ditimpa: snapshot kompatibilitas beku.
    assert pd.read_csv(tmp_path / "history_ou.csv")["match_uid"].tolist() == ["old"]
    assert provider.exists(HISTORY)


def test_shard_hanya_part_berubah_dan_obsolete_dihapus(tmp_path):
    provider = _provider(tmp_path)
    df = pd.DataFrame({"match_uid": [f"m{i}" for i in range(6)],
                       "v": ["x" * 60] * 6})
    provider.save_dataframe(HISTORY, df)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.part*.csv")}
    df2 = df.iloc[:3].copy()
    df2.loc[df2.index[-1], "v"] = "z" * 60
    provider.save_dataframe(HISTORY, df2)
    after = {p.name: p.read_bytes() for p in tmp_path.glob("*.part*.csv")}
    assert set(after) == {"history_ou.part001.csv", "history_ou.part002.csv"}
    assert after["history_ou.part001.csv"] == before["history_ou.part001.csv"]
    pd.testing.assert_frame_equal(provider.load_dataframe(HISTORY), df2)


def test_shard_korup_gagal_tertutup_bukan_kosong(tmp_path):
    provider = _provider(tmp_path)
    df = pd.DataFrame({"match_uid": ["a", "b", "c"], "v": ["x" * 80] * 3})
    provider.save_dataframe(HISTORY, df)
    part = tmp_path / "history_ou.part001.csv"
    part.write_bytes(part.read_bytes() + b"rusak")
    with pytest.raises(RuntimeError, match="Checksum"):
        provider.load_dataframe(HISTORY)


def test_legacy_tanpa_manifest_tetap_terbaca(tmp_path):
    provider = _provider(tmp_path)
    df = pd.DataFrame({"match_uid": ["a"], "v": [1]})
    df.to_csv(tmp_path / "history_ou.csv", index=False)
    pd.testing.assert_frame_equal(provider.load_dataframe(HISTORY), df)


class _Resp:
    def __init__(self, payload=None, status=200, content=b""):
        self._payload = payload or {}
        self.status_code = status
        self.content = content
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


def test_github_shard_satu_commit_atomik(monkeypatch):
    provider = GitHubStorageProvider("o", "db", "main", "token")
    provider.SHARD_THRESHOLD_BYTES = 200
    provider.SHARD_MAX_PART_BYTES = 500
    provider.SHARD_ROWS_PER_PART = 2
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(("GET", url, None))
        if url.endswith("history_ou.parts.json?ref=main"):
            return _Resp(status=404)
        if "/git/refs/" in url:
            return _Resp({"object": {"sha": "commit1"}})
        if "/git/commits/" in url:
            return _Resp({"tree": {"sha": "tree1"}})
        raise AssertionError(url)

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(("POST", url, json))
        if url.endswith("/git/blobs"):
            return _Resp({"sha": f"blob{len(calls)}"}, 201)
        if url.endswith("/git/trees"):
            return _Resp({"sha": "tree2"}, 201)
        if url.endswith("/git/commits"):
            return _Resp({"sha": "commit2"}, 201)
        raise AssertionError(url)

    def fake_patch(url, headers=None, json=None, timeout=None):
        calls.append(("PATCH", url, json))
        return _Resp({})

    monkeypatch.setattr("services.storage.requests.get", fake_get)
    monkeypatch.setattr("services.storage.requests.post", fake_post)
    monkeypatch.setattr("services.storage.requests.patch", fake_patch)
    df = pd.DataFrame({"match_uid": [f"m{i}" for i in range(5)],
                       "v": ["x" * 80] * 5})
    provider.save_dataframe(HISTORY, df)
    tree = next(c[2] for c in calls if c[1].endswith("/git/trees"))
    paths = [e["path"] for e in tree["tree"]]
    assert paths == ["history_ou.part001.csv", "history_ou.part002.csv",
                     "history_ou.part003.csv", "history_ou.parts.json"]
    blobs = [c[2] for c in calls if c[1].endswith("/git/blobs")]
    assert all(len(base64.b64decode(b["content"])) <= 500
               for b in blobs[:-1])
    assert [c[0] for c in calls].count("PATCH") == 1
