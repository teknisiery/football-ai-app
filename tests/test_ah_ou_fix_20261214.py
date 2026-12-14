"""Regresi perbaikan 14 Des 2026 (perintah Ery).

1. Parser garis AH split negatif: '-0.5/1' = -0.75 (dulu +0,25).
2. Label akumulasi vs 7 hari eksplisit jumlah match/taruhan.
3. Tab OU "Belum ada data" padahal Settlement 525 taruhan: load
   history retry + error dibedakan dari kosong, hasil kosong tidak
   di-cache storage.
"""
import pathlib

import pandas as pd
import pytest

from utils import _parse_ah_line, ah_line_split_negative_flag

APP_TEXT = pathlib.Path("app.py").read_text(encoding="utf-8")
STORAGE_TEXT = pathlib.Path("services/storage.py").read_text(
    encoding="utf-8")


@pytest.mark.parametrize("raw,expected", [
    ("-0.5/1", -0.75),
    ("-1/1.5", -1.25),
    ("-0/-0.5", -0.25),
    ("-0.5/-1", -0.75),
    ("0.5/1", 0.75),
    ("0/0.5", 0.25),
    ("1/1.5", 1.25),
    ("-0.75", -0.75),
    ("0.25", 0.25),
    ("0", 0.0),
    ("tidak-valid", 0.0),
])
def test_parse_ah_line_split_negatif(raw, expected):
    assert _parse_ah_line(raw) == pytest.approx(expected)


def test_flag_match_terdampak_split_negatif():
    assert ah_line_split_negative_flag("-0.5/1") == (
        "ah_line_split_negative_corrected")
    assert ah_line_split_negative_flag("-1/1.5") == (
        "ah_line_split_negative_corrected")
    # Sudah bertanda sendiri / positif: bukan format yang salah parse.
    assert ah_line_split_negative_flag("-0/-0.5") == ""
    assert ah_line_split_negative_flag("0.5/1") == ""
    assert ah_line_split_negative_flag("-0.75") == ""
    # Flag tersimpan saat Save Pending match baru, lama tidak diubah.
    assert "ah_line_parse_flag" in APP_TEXT
    assert "line_parse_flag" in pathlib.Path(
        "utils.py").read_text(encoding="utf-8")


def test_label_akumulasi_vs_7_hari_eksplisit():
    for needle in [
        "### Akumulasi (baseline 109 + dataset seragam mulai 4 Des 2026)",
        "Cakupan akumulasi:",
        "match akumulasi",
        "taruhan AH akumulasi",
        "taruhan OU akumulasi",
        "### Akumulasi OU (baseline 109 + dataset seragam",
        "### Akumulasi AH (baseline 109 + dataset seragam",
        "Cakupan akumulasi OU:",
        "Cakupan akumulasi AH:",
        "### 7 Hari Terakhir OU (settlement",
        "### 7 Hari Terakhir AH (settlement",
        "Cakupan 7 hari OU:",
        "Cakupan 7 hari AH:",
        "bukan akumulasi",
        "tanggal server/UTC",
    ]:
        assert needle in APP_TEXT, needle


def test_load_history_retry_dan_error_dibedakan():
    assert "def _load_history_df(storage):" in APP_TEXT
    assert "Gagal memuat history OU dari storage" in APP_TEXT
    assert "Gagal memuat history AH dari storage" in APP_TEXT
    assert "Gagal memuat data settlement dari storage" in APP_TEXT
    # Bare-except lama yang menelan error jadi kosong sudah hilang
    # dari render OU/AH.
    ou_block = APP_TEXT.split("def render_ou_history")[1].split(
        "def render_1x2_history")[0]
    assert "except: raw = pd.DataFrame()" not in ou_block
    assert "_load_history_df(storage)" in ou_block


def test_storage_tidak_cache_kosong_dan_retry_transient():
    assert "if not result.empty:" in STORAGE_TEXT
    assert "resp.status_code >= 500" in STORAGE_TEXT
    assert "requests.RequestException" in STORAGE_TEXT


def test_storage_load_dataframe_kosong_tidak_tercache(monkeypatch):
    from services.resource_registry import ResourceRegistry
    from services.storage import GitHubStorageProvider

    provider = GitHubStorageProvider("o", "r", "main", "token")
    calls = {"n": 0}

    class Resp:
        status_code = 404
        text = "not found"

        def raise_for_status(self):
            raise AssertionError("404 optional tidak raise")

    def fake_get(url, headers=None, timeout=None):
        calls["n"] += 1
        return Resp()

    monkeypatch.setattr("services.storage.requests.get", fake_get)
    first = provider.load_dataframe(ResourceRegistry.HISTORY)
    second = provider.load_dataframe(ResourceRegistry.HISTORY)
    assert first.empty and second.empty
    # Kosong tidak di-cache: fetch diulang, bukan menempel 60 detik.
    assert calls["n"] == 2


def test_storage_load_dataframe_retry_5xx(monkeypatch):
    from services.resource_registry import ResourceRegistry
    from services.storage import GitHubStorageProvider
    import base64

    provider = GitHubStorageProvider("o", "r", "main", "token")
    csv_b64 = base64.b64encode(b"a,b\n1,2\n").decode()
    responses = []

    class Resp500:
        status_code = 500
        text = "err"

    class Resp200:
        status_code = 200
        text = "ok"

        def raise_for_status(self):
            return None

        def json(self):
            return {"content": csv_b64}

    responses = [Resp500(), Resp200()]

    def fake_get(url, headers=None, timeout=None):
        return responses.pop(0)

    monkeypatch.setattr("services.storage.requests.get", fake_get)
    df = provider.load_dataframe(ResourceRegistry.HISTORY)
    assert len(df) == 1
    assert list(df.columns) == ["a", "b"]
