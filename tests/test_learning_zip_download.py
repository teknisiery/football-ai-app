import ast
import io
import pathlib
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"
HELPERS = ("learning_csv_bytes", "learning_zip_bytes",
           "_register_learning_table", "render_learning_csv_download",
           "_learning_raw_csv_bytes", "_learning_clv_tables",
           "build_learning_zip_tables", "_get_learning_zip",
           "render_learning_zip_download")


class _Resource:
    def __init__(self, name):
        self.name = name


class _Registry:
    HISTORY = _Resource("history")
    PENDING = _Resource("pending")
    DATASET_WITH_GOAL = _Resource("dataset")


def _clv_adjusted(row):
    return {
        "close_quality_ou": "valid", "clv_adj_ou": -0.04,
        "clv_same_line_ou": -0.03, "clv_baseline_margin_ou": -0.05,
        "clv_adj_minus_baseline_ou": 0.01,
        "close_quality_ah": "unknown", "clv_adj_ah": None,
        "clv_same_line_ah": None, "clv_baseline_margin_ah": None,
        "clv_adj_minus_baseline_ah": None,
    }


def _load_helpers(fake_st):
    tree = ast.parse(APP.read_text())
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert len(nodes) == len(HELPERS)
    ns = {
        "pd": pd, "st": fake_st, "io": io, "zipfile": zipfile,
        "datetime": datetime, "timezone": timezone,
        "ResourceRegistry": _Registry,
        "SHADOW_REGISTRY": [{
            "shadow": "anchor80", "freeze_date": "2026-12-15",
            "primary_metric": "brier", "secondary_gates": "roi+clv",
            "min_sample": "1300", "hypotheses": 1,
            "holm_alpha_family": 0.001,
        }],
        "clv_adjusted": _clv_adjusted,
        "_LEARNING_ZIP_CACHE": {},
        "_LEARNING_ZIP_TTL_SECS": 600,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), ns)
    return ns


class FakeSt:
    def __init__(self, with_session=True, clicked=()):
        self.buttons = []
        self.plain_buttons = []
        self.captions = []
        self.clicked = set(clicked)
        if with_session:
            self.session_state = {}

    def download_button(self, label, data, file_name, mime, key):
        self.buttons.append((label, data, file_name, mime, key))

    def button(self, label, key=None):
        self.plain_buttons.append((label, key))
        return key in self.clicked

    def caption(self, text):
        self.captions.append(text)

    @contextmanager
    def spinner(self, text):
        yield

    def rerun(self):
        raise RuntimeError("rerun")


class FakeStorage:
    def __init__(self):
        self.loads = []

    def load_dataframe(self, resource):
        self.loads.append(resource.name)
        if resource.name == "history":
            return pd.DataFrame([
                {"match_uid": "a", "clv_ou": -0.04, "clv_ah": 0.02,
                 "close_ou_record_at_utc": float("nan"),
                 "close_ou_record_at": "2026-12-16T10:00:00+00:00"},
                {"match_uid": "b", "clv_ou": 0.01, "clv_ah": None,
                 "close_ou_record_at_utc": "2026-12-16T11:00:00+00:00",
                 "close_ou_record_at": "2026-12-16T11:00:00+00:00"},
            ])
        if resource.name == "pending":
            return pd.DataFrame(columns=["match_uid", "home_team"])
        return pd.DataFrame([{"match_uid": "a", "x": 1}])


def _zip_names(data):
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return zf.namelist(), {n: zf.read(n) for n in zf.namelist()}


def test_zip_bytes_isi_csv_dan_manifest():
    ns = _load_helpers(FakeSt())
    data = ns["learning_zip_bytes"]({
        "learning-clv.csv": pd.DataFrame([{"pasar": "OU", "clv": -0.04}]),
        "learning-registri-shadow.csv": b"\xef\xbb\xbfshadow\nanchor80\n",
    })
    names, isi = _zip_names(data)
    assert names == ["learning-clv.csv", "learning-registri-shadow.csv",
                     "_isi-zip.txt"]
    assert isi["learning-clv.csv"].startswith(b"\xef\xbb\xbf")
    assert "pasar,clv" in isi["learning-clv.csv"].decode("utf-8-sig")
    assert "learning-clv.csv" in isi["_isi-zip.txt"].decode()


def test_zip_bytes_kosong_dan_tabel_kosong_dilewati():
    ns = _load_helpers(FakeSt())
    assert ns["learning_zip_bytes"]({}) == b""
    assert ns["learning_zip_bytes"](None) == b""
    assert ns["learning_zip_bytes"]({"x.csv": pd.DataFrame()}) == b""


def test_build_tables_dari_data_tersimpan_tanpa_evaluator():
    ns = _load_helpers(FakeSt())
    tables = ns["build_learning_zip_tables"](FakeStorage())
    assert "data-history.csv" in tables
    assert tables["data-pending.csv"].decode("utf-8-sig").strip() == \
        "match_uid,home_team"
    assert "data-dataset-with-goal.csv" in tables
    assert "learning-registri-shadow.csv" in tables
    assert "learning-clv.csv" in tables
    assert "learning-clv-disesuaikan-garis.csv" in tables
    adj = tables["learning-clv-disesuaikan-garis.csv"].decode("utf-8-sig")
    assert "OU" in adj and "-0.04" in adj
    assert "_catatan.txt" in tables


def test_tombol_siapkan_selalu_tampil_tanpa_centang():
    fake = FakeSt()
    ns = _load_helpers(fake)
    ok = ns["render_learning_zip_download"](
        "dl_learning_zip_top", FakeStorage())
    assert ok is False
    assert fake.plain_buttons[0][1] == "dl_learning_zip_top_prepare"
    assert "Siapkan unduh semua Learning" in fake.plain_buttons[0][0]
    assert fake.buttons == []


def test_klik_siapkan_lalu_tombol_unduh_muncul():
    fake = FakeSt(clicked={"dl_learning_zip_top_prepare"})
    ns = _load_helpers(fake)
    ok = ns["render_learning_zip_download"](
        "dl_learning_zip_top", FakeStorage())
    assert ok is True
    label, data, file_name, mime, key = fake.buttons[-1]
    assert file_name == "learning-semua-tabel.zip"
    assert mime == "application/zip"
    assert key == "dl_learning_zip_top"
    assert "CSV" in label
    names, _ = _zip_names(data)
    assert "data-history.csv" in names
    assert "learning-registri-shadow.csv" in names
    assert names[-1] == "_isi-zip.txt"


def test_cache_dipakai_sesi_berikutnya_tanpa_hitung_ulang():
    fake = FakeSt(clicked={"dl_learning_zip_top_prepare"})
    ns = _load_helpers(fake)
    storage = FakeStorage()
    assert ns["render_learning_zip_download"](
        "dl_learning_zip_top", storage) is True
    loads_first = len(storage.loads)
    fake2 = FakeSt()
    ns["st"] = fake2
    assert ns["render_learning_zip_download"](
        "dl_learning_zip_top", storage) is True
    assert len(storage.loads) == loads_first
    assert fake2.buttons and fake2.buttons[-1][2] == \
        "learning-semua-tabel.zip"


def test_perbarui_memaksa_hitung_ulang():
    fake = FakeSt(clicked={"dl_learning_zip_top_prepare"})
    ns = _load_helpers(fake)
    storage = FakeStorage()
    ns["render_learning_zip_download"]("dl_learning_zip_top", storage)
    loads_first = len(storage.loads)
    fake2 = FakeSt(clicked={"dl_learning_zip_top_refresh"})
    ns["st"] = fake2
    ns["render_learning_zip_download"]("dl_learning_zip_top", storage)
    assert len(storage.loads) > loads_first


def test_tabel_sesi_evaluator_ikut_saat_siapkan():
    fake = FakeSt(clicked={"dl_learning_zip_top_prepare"})
    fake.session_state["learning_zip_tables"] = {
        "learning-xgb-anchor80.csv": b"\xef\xbb\xbfPending\n3\n"}
    ns = _load_helpers(fake)
    assert ns["render_learning_zip_download"](
        "dl_learning_zip_top", FakeStorage()) is True
    names, _ = _zip_names(fake.buttons[-1][1])
    assert "learning-xgb-anchor80.csv" in names


def test_tanpa_session_state_tetap_fail_open():
    fake = FakeSt(with_session=False,
                  clicked={"dl_learning_zip_top_prepare"})
    ns = _load_helpers(fake)
    assert ns["render_learning_zip_download"](
        "dl_learning_zip_top", FakeStorage()) is True
    assert fake.buttons


def test_tombol_zip_terpasang_atas_dan_bawah_dengan_storage():
    src = APP.read_text()
    assert 'render_learning_zip_download("dl_learning_zip_top", storage)' in src
    assert 'render_learning_zip_download("dl_learning_zip_bottom", storage)' in src
    learning = src[src.index("def render_learning("):]
    assert learning.index("dl_learning_zip_top") < \
        learning.index("Tampilkan Evaluator Model & CLV")
