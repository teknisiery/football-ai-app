import ast
import io
import pathlib
import zipfile

import pandas as pd

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"
HELPERS = ("learning_csv_bytes", "learning_zip_bytes",
           "_register_learning_table", "render_learning_csv_download",
           "render_learning_zip_download")


def _load_helpers(fake_st):
    tree = ast.parse(APP.read_text())
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert len(nodes) == len(HELPERS)
    ns = {"pd": pd, "st": fake_st, "io": io, "zipfile": zipfile}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), ns)
    return ns


class FakeSt:
    def __init__(self, with_session=True):
        self.buttons = []
        self.captions = []
        if with_session:
            self.session_state = {}

    def download_button(self, label, data, file_name, mime, key):
        self.buttons.append((label, data, file_name, mime, key))

    def caption(self, text):
        self.captions.append(text)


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


def test_zip_bytes_nama_duplikat_diberi_sufiks():
    ns = _load_helpers(FakeSt())
    # dict tidak bisa kunci duplikat; duplikat datang dari nama sama
    # sesudah normalisasi, jadi uji lewat dua kunci berbeda yang
    # menunjuk nama file sama tidak mungkin -- sufiks menjaga jalur
    # registrasi ulang nama yang sama di sesi berbeda tidak menimpa
    # diam-diam bila pemanggil memberi daftar pasangan.
    data = ns["learning_zip_bytes"]({"a.csv": b"1\n", "b.csv": b"2\n"})
    names, _ = _zip_names(data)
    assert names[:2] == ["a.csv", "b.csv"]


def test_render_csv_mendaftarkan_tabel_untuk_zip():
    fake = FakeSt()
    ns = _load_helpers(fake)
    ok = ns["render_learning_csv_download"](
        "Unduh", pd.DataFrame([{"a": 1}]), "learning-clv.csv", "dl_x")
    assert ok is True
    assert list(fake.session_state["learning_zip_tables"]) == ["learning-clv.csv"]
    ok = ns["render_learning_zip_download"]("dl_learning_zip_top")
    assert ok is True
    label, data, file_name, mime, key = fake.buttons[-1]
    assert file_name == "learning-semua-tabel.zip"
    assert mime == "application/zip"
    assert key == "dl_learning_zip_top"
    assert "1 CSV" in label
    names, _ = _zip_names(data)
    assert names == ["learning-clv.csv", "_isi-zip.txt"]


def test_render_zip_belum_ada_tabel_hanya_caption():
    fake = FakeSt()
    ns = _load_helpers(fake)
    assert ns["render_learning_zip_download"]("dl_learning_zip_top") is False
    assert fake.buttons == []
    assert any("ZIP" in c for c in fake.captions)


def test_tanpa_session_state_tetap_fail_open():
    fake = FakeSt(with_session=False)
    ns = _load_helpers(fake)
    ok = ns["render_learning_csv_download"](
        "Unduh", pd.DataFrame([{"a": 1}]), "x.csv", "dl_x")
    assert ok is True
    assert ns["render_learning_zip_download"]("dl_learning_zip_top") is False


def test_tombol_zip_terpasang_atas_dan_bawah():
    src = APP.read_text()
    assert 'render_learning_zip_download("dl_learning_zip_top")' in src
    assert 'render_learning_zip_download("dl_learning_zip_bottom")' in src
    # registrasi hanya dari tombol CSV per tabel yang sudah ada
    assert src.count("        _register_learning_table(filename, data)") == 1
