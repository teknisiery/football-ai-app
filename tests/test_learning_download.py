import ast
import io
import pathlib
import zipfile

import pandas as pd

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"


def _load_helpers(fake_st):
    tree = ast.parse(APP.read_text())
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef)
             and n.name in ("learning_csv_bytes", "learning_zip_bytes",
                            "_register_learning_table",
                            "render_learning_csv_download",
                            "render_learning_zip_download")]
    assert len(nodes) == 5
    ns = {"pd": pd, "st": fake_st, "io": io, "zipfile": zipfile}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), ns)
    return ns


class FakeSt:
    def __init__(self):
        self.buttons = []
        self.captions = []

    def download_button(self, label, data, file_name, mime, key):
        self.buttons.append((label, data, file_name, mime, key))

    def caption(self, text):
        self.captions.append(text)


def test_csv_bytes_bom_and_content():
    ns = _load_helpers(FakeSt())
    data = ns["learning_csv_bytes"](pd.DataFrame(
        [{"Shadow": "anchor80", "Brier": 0.2169}]))
    assert data.startswith(b"\xef\xbb\xbf")
    assert "Shadow,Brier" in data.decode("utf-8-sig")
    assert "anchor80,0.2169" in data.decode("utf-8-sig")


def test_csv_bytes_empty():
    ns = _load_helpers(FakeSt())
    assert ns["learning_csv_bytes"](None) == b""
    assert ns["learning_csv_bytes"](pd.DataFrame()) == b""
    assert ns["learning_csv_bytes"]([]) == b""


def test_render_download_button():
    fake = FakeSt()
    ns = _load_helpers(fake)
    ok = ns["render_learning_csv_download"](
        "Unduh", pd.DataFrame([{"a": 1}]), "x.csv", "dl_x")
    assert ok is True
    assert fake.buttons[0][2:] == ("x.csv", "text/csv", "dl_x")


def test_render_empty_no_button():
    fake = FakeSt()
    ns = _load_helpers(fake)
    assert ns["render_learning_csv_download"](
        "Unduh", pd.DataFrame(), "x.csv", "dl_x") is False
    assert fake.buttons == []


def test_all_learning_tables_have_download():
    src = APP.read_text()
    assert src.count("render_learning_csv_download(") == 21  # def + 20 tabel
    for key in ("dl_learning_clv", "dl_learning_clv_adj",
                "dl_learning_registry", "dl_learning_xgb_anchor80",
                "dl_learning_line_shopping"):
        assert key in src
