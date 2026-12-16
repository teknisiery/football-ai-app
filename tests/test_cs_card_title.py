"""Judul kartu lengkap CS dinamis sesuai jumlah skor tampil."""
import importlib.util
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Stub dependensi UI agar helper murni bisa diimpor tanpa Streamlit.
sys.modules.setdefault("streamlit", types.ModuleType("streamlit"))
services = types.ModuleType("services")
ah = types.ModuleType("services.ah_decision")
ah.display_ah_line = lambda *a, **k: ""
sys.modules.setdefault("services", services)
sys.modules.setdefault("services.ah_decision", ah)
utils = types.ModuleType("utils")
utils.safe_html = lambda s: s
utils.round_stake = lambda x: x
sys.modules.setdefault("utils", utils)

spec = importlib.util.spec_from_file_location(
    "components", ROOT / "ui" / "components.py")
components = importlib.util.module_from_spec(spec)
spec.loader.exec_module(components)


def test_title_three_scores():
    assert components.cs_top_title(3) == (
        "3 Top kemungkinan skor (info — tanpa taruhan)")


def test_title_two_scores_legacy():
    assert components.cs_top_title(2) == (
        "2 Top kemungkinan skor (info — tanpa taruhan)")


def test_caption_uses_dynamic_title():
    src = (ROOT / "ui" / "components.py").read_text()
    assert "st.caption(cs_top_title(len(top3)))" in src
    assert 'st.caption("2 Top kemungkinan skor' not in src


if __name__ == "__main__":
    test_title_three_scores()
    test_title_two_scores_legacy()
    test_caption_uses_dynamic_title()
    print("3 test lulus")
