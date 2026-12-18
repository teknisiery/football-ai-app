import pathlib
APP=pathlib.Path(__file__).parents[1].joinpath("app.py").read_text()
def test_sentinels():
    assert "def safe_html(value)" in APP
    assert '"valid_settled_n"' in APP
    assert '"settled_n": _prov["valid_settled_n"]' in APP
    assert "render_bulk_settlement" in APP
