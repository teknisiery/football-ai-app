"""Indikator warna menang/kalah/push Paper NO BET stake Rp0 di History.

Regresi 2026-12-16: kartu Paper OU NO BET (stake nyata Rp0) selalu
abu-abu #334155 walau arah prediksi benar/salah, dan Paper AH NO BET
tidak menampilkan verdict. Warna harus mengikuti hasil paper hipotetis
atau verdict NO BET, tanpa mengubah profit nyata/stake/keputusan.
"""
import ast
import os

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


def _load():
    src = open(APP, encoding="utf-8").read()
    tree = ast.parse(src)
    wanted = {"format_no_bet_status", "paper_history_bg"}
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted
    ns = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), APP, "exec"), ns)
    return ns["paper_history_bg"], ns["format_no_bet_status"], src


bg, fmt, SRC = _load()


def test_paper_bet_result_colors():
    assert bg("FULL WIN") == "#16a34a"
    assert bg("HALF WIN") == "#65a30d"
    assert bg("PUSH") == "#eab308"
    assert bg("HALF LOSE") == "#f97316"
    assert bg("FULL LOSE") == "#ef4444"


def test_no_bet_verdict_colors_match_win_lose():
    assert bg("BENAR") == bg("FULL WIN")
    assert bg("SALAH") == bg("FULL LOSE")
    assert bg("PUSH") == "#eab308"
    assert fmt("BENAR") == "NO BET ✓ BENAR"
    assert fmt("SALAH") == "NO BET ✗ SALAH"


def test_unknown_result_stays_slate_not_fabricated():
    assert bg("") == "#334155"
    assert bg(None) == "#334155"
    assert bg("NO BET") == "#334155"


def test_history_ou_ah_paper_branches_use_color_and_keep_rp0():
    # OU: paper bet dari status hipotetis, NO BET dari verdict.
    assert "bg = paper_history_bg(_p_status)" in SRC
    assert 'status = f"Paper OU {format_no_bet_status(_verdict)}"' in SRC
    # AH: paper bet dari hasil settle hipotetis, NO BET dari verdict.
    assert "bg = paper_history_bg(_paper_result)" in SRC
    assert 'f"{format_no_bet_status(_verdict)} | "' in SRC
    # Profit/stake nyata tetap Rp0, tidak ada stake dikarang.
    assert SRC.count("profit nyata Rp0") >= 3
    assert "Stake nyata Rp0" in SRC
