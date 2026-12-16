"""Label CS top-3 + probabilitas/EV ringkasan konsisten kartu mentah.

Regresi 2026-12-16: ringkasan Pending berlabel hardcode "2 Top skor",
EV memakai probabilitas berbobot segmen AH/OU (snapshot renormalisasi)
tanpa label mentah, weighted kosong dipalsukan dari mentah, dan skor
ketiga tidak pernah tampil (slot ke-3 dikosongkan saat Save).
"""
import ast
import json
import os

import pandas as pd

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


def _load_helpers():
    src = open(APP, encoding="utf-8").read()
    tree = ast.parse(src)
    wanted = {"_safe_float", "format_cs_top_info"}
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted
    ns = {"pd": pd, "json": json}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), APP, "exec"), ns)
    return ns["format_cs_top_info"], src


fmt, SRC = _load_helpers()


def test_label_top3_and_raw_ev_primary_weighted_separate():
    row = {
        "cs_score_1": "1:1", "cs_prob_1": 0.12, "cs_odds_1": 6.0,
        "cs_prob_weighted_1": 0.10,
        "cs_score_2": "2:1", "cs_prob_2": 0.09, "cs_odds_2": 9.0,
        "cs_prob_weighted_2": None,
        "cs_score_3": "1:0", "cs_prob_3": 0.08, "cs_odds_3": 8.0,
        "cs_prob_weighted_3": 0.08,
    }
    line = fmt(row)
    assert line.startswith("3 Top skor model")
    assert "1:1 (12.0% mentah, @6.00, EV mentah -28.0%" in line
    assert "bobot AH/OU 10.0%, EV bobot -40.0%" in line
    # weighted kosong tidak dipalsukan; weighted == mentah tidak diulang
    assert line.count("bobot AH/OU") == 1
    assert "1:0 (8.0% mentah, @8.00, EV mentah -36.0%)" in line


def test_third_from_top3_json_without_odds_old_rows():
    row = {
        "cs_score_1": "1:1", "cs_prob_1": 0.12, "cs_odds_1": 6.0,
        "cs_score_2": "2:1", "cs_prob_2": 0.09, "cs_odds_2": 9.0,
        "top3_scores_json": json.dumps(
            [[1, 1, 0.12], [2, 1, 0.09], [0, 0, 0.07]]),
    }
    line = fmt(row)
    assert line.startswith("3 Top skor model")
    assert "0:0 (7.0% mentah)" in line


def test_label_matches_count_and_empty():
    assert fmt({}) is None
    line = fmt({"cs_score_1": "1:1", "cs_prob_1": 0.12, "cs_odds_1": 6.0})
    assert line.startswith("1 Top skor model")


def test_no_hardcoded_two_top_label():
    assert "2 Top skor model" not in SRC
    assert "format_cs_top_info(row)" in SRC


def test_save_fills_third_info_only_stake_zero():
    assert '"cs_odds_dict": odds_dict' in SRC
    assert "row['cs_stake_3'] = 0.0" in SRC
    assert "row['cs_odds_3'] = _odds3" in SRC
