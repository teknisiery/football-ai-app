import pathlib
import sys
import types

import pandas as pd

sys.path.insert(0, ".")

# Modul tetangga tidak ikut staging parsial: stub seperlunya.
_stubs = {
    "services.ah_decision": {
        "display_ah_line": lambda line, side: line,
        "settle_ah": lambda *a: (0.0, "PUSH"),
    },
    "services.nobet_accuracy": {
        "ah_nobet": lambda row: None,
        "ah_top_pick": lambda row: None,
        "ou_nobet": lambda row: "BENAR",
    },
    "services.profit_calculator": {
        "ProfitCalculator": type("PC", (), {
            "calculate": staticmethod(
                lambda row, stake=100000: (
                    90000.0 if row.get("stake") else 0.0,
                    "FULL WIN" if row.get("stake") else "NO BET")),
        }),
    },
    "services.league_alias": {
        "canonical_league_name": lambda code, name: name,
        "league_row_key": lambda row: "x",
        "league_search_terms": lambda row, league=None: [],
    },
}
for _name, _attrs in _stubs.items():
    _mod = types.ModuleType(_name)
    for _k, _v in _attrs.items():
        setattr(_mod, _k, _v)
    sys.modules.setdefault(_name, _mod)

from services.shadow_governance import (  # noqa: E402
    evaluate_paper_ou, is_paper_ah, is_paper_ou,
    paper_ou_hypothetical_stake)
from services.excel_table import build_excel_table_with_metadata  # noqa: E402

# Baris lama audit: TARUHAN, flag 1.0, would_be False, hipotetis 0.
OLD = {
    "match_uid": "Persija|Madura United|2026-12-16 15:30:00",
    "ou_paper_mode": 1.0,
    "recommendation": "TARUHAN UNDER",
    "prediction": "UNDER 3.00",
    "stake": 0.0,
    "ou_paper_would_be_active": False,
    "ou_paper_stake_hypothetical": 0.0,
    "ou_model_line": 3.0,
    "current_ou": 3.0,
    "ou_selected_odds": 1.9,
    "current_under_odds": 1.9,
    "home_goals": 1,
    "away_goals": 0,
    "home_team": "Persija",
    "away_team": "Madura United",
    "kickoff_time": "2026-12-16 15:30:00",
}
NO_BET = {
    **OLD,
    "match_uid": "nb",
    "recommendation": "NO BET",
    "ou_model_direction": "UNDER",
}


def test_is_paper_accepts_float_and_series():
    assert is_paper_ou(OLD) is True
    assert is_paper_ou(pd.Series({**OLD, "ou_paper_mode": True})) is True
    assert is_paper_ou({"ou_paper_mode": float("nan")}) is False
    assert is_paper_ou({"ou_paper_mode": 0.0}) is False
    assert is_paper_ah(pd.Series({"ah_paper_mode": 1.0})) is True


def test_old_row_evaluator_counts_paper_bet():
    ev = evaluate_paper_ou(pd.DataFrame([OLD, NO_BET]))
    assert ev["settled_n"] == 2
    assert ev["paper_bets"] == 1
    assert ev["modal_hypothetical"] == 100000.0
    assert abs(ev["profit_paper"] - 90000.0) < 1e-6
    assert abs(ev["roi_paper"] - 0.9) < 1e-9
    assert ev["profit_real"] == 0.0
    assert paper_ou_hypothetical_stake(pd.Series(OLD)) == 100000.0
    assert paper_ou_hypothetical_stake(NO_BET) == 0.0


def test_excel_table_paper_ou_not_no_bet():
    table = build_excel_table_with_metadata(
        pd.DataFrame(), pd.DataFrame([OLD, NO_BET]))
    rows = table.to_dict("records")
    assert rows[0]["Tips OU"] == "Paper OU UNDER 3.00"
    assert rows[0]["Stake OU"] == 0.0
    assert rows[0]["Tips Result OU"].startswith("Paper OU FULL WIN")
    assert rows[0]["Profit OU"] == 0.0
    assert rows[1]["Tips OU"].startswith("Paper OU NO BET")


def test_app_entrypoint_local_helpers_wired():
    src = pathlib.Path("app.py").read_text()
    # Helper lokal menang atas modul lama partial redeploy.
    assert "is_paper_ou = _is_paper_ou_local" in src
    assert "paper_ou_hypothetical_stake = _paper_ou_hypo_local" in src
    # Ringkasan History tidak lagi bergantung evaluator modul.
    assert "_evaluate_paper_ou_local(" in src
    # status_ou tabel History + kolom Excel + cache bump.
    assert 'f"Paper OU {_pc.calculate(_prow, 100000)[1]}"' in src
    assert '"ou_paper_mode", "ou_paper_stake_hypothetical"' in src
    assert "excel_table_paper_ou_v4" in src
