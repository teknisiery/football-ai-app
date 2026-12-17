"""Test shadow bivariate Poisson c=0,05 (manual, tanpa pytest)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.bivariate_poisson_shadow import (  # noqa: E402
    BIVARIATE_POISSON_COLUMNS, COMMON_C, _biv_grid, _dc_grid,
    _result_label, compute_bivariate_poisson_shadow,
    evaluate_bivariate_poisson_shadow)
from services.shadow_governance import (  # noqa: E402
    SHADOW_REGISTRY, TOTAL_HYPOTHESES)


def _score_probs(lam_h=1.42, lam_a=1.38):
    def pmf(k, lam):
        return math.exp(-lam) * lam ** k / math.factorial(k)
    return [(h, a, pmf(h, lam_h) * pmf(a, lam_a))
            for h in range(8) for a in range(8)]


def _summary(**kw):
    base = {"score_probs": _score_probs()}
    base.update(kw)
    return base


def _row(**kw):
    base = {
        "kickoff_time": "2026-12-20 22:00:00",
        "current_ah_line": -0.25, "current_ou": 2.75,
        "odds_snapshot_at": "2026-12-20T13:00:00Z",
        "stats_snapshot_at": "2026-12-20T12:00:00Z",
        "mentalitas_snapshot_at": "2026-12-20T12:30:00Z",
        "besoccer_snapshot_at_utc": "2026-12-20T12:30:00Z",
    }
    base.update(kw)
    return base


NOW = "2026-12-20T13:05:00Z"


def test_biv_grid_marginal_preserving():
    grid = _biv_grid(1.55, 1.25, COMMON_C)
    assert abs(sum(map(sum, grid)) - 1) < 1e-9
    mean_h = sum(h * grid[h][a] for h in range(11) for a in range(11))
    mean_a = sum(a * grid[h][a] for h in range(11) for a in range(11))
    # marginal lambda tetap (komponen bersama tidak menambah gol)
    assert abs(mean_h - 1.55) < 0.01, mean_h
    assert abs(mean_a - 1.25) < 0.01, mean_a
    # c=0 identik Poisson independen
    g0 = _biv_grid(1.55, 1.25, 0.0)
    assert abs(g0[1][1] - _dc_grid(1.55, 1.25, rho=0.0)[1][1]) < 1e-9


def test_result_labels_color_categories():
    assert _result_label(1.0) == "FULL WIN"
    assert _result_label(0.75) == "HALF WIN"
    assert _result_label(0.5) == "PUSH"
    assert _result_label(0.25) == "HALF LOSE"
    assert _result_label(0.0) == "FULL LOSE"
    assert _result_label(None) is None


def test_complete_snapshot_home1240_lambda():
    out = compute_bivariate_poisson_shadow(_summary(), row=_row(),
                                           now=NOW)
    assert set(BIVARIATE_POISSON_COLUMNS) <= set(out)
    assert out["bp_status"] == "complete", out["bp_status_reason"]
    assert out["bp_c"] == 0.05
    assert out["bp_home_factor"] == 1.240
    total = out["bp_lambda_total"]
    assert abs(total - 2.80) < 0.05, total
    # share kandang naik oleh faktor 1,240, total dipertahankan
    assert out["bp_lambda_home"] > 1.42
    assert abs(out["bp_lambda_home"] + out["bp_lambda_away"]
               - total) < 1e-9
    # baseline DC memakai lambda faktor kandang yang sama
    assert out["bp_lambda_home_baseline"] == out["bp_lambda_home"]
    assert out["bp_stake_hypothetical"] == 0.0
    assert out["bp_top1"] and out["bp_baseline_top1"]


def test_incomplete_and_after_kickoff():
    out = compute_bivariate_poisson_shadow(
        _summary(), row=_row(besoccer_snapshot_at_utc=None), now=NOW)
    assert out["bp_status"] == "incomplete"
    out = compute_bivariate_poisson_shadow(
        _summary(), row=_row(), now="2026-12-20T16:00:00Z")
    assert out["bp_status"] == "after_kickoff"
    out = compute_bivariate_poisson_shadow(
        {}, row=_row(stats_snapshot_at=float("nan")), now=NOW)
    assert out["bp_status"] == "incomplete"


def test_evaluator_metrics_and_color_results():
    import pandas as pd
    snap = compute_bivariate_poisson_shadow(_summary(), row=_row(),
                                            now=NOW)
    row = dict(snap, match_uid="m1", home_team="A", away_team="B",
               home_goals=2, away_goals=1)
    ev = evaluate_bivariate_poisson_shadow(pd.DataFrame([row]))
    assert ev["settled_n"] == 1 and ev["target_n"] == 1300
    assert ev["logloss"] is not None
    assert ev["logloss_diff_shadow_minus_baseline"] is not None
    assert ev["brier_cs_diff"] is not None
    assert ev["brier_ah_n"] == 1 and ev["brier_ou_n"] == 1
    entry = ev["settled"][0]
    # FT 2-1: OVER 2.75 half win, AH HOME -0.25 full win
    assert entry["ou_result"] == "HALF WIN", entry
    assert entry["ah_result"] == "FULL WIN", entry
    # push/half lose/full lose lewat garis lain
    row2 = dict(row, match_uid="m2", home_goals=1, away_goals=1,
                bp_ou_line=2.0, bp_ah_line=0.25)
    ev2 = evaluate_bivariate_poisson_shadow(pd.DataFrame([row2]))
    assert ev2["settled"][0]["ou_result"] == "PUSH"
    assert ev2["settled"][0]["ah_result"] == "HALF LOSE"


def test_registry_plus_one():
    names = [r["shadow"] for r in SHADOW_REGISTRY]
    assert "home1240_biv_c05" in names
    assert TOTAL_HYPOTHESES == 48, TOTAL_HYPOTHESES


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all ok")
