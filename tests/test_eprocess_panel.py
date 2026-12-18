import math
import pathlib

import pandas as pd

from services.eprocess_panel import (
    COLUMNS, EP_VERSION, THRESHOLD, compute_eprocess_snapshot,
    evaluate_eprocess_panel, frac_outcome,
)
from services.outcome_colors import outcome_cell_style
from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES
from services.xgb_shrink_anchor_shadow import _frac_outcome, _p_over_frac

ROW = {
    "xsa_status": "complete", "xsa_p_def": "frac_quarter_v2",
    "model_provenance_status": "valid",
    "xsa_kickoff_utc": "2026-12-20T15:00:00Z",
    "xsa_line": 2.75, "xsa_side": "OVER", "xsa_decision": "NO_BET",
    "xsa_p_blend_over": 0.55, "xsa_p_market_over": 0.50,
}
NOW = "2026-12-20T13:00:00Z"


def _settled(uid, kickoff, home, away, q=0.55, m=0.50, line=2.75,
             side="OVER"):
    snap = compute_eprocess_snapshot(
        {**ROW, "xsa_kickoff_utc": kickoff, "xsa_line": line,
         "xsa_side": side, "xsa_p_blend_over": q,
         "xsa_p_market_over": m}, now="2026-12-19T13:00:00Z")
    snap.update(match_uid=uid, home_team="A", away_team="B",
                home_goals=home, away_goals=away)
    return snap


def test_p_over_frac_quarter_is_expected_frac_outcome():
    for lam in (0.8, 2.7, 3.4):
        for line in (1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25):
            brute = sum(
                math.exp(-lam) * lam ** t / math.factorial(t)
                * _frac_outcome(t, line) for t in range(40))
            assert abs(_p_over_frac(lam, line) - brute) < 1e-9
    # Cacat lama: 2,25 dan 2,75 sama-sama P(T>=3); kini berbeda arah benar.
    assert _p_over_frac(2.7, 2.25) > _p_over_frac(2.7, 2.5)
    assert _p_over_frac(2.7, 2.75) < _p_over_frac(2.7, 2.5)
    assert frac_outcome(3, 2.75) == 0.75
    assert frac_outcome(2, 2.25) == 0.25


def test_snapshot_complete_and_fail_closed_inclusion():
    snap = compute_eprocess_snapshot(dict(ROW), now=NOW)
    assert set(snap) == set(COLUMNS)
    assert snap["ep_version"] == EP_VERSION
    assert snap["ep_status"] == "complete"
    for patch, reason in (
            ({"model_provenance_status": "invalid"},
             "model_provenance_not_valid"),
            ({"xsa_p_def": None}, "p_def_not_frac_quarter_v2"),
            ({"xsa_status": "incomplete"}, "xsa_not_complete")):
        bad = compute_eprocess_snapshot({**ROW, **patch}, now=NOW)
        assert bad["ep_status"] == "incomplete"
        assert reason in bad["ep_status_reason"]
    late = compute_eprocess_snapshot(
        dict(ROW), now="2026-12-20T15:00:00Z")
    assert late["ep_status"] == "incomplete"
    assert "snapshot_at_or_after_kickoff" in late["ep_status_reason"]


def test_evaluator_empty_batch_e_is_one_and_old_rows_excluded():
    result = evaluate_eprocess_panel(pd.DataFrame())
    assert result["e_value"] == 1.0 and result["settled_n"] == 0
    old = pd.DataFrame([{"match_uid": "old", "xsa_status": "complete",
                         "home_goals": 3, "away_goals": 0}])
    result = evaluate_eprocess_panel(old)
    assert result["e_value"] == 1.0 and result["total_snapshot_n"] == 0


def test_evaluator_mixture_order_dedup_and_outcome_colors():
    rows = [
        _settled("m2", "2026-12-21T15:00:00Z", 1, 0),   # y=0, g<0
        _settled("m1", "2026-12-20T15:00:00Z", 2, 1),   # y=.75 half win
        _settled("m1", "2026-12-20T15:00:00Z", 2, 1),   # duplikat uid
    ]
    result = evaluate_eprocess_panel(pd.DataFrame(rows))
    assert result["settled_n"] == 2
    first, second = result["settled_matches"]
    assert first["match_uid"] == "m1" and first["hasil"] == "HALF WIN"
    assert second["hasil"] == "FULL LOSE"
    assert "101, 163, 13" in outcome_cell_style(first["hasil"], "Hasil")
    assert "239, 68, 68" in outcome_cell_style(second["hasil"], "Hasil")
    # Reproduksi manual campuran Kelly beku.
    wealth = [1.0] * 5
    for entry in result["settled_matches"]:
        cap = min(6.0, 0.9 / entry["bound"])
        lam = [min(g, cap) for g in (0.0, 0.5, 1.0, 2.0, 4.0)]
        wealth = [w * (1 + l * entry["g"]) for w, l in zip(wealth, lam)]
    assert abs(result["e_value"] - sum(wealth) / 5) < 1e-12
    assert result["threshold"] == THRESHOLD == 20.0
    assert result["crossed_threshold"] is False


def test_evaluator_strong_blend_can_cross_threshold():
    rows = [_settled(f"s{i}", f"2026-12-{20 + i % 9:02d}T15:00:00Z",
                     3, 1, q=0.80, m=0.50, line=2.5)
            for i in range(60)]
    result = evaluate_eprocess_panel(pd.DataFrame(rows))
    assert result["e_value"] >= THRESHOLD
    assert result["crossed_threshold"] is True
    assert result["brier_diff_blend_minus_market"] < 0


def test_registry_stays_48_primary_monitoring_not_new_hypothesis():
    assert TOTAL_HYPOTHESES == 48
    entry = [r for r in SHADOW_REGISTRY
             if r["shadow"] == "xgb_shrink_anchor80"]
    assert len(entry) == 1 and entry[0]["hypotheses"] == 1
    assert entry[0]["role"] == "primer"
    assert "e-process" in entry[0]["secondary_gates"]
    assert "bukan gerbang" in entry[0]["secondary_gates"]


def test_app_wiring_guarded_and_panel_sentinel():
    app = pathlib.Path("app.py").read_text()
    assert "from services.eprocess_panel import" in app
    assert "evaluate_eprocess_panel = None" in app
    assert "compute_eprocess_snapshot(row)" in app
    assert "Panel E-Process Primer Anchor80 (pemantauan)" in app
    assert '"Hasil": e.get("hasil")' in app
    assert "style_outcome_table(_ep_df)" in app
