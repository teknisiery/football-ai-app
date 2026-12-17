"""Test shadow fair 1X2 Shin (manual, tanpa pytest)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.shin_1x2_shadow import (  # noqa: E402
    SHIN_1X2_COLUMNS, compute_shin_1x2_shadow,
    evaluate_shin_1x2_shadow, proportional_probs, shin_probs)
from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES  # noqa: E402


def _summary(**kw):
    base = {"market_odds_1x2": {"home": 1.80, "draw": 3.60,
                                 "away": 4.20}}
    base.update(kw)
    return base


def _row(**kw):
    base = {
        "kickoff_time": "2026-12-20 22:00:00",
        "odds_snapshot_at": "2026-12-20T13:00:00Z",
        "stats_snapshot_at": "2026-12-20T12:00:00Z",
        "mentalitas_snapshot_at": "2026-12-20T12:30:00Z",
        "besoccer_snapshot_at_utc": "2026-12-20T12:30:00Z",
    }
    base.update(kw)
    return base


NOW = "2026-12-20T13:05:00Z"


def test_shin_formula_favorite_up_longshot_down():
    odds = [1.80, 3.60, 4.20]
    p_shin, z = shin_probs(odds)
    p_prop = proportional_probs(odds)
    assert abs(sum(p_shin) - 1) < 1e-9
    assert abs(sum(p_prop) - 1) < 1e-9
    assert 0 < z < 1
    assert p_shin[0] > p_prop[0]
    assert p_shin[2] < p_prop[2]
    # S<=1 fallback proporsional persis uji offline
    p2, z2 = shin_probs([2.10, 3.60, 4.20])
    assert z2 == 0.0 or sum(1 / o for o in [2.10, 3.60, 4.20]) > 1


def test_complete_snapshot():
    out = compute_shin_1x2_shadow(_summary(), row=_row(), now=NOW)
    assert set(SHIN_1X2_COLUMNS) <= set(out)
    assert out["shin1x2_status"] == "complete", out["shin1x2_status_reason"]
    assert out["shin1x2_p_home"] > out["shin1x2_p_home_prop"]
    assert out["shin1x2_stake_hypothetical"] == 0.0
    assert out["shin1x2_overround"] > 1


def test_row_odds_and_nan_stamps():
    out = compute_shin_1x2_shadow(
        {}, row=_row(market_odds_1x2_home=2.0,
                     market_odds_1x2_draw=3.4,
                     market_odds_1x2_away=3.8,
                     odds_snapshot_at=float("nan"),
                     odds_snapshot_at_utc="2026-12-20T13:00:00Z"),
        now=NOW)
    assert out["shin1x2_status"] == "complete", out["shin1x2_status_reason"]


def test_incomplete_and_after_kickoff():
    out = compute_shin_1x2_shadow(
        _summary(), row=_row(mentalitas_snapshot_at=None), now=NOW)
    assert out["shin1x2_status"] == "incomplete"
    assert "mentalitas_snapshot_at" in out["shin1x2_status_reason"]
    out = compute_shin_1x2_shadow(
        _summary(), row=_row(), now="2026-12-20T15:30:00Z")
    assert out["shin1x2_status"] == "after_kickoff"
    out = compute_shin_1x2_shadow({}, row=_row(), now=NOW)
    assert out["shin1x2_status"] == "incomplete"
    assert "odds_1x2" in out["shin1x2_status_reason"]


def test_evaluator_brier_logloss():
    import pandas as pd
    rows = []
    for i, (hg, ag) in enumerate([(2, 1), (1, 1), (3, 0), (0, 1)]):
        snap = compute_shin_1x2_shadow(_summary(), row=_row(), now=NOW)
        snap.update(match_uid=f"m{i}", home_team="H", away_team="A",
                    home_goals=hg, away_goals=ag)
        rows.append(snap)
    ev = evaluate_shin_1x2_shadow(pd.DataFrame(rows))
    assert ev["settled_n"] == 4 and ev["complete_n"] == 4
    assert ev["brier"] is not None and ev["brier_prop"] is not None
    assert ev["brier_diff_shin_minus_prop"] is not None
    assert ev["logloss_diff_shin_minus_prop"] is not None
    assert ev["target_n"] == 1300
    assert ev["sample_progress"] == "4/1300"


def test_registry():
    names = [r["shadow"] for r in SHADOW_REGISTRY]
    assert "shin_1x2_fair" in names
    assert TOTAL_HYPOTHESES == 47


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("semua test lulus")
