"""Test shadow faktor kandang 1,240 (manual, tanpa pytest)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.home_factor_shadow import (  # noqa: E402
    HOME_FACTOR_COLUMNS, compute_home_factor_shadow,
    evaluate_home_factor_shadow)
from services.shadow_governance import SHADOW_REGISTRY, TOTAL_HYPOTHESES  # noqa: E402


def _probs(lam_h=1.42, lam_a=1.38):
    def pmf(k, lam):
        return math.exp(-lam) * lam ** k / math.factorial(k)
    return [(h, a, pmf(h, lam_h) * pmf(a, lam_a))
            for h in range(8) for a in range(8)]


def _summary(**kw):
    base = {"score_probs": _probs()}
    base.update(kw)
    return base


def _row(**kw):
    base = {
        "kickoff_time": "2026-12-20 22:00:00",
        "odds_snapshot_at": "2026-12-20T13:00:00Z",
        "stats_snapshot_at": "2026-12-20T12:00:00Z",
        "mentalitas_snapshot_at": "2026-12-20T12:30:00Z",
        "besoccer_snapshot_at_utc": "2026-12-20T12:30:00Z",
        "current_ah_line": -0.25, "current_ou": 2.75,
    }
    base.update(kw)
    return base


NOW = "2026-12-20T13:05:00Z"


def test_complete_snapshot_total_fixed_share_up():
    out = compute_home_factor_shadow(_summary(), row=_row(), now=NOW)
    assert set(HOME_FACTOR_COLUMNS) <= set(out)
    assert out["hf_status"] == "complete", out["hf_status_reason"]
    assert abs(out["hf_lambda_total"]
               - (out["hf_lambda_home"] + out["hf_lambda_away"])) < 1e-9
    assert out["hf_lambda_home"] > out["hf_lambda_home_baseline"]
    assert out["hf_lambda_away"] < out["hf_lambda_away_baseline"]
    share = out["hf_lambda_home"] / out["hf_lambda_total"]
    expect = 1.240 * 1.42 / (1.240 * 1.42 + 1.38)
    assert abs(share - expect) < 0.01
    assert out["hf_top1"] and out["hf_top3"]
    assert out["hf_p_ah_home"] > out["hf_p_ah_home_baseline"]
    assert out["hf_stake_hypothetical"] == 0.0


def test_incomplete_and_after_kickoff():
    out = compute_home_factor_shadow(
        _summary(), row=_row(mentalitas_snapshot_at=None), now=NOW)
    assert out["hf_status"] == "incomplete"
    assert "mentalitas_snapshot_at" in out["hf_status_reason"]
    out = compute_home_factor_shadow(
        _summary(), row=_row(), now="2026-12-20T15:30:00Z")
    assert out["hf_status"] == "after_kickoff"
    out = compute_home_factor_shadow({}, row=_row(), now=NOW)
    assert out["hf_status"] == "incomplete"
    assert "score_probs" in out["hf_status_reason"]


def test_score_probs_string_and_nan_stamps():
    out = compute_home_factor_shadow(
        {"score_probs": str(_probs())},
        row=_row(odds_snapshot_at=float("nan"),
                 odds_snapshot_at_utc="2026-12-20T13:00:00Z"),
        now=NOW)
    assert out["hf_status"] == "complete", out["hf_status_reason"]


def test_evaluator_logloss_brier():
    import pandas as pd
    rows = []
    for i, (hg, ag) in enumerate([(2, 1), (1, 1), (3, 0), (0, 1)]):
        snap = compute_home_factor_shadow(_summary(), row=_row(),
                                          now=NOW)
        snap.update(match_uid=f"m{i}", home_team="H", away_team="A",
                    home_goals=hg, away_goals=ag)
        rows.append(snap)
    ev = evaluate_home_factor_shadow(pd.DataFrame(rows))
    assert ev["settled_n"] == 4 and ev["complete_n"] == 4
    assert ev["logloss"] is not None
    assert ev["logloss_diff_shadow_minus_baseline"] is not None
    assert ev["brier_ah_n"] == 4 and ev["brier_ah_diff"] is not None
    assert ev["target_n"] == 1300
    assert ev["sample_progress"] == "4/1300"
    assert 0 <= ev["top1_11_share"] <= 1


def test_registry():
    names = [r["shadow"] for r in SHADOW_REGISTRY]
    assert "home_factor_1240" in names
    assert TOTAL_HYPOTHESES == 46


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("semua test lulus")
