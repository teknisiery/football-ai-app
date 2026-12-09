"""Shadow market_anchor: snapshot saja, tanpa mengubah keputusan produksi."""
import json

import pytest

from services.market_anchor_shadow import (
    MARKET_ANCHOR_COLUMNS,
    compute_market_anchor_shadow,
)


def _row():
    return {
        "home_xg": 1.8, "away_xg": 1.1,
        "home_xga": 1.0, "away_xga": 1.6,
        "last5_home_xg": 2.0, "last5_away_xg": 0.9,
        "last5_home_xga": 0.8, "last5_away_xga": 1.8,
        "last5_home_avg_goals": 2.2, "last5_away_avg_goals": 1.0,
        "last5_home_conceded": 0.8, "last5_away_conceded": 2.0,
        "home_avg_goals": 1.55, "away_avg_goals": 1.15,
    }


def _snapshot():
    return compute_market_anchor_shadow(
        _row(), 2.5, 1.90, 1.90,
        odds_1x2={"home": 1.80, "draw": 3.60, "away": 4.20},
        # Konvensi aplikasi: +0,75 = home memberi voor.
        ah_decision={"ah_line": 0.75, "ah_home_odds": 1.95,
                     "ah_away_odds": 1.85},
        score_probs=[(2, 1, 0.4), (1, 1, 0.3), (1, 0, 0.3)],
    )


def test_snapshot_has_all_columns_and_probabilities():
    snap = _snapshot()
    assert set(snap) == set(MARKET_ANCHOR_COLUMNS)
    assert snap["ma_version"] == "market-anchor-shadow-v1"
    assert snap["ma_w_model"] == pytest.approx(0.20)
    for variant in ("market", "xg", "prod", "xg20", "prod20"):
        total = sum(snap[f"ma_{variant}_{suffix}"] for suffix in
                    ("p_over", "p_ou_push", "p_under"))
        assert total == pytest.approx(1.0)
        total_1x2 = sum(snap[f"ma_{variant}_{suffix}"] for suffix in
                        ("p_home", "p_draw", "p_away"))
        assert total_1x2 == pytest.approx(1.0)
    json.dumps(snap)


def test_ah_orientation_and_blend_between_market_and_model():
    snap = _snapshot()
    assert snap["ma_ah_line_internal"] == pytest.approx(0.75)
    # Home favorit memberi 0,75: peluang cover home di bawah peluang away.
    assert snap["ma_market_p_ah_home"] < snap["ma_market_p_ah_away"]
    assert snap["ma_xg20_ah_side"].startswith(("HOME -0.75", "AWAY +0.75"))
    low, high = sorted((snap["ma_market_p_over"], snap["ma_xg_p_over"]))
    assert low <= snap["ma_xg20_p_over"] <= high


def test_missing_optional_markets_still_snapshots_ou():
    snap = compute_market_anchor_shadow(_row(), 2.25, 1.85, 1.95)
    assert snap["ma_market_p_over"] is not None
    assert snap["ma_market_p_ah_home"] is None
    assert snap["ma_prod20_decision"] in ("NO BET", "BET OU OVER 2.25",
                                           "BET OU UNDER 2.25")


def test_invalid_ou_odds_rejected():
    with pytest.raises(ValueError):
        compute_market_anchor_shadow(_row(), 2.5, 0.90, 1.90)


def test_evaluate_shadow_after_settlement():
    import pandas as pd
    from services.market_anchor_shadow import evaluate_market_anchor_shadow

    snap = _snapshot()
    snap.update({"home_goals": 2, "away_goals": 1})
    result = evaluate_market_anchor_shadow(pd.DataFrame([snap]))
    assert result["n"] == 1
    assert result["variants"]["market"]["ou_n"] == 1
    assert result["variants"]["xg20"]["x12_n"] == 1
    assert result["recommendations"]["xg20"]["bets"] >= 0
    assert evaluate_market_anchor_shadow(pd.DataFrame())["n"] == 0


def test_evaluate_quarter_lines_use_fractional_outcomes():
    import math
    import pandas as pd
    from services.market_anchor_shadow import evaluate_market_anchor_shadow

    def row(ou_line, home_goals, away_goals):
        snap = {
            "ma_version": "market-anchor-shadow-v1",
            "ma_ou_line": ou_line,
            "ma_ah_line_internal": 0.75,
            "home_goals": home_goals, "away_goals": away_goals,
        }
        for variant in ("market", "xg", "prod", "xg20", "prod20"):
            snap.update({
                f"ma_{variant}_p_over": 0.4,
                f"ma_{variant}_p_ou_push": 0.2,
                f"ma_{variant}_p_under": 0.4,
                f"ma_{variant}_p_ah_home": 0.4,
                f"ma_{variant}_p_ah_push": 0.2,
                f"ma_{variant}_p_ah_away": 0.4,
                f"ma_{variant}_p_home": 0.5,
                f"ma_{variant}_p_draw": 0.25,
                f"ma_{variant}_p_away": 0.25,
                f"ma_{variant}_p_btts": 0.5,
            })
        return snap

    # Over 2,25 total 2 = half lose (outcome 0,25). Probabilitas
    # fraksionalnya 0,4 + 0,5*0,2 = 0,5, jadi Brier = 0,25^2.
    result = evaluate_market_anchor_shadow(pd.DataFrame([row(2.25, 2, 0)]))
    market = result["variants"]["market"]
    assert market["ou_brier"] == pytest.approx(0.0625)
    assert market["ou_logloss"] == pytest.approx(math.log(2))
    # AH home memberi 0,75 dan menang selisih 2 = menang penuh.
    assert market["ah_brier"] == pytest.approx(0.25)

    # Over 2,75 total 3 = half win (outcome 0,75), bukan menang penuh;
    # AH home memberi 0,75 dan menang selisih 1 juga half win.
    result = evaluate_market_anchor_shadow(pd.DataFrame([row(2.75, 2, 1)]))
    assert result["variants"]["market"]["ou_brier"] == pytest.approx(0.0625)
    assert result["variants"]["market"]["ah_brier"] == pytest.approx(0.0625)
