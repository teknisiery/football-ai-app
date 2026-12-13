import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

sys.modules.setdefault("streamlit", MagicMock())

from services.pure_fair_odds_shadow import (
    BANNED_FEATURE_TOKENS,
    CS_LABELS,
    FEATURES,
    PURE_FAIR_ODDS_COLUMNS,
    ah_category_probs,
    compute_pure_fair_odds_shadow,
    evaluate_pure_fair_odds_shadow,
    ev_from_categories,
    extract_pure_features,
    fair_odds_from_categories,
    ou_category_probs,
    score_grid,
)

APP_SOURCE = Path("app.py").read_text(encoding="utf-8")
NOW = datetime(2026, 12, 13, 5, 0, tzinfo=timezone.utc)


def complete_row(**overrides):
    row = {
        "kickoff_time": "2026-12-13 20:00",
        "home_xg": 1.7, "away_xg": 1.2,
        "home_xga": 1.1, "away_xga": 1.5,
        "last5_home_xg": 1.8, "last5_away_xg": 1.1,
        "last5_home_xga": 1.0, "last5_away_xga": 1.6,
        "last5_home_avg_goals": 1.8, "last5_away_avg_goals": 1.2,
        "last5_home_conceded": 1.0, "last5_away_conceded": 1.6,
        "last5_home_over25": 0.6, "last5_away_over25": 0.4,
        "last5_home_btts": 0.6, "last5_away_btts": 0.4,
        "home_ppg_all": 1.8, "away_ppg_all": 1.2,
        "home_ppg_last5": 2.0, "away_ppg_last5": 1.0,
        "home_position": 3, "away_position": 10,
        "league_team_count": 18,
        "home_form_results": "WWDWL", "away_form_results": "LLDWL",
        "home_last_match_date_league": "2026-12-06",
        "away_last_match_date_league": "2026-12-07",
        "home_matches_last_14d_league": 3,
        "away_matches_last_14d_league": 4,
        "home_index": 0.4, "away_index": -0.2,
        "home_coverage": 0.88, "away_coverage": 0.8,
        "besoccer_elo_home": 62, "besoccer_elo_away": 55,
        "besoccer_tilt_home": 4.0, "besoccer_tilt_away": -3.0,
        "besoccer_xg_home": 1.7, "besoccer_xg_away": 1.1,
        "besoccer_elo_prob_home": 50.0,
        "besoccer_elo_prob_draw": 25.0,
        "besoccer_elo_prob_away": 25.0,
        "stats_source": "makeyourstats",
        "stats_snapshot_at": "2026-12-13T04:00:00Z",
        "mentalitas_source": "futbol24",
        "mentalitas_snapshot_at": "2026-12-13T04:10:00Z",
        "besoccer_source": "besoccer",
        "besoccer_snapshot_at_utc": "2026-12-13T04:20:00Z",
        "odds_source": "goaloo",
        "odds_snapshot_at": "2026-12-13T04:30:00Z",
    }
    row.update(overrides)
    return row


def market():
    return {
        "x12_home": 2.0, "x12_draw": 3.4, "x12_away": 3.8,
        "ah_line": 0.5, "ah_home": 1.95, "ah_away": 1.95,
        "ou_line": 2.75, "ou_over": 1.9, "ou_under": 2.0,
        "cs_odds": {label: 12.0 for label in CS_LABELS},
        "source": "goaloo", "snapshot_at": "2026-12-13T04:30:00Z",
    }


def snapshot(**overrides):
    return compute_pure_fair_odds_shadow(
        complete_row(**overrides), summary={}, market=market(), now=NOW)


def test_no_market_features_and_candidate_b_excludes_besoccer_prob():
    for features in FEATURES.values():
        for feature in features:
            assert not any(
                token in feature.lower()
                for token in BANNED_FEATURE_TOKENS), feature
    assert any("besoccer_prob" in f for f in FEATURES["a"])
    assert not any("besoccer_prob" in f for f in FEATURES["b"])


def test_market_odds_do_not_change_lambda_or_fair_odds():
    first = snapshot()
    changed_market = market()
    changed_market.update({
        "x12_home": 9.0, "ah_home": 9.0, "ou_over": 9.0,
        "cs_odds": {label: 99.0 for label in CS_LABELS},
    })
    second = compute_pure_fair_odds_shadow(
        complete_row(), summary={}, market=changed_market, now=NOW)
    for cand in ("a", "b"):
        assert first[f"pfo_{cand}_status"] == "complete"
        assert first[f"pfo_{cand}_lambda_home"] == second[
            f"pfo_{cand}_lambda_home"]
        assert first[f"pfo_{cand}_fair_ah_home"] == second[
            f"pfo_{cand}_fair_ah_home"]
        assert first[f"pfo_{cand}_cs_probs_json"] == second[
            f"pfo_{cand}_cs_probs_json"]


def test_fair_odds_exact_categories():
    grid = score_grid(1.5, 1.0, rho=-0.06)
    for cats in (
            ah_category_probs(grid, 0.25, "home"),
            ah_category_probs(grid, 0.0, "away"),
            ou_category_probs(grid, 2.75, "over"),
            ou_category_probs(grid, 2.5, "under")):
        assert math.isclose(sum(cats), 1.0)
        assert abs(ev_from_categories(
            cats, fair_odds_from_categories(cats))) < 1e-10
    snap = snapshot()
    for cand in ("a", "b"):
        cats = json.loads(snap[f"pfo_{cand}_ah_home_categories_json"])
        assert abs(ev_from_categories(
            cats, snap[f"pfo_{cand}_fair_ah_home"])) < 1e-10
        assert snap[f"pfo_{cand}_balanced_ah_line_internal"] is not None
        assert snap[f"pfo_{cand}_balanced_ou_line"] is not None


def test_incomplete_and_after_kickoff_not_imputed():
    incomplete = snapshot(besoccer_xg_home=None)
    assert incomplete["pfo_a_status"] == "incomplete"
    assert incomplete["pfo_b_status"] == "incomplete"
    assert incomplete["pfo_a_lambda_home"] is None
    assert "own_besoccer_xg" in json.loads(
        incomplete["pfo_a_missing_features_json"])
    after = compute_pure_fair_odds_shadow(
        complete_row(), market=market(),
        now=datetime(2026, 12, 13, 14, 0, tzinfo=timezone.utc))
    assert after["pfo_a_status"] == "after_kickoff"
    assert after["pfo_b_lambda_home"] is None


def test_extract_features_ignores_market_columns():
    row = complete_row(
        current_over_odds=99, ah_line=99, cs_odds=99,
        closing_odds=99, market_prob=0.99)
    home, away = extract_pure_features(row)
    assert home["own_xg_as"] == 1.7
    assert away["own_xg_as"] == 1.2
    assert not any("odds" in key for key in home)


def test_evaluator_settled_only_pending_counts_and_clv():
    snap = snapshot()
    base = {
        "match_uid": "A|B|2026-12-13 20:00",
        "home_team": "A", "away_team": "B",
        "kickoff_time": "2026-12-13 20:00",
        **snap,
    }
    pending = pd.DataFrame([base])
    result_pending = evaluate_pure_fair_odds_shadow(
        pd.DataFrame(), pending_df=pending)
    assert result_pending["a"]["pending_n"] == 1
    assert result_pending["a"]["settled_n"] == 0
    assert result_pending["a"]["markets"]["ou"]["model"]["n"] == 0

    settled = pd.DataFrame([{
        **base, "home_goals": 2, "away_goals": 1,
        "close_ou_line": 2.75, "close_over_odds": 1.8,
        "close_under_odds": 2.1,
        "close_ah_line_internal": 0.5,
        "close_ah_home_odds": 1.85, "close_ah_away_odds": 2.05,
        "close_1x2_home_odds": 1.9,
        "close_1x2_draw_odds": 3.5,
        "close_1x2_away_odds": 4.0,
    }])
    result = evaluate_pure_fair_odds_shadow(
        settled, pending_df=pending, dataset_df=settled)
    for cand in ("a", "b"):
        assert result[cand]["settled_n"] == 1
        assert result[cand]["pending_n"] == 0
        for market_name in ("1x2", "ah", "ou", "cs"):
            values = result[cand]["markets"][market_name]
            assert values["model"]["n"] == 1
            assert values["market"]["n"] == 1
            assert values["model"]["brier"] is not None
            assert values["model"]["ece"] is not None
            assert "ev_gt_2" in values["simulations"]
            assert "ev_gt_5" in values["simulations"]


def test_app_integration_save_pending_learning_and_contract():
    assert "PURE_FAIR_ODDS_COLUMNS" in APP_SOURCE
    assert "compute_pure_fair_odds_shadow" in APP_SOURCE
    assert "evaluate_pure_fair_odds_shadow" in APP_SOURCE
    assert "pure_fair_odds_shadow" in APP_SOURCE
    assert "Fair Odds Murni Shadow A/B" in APP_SOURCE
    assert "_cached_by_data(\n                \"pure_fair_odds_eval\"" in APP_SOURCE
    assert len(PURE_FAIR_ODDS_COLUMNS) == len(set(PURE_FAIR_ODDS_COLUMNS))


def test_production_decision_paths_unchanged_by_shadow_block():
    # Blok shadow berada sesudah opposite dan hanya menulis summary;
    # tidak ada assignment stake/recommendation di blok fair odds.
    start = APP_SOURCE.index("# Fair odds murni A/B")
    end = APP_SOURCE.index("return summary", start)
    block = APP_SOURCE[start:end]
    assert "stake" not in block
    assert "recommendation" not in block
    assert "threshold" not in block
