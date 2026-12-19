import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.anchor_variants_shadow import (
    compute_line_shopping_snapshot,
    evaluate_line_shopping,
    normalize_ah_line,
)

NOW = "2026-12-19T08:00:00Z"
KICKOFF = "2026-12-19 18:00:00"  # WIB = 11:00Z


def _summary():
    return {"xgb_shrink_anchor_shadow": {
        "xsa_line": 3.0, "xsa_over_odds": 1.95,
        "xsa_under_odds": 1.95, "xsa_p_market_over": 0.50}}


def _row(**extra):
    row = {
        "ls_source": "goaloo",
        "odds_snapshot_at_utc": "2026-12-19T07:58:00Z",
        "ls_bet365_odds_snapshot_at_utc": "2026-12-19T07:58:00Z",
        "ls_sbobet_odds_snapshot_at_utc": "2026-12-19T07:59:00Z",
        "ls_crown_odds_snapshot_at_utc": "2026-12-19T08:00:00Z",
        "ls_sbobet_ou_line": 3.0, "ls_sbobet_over_odds": 2.02,
        "ls_sbobet_under_odds": 1.90,
        "ls_crown_ou_line": 3.0, "ls_crown_over_odds": 1.98,
        "ls_crown_under_odds": 1.97,
        # Kandang favorit 1X2 -> voor home -> garis ternormalisasi
        # positif; Sbobet/Crown mentah berlawanan tanda.
        "market_odds_1x2_home": 1.80, "market_odds_1x2_away": 4.20,
        "ah_line": 0.75, "ah_home_odds": 1.95, "ah_away_odds": 1.95,
        "ls_sbobet_ah_line_raw": -0.75,
        "ls_sbobet_ah_home_odds": 2.00, "ls_sbobet_ah_away_odds": 1.90,
        "ls_crown_ah_line_raw": -0.75,
        "ls_crown_ah_home_odds": 1.98, "ls_crown_ah_away_odds": 1.97,
    }
    row.update(extra)
    return row


def test_v2_complete_per_book_timestamps_and_ah_normalized():
    out = compute_line_shopping_snapshot(
        _summary(), row=_row(), kickoff_time=KICKOFF, now=NOW)
    assert out["ls_status"] == "complete"
    assert out["ls_ah_status"] == "complete"
    assert out["ls_timestamp_spread_seconds"] == 120
    assert out["ls_ah_voor"] == "home"
    assert out["ls_sbobet_ah_line_raw"] == -0.75
    assert out["ls_sbobet_ah_line"] == 0.75
    assert out["ls_sbobet_ah_sign_normalized"] is True
    assert out["ls_bet365_ah_sign_normalized"] is False
    assert out["ls_best_over_bookmaker"] == "Sbobet"
    assert out["ls_best_ah_home_bookmaker"] == "Sbobet"
    assert out["ls_best_ah_home_gain_vs_bet365"] > 0
    assert out["ls_best_ah_away_bookmaker"] == "Crown"


def test_shared_timestamp_only_is_incomplete_v2():
    row = _row()
    for book in ("bet365", "sbobet", "crown"):
        del row[f"ls_{book}_odds_snapshot_at_utc"]
    del row["odds_snapshot_at_utc"]
    row["ls_odds_snapshot_at_utc"] = NOW
    out = compute_line_shopping_snapshot(
        _summary(), row=row, kickoff_time=KICKOFF, now=NOW)
    assert out["ls_status"] == "incomplete"
    assert "sbobet_odds_snapshot_at" in out["ls_status_reason"]
    assert "crown_odds_snapshot_at" in out["ls_status_reason"]


def test_timestamp_spread_over_300s_incomplete():
    out = compute_line_shopping_snapshot(
        _summary(),
        row=_row(ls_crown_odds_snapshot_at_utc="2026-12-19T08:10:00Z"),
        kickoff_time=KICKOFF, now="2026-12-19T08:10:00Z")
    assert out["ls_status"] == "incomplete"
    assert "timestamp_spread_gt_300s" in out["ls_status_reason"]


def test_zero_odds_pair_atomic_and_away_voor():
    out = compute_line_shopping_snapshot(
        _summary(),
        row=_row(ls_sbobet_over_odds=0.0,
                 market_odds_1x2_home=4.20,
                 market_odds_1x2_away=1.80),
        kickoff_time=KICKOFF, now=NOW)
    # Pasangan Sbobet OU gugur dua sisi, bukan hanya Over.
    assert out["ls_sbobet_over_odds"] is None
    assert out["ls_sbobet_under_odds"] is None
    assert out["ls_status"] == "incomplete"
    # Voor away -> garis ternormalisasi negatif.
    assert out["ls_ah_voor"] == "away"
    assert out["ls_sbobet_ah_line"] == -0.75
    assert normalize_ah_line(0.5, None) is None


def test_evaluator_same_line_v1_v2_and_after_kickoff_excluded():
    import pandas as pd

    v2 = compute_line_shopping_snapshot(
        _summary(), row=_row(), kickoff_time=KICKOFF, now=NOW)
    v1 = dict(v2)
    v1.update({
        "ls_version": "line-shopping-shadow-v1-20261216",
        # Mentah v1 berlawanan tanda; evaluator normalisasi ulang.
        "ls_sbobet_ah_line": -0.75, "ls_crown_ah_line": -0.75,
        "ls_bet365_ah_line": 0.75, "ls_ah_voor": None,
        "market_odds_1x2_home": 1.80, "market_odds_1x2_away": 4.20,
    })
    late = dict(v2, ls_status="after_kickoff")
    hist = pd.DataFrame([
        {**v2, "match_uid": "m2", "home_team": "A", "away_team": "B"},
        {**v1, "match_uid": "m1", "home_team": "C", "away_team": "D"},
        {**late, "match_uid": "m3", "home_team": "E", "away_team": "F"},
    ])
    ev = evaluate_line_shopping(hist)
    assert ev["total_snapshot_n"] == 3
    assert ev["after_kickoff_n"] == 1
    assert ev["ou_same_line_all3_n"] == 2
    assert ev["ah_same_line_all3_n"] == 2
    assert ev["gain_ou_same_line_all3_mean"] > 0
    assert ev["gain_ah_same_line_all3_mean"] > 0
    assert ev["gain_ou_pairwise_se_cluster_match"] is not None
    assert ev["margin_ou_sbobet_median"] is not None
    assert ev["timestamp_spread_n"] == 1  # hanya v2 non-after
    assert ev["target_same_line_n"] == 300
