"""AH V3 residual Paper Shadow: definisi beku 2026-12-14."""
import pandas as pd

from services.ah_v3_shadow import (
    AH_V3_COLUMNS, AH_V3_HOME_ADVANTAGE, AH_V3_VERSION,
    ah_v3_cover_probs, ah_v3_lambdas, compute_ah_v3_shadow,
    evaluate_ah_v3_shadow,
)
from services.shadow_governance import SHADOW_REGISTRY

FEATURES = {
    "home_xg": 1.6, "home_xga": 1.0, "away_xg": 1.1, "away_xga": 1.4,
    "last5_home_xg": 1.8, "last5_home_xga": 0.9,
    "last5_away_xg": 1.0, "last5_away_xga": 1.5,
    "odds_source": "goaloo", "odds_bookmaker": "Bet365",
    "odds_snapshot_at": "2026-12-14T10:00:00Z",
    "stats_source": "makeyourstats",
    "stats_snapshot_at": "2026-12-14T09:00:00Z",
}
SUMMARY = {
    "expected_goal": 2.7, "ah_line": 0.5,
    "ah_home_odds": 1.95, "ah_away_odds": 1.95,
    "prediction_ah": "AWAY", "stake_ah": 0.0,
}
KICKOFF = "2026-12-14 20:00"  # WIB naive
NOW = "2026-12-14T11:00:00Z"  # 18:00 WIB, sebelum kickoff


def _snapshot(**kw):
    return compute_ah_v3_shadow(
        kw.get("features", FEATURES), summary=kw.get("summary", SUMMARY),
        kickoff_time=kw.get("kickoff", KICKOFF), now=kw.get("now", NOW))


def test_lambdas_xga_aware_home_advantage_total_preserved():
    feats = {
        "home_xg_as": 1.6, "home_xga_as": 1.0,
        "away_xg_as": 1.1, "away_xga_as": 1.4,
        "home_xg_l5": 1.8, "home_xga_l5": 0.9,
        "away_xg_l5": 1.0, "away_xga_l5": 1.5,
    }
    lam_home, lam_away, total = ah_v3_lambdas(feats, 2.7)
    assert total == 2.7
    assert abs(lam_home + lam_away - 2.7) < 1e-9
    # raw_home=1.575 raw_away=1.0, margin raw 0.575 + HA 0.35,
    # diskalakan 2.7/2.575.
    assert abs((lam_home - lam_away) - 0.925 * 2.7 / 2.575) < 1e-9
    assert AH_V3_HOME_ADVANTAGE == 0.35
    assert ah_v3_lambdas({**feats, "home_xg_as": None}, 2.7) is None


def test_cover_probs_quarter_and_integer_lines():
    win, push, lose = ah_v3_cover_probs(1.6, 1.1, 0.25)
    assert abs(win + push + lose - 1.0) < 1e-9
    assert 0 < push < 0.2  # setengah push garis 0
    win0, push0, lose0 = ah_v3_cover_probs(1.6, 1.1, 0.0)
    assert push0 > push
    # Kategori menang murni sama; fraksional garis 0 lebih tinggi
    # karena push penuh vs setengah push.
    assert abs(win0 - win) < 1e-9
    assert win0 + 0.5 * push0 > win + 0.5 * push
    # Simetri tukar lambda + balik garis.
    w2, p2, l2 = ah_v3_cover_probs(1.1, 1.6, -0.25)
    assert abs(w2 - lose) < 1e-9 and abs(l2 - win) < 1e-9


def test_snapshot_complete_blend_ev_paper():
    snap = _snapshot()
    assert set(snap) == set(AH_V3_COLUMNS)
    assert snap["ah_v3_version"] == AH_V3_VERSION
    assert snap["ah_v3_status"] == "complete"
    assert snap["ah_v3_missing_features"] is None
    assert snap["ah_v3_odds_source"] == "goaloo"
    assert snap["ah_v3_snapshot_at_utc"] == NOW
    assert snap["ah_v3_kickoff_utc"] == "2026-12-14T13:00:00Z"
    assert snap["ah_v3_stake_real"] == 0.0
    # Blend fraksional = 80% pasar + 20% V3.
    expected = (0.8 * snap["ah_v3_p_market_home_fractional"]
                + 0.2 * snap["ah_v3_p_v3_home_fractional"])
    assert abs(snap["ah_v3_p_blend_home_fractional"] - expected) < 1e-12
    # Kategori sisi terpilih jumlah 1, confidence fraksional.
    assert abs(snap["ah_v3_p_cover"] + snap["ah_v3_p_push"]
               + snap["ah_v3_p_lose"] - 1.0) < 1e-9
    assert abs(snap["ah_v3_confidence"]
               - (snap["ah_v3_p_cover"] + 0.5 * snap["ah_v3_p_push"])) < 1e-9
    # Display line konvensi bandar.
    if snap["ah_v3_side"] == "HOME":
        assert snap["ah_v3_display_line"] == -0.5
    else:
        assert snap["ah_v3_display_line"] == 0.5
    if snap["ah_v3_ev"] > 0.02:
        assert snap["ah_v3_decision"] == "BET"
        assert snap["ah_v3_stake_hypothetical"] == 100000.0
    else:
        assert snap["ah_v3_decision"] == "NO BET"
        assert snap["ah_v3_stake_hypothetical"] == 0.0
    # Summary produksi tidak diubah.
    assert SUMMARY["prediction_ah"] == "AWAY" and SUMMARY["stake_ah"] == 0.0


def test_snapshot_incomplete_and_after_kickoff_excluded_decision():
    feats = dict(FEATURES)
    del feats["last5_away_xga"]
    snap = _snapshot(features=feats)
    assert snap["ah_v3_status"] == "incomplete"
    assert "away_xga_l5" in snap["ah_v3_missing_features"]
    assert snap["ah_v3_decision"] is None
    assert snap["ah_v3_stake_hypothetical"] == 0.0
    late = _snapshot(now="2026-12-14T14:00:00Z")  # 21:00 WIB > KO
    assert late["ah_v3_status"] == "after_kickoff"
    assert late["ah_v3_decision"] is None
    assert late["ah_v3_stake_real"] == 0.0


def test_recompute_from_snapshot_aliases_stable():
    snap = _snapshot()
    again = compute_ah_v3_shadow(
        snap, summary=SUMMARY, kickoff_time=KICKOFF, now=NOW)
    for col in ("ah_v3_lambda_home", "ah_v3_lambda_away", "ah_v3_side",
                "ah_v3_ev", "ah_v3_confidence", "ah_v3_decision",
                "ah_v3_odds_source", "ah_v3_stats_source"):
        assert again[col] == snap[col]


def _settled_row(uid, home, away, **over):
    snap = _snapshot()
    row = {**snap, "match_uid": uid, "kickoff_time": KICKOFF,
           "home_goals": home, "away_goals": away,
           "close_ah_home_odds": 1.90, "close_ah_away_odds": 2.00,
           "close_ah_record_at": "2026-12-14T12:45:00Z"}  # 15m sebelum KO
    row.update(over)
    return row


def test_evaluator_brier_roi_clv_gates():
    rows = [
        _settled_row("a", 2, 0),
        _settled_row("b", 1, 1),
        _settled_row("c", 0, 2, ah_v3_decision="NO BET",
                     ah_v3_stake_hypothetical=0.0),
        _settled_row("d", None, None),
        _settled_row("e", 3, 0, ah_v3_status="after_kickoff"),
    ]
    result = evaluate_ah_v3_shadow(pd.DataFrame(rows))
    assert result["total_snapshot_n"] == 5
    assert result["complete_n"] == 4
    assert result["after_kickoff_n"] == 1
    assert result["pending_n"] == 1
    assert result["settled_n"] == 3
    assert result["brier_n"] == 3
    assert result["brier_blend"] is not None
    assert result["brier_market"] is not None
    assert abs(result["brier_diff_blend_minus_market"]
               - (result["brier_blend"] - result["brier_market"])) < 1e-12
    assert result["gates"]["brier_beats_market"] is (
        result["brier_diff_blend_minus_market"] < 0)
    assert result["min_sample"] == 700
    assert result["gates"]["sample_700"] is False
    # CLV hanya BET complete dengan closing valid.
    assert result["clv_adj_n"] == result["bets"]
    assert result["modal_flat"] == result["bets"] * 100000.0


def test_evaluator_empty_and_registry():
    result = evaluate_ah_v3_shadow(pd.DataFrame())
    assert result["total_snapshot_n"] == 0
    assert result["brier_diff_blend_minus_market"] is None
    entry = [r for r in SHADOW_REGISTRY
             if r["shadow"] == "ah_v3_residual_paper"]
    assert len(entry) == 1
    assert entry[0]["min_sample"] == "700 paper AH settle"
    assert entry[0]["hypotheses"] == 1


def test_app_integration_lazy_and_save_pending():
    app = open("app.py", encoding="utf-8").read()
    assert "from services.ah_v3_shadow import" in app
    assert "+ AH_V3_COLUMNS" in app
    assert 'summary["ah_v3_shadow"] = compute_ah_v3_shadow(' in app
    assert "AH V3 Residual Paper Shadow" in app
    # Evaluator di dalam blok lazy shadow Learning.
    lazy = app.index("Tampilkan Evaluator Shadow Learning (berat)")
    assert app.index("AH V3 Residual Paper Shadow") > lazy
