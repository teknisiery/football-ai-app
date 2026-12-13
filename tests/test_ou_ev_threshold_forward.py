"""Regresi forward test threshold EV OU (dibekukan 2026-12-13).

Threshold >0/2/5/8/10% dicatat paralel untuk EV mentah dan EV
shadow. Shadow tidak mengubah keputusan/stake/threshold produksi.
"""
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ou_ev_threshold_forward import (
    OU_EV_FORWARD_COLUMNS,
    OU_EV_FORWARD_THRESHOLDS,
    OU_EV_FORWARD_VERSION,
    compute_ou_ev_threshold_forward,
    evaluate_ou_ev_threshold_forward,
    settle_ou_ev_forward,
)
import services.pending_service as pending_service
from services.pending_service import PendingService

NOW = datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc)
KICKOFF = "2026-12-13 19:00:00"  # WIB = 12:00 UTC


def _summary(**overrides):
    summary = {
        "ou_model_direction": "OVER",
        "ou_pred": "OVER",
        "ou_model_line": 2.75,
        "ou_line": 2.75,
        "ou_over_odds": 1.95,
        "ou_under_odds": 1.85,
        "ou_selected_odds": 1.95,
        "ou_selected_ev": 0.085,
        "ou_ev_over": 0.085,
        "ou_ev_under": -0.12,
        "ou_prob_selected": 0.58,
        "recommendation": "TARUHAN OVER",
        "stake": 100000.0,
        "confidence_calibration_shadow": {
            "cc_ou_side": "OVER",
            "cc_ou_p_model_raw": 0.575,
            "cc_ou_p_market_devig": 0.51,
            "cc_ou_confidence_shadow": 0.53,
            "cc_ou_base_source": "blend80_20",
        },
    }
    summary.update(overrides)
    return summary


def test_snapshot_complete_threshold_paralel_shadow_approx():
    before = _summary()
    snap = compute_ou_ev_threshold_forward(
        before, kickoff_time=KICKOFF, now=NOW)

    assert set(OU_EV_FORWARD_COLUMNS) <= set(snap)
    assert snap["ou_ev_fwd_version"] == OU_EV_FORWARD_VERSION
    assert snap["ou_ev_fwd_snapshot_at"] == NOW.isoformat()
    assert snap["ou_ev_fwd_kickoff_utc"] == "2026-12-13T12:00:00+00:00"
    assert snap["ou_ev_fwd_status"] == "complete"
    assert snap["ou_ev_fwd_side"] == "OVER"
    assert snap["ou_ev_fwd_line"] == 2.75
    assert snap["ou_ev_fwd_odds"] == 1.95
    assert snap["ou_ev_fwd_ev_raw"] == 0.085
    assert snap["ou_ev_fwd_p_model"] == 0.575
    assert snap["ou_ev_fwd_p_market"] == 0.51
    assert snap["ou_ev_fwd_p_shadow"] == 0.53
    # Garis kuarter + probabilitas fraksional saja = approx eksplisit.
    assert snap["ou_ev_fwd_ev_shadow_exact"] is False
    assert snap["ou_ev_fwd_ev_shadow_method"] == \
        "approx_fractional_probability"
    assert abs(snap["ou_ev_fwd_ev_shadow"]
               - (0.53 * 0.95 - 0.47)) < 1e-12
    # EV mentah 8,5% lolos >0/2/5/8, belum >10; paralel, bukan pilihan.
    assert [snap[f"ou_ev_fwd_raw_pass_gt_{label}"]
            for label in (0, 2, 5, 8, 10)] == \
        [True, True, True, True, False]
    assert OU_EV_FORWARD_THRESHOLDS == (0.0, 0.02, 0.05, 0.08, 0.10)
    # Produksi tidak disentuh.
    assert before["recommendation"] == "TARUHAN OVER"
    assert before["stake"] == 100000.0
    assert "ou_ev_threshold_forward" not in before


def test_snapshot_shadow_exact_garis_setengah_dan_kategori():
    half = compute_ou_ev_threshold_forward(
        _summary(ou_model_line=2.5, ou_line=2.5),
        kickoff_time=KICKOFF, now=NOW)
    assert half["ou_ev_fwd_ev_shadow_exact"] is True
    assert half["ou_ev_fwd_p_shadow_cover"] == 0.53
    assert half["ou_ev_fwd_p_shadow_push"] == 0.0
    assert half["ou_ev_fwd_p_shadow_lose"] == 0.47

    cc = dict(_summary()["confidence_calibration_shadow"])
    cc.update({
        "cc_ou_p_shadow_cover": 0.50,
        "cc_ou_p_shadow_push": 0.06,
        "cc_ou_p_shadow_lose": 0.44,
    })
    exact = compute_ou_ev_threshold_forward(
        _summary(confidence_calibration_shadow=cc),
        kickoff_time=KICKOFF, now=NOW)
    assert exact["ou_ev_fwd_ev_shadow_exact"] is True
    assert exact["ou_ev_fwd_ev_shadow_method"] == \
        "exact_shadow_categories"
    assert abs(exact["ou_ev_fwd_ev_shadow"]
               - (0.50 * 0.95 - 0.44)) < 1e-12


def test_snapshot_incomplete_after_kickoff_dan_tanpa_shadow():
    incomplete = compute_ou_ev_threshold_forward(
        {}, kickoff_time=KICKOFF, now=NOW)
    assert incomplete["ou_ev_fwd_status"] == "incomplete"
    assert incomplete["ou_ev_fwd_side"] is None
    assert incomplete["ou_ev_fwd_ev_raw"] is None

    after = compute_ou_ev_threshold_forward(
        _summary(), kickoff_time=KICKOFF,
        now=datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc))
    assert after["ou_ev_fwd_status"] == "after_kickoff"

    no_shadow = compute_ou_ev_threshold_forward(
        _summary(confidence_calibration_shadow=None),
        kickoff_time=KICKOFF, now=NOW)
    assert no_shadow["ou_ev_fwd_status"] == "complete"
    assert no_shadow["ou_ev_fwd_p_shadow"] is None
    assert no_shadow["ou_ev_fwd_ev_shadow"] is None
    assert no_shadow["ou_ev_fwd_p_market_source"] == \
        "binary_devig_approx"


def test_settle_half_push_full_exact():
    profit, label, outcome = settle_ou_ev_forward(
        2, 1, "OVER", 2.75, 1.95)
    assert label == "HALF WIN" and outcome == 0.75
    assert abs(profit - 47500.0) < 1e-9

    profit, label, outcome = settle_ou_ev_forward(
        1, 1, "OVER", 2.25, 2.0)
    assert label == "HALF LOSE" and outcome == 0.25
    assert profit == -50000.0

    profit, label, outcome = settle_ou_ev_forward(
        2, 1, "UNDER", 3.0, 1.90)
    assert label == "PUSH" and outcome == 0.5 and profit == 0.0

    profit, label, outcome = settle_ou_ev_forward(
        3, 1, "OVER", 2.5, 1.80)
    assert label == "FULL WIN" and outcome == 1.0
    assert abs(profit - 80000.0) < 1e-9


def _row(uid, kickoff, ev_raw, ev_shadow, side="OVER", line=2.75,
         odds=1.95, status="complete", **overrides):
    row = {
        "match_uid": uid,
        "home_team": f"Home {uid}",
        "away_team": f"Away {uid}",
        "kickoff_time": kickoff,
        "ou_ev_fwd_version": OU_EV_FORWARD_VERSION,
        "ou_ev_fwd_snapshot_at": "2026-12-13T10:00:00+00:00",
        "ou_ev_fwd_kickoff_utc": "2026-12-13T12:00:00+00:00",
        "ou_ev_fwd_status": status,
        "ou_ev_fwd_side": side,
        "ou_ev_fwd_line": line,
        "ou_ev_fwd_odds": odds,
        "ou_ev_fwd_ev_raw": ev_raw,
        "ou_ev_fwd_p_model": 0.60,
        "ou_ev_fwd_p_market": 0.52,
        "ou_ev_fwd_p_shadow": 0.54,
        "ou_ev_fwd_ev_shadow": ev_shadow,
        "ou_ev_fwd_ev_shadow_exact": False,
        "ou_ev_fwd_ev_shadow_method": "approx_fractional_probability",
    }
    row.update(overrides)
    return row


def test_evaluator_paralel_settle_saja_clv_drawdown_streak_dedupe():
    hist = pd.DataFrame([
        # Raw >10, shadow >0: half win, CLV same-line positif.
        _row("a", "2026-12-13 19:00:00", 0.12, 0.01,
             home_goals=2, away_goals=1,
             close_ou_line=2.75, close_over_odds=1.85,
             close_under_odds=1.95),
        # Raw >5 (bukan >8), shadow >10: full lose; closing beda garis.
        _row("b", "2026-12-13 21:00:00", 0.06, 0.11,
             home_goals=1, away_goals=0,
             close_ou_line=2.5, close_over_odds=1.70),
        # Raw tepat 2% tidak lolos >2 (strict), shadow negatif: push.
        _row("c", "2026-12-13 23:00:00", 0.02, -0.01,
             side="UNDER", line=3.0, odds=1.90,
             home_goals=2, away_goals=1,
             close_ou_line=3.0, close_under_odds=1.90),
        # Raw >0 saja: half lose.
        _row("d", "2026-12-14 01:00:00", 0.01, -0.02,
             line=2.25, odds=2.0, home_goals=1, away_goals=1),
        # Incomplete/after tidak masuk kelompok threshold.
        _row("e", "2026-12-14 03:00:00", 0.20, 0.20,
             status="incomplete", home_goals=3, away_goals=0),
        _row("f", "2026-12-14 05:00:00", 0.20, 0.20,
             status="after_kickoff", home_goals=3, away_goals=0),
        # Baris lama kosong aman.
        {"match_uid": "lama", "home_goals": 1, "away_goals": 0},
    ])
    dataset = hist.iloc[[0]].copy()
    pending = pd.DataFrame([
        _row("g", "2026-12-14 19:00:00", 0.09, 0.03),
        _row("a", "2026-12-13 19:00:00", 0.12, 0.01),  # duplikat settle
        _row("h", "2026-12-14 21:00:00", -0.01, 0.06),
    ])

    result = evaluate_ou_ev_threshold_forward(
        hist, pending_df=pending, dataset_df=dataset)

    assert result["total_snapshot_n"] == 8
    assert result["complete_n"] == 6
    assert result["incomplete_n"] == 1
    assert result["after_kickoff_n"] == 1
    assert result["pending_snapshot_n"] == 2
    assert result["settled_snapshot_n"] == 4

    raw0 = result["raw"]["gt_0"]
    assert raw0["pending_n"] == 1
    assert raw0["settled_n"] == 4
    assert raw0["half_win"] == 1 and raw0["full_lose"] == 1
    assert raw0["push"] == 1 and raw0["half_lose"] == 1
    assert raw0["w"] == 0.5 and raw0["p"] == 2.0 and raw0["l"] == 1.5
    assert raw0["win_fractional_sum"] == 1.5
    assert raw0["win_fractional_rate"] == 0.375
    # +47.500 -100.000 +0 -50.000; Pending tidak ikut profit.
    assert abs(raw0["profit"] - (-102500.0)) < 1e-9
    assert abs(raw0["roi"] - (-102500.0 / 400000.0)) < 1e-12
    assert raw0["clv_n"] == 2  # a same-line + c same-line; b beda garis
    assert abs(raw0["clv_mean"]
               - ((1.95 / 1.85 - 1) + 0.0) / 2) < 1e-12
    assert raw0["clv_positive"] == 0.5
    assert raw0["brier_model_n"] == 4
    assert raw0["brier_market_n"] == 4
    assert raw0["brier_model"] is not None
    assert raw0["log_loss_model"] is not None
    assert raw0["brier_market"] < raw0["brier_model"]
    assert abs(raw0["max_drawdown"] - (-150000.0)) < 1e-9
    assert raw0["max_win_streak"] == 1
    assert raw0["max_lose_streak"] == 1  # push memutus streak
    assert raw0["current_streak_type"] == "LOSE"

    # Kelompok bersarang paralel dan strict >.
    assert result["raw"]["gt_2"]["settled_n"] == 2
    assert result["raw"]["gt_5"]["settled_n"] == 2
    assert result["raw"]["gt_8"]["settled_n"] == 1
    assert result["raw"]["gt_10"]["settled_n"] == 1
    assert result["raw"]["gt_8"]["pending_n"] == 1
    assert result["shadow"]["gt_0"]["settled_n"] == 2
    assert result["shadow"]["gt_2"]["settled_n"] == 1
    assert result["shadow"]["gt_5"]["pending_n"] == 1
    assert result["shadow"]["gt_10"]["settled_n"] == 1
    assert result["shadow"]["gt_0"]["settled_shadow_approx_n"] == 2
    assert result["shadow"]["gt_0"]["settled_shadow_exact_n"] == 0

    kosong = evaluate_ou_ev_threshold_forward(
        pd.DataFrame(), pending_df=pd.DataFrame())
    assert kosong["total_snapshot_n"] == 0
    assert kosong["raw"]["gt_0"]["roi"] is None
    assert kosong["shadow"]["gt_10"]["pending_n"] == 0


class _FakeStorage:
    def __init__(self, pending):
        self.data = {"pending": pending}

    def load_dataframe(self, resource):
        return self.data.get(resource.id, pd.DataFrame()).copy()

    def save_dataframe(self, resource, df):
        self.data[resource.id] = df.copy()


def test_settlement_membawa_snapshot_ke_history_dan_dataset(monkeypatch):
    monkeypatch.setattr(
        pending_service, "update_league_profile", lambda *a, **k: None)
    snap = compute_ou_ev_threshold_forward(
        _summary(), kickoff_time=KICKOFF, now=NOW)
    row = {
        "match_uid": "Home|Away|2026-12-13 19:00:00",
        "home_team": "Home", "away_team": "Away",
        "league_name": "Test League", "league_code": 999,
        "kickoff_time": KICKOFF,
        "prediction": "OVER 2.75", "recommendation": "TARUHAN OVER",
        "stake": 100000.0, "current_ou": 2.75,
        "current_over_odds": 1.95, "current_under_odds": 1.85,
        "prediction_ah": "NO BET", "stake_ah": 0.0, "ah_line": 0.75,
        "ah_home_odds": 1.95, "ah_away_odds": 1.90,
    }
    row.update(snap)
    storage = _FakeStorage(pd.DataFrame([row]))
    ok, _message, record = PendingService.process_settlement(
        row, 1, 0, 2, 1, storage)
    assert ok
    for resource in ("history", "dataset_with_goal"):
        saved = storage.data[resource]
        assert len(saved) == 1
        for col in OU_EV_FORWARD_COLUMNS:
            assert col in saved.columns, f"{resource} kehilangan {col}"
            got = saved.iloc[0][col]
            expected = snap[col]
            if expected is None:
                assert got is None or (
                    isinstance(got, float) and math.isnan(got))
            else:
                assert got == expected, f"{resource}.{col} berubah"
    assert record["recommendation"] == "TARUHAN OVER"
    assert record["stake"] == 100000.0


def test_app_integration_contract_cache_dan_defensive_import():
    from unittest.mock import MagicMock
    sys.modules.setdefault("streamlit", MagicMock())
    from app import PendingContract

    for col in OU_EV_FORWARD_COLUMNS:
        assert col in PendingContract.CORE_COLUMNS

    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(
        encoding="utf-8")
    assert "from services.ou_ev_threshold_forward import" in source
    assert "except ImportError:  # redeploy sebagian: forward test" in source
    assert "compute_ou_ev_threshold_forward" in source
    assert "evaluate_ou_ev_threshold_forward" in source
    assert '"ou_ev_threshold_forward_eval"' in source
    assert "Forward Test Threshold EV OU (prospektif)" in source
    # Learning tetap di tab lazy; evaluator memakai cache fingerprint.
    assert "if tab5.open:" in source
    assert "_cached_by_data(\n                    \"ou_ev_threshold_forward_eval\"" in source
