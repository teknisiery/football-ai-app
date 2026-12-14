import copy
from pathlib import Path

import pandas as pd
import pytest

from services.ou_parlay_shadow import (
    OU_PARLAY_COLUMNS,
    compute_ou_parlay_shadow,
    evaluate_ou_parlay_shadow,
    settle_ou_parlay_leg,
    OU_PARLAY_SIZES,
)


def _summary(blend=(0.55, 0.05, 0.40), side="OVER", line=2.5, odds=1.90):
    win, push, lose = blend
    fractional = win + 0.5 * push
    import math
    confidence = 1 / (1 + math.exp(-0.75 * math.log(fractional / (1 - fractional))))
    over = win if side == "OVER" else lose
    under = lose if side == "OVER" else win
    return {
        "ou_model_direction": side,
        "ou_model_line": line,
        "ou_over_odds": odds if side == "OVER" else 1.90,
        "ou_under_odds": odds if side == "UNDER" else 1.90,
        "ou_selected_odds": odds,
        "recommendation": "NO BET",
        "stake": 0,
        "confidence_ou": 0.87,  # legacy: tidak boleh dipakai seleksi
        "market_anchor_shadow": {
            "ma_ou_line": line,
            "ma_market_p_over": over - 0.01,
            "ma_market_p_ou_push": push,
            "ma_market_p_under": under + 0.01,
            "ma_prod_p_over": over + 0.04,
            "ma_prod_p_ou_push": push,
            "ma_prod_p_under": under - 0.04,
            "ma_prod20_p_over": over,
            "ma_prod20_p_ou_push": push,
            "ma_prod20_p_under": under,
        },
        "confidence_calibration_shadow": {
            "cc_ou_side": side,
            "cc_ou_base_source": "blend80_20",
            "cc_ou_confidence_shadow": confidence,
        },
        "pure_fair_odds_shadow": {
            "pfo_a_status": "complete",
            "pfo_a_ou_over_expected": 0.56,
            "pfo_a_ou_under_expected": 0.42,
            "pfo_a_fair_ou_over": 1.80,
            "pfo_a_fair_ou_under": 2.10,
            "pfo_b_status": "complete",
            "pfo_b_ou_over_expected": 0.54,
            "pfo_b_ou_under_expected": 0.44,
            "pfo_b_fair_ou_over": 1.85,
            "pfo_b_fair_ou_under": 2.00,
        },
    }


def _row(uid="A|B|2026-12-14 19:00:00", league="Liga A"):
    return {
        "match_uid": uid,
        "home_team": uid.split("|")[0],
        "away_team": uid.split("|")[1],
        "league_name": league,
        "league_code": league,
        "kickoff_time": "2026-12-14 19:00:00",
        "ou_segment_key": "OVER 2.50",
        "ou_segment_w": 10,
        "ou_segment_p": 2,
        "ou_segment_l": 8,
        "ou_conf_segment": 0.55,
        "segment_snapshot_at": "2026-12-14T10:00:00+00:00",
        "segment_snapshot_source": "save",
        "recommendation": "NO BET",
        "stake": 0,
    }


def _snapshot(uid, league, snapshot_at, kickoff_utc, blend=(0.55, 0.05, 0.40),
              line=2.5, odds=1.90, side="OVER"):
    row = _row(uid, league)
    # kickoff_time WIB = UTC+7; snapshot now diberikan eksplisit UTC.
    from datetime import datetime, timedelta, timezone
    kickoff = datetime.fromisoformat(kickoff_utc.replace("Z", "+00:00"))
    row["kickoff_time"] = (kickoff + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
    snap = compute_ou_parlay_shadow(
        _summary(blend=blend, side=side, line=line, odds=odds),
        row=row, kickoff_time=row["kickoff_time"], now=snapshot_at)
    merged = {**row, **snap}
    return merged


def test_snapshot_complete_exact_ev_and_legacy_ignored():
    before = copy.deepcopy(_summary())
    snap = compute_ou_parlay_shadow(
        before, row=_row(), now="2026-12-14T10:00:00+00:00")
    assert set(snap) == set(OU_PARLAY_COLUMNS)
    assert snap["ou_parlay_status"] == "complete"
    assert snap["ou_parlay_late_flag"] is False
    assert snap["ou_parlay_uses_legacy_confidence"] is False
    assert snap["ou_parlay_confidence_shadow"] == pytest.approx(0.556, abs=0.002)
    assert snap["ou_parlay_confidence_shadow"] < 0.60
    assert snap["ou_parlay_p_shadow_win"] + 0.5 * snap["ou_parlay_p_shadow_push"] \
        == pytest.approx(snap["ou_parlay_confidence_shadow"])
    assert snap["ou_parlay_ev_shadow_exact"] is True
    assert snap["ou_parlay_ev_shadow"] == pytest.approx(
        snap["ou_parlay_p_shadow_win"] * 0.90 - snap["ou_parlay_p_shadow_lose"])
    assert snap["ou_parlay_conf_segment"] == 0.55
    assert snap["ou_parlay_segment_n"] == 20
    assert snap["ou_parlay_fair_a_same_direction"] is True
    assert snap["ou_parlay_fair_b_same_direction"] is True
    assert before["recommendation"] == "NO BET"
    assert before["stake"] == 0


def test_snapshot_incomplete_and_after_kickoff():
    summary = _summary()
    summary["pure_fair_odds_shadow"]["pfo_b_status"] = "incomplete"
    incomplete = compute_ou_parlay_shadow(
        summary, row=_row(), now="2026-12-14T10:00:00+00:00")
    assert incomplete["ou_parlay_status"] == "incomplete"
    assert "fair_odds_b_complete" in incomplete["ou_parlay_status_reason"]

    late = compute_ou_parlay_shadow(
        _summary(), row=_row(), now="2026-12-14T12:00:00+00:00")
    assert late["ou_parlay_status"] == "after_kickoff"
    assert late["ou_parlay_late_flag"] is True


def test_settlement_multiplier_asian_exact():
    assert settle_ou_parlay_leg(2, 1, "OVER", 2.5, 1.9) == (1.9, "FULL WIN", 1.0)
    assert settle_ou_parlay_leg(1, 1, "OVER", 2.25, 1.9)[1:] == ("HALF LOSE", 0.25)
    assert settle_ou_parlay_leg(1, 1, "OVER", 2.25, 1.9)[0] == pytest.approx(0.5)
    assert settle_ou_parlay_leg(2, 1, "OVER", 2.75, 1.9)[0] == pytest.approx(1.45)
    assert settle_ou_parlay_leg(1, 1, "UNDER", 2.0, 1.9) == (1.0, "PUSH", 0.5)
    assert settle_ou_parlay_leg(0, 0, "OVER", 2.5, 1.9) == (0.0, "FULL LOSE", 0.0)


def test_evaluator_freeze_nested_pending_settle_and_exclusions():
    rows = [
        _snapshot("A|B|x", "Liga A", "2026-12-14T10:10:00+00:00",
                  "2026-12-14T12:00:00+00:00", blend=(0.58, 0.04, 0.38)),
        _snapshot("C|D|x", "Liga B", "2026-12-14T10:20:00+00:00",
                  "2026-12-14T12:30:00+00:00", blend=(0.56, 0.04, 0.40)),
        _snapshot("E|F|x", "Liga C", "2026-12-14T10:30:00+00:00",
                  "2026-12-14T13:00:00+00:00", blend=(0.55, 0.04, 0.41)),
    ]
    assert all(r["ou_parlay_status"] == "complete" for r in rows)
    history = pd.DataFrame([
        {**rows[0], "home_goals": 2, "away_goals": 1,
         "close_ou_line": 2.5, "close_over_odds": 1.80, "close_under_odds": 2.0},
        {**rows[1], "home_goals": 2, "away_goals": 1,
         "close_ou_line": 2.5, "close_over_odds": 2.0, "close_under_odds": 1.80},
    ])
    pending = pd.DataFrame([rows[2]])
    incomplete = dict(rows[0])
    incomplete["match_uid"] = "X|Y|x"
    incomplete["ou_parlay_match_uid"] = "X|Y|x"
    incomplete["ou_parlay_status"] = "incomplete"
    late = dict(rows[1])
    late["match_uid"] = "P|Q|x"
    late["ou_parlay_match_uid"] = "P|Q|x"
    late["ou_parlay_status"] = "after_kickoff"
    late["ou_parlay_late_flag"] = True
    dataset = pd.DataFrame([incomplete, late, {"match_uid": "old"}])

    result = evaluate_ou_parlay_shadow(history, pending_df=pending, dataset_df=dataset)
    assert result["complete_snapshot_n"] == 3
    assert result["eligible_snapshot_n"] == 3
    assert result["incomplete_n"] == 1
    assert result["after_kickoff_n"] == 1
    assert OU_PARLAY_SIZES == (3, 4, 5)
    assert set(result["groups"]) == {3, 4, 5}
    assert "parlay_2" not in result
    assert result["parlay_3"]["total_n"] == 1
    assert result["parlay_4"]["total_n"] == 0
    assert result["parlay_5"]["total_n"] == 0
    assert result["parlay_3"]["pending_n"] == 1
    assert result["parlay_3"]["settled_n"] == 0
    assert len(result["parlay_3"]["legs"]) == 3


def test_evaluator_leg_not_reused_and_one_per_league():
    rows = [
        _snapshot("A|B|x", "Liga A", "2026-12-14T10:05:00+00:00",
                  "2026-12-14T12:00:00+00:00", blend=(0.60, 0.04, 0.36)),
        _snapshot("C|D|x", "Liga A", "2026-12-14T10:06:00+00:00",
                  "2026-12-14T12:10:00+00:00", blend=(0.59, 0.04, 0.37)),
        _snapshot("E|F|x", "Liga B", "2026-12-14T10:07:00+00:00",
                  "2026-12-14T12:20:00+00:00", blend=(0.58, 0.04, 0.38)),
        _snapshot("G|H|x", "Liga C", "2026-12-14T10:08:00+00:00",
                  "2026-12-14T13:30:00+00:00", blend=(0.57, 0.04, 0.39)),
    ]
    result = evaluate_ou_parlay_shadow(pd.DataFrame(), pending_df=pd.DataFrame(rows))
    # Freeze 11:00 memilih A (Liga A), E (Liga B), G (Liga C); C dilewati
    # karena liga sama dan tidak membentuk parlay kedua dari leg terpakai.
    assert result["parlay_3"]["total_n"] == 1
    assert result["parlay_4"]["total_n"] == 0
    assert result["parlay_5"]["total_n"] == 0
    leg_uids = [leg["match_uid"] for leg in result["parlay_3"]["legs"]]
    assert leg_uids == ["A|B|x", "E|F|x", "G|H|x"]


def test_app_integration_lazy_and_save_pending():
    app = Path("app.py").read_text()
    assert "from services.ou_parlay_shadow import" in app
    assert "OU_PARLAY_COLUMNS" in app
    assert "compute_ou_parlay_shadow(" in app
    assert "evaluate_ou_parlay_shadow(" in app
    # Tab sendiri Parlay OU, evaluator lazy di tab itu, bukan Learning.
    assert '"🎯 Parlay OU"' in app
    assert "def render_ou_parlay(" in app
    assert "render_ou_parlay(session, db_storage)" in app
    assert 'Tampilkan Evaluator Parlay OU (berat)' in app
    parlay_fn = app.index("def render_ou_parlay(")
    learning_fn = app.index("def render_learning(")
    assert parlay_fn < learning_fn
    learning_src = app[learning_fn:app.index("def render_database(")]
    assert "evaluate_ou_parlay_shadow(" not in learning_src
    assert "Parlay OU Shadow" not in learning_src
    assert "for _size in (3, 4, 5):" in app
    assert "for _size in (2, 3):" not in app
    save = app.index('st.button("💾 Save Pending")')
    snapshot = app.index("compute_ou_parlay_shadow(", save)
    segment = app.index("build_segment_snapshot(", save)
    assert save < segment < snapshot


def test_evaluator_nested_3_4_5_and_minimum_3():
    teams = [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H"), ("I", "J")]
    rows = [
        _snapshot(f"{h}|{a}|x", f"Liga {i}",
                  "2026-12-14T10:05:00+00:00",
                  "2026-12-14T12:30:00+00:00",
                  blend=(0.60 - 0.01 * i, 0.04, 0.36 + 0.01 * i))
        for i, (h, a) in enumerate(teams)
    ]
    history = pd.DataFrame([
        {**r, "home_goals": 2, "away_goals": 1,
         "close_ou_line": 2.5, "close_over_odds": 1.80,
         "close_under_odds": 2.0} for r in rows])
    result = evaluate_ou_parlay_shadow(history)
    for size in (3, 4, 5):
        group = result[f"parlay_{size}"]
        assert group["total_n"] == 1
        assert group["settled_n"] == 1
        assert group["hit_n"] == 1
        assert len(group["legs"]) == size
        assert group["profit"] == pytest.approx(
            100000 * (1.9 ** size - 1))
        assert group["brier_shadow"] is not None
        assert group["brier_market"] is not None
        assert group["clv_n"] == size
    # Nested: leg 3 leg adalah awalan leg 4 dan 5 leg.
    uids = {size: [leg["match_uid"]
                   for leg in result[f"parlay_{size}"]["legs"]]
            for size in (3, 4, 5)}
    assert uids[4][:3] == uids[3]
    assert uids[5][:4] == uids[4]

    # Hanya 2 eligible: tidak ada parlay sama sekali (minimal 3).
    two = evaluate_ou_parlay_shadow(
        pd.DataFrame(), pending_df=pd.DataFrame(rows[:2]))
    assert two["eligible_snapshot_n"] == 2
    assert two["total_n"] == 0
    assert all(two[f"parlay_{size}"]["total_n"] == 0
               for size in (3, 4, 5))
