import pandas as pd
import pytest

from services.resource_registry import ResourceRegistry
from services.score_correction import correct_settled_score


class FakeStorage:
    def __init__(self, frames):
        self.frames = {key: frame.copy() for key, frame in frames.items()}
        self.saved = []

    def load_dataframe(self, resource):
        return self.frames[resource.id].copy()

    def save_dataframe(self, resource, frame):
        self.frames[resource.id] = frame.copy()
        self.saved.append(resource.id)


def _row():
    return {
        "match_uid": "Universitario|Alianza Lima|2026-12-09 06:00:00",
        "home_team": "Universitario",
        "away_team": "Alianza Lima",
        "home_ht_goals": 1,
        "away_ht_goals": 1,
        "home_goals": 1,
        "away_goals": 1,
        "totalgol_ht": 2,
        "totalgol_ft": 2,
        "settlement_time": "2026-12-09 08:00:00",
        "prediction": "OVER 2",
        "recommendation": "TARUHAN OVER",
        "stake": 100000,
        "current_ou": 2.0,
        "current_over_odds": 1.85,
        "current_under_odds": 1.95,
        "profit": 0.0,
        "result": "PUSH",
        "actual_over": None,
        "actual_btts": 1,
        "prediction_ah": "AWAY",
        "stake_ah": 100000,
        "ah_line": 0.25,
        "ah_home_odds": 1.80,
        "ah_away_odds": 2.00,
        "profit_ah": 50000.0,
        "result_ah": "HALF WIN",
        "cs_score_1": "1:1",
        "cs_odds_1": 4.6,
        "cs_stake_1": 0,
        "cs_score_2": "1:2",
        "cs_odds_2": 8.0,
        "cs_stake_2": 0,
        "cs_profit": 0.0,
        "prediction_1x2": "HOME",
        "stake_1x2": 0,
        "profit_1x2": 12345.0,
        "result_1x2": "WIN",
        "recommendation_btts": "YES",
        "stake_btts": 0,
        "profit_btts": 12345.0,
        "result_btts": "WIN",
    }


def test_correct_score_updates_all_datasets_and_derived_fields():
    row = _row()
    storage = FakeStorage({
        ResourceRegistry.HISTORY.id: pd.DataFrame([row]),
        ResourceRegistry.DATASET_WITH_GOAL.id: pd.DataFrame([row]),
        ResourceRegistry.DATASET.id: pd.DataFrame([{
            "match_uid": row["match_uid"],
            "home_goals": 1,
            "away_goals": 1,
        }]),
    })

    summary = correct_settled_score(
        storage, row["match_uid"], 0, 0, 0, 1)

    assert summary["updated_resources"] == [
        "history", "dataset_with_goal", "dataset"]
    assert summary["result_ou"] == "FULL LOSE"
    assert summary["profit_ou"] == -100000
    assert summary["result_ah"] == "FULL WIN"
    assert summary["profit_ah"] == 100000

    for resource_id in ("history", "dataset_with_goal"):
        corrected = storage.frames[resource_id].iloc[0]
        assert corrected["home_ht_goals"] == 0
        assert corrected["away_ht_goals"] == 0
        assert corrected["home_goals"] == 0
        assert corrected["away_goals"] == 1
        assert corrected["totalgol_ft"] == 1
        assert corrected["actual_btts"] == 0
        assert corrected["profit"] == -100000
        assert corrected["profit_ah"] == 100000
        assert corrected["profit_1x2"] == 0
        assert corrected["profit_btts"] == 0
        assert corrected["settlement_time"] == "2026-12-09 08:00:00"

    dataset = storage.frames["dataset"].iloc[0]
    assert dataset["home_goals"] == 0
    assert dataset["away_goals"] == 1
    assert "profit" not in storage.frames["dataset"].columns


def test_correct_score_rejects_ht_above_ft_without_saving():
    row = _row()
    storage = FakeStorage({
        ResourceRegistry.HISTORY.id: pd.DataFrame([row]),
        ResourceRegistry.DATASET_WITH_GOAL.id: pd.DataFrame([row]),
        ResourceRegistry.DATASET.id: pd.DataFrame([row]),
    })
    with pytest.raises(ValueError):
        correct_settled_score(storage, row["match_uid"], 1, 0, 0, 1)
    assert storage.saved == []


from services.score_correction import (
    closing_defaults, format_correction_success, normalize_closing_odds)

PRESTON_CLOSING = {
    "close_ou_line": 2.25,
    "close_over_odds": 1.78,
    "close_under_odds": 2.03,
    "close_ou_record_at": "2026-12-11T08:53:00Z",
    "close_ah_line_internal": -0.25,
    "close_ah_home_odds": 1.95,
    "close_ah_away_odds": 1.85,
    "close_ah_record_at": "2026-12-11T08:53:00Z",
    "close_1x2_home_odds": 3.10,
    "close_1x2_draw_odds": 3.30,
    "close_1x2_away_odds": 2.20,
    "close_1x2_record_at": "2026-12-11T08:50:00Z",
    "closing_source": "goaloo Bet365",
}


def _preston_row():
    row = _row()
    row.update({
        "match_uid": "Preston Lions|South Melbourne|2026-12-11 15:30:00",
        "home_team": "Preston Lions",
        "away_team": "South Melbourne",
        "home_ht_goals": 3, "away_ht_goals": 1,
        "home_goals": 3, "away_goals": 1,
        "totalgol_ht": 4, "totalgol_ft": 4,
        "settlement_time": "2026-12-11 17:40:00",
        "prediction": "OVER 2.25", "recommendation": "TARUHAN OVER",
        "stake": 100000, "current_ou": 2.25,
        "current_over_odds": 1.90, "current_under_odds": 1.90,
        "profit": 90000.0, "result": "FULL WIN",
        "prediction_ah": "AWAY", "stake_ah": 111000, "ah_line": -0.25,
        "ah_home_odds": 1.88, "ah_away_odds": 1.90,
        "profit_ah": 99900.0, "result_ah": "FULL WIN",
        "prediction_1x2": "AWAY", "market_odds_1x2_away": 2.30,
        # Nilai lama aplikasi yang salah (kick-off aktual mundur).
        "close_ou_line": 2.5, "close_over_odds": 1.95,
        "close_under_odds": 1.85, "close_ou_record_at": "2026-12-11T08:20:00Z",
        "close_ah_line_internal": -0.25, "close_ah_home_odds": 1.88,
        "close_ah_away_odds": 1.93,
        "close_ah_record_at": "2026-12-11T08:20:00Z",
        "close_1x2_home_odds": 3.10, "close_1x2_draw_odds": 3.30,
        "close_1x2_away_odds": 2.15,
        "close_1x2_record_at": "2026-12-11T08:20:00Z",
        "closing_source": "goaloo Bet365",
        "clv_ou": None, "clv_ah": 1.90 / 1.93 - 1, "clv_1x2": 2.30 / 2.15 - 1,
    })
    return row


def _preston_storage(row=None):
    row = row or _preston_row()
    return FakeStorage({
        ResourceRegistry.HISTORY.id: pd.DataFrame([row]),
        ResourceRegistry.DATASET_WITH_GOAL.id: pd.DataFrame([row]),
        # dataset tanpa kolom closing: harus ditambah saat koreksi.
        ResourceRegistry.DATASET.id: pd.DataFrame([{
            "match_uid": row["match_uid"],
            "home_goals": 3, "away_goals": 1,
        }]),
    })


def test_closing_defaults_load_stored_values():
    defaults = closing_defaults(_preston_row())
    assert defaults["close_ou_line"] == 2.5
    assert defaults["close_over_odds"] == 1.95
    assert defaults["close_ah_line_internal"] == -0.25
    assert defaults["close_1x2_away_odds"] == 2.15
    assert defaults["closing_source"] == "goaloo Bet365"
    empty = closing_defaults({})
    assert empty["close_over_odds"] is None
    assert empty["close_ou_record_at"] == ""


def test_correct_closing_preston_exact_without_touching_score_or_profit():
    storage = _preston_storage()
    uid = _preston_row()["match_uid"]
    summary = correct_settled_score(
        storage, uid, 3, 1, 3, 1, closing_odds=dict(PRESTON_CLOSING))

    assert summary["updated_resources"] == [
        "history", "dataset_with_goal", "dataset"]
    for resource_id in ("history", "dataset_with_goal", "dataset"):
        corrected = storage.frames[resource_id].iloc[0]
        for column, value in PRESTON_CLOSING.items():
            assert corrected[column] == value, (resource_id, column)
    for resource_id in ("history", "dataset_with_goal"):
        corrected = storage.frames[resource_id].iloc[0]
        assert corrected["home_ht_goals"] == 3
        assert corrected["home_goals"] == 3
        assert corrected["away_goals"] == 1
        assert corrected["stake"] == 100000
        assert corrected["stake_ah"] == 111000
        assert corrected["profit"] == 90000.0
        assert corrected["profit_ah"] == 99900.0
        assert corrected["settlement_time"] == "2026-12-11 17:40:00"
        # CLV garis sama: OU 2.25=2.25, AH -0.25=-0.25.
        assert corrected["clv_ou"] == pytest.approx(1.90 / 1.78 - 1)
        assert corrected["clv_ah"] == pytest.approx(1.90 / 1.85 - 1)
        assert corrected["clv_1x2"] == pytest.approx(2.30 / 2.20 - 1)


def test_correct_closing_different_line_gives_no_same_line_clv():
    storage = _preston_storage()
    closing = dict(PRESTON_CLOSING)
    closing["close_ou_line"] = 2.5       # taruhan OU 2.25
    closing["close_ah_line_internal"] = 0.0  # taruhan AH -0.25
    correct_settled_score(
        storage, _preston_row()["match_uid"], 3, 1, 3, 1,
        closing_odds=closing)
    corrected = storage.frames["history"].iloc[0]
    assert corrected["close_ou_line"] == 2.5
    assert corrected["close_ah_line_internal"] == 0.0
    assert pd.isna(corrected["clv_ou"])
    assert pd.isna(corrected["clv_ah"])
    assert corrected["clv_1x2"] == pytest.approx(2.30 / 2.20 - 1)


def test_correct_closing_empty_stays_empty_not_zero():
    storage = _preston_storage()
    correct_settled_score(
        storage, _preston_row()["match_uid"], 3, 1, 3, 1,
        closing_odds={})
    corrected = storage.frames["history"].iloc[0]
    for column in PRESTON_CLOSING:
        assert pd.isna(corrected[column]), column
    assert pd.isna(corrected["clv_ou"])
    assert pd.isna(corrected["clv_ah"])
    assert corrected["profit"] == 90000.0


@pytest.mark.parametrize("closing", [
    {"close_ou_line": 2.25, "close_over_odds": 1.0,
     "close_under_odds": 2.03},                       # odds tidak > 1
    {"close_ou_line": 2.25, "close_over_odds": 1.78},  # parsial satu sisi
    {"close_over_odds": 1.78, "close_under_odds": 2.03},  # tanpa garis
    {"close_ou_line": 2.3, "close_over_odds": 1.78,
     "close_under_odds": 2.03},                       # garis bukan 0,25
    {"close_ou_line": 2.25},                          # garis tanpa odds
    {"close_1x2_home_odds": 3.10, "close_1x2_draw_odds": 3.30,
     "close_1x2_away_odds": 2.20,
     "close_1x2_record_at": "bukan-waktu"},           # ISO tidak valid
    {"close_ah_line_internal": -9.0, "close_ah_home_odds": 1.95,
     "close_ah_away_odds": 1.85},                     # garis tak masuk akal
])
def test_correct_closing_validation_failure_writes_nothing(closing):
    storage = _preston_storage()
    with pytest.raises(ValueError):
        correct_settled_score(
            storage, _preston_row()["match_uid"], 3, 1, 3, 1,
            closing_odds=closing)
    assert storage.saved == []
    assert storage.frames["history"].iloc[0]["close_over_odds"] == 1.95


def test_normalize_closing_none_means_no_correction():
    assert normalize_closing_odds(None) is None


def test_closing_only_correction_success_message_none_safe_clv_none():
    # Regresi Preston produksi b933ef3: taruhan OU 2.5 vs closing 2.25
    # membuat CLV OU None, dan profit/result lama kosong (None). Koreksi
    # tersimpan, tetapi pesan sukses lama crash saat memformat
    # Rp{profit:+,.0f} sehingga tampil "Koreksi gagal".
    row = _preston_row()
    row.update({
        "prediction": "OVER 2.5", "current_ou": 2.5,
        "profit": None, "result": None,
        "profit_ah": None, "result_ah": None,
    })
    storage = _preston_storage(row)
    summary = correct_settled_score(
        storage, row["match_uid"], 3, 1, 3, 1,
        closing_odds=dict(PRESTON_CLOSING))

    assert summary["clv_ou"] is None
    assert summary["profit_ou"] is None
    assert summary["profit_ah"] is None
    message = format_correction_success(summary)
    assert "Preston Lions vs South Melbourne tersimpan" in message
    assert "HT 3-1, FT 3-1" in message
    assert "OU - Rp-" in message
    assert "AH - Rp-" in message
    assert "CLV OU tidak dihitung (garis beda/kosong)" in message
    # Nilai kosong tidak dikarang menjadi profit/CLV 0 di dataset.
    corrected = storage.frames["history"].iloc[0]
    assert pd.isna(corrected["clv_ou"])
    assert corrected["close_ou_line"] == 2.25


def test_format_correction_success_handles_all_none_summary():
    message = format_correction_success({
        "home_team": "A", "away_team": "B",
        "new_ht": (0, 0), "new_ft": (1, 0),
        "updated_resources": ["history"],
        "result_ou": None, "profit_ou": None,
        "result_ah": None, "profit_ah": float("nan"),
        "clv_ou": None, "clv_ah": None,
    })
    assert "A vs B tersimpan" in message
    assert "OU - Rp-" in message
    assert "AH - Rp-" in message
