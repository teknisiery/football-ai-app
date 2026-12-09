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
