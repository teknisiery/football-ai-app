"""Odds CS unggahan tersimpan komplit untuk data pembelajaran.

Semua 26 skor (10 Home + 10 Away + 5 Draw + Other) masuk ke
correct_score_odds_history, dan re-upload match yang sama menimpa
odds CS lama (bukan hanya kolom 1X2).
"""
import pandas as pd
from services.odds_handler import process_combined_odds
from services.resource_registry import ResourceRegistry

CS_CSV = """open_1x2_home,open_1x2_draw,open_1x2_away,current_1x2_home,current_1x2_draw,current_1x2_away
1.51,4.23,5.52,1.35,5.36,8.22

Type,Score,Odds
Home,1:0,6.9
Home,2:0,5.6
Home,2:1,7.2
Home,3:0,7.2
Home,3:1,9.0
Home,3:2,24
Home,4:0,12
Home,4:1,16
Home,4:2,41
Home,4:3,149
Away,1:0,22
Away,2:0,59
Away,2:1,23
Away,3:0,194
Away,3:1,89
Away,3:2,74
Away,4:0,199
Away,4:1,199
Away,4:2,199
Away,4:3,194
Draw,0:0,18
Draw,1:1,8.8
Draw,2:2,19
Draw,3:3,94
Draw,4:4,199
Draw,Other,6.8
"""


class FakeStorage:
    def __init__(self):
        self.data = {}

    def exists(self, resource):
        return resource in self.data

    def load_dataframe(self, resource):
        return self.data[resource].copy()

    def save_dataframe(self, resource, df):
        self.data[resource] = df.copy()


def test_all_26_cs_odds_stored():
    storage = FakeStorage()
    process_combined_odds(CS_CSV.encode(), "A|B|2026-12-07", storage)
    hist = storage.data[ResourceRegistry.CS_ODDS_HISTORY]
    assert len(hist) == 1
    odds_cols = [c for c in hist.columns if c.startswith("odds_")]
    assert len(odds_cols) == 26
    assert hist.iloc[0]["odds_1_1_draw"] == 8.8
    assert hist.iloc[0]["odds_other_all"] == 6.8


def test_reupload_overwrites_cs_odds():
    storage = FakeStorage()
    process_combined_odds(CS_CSV.encode(), "A|B|2026-12-07", storage)
    updated = CS_CSV.replace("Draw,1:1,8.8", "Draw,1:1,7.5")
    process_combined_odds(updated.encode(), "A|B|2026-12-07", storage)
    hist = storage.data[ResourceRegistry.CS_ODDS_HISTORY]
    assert len(hist) == 1
    assert hist.iloc[0]["odds_1_1_draw"] == 7.5
