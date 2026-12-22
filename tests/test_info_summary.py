"""Tampilan informasi seragam 22 Des 2026 (permintaan Ery)."""
from datetime import date

from services.info_summary import (
    aggregate_info_summary, render_info_summary, week_bounds,
    fmt_rp, fmt_roi,
)


def _ou_row(uid, ko, rec, line, odds, hg, ag, **kw):
    row = {"match_uid": uid, "kickoff_time": ko, "recommendation": rec,
           "ou_paper_mode": True, "ou_model_line": line,
           "ou_selected_odds": odds, "home_goals": hg, "away_goals": ag}
    row.update(kw)
    return row


def _ah_row(uid, ko, side, line, odds, hg, ag):
    return {"match_uid": uid, "kickoff_time": ko, "prediction_ah": side,
            "ah_paper_mode": True, "ah_line": line,
            "ah_selected_odds": odds, "home_goals": hg, "away_goals": ag}


ROWS = [
    # Minggu ini 21-27 Des 2026: OU full win, AH half lose
    {**_ou_row("a", "2026-12-21 20:00:00", "TARUHAN OVER", 2.5, 1.9, 3, 1),
     "prediction_ah": "HOME", "ah_paper_mode": True, "ah_line": 2.25,
     "ah_selected_odds": 1.9},
    # Desember awal: OU push, AH full lose
    {**_ou_row("b", "2026-12-05 20:00:00", "TARUHAN UNDER", 3.0, 1.8, 2, 1),
     "prediction_ah": "AWAY", "ah_paper_mode": True, "ah_line": -0.5,
     "ah_selected_odds": 2.0},
    # Baseline dikecualikan dari OU/AH/Settlement
    _ou_row("base1", "2026-08-10 20:00:00", "TARUHAN OVER", 2.5, 2.0, 3, 0),
    # BTTS shadow incomplete tidak masuk W/P/L
    {"match_uid": "c", "kickoff_time": "2026-12-22 01:00:00",
     "home_goals": 1, "away_goals": 1, "home_ht_goals": 1,
     "away_ht_goals": 0, "htbtts_status": "incomplete",
     "htbtts_btts_side": "YES", "htbtts_btts_yes_price": 1.9},
    # OU HT complete hipotetis Over half win (total HT 1, garis 0.75)
    {"match_uid": "d", "kickoff_time": "2026-12-22 02:00:00",
     "home_goals": 2, "away_goals": 0, "home_ht_goals": 1,
     "away_ht_goals": 0, "htbtts_status": "complete",
     "htbtts_ou_ht_line": 0.75, "htbtts_ou_ht_over_price": 1.8,
     "htbtts_ou_ht05_over_price": 1.3},
]


def _summary():
    return aggregate_info_summary(
        ROWS, baseline_uids={"base1"}, today=date(2026, 12, 22))


def test_agregat_wpl_profit_periode():
    s = _summary()
    ou = s["markets"]["ou"]["total"]
    assert ou["match"] == 5 and ou["taruhan"] == 2
    assert (ou["W"], ou["P"], ou["L"]) == (1, 1, 0)
    assert abs(ou["profit"] - 90000.0) < 0.01
    ah = s["markets"]["ah"]["total"]
    # W/P/L fraksional: HALF LOSE = P0,5 + L0,5
    assert (ah["W"], ah["P"], ah["L"]) == (0, 0.5, 1.5)
    assert ah["W"] + ah["P"] + ah["L"] == ah["taruhan"]
    assert ah["HALF LOSE"] == 1 and ah["FULL LOSE"] == 1
    assert abs(ah["profit"] + 150000.0) < 0.01
    settle = s["markets"]["settlement"]["total"]
    assert settle["taruhan"] == 4 and abs(settle["profit"] + 60000.0) < 0.01
    # 7 Hari Terakhir 16-22 Des 2026 kickoff WIB: baris a,c,d
    seven = s["markets"]["ou"]["tujuh_hari"]
    assert seven["match"] == 3 and seven["taruhan"] == 1
    assert (seven["W"], seven["P"], seven["L"]) == (1, 0, 0)
    settle7 = s["markets"]["settlement"]["tujuh_hari"]
    assert settle7["taruhan"] == 2
    assert settle7["W"] + settle7["P"] + settle7["L"] == 2
    assert dict(s["periods"])["total"] == "Akumulasi Total Keseluruhan"
    assert dict(s["periods"])["tujuh_hari"] == \
        "7 Hari Terakhir 16 Des–22 Des 2026"
    week = s["markets"]["ou"]["minggu_ini"]
    assert week["match"] == 3 and week["taruhan"] == 1
    assert s["markets"]["ou"]["2026-08"]["taruhan"] == 0
    assert s["markets"]["ou"]["2026-08"]["roi"] is None


def test_incomplete_dan_ou_ht():
    s = _summary()
    shadow = s["markets"]["btts_shadow"]["total"]
    assert shadow["incomplete"] == 1
    ou_ht = s["markets"]["ou_ht"]["total"]
    assert ou_ht["taruhan"] == 1 and ou_ht["HALF WIN"] == 1
    assert abs(ou_ht["profit"] - 40000.0) < 0.01
    assert s["markets"]["ou_ht05"]["total"]["W"] == 1


def test_minggu_lintas_bulan():
    monday, sunday = week_bounds(date(2027, 1, 1))  # Jumat
    assert monday == date(2026, 12, 28)
    assert sunday == date(2027, 1, 3)


def test_format():
    assert fmt_rp(-3321500) == "−Rp3.321.500"
    assert fmt_rp(137500) == "+Rp137.500"
    assert fmt_roi(None) == "—"
    assert fmt_roi(-0.0496) == "-4,96%"


class _FakeCol:
    def metric(self, *a, **k):
        pass


class _FakeSt:
    def __init__(self):
        self.markdowns = []
        self.captions = []

    def markdown(self, text, **k):
        self.markdowns.append(str(text))

    def caption(self, text, **k):
        self.captions.append(str(text))

    def columns(self, n):
        return [_FakeCol() for _ in range(n)]

    def expander(self, *a, **k):
        import contextlib
        return contextlib.nullcontext()


def test_render_seragam_warna_tanpa_rp0_besar():
    s = _summary()
    for market in ("settlement", "x12", "ou", "ah", "btts_rec",
                   "btts_shadow", "ou_ht", "ou_ht05"):
        fake = _FakeSt()
        render_info_summary(fake, s, market)
        joined = " ".join(fake.markdowns)
        assert "#16a34a" in joined and "#ef4444" in joined
        assert "Minggu ini" in joined
        assert "Akumulasi Total Keseluruhan" in joined
        assert "7 Hari Terakhir 16 Des–22 Des 2026" in joined
        assert "Rp0" not in joined  # hanya caption kecil
        assert any("Dua lapis utama" in c for c in fake.captions)
