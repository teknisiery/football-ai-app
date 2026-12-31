"""Builder tampilan tabel seperti Excel untuk Pending + History.

Satu match satu baris dengan kolom persis permintaan Ery
(2026-12-12). Builder ini murni tampilan: tidak mengubah keputusan,
stake, atau data tersimpan. Nilai yang tidak tercatat dibiarkan
kosong (None / ""), tidak dikarang; NO BET eksplisit profitnya 0.
"""
from typing import Optional

import pandas as pd

from services.ah_decision import display_ah_line, paper_ah_display_text, settle_ah
from services.nobet_accuracy import ah_nobet, ah_top_pick, ou_nobet
from services.profit_calculator import ProfitCalculator
from services.league_alias import (
    canonical_league_name, league_row_key, league_search_terms)
try:
    from services.outcome_colors import outcome_cell_style
except Exception:  # redeploy sebagian: modul warna belum tersedia
    def outcome_cell_style(value, column=None):
        return ""


EXCEL_TABLE_COLUMNS = [
    "Tanggal",
    "Match",
    "Tips OU",
    "Odds OU",
    "Stake OU",
    "Tips AH",
    "Odds AH",
    "Stake AH",
    "Result HT:FT",
    "Tips Result OU",
    "Profit OU",
    "Tips Result AH",
    "Profit AH",
    # Shadow per match (2026-12-21): field tersimpan htbtts_*/ls_*,
    # kosong pada baris lama, tidak mengubah keputusan/stake.
    "htbtts_status",
    "htbtts_btts_yes_price",
    "htbtts_ou_ht_line",
    "ls_status",
    "ls_best_over_odds",
]

METADATA_COLUMNS = ["_status", "_league", "_kickoff_dt", "_search"]

_MONTHS_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}

_RESULT_LABELS = {
    "FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE",
}


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _num(value) -> Optional[float]:
    if _is_missing(value):
        return None
    try:
        number = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _money(value) -> Optional[float]:
    """Rupiah tampilan dibulatkan ke rupiah penuh.

    Profit tersimpan bisa membawa artefak float seperti
    85000.00000000001; tanpa pembulatan artefak itu bocor ke
    tampilan/CSV meski format kolom sudah 0 desimal.
    """
    number = _num(value)
    if number is None:
        return None
    rounded = float(round(number))
    return 0.0 if rounded == 0 else rounded


def _odds(value) -> Optional[float]:
    number = _num(value)
    return None if number is None else round(number, 2)


def _text(value) -> str:
    if _is_missing(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none", "nat") else text


def _int_score(value) -> Optional[int]:
    number = _num(value)
    if number is None or number < 0 or not float(number).is_integer():
        return None
    return int(number)


def _kickoff(row: dict):
    raw = row.get("kickoff_time")
    if _is_missing(raw) or not _text(raw):
        return pd.NaT
    return pd.to_datetime(_text(raw), errors="coerce")


def _format_tanggal(kickoff) -> str:
    if kickoff is pd.NaT or _is_missing(kickoff):
        return ""
    return (
        f"{kickoff.day:02d} {_MONTHS_ID[kickoff.month]} {kickoff.year} "
        f"{kickoff:%H:%M}"
    )


def _identity(row: dict, kickoff) -> str:
    uid = _text(row.get("match_uid"))
    if uid:
        return f"uid:{uid}"
    home = _text(row.get("home_team")).lower()
    away = _text(row.get("away_team")).lower()
    league = league_row_key(row)
    kickoff_text = "" if _is_missing(kickoff) else kickoff.isoformat()
    return f"match:{kickoff_text}|{league}|{home}|{away}"


def _ou_direction(row: dict) -> str:
    direction = _text(row.get("ou_model_direction")).upper()
    if direction in ("OVER", "UNDER"):
        return direction
    prediction = _text(row.get("prediction")).upper()
    if prediction.startswith("OVER"):
        return "OVER"
    if prediction.startswith("UNDER"):
        return "UNDER"
    recommendation = _text(row.get("recommendation")).upper()
    if "OVER" in recommendation:
        return "OVER"
    if "UNDER" in recommendation:
        return "UNDER"
    return ""


def _paper_truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value == value and value != 0)
    return _text(value).lower() in ("true", "1", "1.0", "yes", "ya")


def _is_paper_ou(row: dict) -> bool:
    return _paper_truthy(row.get("ou_paper_mode"))


def _ou_bet_side(row: dict) -> str:
    recommendation = _text(row.get("recommendation")).upper()
    if recommendation in ("TARUHAN OVER", "OVER"):
        return "OVER"
    if recommendation in ("TARUHAN UNDER", "UNDER"):
        return "UNDER"
    return ""


def _ou_paper_hypo(row: dict) -> float:
    stake = _num(row.get("ou_paper_stake_hypothetical")) or 0.0
    if stake > 0:
        return stake
    # Baris lama rusak: TARUHAN hipotetis 0 -> flat Rp100.000.
    return 100000.0 if _ou_bet_side(row) else 0.0


def _ou_state(row: dict) -> str:
    """'active', 'paper', 'no_bet', atau 'unknown' dari field tersimpan."""
    recommendation = _text(row.get("recommendation")).upper()
    stake = _num(row.get("stake"))
    if _is_paper_ou(row):
        # Paper OU: TARUHAN stake nyata Rp0 bukan NO BET.
        return "paper" if _ou_bet_side(row) else "no_bet"
    if recommendation == "NO BET" or stake == 0:
        return "no_bet"
    if stake is not None and stake > 0 and _ou_direction(row):
        return "active"
    return "unknown"


def _ou_odds(row: dict, direction: str) -> Optional[float]:
    odds = _num(row.get("ou_selected_odds"))
    if odds is None and direction in ("OVER", "UNDER"):
        odds = _num(row.get(
            "ou_over_odds" if direction == "OVER" else "ou_under_odds"))
    if odds is None and direction in ("OVER", "UNDER"):
        odds = _num(row.get(
            "current_over_odds" if direction == "OVER"
            else "current_under_odds"))
    return odds if odds is not None and odds > 1 else None


def _ah_side(row: dict) -> str:
    prediction = _text(row.get("prediction_ah")).upper()
    if prediction in ("HOME", "AWAY"):
        return prediction
    side = _text(row.get("ah_model_side")).upper()
    if side in ("HOME", "AWAY"):
        return side
    if prediction == "NO BET":
        return ah_top_pick(row) or ""
    return ""


def _is_paper_ah(row: dict) -> bool:
    return _paper_truthy(row.get("ah_paper_mode"))


def _ah_state(row: dict) -> str:
    prediction = _text(row.get("prediction_ah")).upper()
    stake = _num(row.get("stake_ah"))
    if _is_paper_ah(row):
        # Paper AH (Ery 2026-12-14): rekomendasi tetap dicatat,
        # stake nyata Rp0; bukan NO BET dan bukan taruhan aktif.
        return "paper"
    if prediction == "NO BET" or (
            prediction in ("HOME", "AWAY") and stake == 0):
        return "no_bet"
    if prediction in ("HOME", "AWAY") and stake is not None and stake > 0:
        return "active"
    if _text(row.get("ah_no_bet_reason")) == "incomplete_data":
        return "no_bet"
    return "unknown"


def _ah_odds(row: dict, side: str) -> Optional[float]:
    odds = _num(row.get("ah_selected_odds"))
    if odds is None and side in ("HOME", "AWAY"):
        odds = _num(row.get(
            "ah_home_odds" if side == "HOME" else "ah_away_odds"))
    return odds if odds is not None and odds > 1 else None


def _stored_result(value) -> str:
    result = _text(value).upper()
    return result if result in _RESULT_LABELS else ""


def _no_bet_result(verdict: Optional[str]) -> str:
    verdict = _text(verdict).upper()
    if verdict == "BENAR":
        return "NO BET ✓ BENAR"
    if verdict == "SALAH":
        return "NO BET ✗ SALAH"
    if verdict == "PUSH":
        return "NO BET — PUSH"
    return "NO BET"


def _ou_result_profit(row: dict, settled: bool):
    if not settled:
        return "", None
    state = _ou_state(row)
    if state == "paper":
        # Profit nyata Rp0; hasil paper flat ditandai terpisah.
        hypo = _ou_paper_hypo(row)
        side = _ou_bet_side(row)
        if hypo <= 0 or not side:
            return "Paper OU", 0.0
        prow = dict(row)
        prow["stake"] = hypo
        prow["prediction"] = side
        line = _num(row.get("ou_model_line"))
        if line is not None:
            prow["current_ou"] = line
        odds = _ou_odds(row, side)
        if odds is not None:
            prow["current_over_odds" if side == "OVER"
                 else "current_under_odds"] = odds
        paper_profit, result = ProfitCalculator.calculate(prow)
        return (f"Paper OU {result} "
                f"(hipotetis Rp{float(paper_profit):+,.0f})"), 0.0
    if state == "no_bet":
        label = _no_bet_result(ou_nobet(row))
        return (f"Paper OU {label}" if _is_paper_ou(row)
                else label), 0.0
    if state != "active":
        return "", None

    profit = _num(row.get("profit_ou"))
    if profit is None:
        profit = _num(row.get("profit"))
    result = _stored_result(row.get("result_ou")) or _stored_result(
        row.get("result"))
    if profit is None or not result:
        home_goals = _int_score(row.get("home_goals"))
        away_goals = _int_score(row.get("away_goals"))
        if home_goals is None or away_goals is None:
            return result, profit
        calc_profit, calc_result = ProfitCalculator.calculate(row)
        if profit is None:
            profit = float(calc_profit)
        if not result:
            result = _stored_result(calc_result)
    return result, profit


def _ah_result_profit(row: dict, settled: bool):
    if not settled:
        return "", None
    state = _ah_state(row)
    if state == "paper":
        # Profit nyata Rp0; hasil paper ditandai terpisah.
        side = _ah_side(row)
        home_goals = _int_score(row.get("home_goals"))
        away_goals = _int_score(row.get("away_goals"))
        line = _num(row.get("ah_line"))
        odds = _ah_odds(row, side)
        hypo = _num(row.get("ah_paper_stake_hypothetical")) or 0.0
        if None in (home_goals, away_goals, line, odds) or hypo <= 0:
            return "Paper AH", 0.0
        paper_profit, result = settle_ah(
            home_goals, away_goals, line, side, hypo, odds)
        return f"Paper AH {result} (hipotetis Rp{paper_profit:+,.0f})", 0.0
    if state == "no_bet":
        return _no_bet_result(ah_nobet(row)), 0.0
    if state != "active":
        return "", None

    profit = _num(row.get("profit_ah"))
    result = _stored_result(row.get("result_ah"))
    if profit is None or not result:
        side = _ah_side(row)
        home_goals = _int_score(row.get("home_goals"))
        away_goals = _int_score(row.get("away_goals"))
        line = _num(row.get("ah_line"))
        odds = _ah_odds(row, side)
        stake = _num(row.get("stake_ah"))
        if None in (home_goals, away_goals, line, odds, stake):
            return result, profit
        calc_profit, calc_result = settle_ah(
            home_goals, away_goals, line, side, stake, odds)
        if profit is None:
            profit = float(calc_profit)
        if not result:
            result = _stored_result(calc_result)
    return result, profit


def _row_to_excel(row: dict, status: str) -> dict:
    settled = status == "Settle"
    kickoff = _kickoff(row)
    home = _text(row.get("home_team"))
    away = _text(row.get("away_team"))
    match = f"{home} vs {away}" if home and away else (home or away)
    # Filter/pencarian liga kanonis: alias lama tampil nama kanonis.
    league = canonical_league_name(
        row.get("league_code"), row.get("league_name")) or \
        _text(row.get("league_name"))

    ou_direction = _ou_direction(row)
    ou_line = _num(row.get("ou_model_line"))
    if ou_line is None:
        ou_line = _num(row.get("current_ou"))
    ou_state = _ou_state(row)
    if ou_direction:
        tips_ou = ou_direction
        if ou_line is not None:
            tips_ou += f" {ou_line:.2f}"
        if ou_state == "paper":
            tips_ou = f"Paper OU {tips_ou}"
        elif ou_state == "no_bet":
            tips_ou = (f"Paper OU NO BET {tips_ou}"
                       if _is_paper_ou(row) else f"NO BET {tips_ou}")
    elif ou_state == "no_bet":
        tips_ou = "Paper OU NO BET" if _is_paper_ou(row) else "NO BET"
    else:
        tips_ou = "-"
    stake_ou = _num(row.get("stake"))
    if ou_state in ("no_bet", "paper"):
        stake_ou = 0.0
    elif ou_state != "active":
        stake_ou = None

    ah_side = _ah_side(row)
    ah_state = _ah_state(row)
    ah_display_line = _num(row.get("ah_display_line"))
    if ah_display_line is None and ah_side:
        internal_line = _num(row.get("ah_line"))
        if internal_line is not None:
            ah_display_line = display_ah_line(internal_line, ah_side)
    if ah_state == "paper":
        # Sama dengan kartu Pending: nama tim + garis + odds, dan
        # NO BET eksplisit bila stake hipotetis nol.
        _hypo = _num(row.get("ah_paper_stake_hypothetical")) or 0.0
        tips_ah = paper_ah_display_text(row, _hypo)
        tips_ah = tips_ah.removeprefix("Paper AH (").removesuffix(
            ", stake nyata Rp0)")
        tips_ah = f"Paper AH {tips_ah}"
    elif ah_side:
        tips_ah = ah_side
        if ah_display_line is not None:
            tips_ah += f" {ah_display_line:+.2f}"
        if ah_state == "no_bet":
            tips_ah = f"NO BET {tips_ah}"
    elif ah_state == "no_bet":
        tips_ah = "NO BET"
    else:
        tips_ah = "-"
    stake_ah = _num(row.get("stake_ah"))
    if ah_state in ("no_bet", "paper"):
        stake_ah = 0.0
    elif ah_state != "active":
        stake_ah = None

    result_ht_ft = ""
    if settled:
        ht_home = _int_score(row.get("home_ht_goals"))
        ht_away = _int_score(row.get("away_ht_goals"))
        ft_home = _int_score(row.get("home_goals"))
        ft_away = _int_score(row.get("away_goals"))
        if ft_home is not None and ft_away is not None:
            ht_text = (
                f"{ht_home}-{ht_away}"
                if ht_home is not None and ht_away is not None else "-")
            result_ht_ft = f"{ht_text} : {ft_home}-{ft_away}"

    result_ou, profit_ou = _ou_result_profit(row, settled)
    result_ah, profit_ah = _ah_result_profit(row, settled)

    return {
        "Tanggal": _format_tanggal(kickoff),
        "Match": match,
        "Tips OU": tips_ou,
        "Odds OU": _odds(_ou_odds(row, ou_direction)),
        "Stake OU": _money(stake_ou),
        "Tips AH": tips_ah,
        "Odds AH": _odds(_ah_odds(row, ah_side)),
        "Stake AH": _money(stake_ah),
        "Result HT:FT": result_ht_ft,
        "Tips Result OU": result_ou,
        "Profit OU": _money(profit_ou),
        "Tips Result AH": result_ah,
        "Profit AH": _money(profit_ah),
        "htbtts_status": _text(row.get("htbtts_status")),
        "htbtts_btts_yes_price": _odds(
            row.get("htbtts_btts_yes_price")),
        "htbtts_ou_ht_line": _num(row.get("htbtts_ou_ht_line")),
        "ls_status": _text(row.get("ls_status")),
        "ls_best_over_odds": _odds(row.get("ls_best_over_odds")),
        "_status": status,
        "_league": league,
        "_kickoff_dt": kickoff,
        # Pencarian liga satu grup alias+kanonis: nama kanonis, nama
        # asli baris lama, dan kedua kode sama-sama bisa dicari.
        "_search": " ".join(
            part for part in (
                [match, league, tips_ou, tips_ah]
                + league_search_terms(
                    row.get("league_code"), row.get("league_name")))
            if part
        ).lower(),
        "_identity": _identity(row, kickoff),
    }


def _records(df) -> list:
    if df is None or getattr(df, "empty", True):
        return []
    return [row.to_dict() for _, row in df.iterrows()]


def build_excel_table_with_metadata(pending_df=None, history_df=None):
    """Gabungkan Pending + History, satu match satu baris.

    Urutan bawaan: Pending kickoff terdekat lebih dulu, lalu History
    settle kickoff terbaru lebih dulu. Match yang sama di Pending dan
    History hanya tampil sekali sebagai Settle (History menang).
    Kolom metadata berawalan "_" hanya untuk filter UI.
    """
    by_identity = {}
    # History dimasukkan lebih dulu agar salinan Pending match yang
    # sudah settle tidak menimpa/menggandakan baris settle.
    for row in _records(history_df):
        excel_row = _row_to_excel(row, "Settle")
        by_identity.setdefault(excel_row["_identity"], excel_row)
    for row in _records(pending_df):
        excel_row = _row_to_excel(row, "Pending")
        by_identity.setdefault(excel_row["_identity"], excel_row)

    rows = list(by_identity.values())
    pending = [row for row in rows if row["_status"] == "Pending"]
    settled = [row for row in rows if row["_status"] == "Settle"]

    def kickoff_key(row):
        kickoff = row["_kickoff_dt"]
        return pd.Timestamp.max if _is_missing(kickoff) else kickoff

    pending.sort(key=lambda row: (kickoff_key(row), row["Match"].lower()))
    settled.sort(
        key=lambda row: (kickoff_key(row), row["Match"].lower()),
        reverse=True)
    ordered = pending + settled
    columns = EXCEL_TABLE_COLUMNS + METADATA_COLUMNS
    return pd.DataFrame(ordered, columns=columns)


def build_excel_table(pending_df=None, history_df=None):
    """Tabel tampilan dengan urutan kolom exact permintaan Ery."""
    table = build_excel_table_with_metadata(pending_df, history_df)
    return table[EXCEL_TABLE_COLUMNS].copy()


def style_excel_table(table):
    """Warna kondisional profit/hasil; aman untuk tema terang/gelap."""
    # Warna hasil bersama (services.outcome_colors): FULL WIN hijau,
    # HALF WIN hijau muda, PUSH kuning, HALF LOSE oranye, FULL LOSE
    # merah, NO BET BENAR/SALAH/PUSH sama; profit 0 = kuning push.
    def profit_style(value):
        return outcome_cell_style(value, "Profit")

    def result_style(value):
        return outcome_cell_style(value, "Tips Result")

    styler = table.style
    # pandas >=2.1 memakai Styler.map; applymap adalah nama lama.
    mapper = getattr(styler, "map", None) or styler.applymap
    styler = mapper(profit_style, subset=["Profit OU", "Profit AH"])
    mapper = getattr(styler, "map", None) or styler.applymap
    styler = mapper(
        result_style, subset=["Tips Result OU", "Tips Result AH"])
    return styler.format({
        "Odds OU": "{:.2f}",
        "Odds AH": "{:.2f}",
        "Stake OU": "Rp{:,.0f}",
        "Stake AH": "Rp{:,.0f}",
        "Profit OU": "Rp{:+,.0f}",
        "Profit AH": "Rp{:+,.0f}",
    }, na_rep="")
