"""Koreksi skor pertandingan yang sudah settle.

Satu koreksi harus memperbarui semua salinan dataset aplikasi yang
memuat match yang sama (history, dataset_with_goal, dan dataset),
termasuk field turunan settlement. Tanpa itu tab-tab bisa menampilkan
skor/profit lama yang bertentangan dengan skor aktual.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from services.ah_decision import settle_ah
from services.resource_registry import ResourceRegistry
from services.settlement import SettlementEngine
from services.storage import DatabaseManager


def _float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(number) else number


def _derived_fields(row: dict, ht_home: int, ht_away: int,
                    ft_home: int, ft_away: int) -> dict:
    corrected = dict(row)
    corrected.update({
        "home_ht_goals": ht_home,
        "away_ht_goals": ht_away,
        "home_goals": ft_home,
        "away_goals": ft_away,
        "totalgol_ht": ht_home + ht_away,
        "totalgol_ft": ft_home + ft_away,
        "prediction_status": "VALIDATED",
    })
    settlement = SettlementEngine.evaluate(corrected, ft_home, ft_away)
    corrected.update(settlement)

    # AH: hitung ulang bila taruhan aktif; NO BET tetap profit 0.
    pred_ah = str(corrected.get("prediction_ah", "")).strip().upper()
    stake_ah = _float(corrected.get("stake_ah"))
    odds_ah = _float(corrected.get(
        "ah_home_odds" if pred_ah == "HOME" else "ah_away_odds"))
    if pred_ah in ("HOME", "AWAY") and stake_ah > 0 and odds_ah > 1:
        profit_ah, result_ah = settle_ah(
            ft_home, ft_away, _float(corrected.get("ah_line")),
            pred_ah, stake_ah, odds_ah)
    else:
        profit_ah, result_ah = 0.0, "NO BET"
    corrected["profit_ah"] = profit_ah
    corrected["result_ah"] = result_ah

    # 1X2 dan BTTS kini info/NO BET, tetapi profit tersimpan lama tetap
    # harus mengikuti skor aktual bila kolomnya ada di dataset.
    pred_1x2 = str(corrected.get("prediction_1x2", "")).strip().upper()
    stake_1x2 = _float(corrected.get("stake_1x2"))
    odds_1x2 = _float(corrected.get(f"market_odds_1x2_{pred_1x2.lower()}"))
    actual_1x2 = (
        "HOME" if ft_home > ft_away
        else "DRAW" if ft_home == ft_away
        else "AWAY"
    )
    if pred_1x2 in ("HOME", "DRAW", "AWAY") and stake_1x2 > 0 and odds_1x2 > 1:
        profit_1x2 = (
            stake_1x2 * (odds_1x2 - 1)
            if pred_1x2 == actual_1x2 else -stake_1x2
        )
        corrected["profit_1x2"] = profit_1x2
        corrected["result_1x2"] = "WIN" if profit_1x2 > 0 else "LOSE"
    else:
        corrected["profit_1x2"] = 0.0
        corrected["result_1x2"] = "NO BET"

    pred_btts = str(corrected.get("recommendation_btts", "")).strip().upper()
    stake_btts = _float(corrected.get("stake_btts"))
    odds_btts = _float(corrected.get(
        "market_odds_btts_yes" if pred_btts == "YES"
        else "market_odds_btts_no"))
    actual_btts = int(corrected.get("actual_btts", 0) or 0)
    if pred_btts in ("YES", "NO") and stake_btts > 0 and odds_btts > 1:
        won = ((pred_btts == "YES" and actual_btts == 1)
               or (pred_btts == "NO" and actual_btts == 0))
        profit_btts = stake_btts * (odds_btts - 1) if won else -stake_btts
        corrected["profit_btts"] = profit_btts
        corrected["result_btts"] = "WIN" if profit_btts > 0 else "LOSE"
    else:
        corrected["profit_btts"] = 0.0
        corrected["result_btts"] = "NO BET"

    return corrected


def correct_settled_score(storage, match_uid: str,
                          ht_home: int, ht_away: int,
                          ft_home: int, ft_away: int) -> dict:
    """Perbarui skor satu match di semua dataset aplikasi.

    settlement_time sengaja tidak diubah: koreksi skor tidak memindahkan
    match ke tanggal settlement lain.
    """
    scores = (ht_home, ht_away, ft_home, ft_away)
    if any(not isinstance(score, int) or score < 0 for score in scores):
        raise ValueError("Skor HT dan FT harus bilangan bulat >= 0.")
    if ht_home > ft_home or ht_away > ft_away:
        raise ValueError("Skor HT tidak boleh lebih besar dari skor FT.")
    if not str(match_uid).strip():
        raise ValueError("match_uid kosong.")

    db = DatabaseManager(storage)
    resources = [
        ("history", ResourceRegistry.HISTORY, db.load_history, db.save_history),
        ("dataset_with_goal", ResourceRegistry.DATASET_WITH_GOAL,
         db.load_dataset_with_goal, db.save_dataset_with_goal),
        ("dataset", ResourceRegistry.DATASET, db.load_dataset, db.save_dataset),
    ]

    # Validasi semua resource dulu sebelum menulis apa pun, supaya
    # koreksi tidak berhenti di tengah dan meninggalkan dataset campur.
    prepared = []
    missing = []
    summary = None
    for name, _resource, load, save in resources:
        try:
            frame = load()
        except FileNotFoundError:
            frame = pd.DataFrame()
        if frame is None or frame.empty or "match_uid" not in frame.columns:
            missing.append(name)
            continue
        mask = frame["match_uid"].astype(str) == str(match_uid)
        matches = frame.index[mask].tolist()
        if not matches:
            missing.append(name)
            continue
        if len(matches) > 1:
            raise ValueError(
                f"match_uid duplikat di {name}: {len(matches)} baris.")
        idx = matches[0]
        old_row = frame.loc[idx].to_dict()
        corrected = _derived_fields(
            old_row, ht_home, ht_away, ft_home, ft_away)
        for column, value in corrected.items():
            if column in frame.columns:
                frame.at[idx, column] = value
        prepared.append((name, frame, save))
        if summary is None:
            summary = {
                "match_uid": str(match_uid),
                "home_team": old_row.get("home_team"),
                "away_team": old_row.get("away_team"),
                "old_ht": (old_row.get("home_ht_goals"),
                           old_row.get("away_ht_goals")),
                "old_ft": (old_row.get("home_goals"),
                           old_row.get("away_goals")),
                "new_ht": (ht_home, ht_away),
                "new_ft": (ft_home, ft_away),
                "profit_ou": corrected.get("profit"),
                "result_ou": corrected.get("result"),
                "profit_ah": corrected.get("profit_ah"),
                "result_ah": corrected.get("result_ah"),
                "cs_profit": corrected.get("cs_profit"),
                "actual_btts": corrected.get("actual_btts"),
            }

    if not any(name == "history" for name, _frame, _save in prepared):
        raise ValueError("Match tidak ditemukan di History.")

    updated = []
    for name, frame, save in prepared:
        save(frame)
        updated.append(name)

    summary["updated_resources"] = updated
    summary["missing_resources"] = missing
    return summary
