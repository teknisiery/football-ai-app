"""Koreksi skor pertandingan yang sudah settle.

Satu koreksi harus memperbarui semua salinan dataset aplikasi yang
memuat match yang sama (history, dataset_with_goal, dan dataset),
termasuk field turunan settlement. Tanpa itu tab-tab bisa menampilkan
skor/profit lama yang bertentangan dengan skor aktual.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from services.ah_decision import settle_ah
from services.resource_registry import ResourceRegistry
from services.settlement import SettlementEngine
from services.provenance import build_ou_closing_provenance
from services.storage import DatabaseManager

try:
    from services.shadow_governance import (
        CLV_ADJUSTED_COLUMNS, clv_adjusted, utc_fields)
except Exception:  # redeploy sebagian: modul lama/belum termuat
    CLV_ADJUSTED_COLUMNS = [
        "clv_adj_ou", "clv_adj_ah", "close_quality_ou",
        "close_quality_ah", "close_ou_minutes_before_kickoff",
        "close_ah_minutes_before_kickoff", "clv_same_line_ou",
        "clv_same_line_ah", "clv_baseline_margin_ou",
        "clv_baseline_margin_ah", "clv_adj_minus_baseline_ou",
        "clv_adj_minus_baseline_ah", "clv_adj_method",
    ]
    clv_adjusted = None
    utc_fields = None


def _refresh_clv_adjusted(record):
    """CLV adj/close_quality mengikuti closing hasil koreksi.

    Tanpa ini koreksi closing hanya memperbarui CLV same-line lama;
    kolom adj/quality basi (unknown dari Save Pending) tetap terbaca
    gerbang promosi. Gagal hitung mengosongkan nilai basi, tidak
    memblokir koreksi skor/closing (fail-closed untuk gerbang).
    """
    try:
        if clv_adjusted is None:
            raise RuntimeError("clv_adjusted tidak tersedia")
        record.update(clv_adjusted(record))
        if utc_fields is not None:
            record.update(utc_fields(record))
    except Exception:
        for column in CLV_ADJUSTED_COLUMNS:
            record[column] = None
    return record

# Field closing odds yang boleh dikoreksi setelah settle. Nama kolom
# sama dengan kontrak provenance/pending (services/provenance.py).
CLOSING_EDIT_COLUMNS = [
    "close_ou_line", "close_over_odds", "close_under_odds",
    "close_ou_record_at",
    "close_ah_line_internal", "close_ah_home_odds", "close_ah_away_odds",
    "close_ah_record_at",
    "close_1x2_home_odds", "close_1x2_draw_odds", "close_1x2_away_odds",
    "close_1x2_record_at",
    "closing_source",
    "close_ou_record_at_raw", "close_ou_timezone_offset_minutes",
    "close_ou_timezone_verified", "close_ou_record_at_utc",
    "close_ou_source", "close_ou_bookmaker",
    "close_ou_bookmaker_cid", "close_ou_record_id",
]
_CLOSING_CLV_COLUMNS = ["clv_ou", "clv_ah", "clv_1x2"]
_CLOSING_MARKETS = {
    "OU": {
        "line": "close_ou_line",
        "odds": ["close_over_odds", "close_under_odds"],
        "record": "close_ou_record_at",
        "line_range": (0.25, 10.0),
    },
    "AH": {
        "line": "close_ah_line_internal",
        "odds": ["close_ah_home_odds", "close_ah_away_odds"],
        "record": "close_ah_record_at",
        "line_range": (-5.0, 5.0),
    },
    "1X2": {
        "line": None,
        "odds": ["close_1x2_home_odds", "close_1x2_draw_odds",
                 "close_1x2_away_odds"],
        "record": "close_1x2_record_at",
        "line_range": None,
    },
}


def _clean_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    return text if text and text.lower() not in ("nan", "none") else None


def _closing_number(value: Any) -> Optional[float]:
    """Angka closing; kosong/0/NaN berarti tidak ada data (None)."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Nilai closing odds tidak valid: {value!r}.")
    if math.isnan(number) or number == 0:
        return None
    if not math.isfinite(number):
        raise ValueError(f"Nilai closing odds tidak valid: {value!r}.")
    return number


def _validate_record_at(value: Any, market: str) -> Optional[str]:
    text = _clean_text(value)
    if text is None:
        return None
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(
            f"Waktu record closing {market} bukan ISO valid: {text!r}.")
    return text


def normalize_closing_odds(closing_odds: Optional[dict]) -> Optional[dict]:
    """Validasi + normalisasi koreksi closing odds.

    Mengembalikan None bila closing_odds None (tidak ada koreksi
    closing). Bila dict diberikan, hasilnya memuat semua kolom
    CLOSING_EDIT_COLUMNS; pasar yang dikosongkan menjadi None semua
    (kosong = tidak ada data, bukan 0/CLV 0).

    Satu pasar harus lengkap atau kosong sama sekali: garis/waktu
    record tanpa odds, atau odds satu sisi saja, ambigu dan ditolak.
    """
    if closing_odds is None:
        return None
    if not isinstance(closing_odds, dict):
        raise ValueError("closing_odds harus dict.")
    unknown = set(closing_odds) - set(CLOSING_EDIT_COLUMNS)
    if unknown:
        raise ValueError(
            f"Field closing odds tidak dikenal: {sorted(unknown)}.")

    normalized = {column: None for column in CLOSING_EDIT_COLUMNS}
    for market, spec in _CLOSING_MARKETS.items():
        odds = {column: _closing_number(closing_odds.get(column))
                for column in spec["odds"]}
        line = (_closing_number(closing_odds.get(spec["line"]))
                if spec["line"] else None)
        # Garis AH 0 adalah garis sah bila odds terisi; _closing_number
        # mengubah 0 menjadi None, jadi pulihkan khusus kasus itu.
        if (spec["line"] and line is None
                and any(v is not None for v in odds.values())
                and closing_odds.get(spec["line"]) is not None
                and str(closing_odds.get(spec["line"])).strip() not in ("",)):
            try:
                if float(closing_odds.get(spec["line"])) == 0:
                    line = 0.0
            except (TypeError, ValueError):
                pass
        record = _validate_record_at(
            closing_odds.get(spec["record"]), market)
        filled_odds = [c for c, v in odds.items() if v is not None]
        if not filled_odds:
            if line is not None or record is not None:
                raise ValueError(
                    f"Closing {market} parsial: garis/waktu record "
                    "terisi tetapi odds kosong.")
            continue
        if len(filled_odds) != len(spec["odds"]):
            raise ValueError(
                f"Closing {market} parsial: semua sisi odds harus "
                "terisi atau kosong semua.")
        for column, value in odds.items():
            if value <= 1.0:
                raise ValueError(
                    f"Odds closing {market} harus > 1: {column}={value}.")
            normalized[column] = value
        if spec["line"]:
            if line is None:
                raise ValueError(
                    f"Closing {market} parsial: garis wajib terisi "
                    "bila odds terisi.")
            low, high = spec["line_range"]
            if not low <= line <= high:
                raise ValueError(
                    f"Garis closing {market} di luar rentang masuk "
                    f"akal ({low} s.d. {high}): {line}.")
            if abs(line * 4 - round(line * 4)) > 1e-9:
                raise ValueError(
                    f"Garis closing {market} harus kelipatan 0,25: "
                    f"{line}.")
            normalized[spec["line"]] = line
        normalized[spec["record"]] = record
    normalized["closing_source"] = _clean_text(
        closing_odds.get("closing_source"))
    # Provenance closing OU: raw + offset terverifikasi -> UTC eksplisit.
    # Field provenance tanpa odds OU adalah parsial dan ditolak.
    _prov_input = {column: closing_odds.get(column) for column in (
        "close_ou_record_at", "close_ou_record_at_raw",
        "close_ou_timezone_offset_minutes",
        "close_ou_timezone_verified", "close_ou_source",
        "close_ou_bookmaker", "close_ou_bookmaker_cid",
        "close_ou_record_id")}
    if normalized["close_over_odds"] is None and any(
            _clean_text(v) is not None for v in _prov_input.values()):
        raise ValueError(
            "Closing OU parsial: provenance terisi tetapi odds kosong.")
    if normalized["close_over_odds"] is not None:
        _offset = closing_odds.get("close_ou_timezone_offset_minutes")
        if _clean_text(_offset) is not None:
            try:
                _offset = int(float(_offset))
            except (TypeError, ValueError):
                raise ValueError("Offset zona closing OU tidak valid.")
            if not -720 <= _offset <= 840:
                raise ValueError("Offset zona closing OU di luar rentang.")
            _prov_input["close_ou_timezone_offset_minutes"] = _offset
        _prov = build_ou_closing_provenance(_prov_input)
        if (_clean_text(_prov_input.get("close_ou_record_at_raw"))
                is not None and _prov["close_ou_record_at_utc"] is None):
            raise ValueError(
                "Raw timestamp closing OU tidak bisa dikonversi ke UTC; "
                "periksa format dan offset zona terverifikasi.")
        normalized.update(_prov)
        if _prov.get("close_ou_record_at_utc"):
            normalized["close_ou_record_at"] = _prov[
                "close_ou_record_at_utc"]
    return normalized


def closing_defaults(row: dict) -> dict:
    """Nilai closing tersimpan untuk default form koreksi.

    Kosong tetap None/'' agar form menampilkan kosong, bukan 0.
    """
    defaults = {}
    for column in CLOSING_EDIT_COLUMNS:
        value = (row or {}).get(column)
        if column in ("close_ou_timezone_offset_minutes",):
            try:
                defaults[column] = int(float(value))
            except (TypeError, ValueError):
                defaults[column] = None
        elif column == "close_ou_timezone_verified":
            defaults[column] = value if isinstance(value, bool) else (
                str(value).strip().lower() in ("true", "1", "yes", "ya")
                if _clean_text(value) is not None else None)
        elif (column.endswith("_record_at")
                or column.endswith("_record_at_raw")
                or column.endswith("_record_at_utc")
                or column in ("closing_source", "close_ou_source",
                              "close_ou_bookmaker",
                              "close_ou_bookmaker_cid",
                              "close_ou_record_id")):
            defaults[column] = _clean_text(value) or ""
        else:
            try:
                defaults[column] = _closing_number(value)
            except ValueError:
                defaults[column] = None
            # Garis AH 0 tersimpan sah; tampilkan 0, bukan kosong,
            # bila odds AH-nya ada.
            if (column == "close_ah_line_internal"
                    and defaults[column] is None
                    and _closing_number(
                        (row or {}).get("close_ah_home_odds")) is not None):
                try:
                    if float(value) == 0:
                        defaults[column] = 0.0
                except (TypeError, ValueError):
                    pass
    return defaults


def _float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(number) else number


def _optional_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or not math.isfinite(number) else number


def _format_profit(value: Any) -> str:
    number = _optional_float(value)
    return "Rp-" if number is None else f"Rp{number:+,.0f}"


def _format_clv(value: Any) -> str:
    number = _optional_float(value)
    if number is None:
        return "tidak dihitung (garis beda/kosong)"
    return f"{number:+.2%}"


def format_correction_success(summary: dict) -> str:
    """Pesan sukses koreksi; None-safe untuk profit/result/CLV kosong.

    Koreksi closing-saja tidak menghitung ulang profit, jadi baris lama
    bisa membawa profit/result None (mis. kolom profit kosong) dan CLV
    None bila garis taruhan beda dari garis closing. Nilai kosong
    ditampilkan sebagai '-', bukan diformat sebagai angka.
    """
    summary = summary or {}
    ht_home, ht_away = summary.get("new_ht") or ("-", "-")
    ft_home, ft_away = summary.get("new_ft") or ("-", "-")
    updated = ", ".join(summary.get("updated_resources") or [])
    return (
        f"Koreksi {summary.get('home_team')} vs "
        f"{summary.get('away_team')} tersimpan: "
        f"HT {ht_home}-{ht_away}, FT {ft_home}-{ft_away}. "
        f"Dataset terupdate: {updated}. "
        f"OU {summary.get('result_ou') or '-'} "
        f"{_format_profit(summary.get('profit_ou'))}; "
        f"AH {summary.get('result_ah') or '-'} "
        f"{_format_profit(summary.get('profit_ah'))}. "
        f"CLV OU {_format_clv(summary.get('clv_ou'))}; "
        f"CLV AH {_format_clv(summary.get('clv_ah'))}.")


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
                          ft_home: int, ft_away: int,
                          closing_odds: Optional[dict] = None) -> dict:
    """Perbarui skor dan/atau closing odds satu match di semua dataset.

    settlement_time sengaja tidak diubah: koreksi tidak memindahkan
    match ke tanggal settlement lain. Bila skor tidak berubah dan hanya
    closing odds yang dikoreksi, prediksi/stake/profit tidak dihitung
    ulang; hanya kolom closing dan CLV yang diperbarui. CLV mengikuti
    aturan garis sama SettlementEngine (garis beda -> CLV None).
    """
    normalized_closing = normalize_closing_odds(closing_odds)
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
        score_changed = (
            _float(old_row.get("home_ht_goals"), -1) != ht_home
            or _float(old_row.get("away_ht_goals"), -1) != ht_away
            or _float(old_row.get("home_goals"), -1) != ft_home
            or _float(old_row.get("away_goals"), -1) != ft_away)
        base_row = dict(old_row)
        if normalized_closing is not None:
            base_row.update(normalized_closing)
        if score_changed or normalized_closing is None:
            corrected = _derived_fields(
                base_row, ht_home, ht_away, ft_home, ft_away)
        else:
            # Koreksi closing saja: jangan sentuh skor/prediksi/stake/
            # profit; hitung ulang CLV saja dari closing baru.
            corrected = dict(base_row)
            settlement = SettlementEngine.evaluate(
                corrected, ft_home, ft_away)
            for column in _CLOSING_CLV_COLUMNS:
                corrected[column] = settlement.get(column)
            corrected["clv"] = settlement.get("clv")
        if normalized_closing is not None:
            _refresh_clv_adjusted(corrected)
            for column in (CLOSING_EDIT_COLUMNS + _CLOSING_CLV_COLUMNS
                           + CLV_ADJUSTED_COLUMNS):
                if column not in frame.columns:
                    frame[column] = None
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
                "profit_ou": (
                    _optional_float(corrected.get("profit"))
                    if _optional_float(corrected.get("profit")) is not None
                    else _optional_float(corrected.get("profit_ou"))),
                "result_ou": (
                    _clean_text(corrected.get("result"))
                    or _clean_text(corrected.get("result_ou"))),
                "profit_ah": _optional_float(corrected.get("profit_ah")),
                "result_ah": _clean_text(corrected.get("result_ah")),
                "cs_profit": corrected.get("cs_profit"),
                "actual_btts": corrected.get("actual_btts"),
                "closing_odds": normalized_closing,
                "clv_ou": corrected.get("clv_ou"),
                "clv_ah": corrected.get("clv_ah"),
                "clv_1x2": corrected.get("clv_1x2"),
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
