"""Kalibrasi confidence shadow AH/OU (Ery, 2026-12-12).

Tujuan: menguji prospektif apakah confidence dapat dibuat sesuai
akurasi nyata, terpisah untuk AH dan OU, tanpa mengubah keputusan,
stake, atau threshold produksi.

Desain v1 konservatif (BUKAN hasil fitting post-hoc):
- Basis probabilitas sisi terpilih adalah blend market-anchor
  80% pasar + 20% model bila tersedia; bila tidak, probabilitas pasar
  de-vig; bila pasar juga tidak tersedia, probabilitas model mentah.
- Confidence shadow = sigmoid(0,75 * logit(basis)). Faktor 0,75
  adalah prior tetap yang menyusutkan basis menuju 50% karena model
  produksi terbukti overconfident. Angka ini tidak dilatih dari hasil
  historis dan tidak boleh disebut kalibrator terlatih.
- Probabilitas dinilai dalam bentuk fraksi settlement:
  P(menang) + 0,5 * P(push), sehingga garis kuarter half win/lose
  dinilai 0,75/0,25, konsisten dengan evaluator market_anchor.

Promosi ke produksi hanya setelah data prospektif cukup (panduan awal
sekitar 400 OU dan 700 AH settle) dan shadow mengalahkan pasar serta
blend pada Brier/log-loss, kalibrasi bins/ECE, ROI flat, dan CLV.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

CONFIDENCE_CALIBRATION_VERSION = "confidence-calibration-shadow-v1"
CONFIDENCE_CALIBRATION_METHOD = "blend80_20_logit_shrink_0.75_to_50"
CONFIDENCE_CALIBRATION_SHRINK_LOGIT = 0.75

_MARKETS = ("ah", "ou")
_MARKET_FIELDS = (
    "side", "line", "display_line", "segment_key", "segment_rate",
    "conf_segment", "active", "stake", "odds", "ev",
    "p_model_cover", "p_model_push", "p_model_raw",
    "p_market_devig", "p_blend80_20", "p_base", "base_source",
    "confidence_production", "confidence_shadow",
)

CONFIDENCE_CALIBRATION_COLUMNS = [
    "cc_version", "cc_snapshot_at", "cc_method", "cc_shrink_logit",
] + [
    f"cc_{market}_{field}"
    for market in _MARKETS for field in _MARKET_FIELDS
]

_VARIANTS = ("model_raw", "market", "blend80_20", "shadow")
_VARIANT_COLUMNS = {
    "model_raw": "p_model_raw",
    "market": "p_market_devig",
    "blend80_20": "p_blend80_20",
    "shadow": "confidence_shadow",
}
_BINS = (
    (0.0, 0.50, "<50%"),
    (0.50, 0.60, "50-60%"),
    (0.60, 0.70, "60-70%"),
    (0.70, 0.80, "70-80%"),
    (0.80, 0.90, "80-90%"),
    (0.90, 1.000001, "90%+"),
)
# Zona confidence R&D sama rentang tampil (cap 60% hanya display;
# exact >=60% tetap zona tersendiri agar tidak tercampur 58-60%).
_ZONES = (
    (0.0, 0.48, "<48%"),
    (0.48, 0.52, "48-52%"),
    (0.52, 0.55, "52-55%"),
    (0.55, 0.58, "55-58%"),
    (0.58, 0.60, "58-60%"),
    (0.60, 1.000001, "60%+"),
)


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _prob(value) -> Optional[float]:
    out = _num(value)
    if out is None or out < 0.0 or out > 1.0:
        return None
    return out


def _fractional_probability(p_win, p_push) -> Optional[float]:
    win = _prob(p_win)
    if win is None:
        return None
    push = _prob(p_push)
    if push is None:
        return win
    return min(max(win + 0.5 * push, 0.0), 1.0)


def shrink_probability_to_half(probability, shrink_logit=0.75):
    """Sigmoid(shrink * logit(p)); p=50% tetap 50%, ekstrem menyusut."""
    p = _prob(probability)
    if p is None:
        return None
    p = min(max(p, 0.001), 0.999)
    logit = math.log(p / (1.0 - p))
    return 1.0 / (1.0 + math.exp(-float(shrink_logit) * logit))


def _selected_market_probabilities(ma, market, side):
    """Probabilitas fraksional pasar dan blend untuk sisi terpilih."""
    if not isinstance(ma, dict) or ma.get("error"):
        return None, None
    if market == "ou":
        suffix = "p_over" if side == "OVER" else "p_under"
        push_suffix = "p_ou_push"
    else:
        suffix = "p_ah_home" if side == "HOME" else "p_ah_away"
        push_suffix = "p_ah_push"
    market_p = _fractional_probability(
        ma.get(f"ma_market_{suffix}"), ma.get(f"ma_market_{push_suffix}"))
    blend_p = _fractional_probability(
        ma.get(f"ma_prod20_{suffix}"), ma.get(f"ma_prod20_{push_suffix}"))
    return market_p, blend_p


def _market_snapshot(market, side, line, display_line, active, stake,
                     odds, ev, p_model_cover, p_model_push, p_model_raw,
                     confidence_production, ma, segment_key=None):
    market_p, blend_p = _selected_market_probabilities(ma, market, side)
    if blend_p is not None:
        base, source = blend_p, "blend80_20"
    elif market_p is not None:
        base, source = market_p, "market_devig"
    elif p_model_raw is not None:
        base, source = p_model_raw, "model_only"
    else:
        base, source = None, None
    values = {
        "side": side,
        "line": _num(line),
        "display_line": _num(display_line),
        "segment_key": segment_key,
        "segment_rate": None,
        "conf_segment": None,
        "active": bool(active) if side else None,
        "stake": _num(stake),
        "odds": _num(odds),
        "ev": _num(ev),
        "p_model_cover": _prob(p_model_cover),
        "p_model_push": _prob(p_model_push),
        "p_model_raw": _prob(p_model_raw),
        "p_market_devig": market_p,
        "p_blend80_20": blend_p,
        "p_base": base,
        "base_source": source,
        "confidence_production": _prob(confidence_production),
        "confidence_shadow": shrink_probability_to_half(
            base, CONFIDENCE_CALIBRATION_SHRINK_LOGIT),
    }
    return {f"cc_{market}_{field}": values[field]
            for field in _MARKET_FIELDS}


def compute_confidence_calibration_shadow(summary) -> dict:
    """Snapshot kalibrasi confidence dari summary prediksi.

    Membaca keputusan yang sudah dibuat; tidak mengubah apa pun.
    AH aktif maupun NO BET memakai ah_model_side. OU aktif maupun
    NO BET memakai ou_model_direction (termasuk coherence veto).
    """
    summary = summary or {}
    ma = summary.get("market_anchor_shadow") or {}

    ah_side = str(summary.get("ah_model_side") or "").strip().upper()
    if ah_side not in ("HOME", "AWAY"):
        prediction_ah = str(summary.get("prediction_ah") or "").strip().upper()
        ah_side = prediction_ah if prediction_ah in ("HOME", "AWAY") else None
    ah_line = _num(summary.get("ah_line"))
    ah_display = _num(summary.get("ah_display_line"))
    if ah_display is None and ah_side and ah_line is not None:
        ah_display = -ah_line if ah_side == "HOME" else ah_line
    ah_cover = _prob(summary.get("ah_p_cover"))
    ah_push = _prob(summary.get("ah_p_push"))
    ah_raw = _fractional_probability(ah_cover, ah_push)
    ah_segment = (
        f"{ah_side} {ah_display:+.2f}"
        if ah_side and ah_display is not None else None)

    ou_side = str(summary.get("ou_model_direction") or "").strip().upper()
    if ou_side not in ("OVER", "UNDER"):
        ou_pred = str(summary.get("ou_pred") or "").strip().upper()
        ou_side = ou_pred if ou_pred in ("OVER", "UNDER") else None
    ou_line = _num(summary.get("ou_model_line"))
    if ou_line is None:
        ou_line = _num(summary.get("ou_line"))
    # Probabilitas cover/push OU dari grid model produksi market_anchor
    # bila tersedia; fallback ou_prob_selected adalah P(menang) model
    # produksi tanpa komponen push eksplisit.
    ou_cover = None
    ou_push = None
    if isinstance(ma, dict) and not ma.get("error") and ou_side:
        suffix = "p_over" if ou_side == "OVER" else "p_under"
        ou_cover = _prob(ma.get(f"ma_prod_{suffix}"))
        ou_push = _prob(ma.get("ma_prod_p_ou_push"))
    if ou_cover is None:
        ou_cover = _prob(summary.get("ou_prob_selected"))
        ou_push = None
    ou_raw = _fractional_probability(ou_cover, ou_push)
    ou_segment = (
        f"{ou_side} {ou_line:.2f}"
        if ou_side and ou_line is not None else None)

    out = {column: None for column in CONFIDENCE_CALIBRATION_COLUMNS}
    out.update({
        "cc_version": CONFIDENCE_CALIBRATION_VERSION,
        "cc_snapshot_at": datetime.now(timezone.utc).isoformat(),
        "cc_method": CONFIDENCE_CALIBRATION_METHOD,
        "cc_shrink_logit": CONFIDENCE_CALIBRATION_SHRINK_LOGIT,
    })
    out.update(_market_snapshot(
        "ah", ah_side, ah_line, ah_display,
        active=(str(summary.get("prediction_ah") or "").strip().upper()
                in ("HOME", "AWAY")
                and (_num(summary.get("stake_ah")) or 0.0) > 0),
        stake=summary.get("stake_ah"),
        odds=summary.get("ah_selected_odds"),
        ev=summary.get("ah_selected_ev"),
        p_model_cover=ah_cover,
        p_model_push=ah_push,
        p_model_raw=ah_raw,
        confidence_production=ah_cover,
        ma=ma,
        segment_key=ah_segment,
    ))
    out.update(_market_snapshot(
        "ou", ou_side, ou_line, ou_line,
        active=((_num(summary.get("stake")) or 0.0) > 0
                and str(summary.get("recommendation") or "").strip().upper()
                != "NO BET"),
        stake=summary.get("stake"),
        odds=summary.get("ou_selected_odds"),
        ev=summary.get("ou_selected_ev"),
        p_model_cover=ou_cover,
        p_model_push=ou_push,
        p_model_raw=ou_raw,
        confidence_production=summary.get("confidence_ou"),
        ma=ma,
        segment_key=ou_segment,
    ))
    return out


def _split_line(line):
    line = float(line)
    base = math.floor(line)
    remainder = round(line - base, 2)
    if remainder == 0.25:
        return (float(base), base + 0.5)
    if remainder == 0.75:
        return (base + 0.5, base + 1.0)
    return (line,)


def _margins(market, side, line, home_goals, away_goals):
    line = _num(line)
    if line is None:
        return None
    if market == "ou":
        value = home_goals + away_goals
        return [
            value - sub if side == "OVER" else sub - value
            for sub in _split_line(line)]
    diff = home_goals - away_goals
    return [
        diff - sub if side == "HOME" else sub - diff
        for sub in _split_line(line)]


def fractional_outcome(market, side, line, home_goals, away_goals):
    """Fraksi hasil sisi terpilih: menang 1, push 0,5, kalah 0."""
    margins = _margins(market, side, line, home_goals, away_goals)
    if margins is None:
        return None
    return sum(1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
               for margin in margins) / len(margins)


def flat_profit_unit(market, side, line, odds, home_goals, away_goals):
    """Profit stake flat 1 unit, settlement Asian exact per sub-garis."""
    odds = _num(odds)
    margins = _margins(market, side, line, home_goals, away_goals)
    if odds is None or odds <= 1.0 or margins is None:
        return None
    return sum(
        (odds - 1.0) if margin > 0 else 0.0 if margin == 0 else -1.0
        for margin in margins) / len(margins)


def _zone_roi(entries):
    """ROI flat per zona confidence R&D wajib n dan SE (celah 4).

    SE = simpangan baku sampel profit flat per match / sqrt(n);
    n<2 SE None (tidak dikarang 0). Aktif dan NO BET hipotetis
    sama-sama flat 1 unit, dihitung terpisah jumlahnya.
    """
    zones = []
    for low, high, label in _ZONES:
        selected = [
            entry for entry in entries
            if entry.get("confidence_shadow") is not None
            and entry.get("profit_unit") is not None
            and low <= entry["confidence_shadow"] < high]
        profits = [entry["profit_unit"] for entry in selected]
        n = len(profits)
        roi = sum(profits) / n if n else None
        se = None
        if n >= 2:
            variance = sum((value - roi) ** 2 for value in profits) / (n - 1)
            se = math.sqrt(variance / n)
        zones.append({
            "label": label, "n": n,
            "active_n": sum(1 for e in selected if e.get("active") is True),
            "no_bet_n": sum(1 for e in selected if e.get("active") is False),
            "profit_units": float(sum(profits)) if n else None,
            "roi_flat": float(roi) if roi is not None else None,
            "roi_se": float(se) if se is not None else None,
        })
    return zones


def _metrics(pairs):
    pairs = [(p, y) for p, y in pairs if p is not None and y is not None]
    if not pairs:
        return {
            "n": 0, "brier": None, "log_loss": None,
            "mean_confidence": None, "accuracy": None, "ece": None,
            "bins": [],
        }
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    log_loss = -sum(
        y * math.log(min(max(p, 1e-9), 1 - 1e-9))
        + (1 - y) * math.log(min(max(1 - p, 1e-9), 1 - 1e-9))
        for p, y in pairs) / len(pairs)
    bins = []
    ece = 0.0
    for low, high, label in _BINS:
        selected = [(p, y) for p, y in pairs if low <= p < high]
        if not selected:
            bins.append({
                "label": label, "n": 0,
                "mean_confidence": None, "accuracy": None,
            })
            continue
        mean_p = sum(p for p, _ in selected) / len(selected)
        mean_y = sum(y for _, y in selected) / len(selected)
        ece += len(selected) / len(pairs) * abs(mean_p - mean_y)
        bins.append({
            "label": label, "n": len(selected),
            "mean_confidence": float(mean_p),
            "accuracy": float(mean_y),
        })
    return {
        "n": len(pairs),
        "brier": float(brier),
        "log_loss": float(log_loss),
        "mean_confidence": float(sum(p for p, _ in pairs) / len(pairs)),
        "accuracy": float(sum(y for _, y in pairs) / len(pairs)),
        "ece": float(ece),
        "bins": bins,
    }


def _text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "nat"):
        return None
    return text


def _active_status(row, market) -> Optional[bool]:
    """True=aktif, False=NO BET, None=field lama tidak cukup."""
    raw = row.get(f"cc_{market}_active")
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        return bool(raw)
    text = _text(raw)
    if text is not None:
        lowered = text.lower()
        if lowered in ("true", "1", "yes", "aktif", "active"):
            return True
        if lowered in ("false", "0", "no", "no bet", "nobet"):
            return False
    stake = _num(row.get(f"cc_{market}_stake"))
    if stake is not None:
        return stake > 0
    return None


def _snapshot_identity(row, market, entry) -> tuple:
    uid = _text(row.get("match_uid"))
    if uid:
        return (market, "uid", uid)
    home = _text(row.get("home_team"))
    away = _text(row.get("away_team"))
    kickoff = _text(row.get("kickoff_time"))
    if home and away:
        return (market, "match", home.lower(), away.lower(), kickoff or "")
    return (
        market, "snapshot", _text(row.get("cc_snapshot_at")) or "",
        entry.get("side"), entry.get("line"),
        entry.get("confidence_shadow"),
    )


def _snapshot_entry(row, market) -> Optional[dict]:
    if _text(row.get("cc_version")) != CONFIDENCE_CALIBRATION_VERSION:
        return None
    side = str(row.get(f"cc_{market}_side") or "").strip().upper()
    valid_sides = ("HOME", "AWAY") if market == "ah" else ("OVER", "UNDER")
    line = _num(row.get(f"cc_{market}_line"))
    if side not in valid_sides or line is None:
        return None
    active = _active_status(row, market)
    home = _text(row.get("home_team"))
    away = _text(row.get("away_team"))
    match = f"{home} vs {away}" if home and away else (
        _text(row.get("match_uid")) or "Match tanpa nama")
    return {
        "match": match,
        "home_team": home,
        "away_team": away,
        "league_name": _text(row.get("league_name")),
        "kickoff_time": _text(row.get("kickoff_time")),
        "match_uid": _text(row.get("match_uid")),
        "side": side,
        "line": line,
        "display_line": _num(row.get(f"cc_{market}_display_line")),
        "active": active,
        "status": (
            "Aktif" if active is True else
            "NO BET" if active is False else "Tidak diketahui"),
        "stake": _num(row.get(f"cc_{market}_stake")),
        "odds": _num(row.get(f"cc_{market}_odds")),
        "ev": _num(row.get(f"cc_{market}_ev")),
        "confidence_production": _prob(
            row.get(f"cc_{market}_confidence_production")),
        "confidence_shadow": _prob(
            row.get(f"cc_{market}_confidence_shadow")),
    }


def _iter_snapshot_rows(df):
    if df is None or getattr(df, "empty", True):
        return
    if "cc_version" not in getattr(df, "columns", []):
        return
    for _, row in df.iterrows():
        yield row


def _status_counts(entries) -> dict:
    return {
        "active": sum(1 for entry in entries if entry["active"] is True),
        "no_bet": sum(1 for entry in entries if entry["active"] is False),
        "unknown": sum(1 for entry in entries if entry["active"] is None),
    }


def evaluate_confidence_calibration_shadow(
        history_df, pending_df=None, dataset_df=None) -> dict:
    """Evaluasi prospektif per pasar dari Pending dan data settle.

    Snapshot Pending hanya dihitung/didaftar sebagai menunggu
    settlement. Brier, log-loss, ECE, dan calibration bins hanya
    memakai history/dataset yang sudah mempunyai skor FT. Match yang
    sama di history dan dataset_with_goal dihitung sekali; salinan
    Pending dari match yang sudah settle juga tidak dihitung ganda.
    """
    pairs = {
        market: {variant: [] for variant in _VARIANTS}
        for market in _MARKETS
    }
    settled_entries = {market: [] for market in _MARKETS}
    settled_identities = {market: set() for market in _MARKETS}

    for source_df in (history_df, dataset_df):
        for row in _iter_snapshot_rows(source_df):
            home_goals = _num(row.get("home_goals"))
            away_goals = _num(row.get("away_goals"))
            if home_goals is None or away_goals is None:
                continue
            for market in _MARKETS:
                entry = _snapshot_entry(row, market)
                if entry is None:
                    continue
                identity = _snapshot_identity(row, market, entry)
                if identity in settled_identities[market]:
                    continue
                outcome = fractional_outcome(
                    market, entry["side"], entry["line"],
                    int(home_goals), int(away_goals))
                if outcome is None:
                    continue
                entry["profit_unit"] = flat_profit_unit(
                    market, entry["side"], entry["line"], entry.get("odds"),
                    int(home_goals), int(away_goals))
                settled_identities[market].add(identity)
                settled_entries[market].append(entry)
                for variant, field in _VARIANT_COLUMNS.items():
                    probability = _prob(row.get(f"cc_{market}_{field}"))
                    if probability is not None:
                        pairs[market][variant].append((probability, outcome))

    pending_entries = {market: [] for market in _MARKETS}
    pending_identities = {market: set() for market in _MARKETS}
    for row in _iter_snapshot_rows(pending_df):
        for market in _MARKETS:
            entry = _snapshot_entry(row, market)
            if entry is None:
                continue
            identity = _snapshot_identity(row, market, entry)
            if (identity in settled_identities[market]
                    or identity in pending_identities[market]):
                continue
            pending_identities[market].add(identity)
            pending_entries[market].append(entry)

    result = {}
    for market in _MARKETS:
        pending = sorted(
            pending_entries[market],
            key=lambda entry: (
                entry.get("kickoff_time") or "", entry.get("match") or ""))
        settled = settled_entries[market]
        pending_counts = _status_counts(pending)
        settled_counts = _status_counts(settled)
        result[market] = {
            # ``n`` dipertahankan sebagai jumlah settle untuk kompatibilitas.
            "n": len(settled),
            "settled_n": len(settled),
            "pending_n": len(pending),
            "total_n": len(settled) + len(pending),
            "pending_active": pending_counts["active"],
            "pending_no_bet": pending_counts["no_bet"],
            "pending_unknown": pending_counts["unknown"],
            "settled_active": settled_counts["active"],
            "settled_no_bet": settled_counts["no_bet"],
            "settled_unknown": settled_counts["unknown"],
            "pending_matches": pending,
            "zone_roi": _zone_roi(settled),
            "variants": {
                variant: _metrics(pairs[market][variant])
                for variant in _VARIANTS
            },
        }
    return result
