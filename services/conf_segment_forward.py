"""Evaluator forward conf segmen dari snapshot exact Save Pending.

Definisi dibekukan 2026-12-13 setelah izin Ery. Evaluator hanya
membaca snapshot segmen yang benar-benar dibekukan saat Save Pending
(``segment_snapshot_source == 'save'``) dan timestamp snapshot-nya
sebelum kickoff. Baris lama, backfill Pending lama, dan source lain
dikeluarkan; tidak ada hitung ulang W/P/L/conf segmen belakangan.

AH dan OU dinilai terpisah. Di dalam tiap pasar, taruhan aktif dan
NO BET hipotetis dipisah, lalu dipecah lagi menurut ukuran history
segmen saat snapshot: seg_n <20, 20-49, dan >=50. Profit memakai
stake flat hipotetis Rp100.000 untuk semua kelompok, termasuk NO BET,
dengan settlement exact garis kuarter.

Probabilitas yang dibandingkan:
- conf segmen exact dari snapshot;
- probabilitas model fraksional exact dari snapshot kalibrasi bila
  tersedia, selain itu probabilitas model segmen tersimpan;
- probabilitas pasar de-vig fraksional dari snapshot kalibrasi bila
  tersedia, selain itu de-vig biner dari odds dua sisi tersimpan.

Evaluator ini hanya membaca data. Keputusan, stake, threshold, dan
confidence produksi tidak diubah.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Optional

CONF_SEGMENT_FORWARD_VERSION = "conf-segment-forward-v1"
CONF_SEGMENT_FORWARD_STAKE = 100000.0
SEGMENT_BUCKETS = ("lt20", "20_49", "ge50")
SEGMENT_BUCKET_LABELS = {
    "lt20": "seg_n <20",
    "20_49": "seg_n 20-49",
    "ge50": "seg_n >=50",
    "all": "semua seg_n",
}
STATUSES = ("active", "no_bet")
STATUS_LABELS = {
    "active": "Aktif",
    "no_bet": "NO BET hipotetis",
    "all": "Aktif + NO BET",
}
MARKETS = ("ah", "ou")
VARIANTS = ("segment", "model", "market")
_BINS = (
    (0.0, 0.50, "<50%"),
    (0.50, 0.60, "50-60%"),
    (0.60, 0.70, "60-70%"),
    (0.70, 0.80, "70-80%"),
    (0.80, 0.90, "80-90%"),
    (0.90, 1.000001, "90%+"),
)
_LABELS = ("FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE")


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


def _odds(value) -> Optional[float]:
    out = _num(value)
    return out if out is not None and out > 1.0 else None


def _text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "nat"):
        return None
    return text


def _parse_time(value, naive_timezone=timezone(timedelta(hours=7))):
    """Parse timestamp; kickoff aplikasi tanpa offset adalah WIB."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = _text(value)
        if text is None:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                        "%Y-%m-%d"):
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
            if parsed is None:
                return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=naive_timezone)
    return parsed.astimezone(timezone.utc)


def segment_bucket(seg_n) -> Optional[str]:
    value = _num(seg_n)
    if value is None or value < 0:
        return None
    if value < 20:
        return "lt20"
    if value < 50:
        return "20_49"
    return "ge50"


def _split_quarter_line(line):
    quarters = round(float(line) * 4)
    if quarters % 2 == 1:
        return ((line - 0.25, 0.5), (line + 0.25, 0.5))
    return ((float(line), 1.0),)


def settle_conf_segment(market, side, line, odds, home_goals, away_goals,
                        stake=CONF_SEGMENT_FORWARD_STAKE):
    """Settlement exact AH/OU; return profit, label, outcome fraksional."""
    market = str(market or "").strip().lower()
    side = str(side or "").strip().upper()
    line = _num(line)
    odds = _odds(odds)
    stake = _num(stake)
    home = _num(home_goals)
    away = _num(away_goals)
    if (market not in MARKETS or line is None or odds is None
            or stake is None or stake <= 0 or home is None or away is None):
        return None, None, None
    if market == "ah" and side not in ("HOME", "AWAY"):
        return None, None, None
    if market == "ou" and side not in ("OVER", "UNDER"):
        return None, None, None

    home_i, away_i = int(home), int(away)
    profit = 0.0
    outcome = 0.0
    results = []
    for sub_line, weight in _split_quarter_line(line):
        if market == "ah":
            # ah_line internal: positif = home memberi voor. Margin sisi
            # terpilih sesudah handicap display sisi itu ditambahkan.
            display_line = -sub_line if side == "HOME" else sub_line
            selected_goals = home_i if side == "HOME" else away_i
            opponent_goals = away_i if side == "HOME" else home_i
            margin = selected_goals + display_line - opponent_goals
        else:
            total = home_i + away_i
            margin = total - sub_line if side == "OVER" else sub_line - total
        if margin > 0:
            result = "WIN"
            profit += stake * weight * (odds - 1.0)
            outcome += weight
        elif margin == 0:
            result = "PUSH"
            outcome += 0.5 * weight
        else:
            result = "LOSE"
            profit -= stake * weight
        results.append(result)

    if all(result == "WIN" for result in results):
        label = "FULL WIN"
    elif all(result == "LOSE" for result in results):
        label = "FULL LOSE"
    elif all(result == "PUSH" for result in results):
        label = "PUSH"
    elif "WIN" in results:
        label = "HALF WIN"
    else:
        label = "HALF LOSE"
    return float(profit), label, float(outcome)


def _binary_devig(selected_odds, other_odds):
    selected = _odds(selected_odds)
    other = _odds(other_odds)
    if selected is None or other is None:
        return None
    inv_selected = 1.0 / selected
    inv_other = 1.0 / other
    return inv_selected / (inv_selected + inv_other)


def _ah_entry(row):
    side = _text(row.get("ah_model_side"))
    side = side.upper() if side else None
    if side not in ("HOME", "AWAY"):
        prediction = _text(row.get("prediction_ah"))
        prediction = prediction.upper() if prediction else None
        side = prediction if prediction in ("HOME", "AWAY") else None
    if side is None:
        # Segment key exact dapat memulihkan sisi snapshot lama aktif.
        key = _text(row.get("ah_segment_key")) or ""
        first = key.split()[0].upper() if key.split() else None
        side = first if first in ("HOME", "AWAY") else None

    line = _num(row.get("ah_line"))
    display_line = _num(row.get("ah_display_line"))
    if display_line is None and side and line is not None:
        display_line = -line if side == "HOME" else line
    odds = _odds(row.get("ah_selected_odds"))
    if odds is None and side:
        odds = _odds(row.get(
            "ah_home_odds" if side == "HOME" else "ah_away_odds"))
    other_odds = _odds(row.get(
        "ah_away_odds" if side == "HOME" else "ah_home_odds")) if side else None

    w = _num(row.get("ah_segment_w"))
    p = _num(row.get("ah_segment_p"))
    l = _num(row.get("ah_segment_l"))
    seg_n = None if None in (w, p, l) else w + p + l
    p_segment = _prob(row.get("ah_conf_segment"))
    p_model = _prob(row.get("cc_ah_p_model_raw"))
    p_model_source = "cc_ah_p_model_raw" if p_model is not None else None
    if p_model is None:
        cover = _prob(row.get("ah_p_cover"))
        push = _prob(row.get("ah_p_push"))
        if cover is not None:
            p_model = min(max(cover + 0.5 * (push or 0.0), 0.0), 1.0)
            p_model_source = "ah_p_cover+0.5*ah_p_push"
    if p_model is None:
        p_model = _prob(row.get("ah_segment_model_prob"))
        p_model_source = (
            "ah_segment_model_prob" if p_model is not None else None)
    p_market = _prob(row.get("cc_ah_p_market_devig"))
    p_market_source = (
        "cc_ah_p_market_devig" if p_market is not None else None)
    if p_market is None:
        p_market = _binary_devig(odds, other_odds)
        p_market_source = (
            "binary_devig_approx" if p_market is not None else None)

    prediction = (_text(row.get("prediction_ah")) or "").upper()
    stake = _num(row.get("stake_ah")) or 0.0
    active = prediction in ("HOME", "AWAY") and stake > 0
    return {
        "market": "ah",
        "side": side,
        "line": line,
        "display_line": display_line,
        "segment_key": _text(row.get("ah_segment_key")),
        "segment_w": w,
        "segment_p": p,
        "segment_l": l,
        "seg_n": seg_n,
        "segment_rate": _prob(row.get("ah_segment_rate")),
        "p_segment": p_segment,
        "p_model": p_model,
        "p_model_source": p_model_source,
        "p_market": p_market,
        "p_market_source": p_market_source,
        "odds": odds,
        "other_odds": other_odds,
        "active": active,
        "status": "active" if active else "no_bet",
        "production_stake": stake,
    }


def _ou_entry(row):
    side = _text(row.get("ou_model_direction"))
    side = side.upper() if side else None
    if side not in ("OVER", "UNDER"):
        prediction = (_text(row.get("prediction")) or "").upper()
        side = ("OVER" if prediction.startswith("OVER") else
                "UNDER" if prediction.startswith("UNDER") else None)
    if side is None:
        key = _text(row.get("ou_segment_key")) or ""
        first = key.split()[0].upper() if key.split() else None
        side = first if first in ("OVER", "UNDER") else None

    line = _num(row.get("ou_model_line"))
    if line is None:
        line = _num(row.get("current_ou"))
    odds = _odds(row.get("ou_selected_odds"))
    if odds is None and side:
        odds = _odds(row.get(
            "ou_over_odds" if side == "OVER" else "ou_under_odds"))
    if odds is None and side:
        odds = _odds(row.get(
            "current_over_odds" if side == "OVER"
            else "current_under_odds"))
    other_odds = None
    if side:
        other_odds = _odds(row.get(
            "ou_under_odds" if side == "OVER" else "ou_over_odds"))
        if other_odds is None:
            other_odds = _odds(row.get(
                "current_under_odds" if side == "OVER"
                else "current_over_odds"))

    w = _num(row.get("ou_segment_w"))
    p = _num(row.get("ou_segment_p"))
    l = _num(row.get("ou_segment_l"))
    seg_n = None if None in (w, p, l) else w + p + l
    p_segment = _prob(row.get("ou_conf_segment"))
    p_model = _prob(row.get("cc_ou_p_model_raw"))
    p_model_source = "cc_ou_p_model_raw" if p_model is not None else None
    if p_model is None:
        p_model = _prob(row.get("ou_segment_model_prob"))
        p_model_source = (
            "ou_segment_model_prob" if p_model is not None else None)
    if p_model is None:
        p_model = _prob(row.get("ou_prob_selected"))
        p_model_source = "ou_prob_selected" if p_model is not None else None
    p_market = _prob(row.get("cc_ou_p_market_devig"))
    p_market_source = (
        "cc_ou_p_market_devig" if p_market is not None else None)
    if p_market is None:
        p_market = _binary_devig(odds, other_odds)
        p_market_source = (
            "binary_devig_approx" if p_market is not None else None)

    recommendation = (_text(row.get("recommendation")) or "").upper()
    stake = _num(row.get("stake")) or 0.0
    active = stake > 0 and recommendation != "NO BET"
    return {
        "market": "ou",
        "side": side,
        "line": line,
        "display_line": line,
        "segment_key": _text(row.get("ou_segment_key")),
        "segment_w": w,
        "segment_p": p,
        "segment_l": l,
        "seg_n": seg_n,
        "segment_rate": _prob(row.get("ou_segment_rate")),
        "p_segment": p_segment,
        "p_model": p_model,
        "p_model_source": p_model_source,
        "p_market": p_market,
        "p_market_source": p_market_source,
        "odds": odds,
        "other_odds": other_odds,
        "active": active,
        "status": "active" if active else "no_bet",
        "production_stake": stake,
    }


def _is_exact_entry(entry):
    return bool(
        entry.get("side") is not None
        and entry.get("line") is not None
        and entry.get("odds") is not None
        and entry.get("seg_n") is not None
        and entry.get("segment_key")
        and entry.get("p_segment") is not None)


def _identity(row):
    uid = _text(row.get("match_uid"))
    if uid:
        return ("uid", uid)
    home = _text(row.get("home_team"))
    away = _text(row.get("away_team"))
    kickoff = _text(row.get("kickoff_time"))
    if home and away:
        return ("match", home.lower(), away.lower(), kickoff or "")
    return (
        "snapshot", _text(row.get("segment_snapshot_at")) or "",
        _text(row.get("ah_segment_key")) or "",
        _text(row.get("ou_segment_key")) or "")


def _iter_rows(df):
    if df is None or getattr(df, "empty", True):
        return
    columns = getattr(df, "columns", [])
    if "segment_snapshot_source" not in columns:
        return
    for _, row in df.iterrows():
        yield row


def _collect_records(history_df, pending_df, dataset_df):
    """Dedupe match; FT/closing hanya dari history/dataset settle."""
    records = {}
    excluded = {
        "non_save_source": 0,
        "after_kickoff": 0,
        "missing_time": 0,
        "incomplete_snapshot_rows": 0,
    }
    sources = (
        (history_df, "settled", 2),
        (dataset_df, "settled", 2),
        (pending_df, "pending", 1),
    )
    for df, source_kind, source_rank in sources:
        for row in _iter_rows(df):
            source = _text(row.get("segment_snapshot_source"))
            if source != "save":
                # Hanya hitung baris yang memang punya snapshot/source;
                # baris lama kosong bukan snapshot forward.
                if source is not None or _text(
                        row.get("segment_snapshot_at")) is not None:
                    excluded["non_save_source"] += 1
                continue
            snapshot_at = _parse_time(
                row.get("segment_snapshot_at"), timezone.utc)
            kickoff = _parse_time(row.get("kickoff_time"))
            if snapshot_at is None or kickoff is None:
                excluded["missing_time"] += 1
                continue
            if snapshot_at >= kickoff:
                excluded["after_kickoff"] += 1
                continue

            entries = {
                "ah": _ah_entry(row),
                "ou": _ou_entry(row),
            }
            if not any(_is_exact_entry(entry) for entry in entries.values()):
                excluded["incomplete_snapshot_rows"] += 1
                continue

            identity = _identity(row)
            home = _text(row.get("home_team"))
            away = _text(row.get("away_team"))
            candidate = {
                "identity": identity,
                "match": (
                    f"{home} vs {away}" if home and away else
                    (_text(row.get("match_uid")) or "Match tanpa nama")),
                "home_team": home,
                "away_team": away,
                "league_name": _text(row.get("league_name")),
                "kickoff_time": _text(row.get("kickoff_time")),
                "kickoff_utc": kickoff.isoformat(),
                "snapshot_at": snapshot_at.isoformat(),
                "snapshot_source": source,
                "snapshot_version": _num(
                    row.get("segment_snapshot_version")),
                "entries": entries,
                "source_rank": source_rank,
                "pending_source": source_kind == "pending",
                "home_goals": None,
                "away_goals": None,
                "close_ah_line_internal": None,
                "close_ah_home_odds": None,
                "close_ah_away_odds": None,
                "close_ou_line": None,
                "close_over_odds": None,
                "close_under_odds": None,
            }
            record = records.get(identity)
            if record is None:
                records[identity] = candidate
                record = candidate
            elif source_rank > record["source_rank"]:
                # Pertahankan FT/closing yang sudah terkumpul dari
                # sumber lain, tetapi snapshot exact dari sumber settle
                # lebih otoritatif daripada salinan Pending.
                preserved = {
                    key: record.get(key) for key in (
                        "home_goals", "away_goals",
                        "close_ah_line_internal", "close_ah_home_odds",
                        "close_ah_away_odds", "close_ou_line",
                        "close_over_odds", "close_under_odds")
                }
                candidate["pending_source"] = (
                    candidate["pending_source"] or record["pending_source"])
                candidate.update({
                    key: value for key, value in preserved.items()
                    if value is not None})
                records[identity] = candidate
                record = candidate
            else:
                record["pending_source"] = (
                    record["pending_source"] or source_kind == "pending")

            if source_kind == "settled":
                home_goals = _num(row.get("home_goals"))
                away_goals = _num(row.get("away_goals"))
                if (home_goals is not None and away_goals is not None
                        and record["home_goals"] is None):
                    record["home_goals"] = int(home_goals)
                    record["away_goals"] = int(away_goals)
                for field in (
                        "close_ah_line_internal", "close_ah_home_odds",
                        "close_ah_away_odds", "close_ou_line",
                        "close_over_odds", "close_under_odds"):
                    if record[field] is None:
                        record[field] = _num(row.get(field))
    return list(records.values()), excluded


def _clv(record, entry):
    if entry["market"] == "ah":
        close_line = _num(record.get("close_ah_line_internal"))
        close_odds = _odds(record.get(
            "close_ah_home_odds" if entry["side"] == "HOME"
            else "close_ah_away_odds"))
    else:
        close_line = _num(record.get("close_ou_line"))
        close_odds = _odds(record.get(
            "close_over_odds" if entry["side"] == "OVER"
            else "close_under_odds"))
    if (close_line is None or entry.get("line") is None
            or abs(close_line - entry["line"]) > 1e-9
            or close_odds is None or entry.get("odds") is None):
        return None
    return entry["odds"] / close_odds - 1.0


def _sort_key(entry):
    kickoff = _parse_time(entry.get("kickoff_utc"), timezone.utc)
    return (
        kickoff.timestamp() if kickoff else float("inf"),
        entry.get("snapshot_at") or "",
        entry.get("match") or "",
        entry.get("market") or "",
    )


def _probability_metrics(entries, field):
    pairs = [
        (entry[field], entry["outcome_fraction"])
        for entry in entries if entry.get(field) is not None]
    if not pairs:
        return {
            "n": 0, "brier": None, "log_loss": None, "ece": None,
            "mean_probability": None, "accuracy": None, "bins": [],
        }
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    log_loss = -sum(
        y * math.log(min(max(p, 1e-9), 1 - 1e-9))
        + (1 - y) * math.log(min(max(1 - p, 1e-9), 1 - 1e-9))
        for p, y in pairs) / len(pairs)
    bins = []
    ece = 0.0
    for low, high, label in _BINS:
        selected = [
            (p, y) for p, y in pairs
            if low <= p < high or (label == "90%+" and p == 1.0)]
        if not selected:
            bins.append({
                "label": label, "n": 0,
                "mean_probability": None, "accuracy": None,
            })
            continue
        mean_p = sum(p for p, _ in selected) / len(selected)
        accuracy = sum(y for _, y in selected) / len(selected)
        ece += len(selected) / len(pairs) * abs(mean_p - accuracy)
        bins.append({
            "label": label, "n": len(selected),
            "mean_probability": float(mean_p),
            "accuracy": float(accuracy),
        })
    return {
        "n": len(pairs),
        "brier": float(brier),
        "log_loss": float(log_loss),
        "ece": float(ece),
        "mean_probability": float(sum(p for p, _ in pairs) / len(pairs)),
        "accuracy": float(sum(y for _, y in pairs) / len(pairs)),
        "bins": bins,
    }


def _group_stats(pending_entries, settled_entries):
    pending = sorted(pending_entries, key=_sort_key)
    settled = sorted(settled_entries, key=_sort_key)
    n = len(settled)
    profit = sum(entry["profit"] for entry in settled)
    counts = {label: 0 for label in _LABELS}
    for entry in settled:
        counts[entry["result"]] += 1
    outcome_sum = sum(entry["outcome_fraction"] for entry in settled)
    clvs = [entry["clv"] for entry in settled if entry.get("clv") is not None]
    variants = {
        variant: _probability_metrics(settled, f"p_{variant}")
        for variant in VARIANTS
    }
    return {
        "pending_n": len(pending),
        "settled_n": n,
        "total_n": len(pending) + n,
        "full_win": counts["FULL WIN"],
        "half_win": counts["HALF WIN"],
        "push": counts["PUSH"],
        "half_lose": counts["HALF LOSE"],
        "full_lose": counts["FULL LOSE"],
        "w": counts["FULL WIN"] + 0.5 * counts["HALF WIN"],
        "p": (counts["PUSH"] + 0.5 * counts["HALF WIN"]
              + 0.5 * counts["HALF LOSE"]),
        "l": counts["FULL LOSE"] + 0.5 * counts["HALF LOSE"],
        "outcome_fractional_sum": float(outcome_sum),
        "outcome_fractional_rate": float(outcome_sum / n) if n else None,
        "stake_per_bet": CONF_SEGMENT_FORWARD_STAKE,
        "modal": CONF_SEGMENT_FORWARD_STAKE * n,
        "profit": float(profit),
        "roi": (
            float(profit / (CONF_SEGMENT_FORWARD_STAKE * n))
            if n else None),
        "clv_n": len(clvs),
        "clv_mean": float(sum(clvs) / len(clvs)) if clvs else None,
        "clv_positive": (
            float(sum(1 for value in clvs if value > 0) / len(clvs))
            if clvs else None),
        "variants": variants,
        # Alias datar memudahkan tabel Learning/test.
        "brier_segment": variants["segment"]["brier"],
        "log_loss_segment": variants["segment"]["log_loss"],
        "ece_segment": variants["segment"]["ece"],
        "brier_model": variants["model"]["brier"],
        "log_loss_model": variants["model"]["log_loss"],
        "ece_model": variants["model"]["ece"],
        "brier_market": variants["market"]["brier"],
        "log_loss_market": variants["market"]["log_loss"],
        "ece_market": variants["market"]["ece"],
        "pending_matches": pending,
        "settled_matches": settled,
    }


def _chronological_blocks(settled_entries, block_size=50):
    settled = sorted(settled_entries, key=_sort_key)
    blocks = []
    for start in range(0, len(settled), block_size):
        chunk = settled[start:start + block_size]
        stats = _group_stats([], chunk)
        blocks.append({
            "block": len(blocks) + 1,
            "start_index": start + 1,
            "end_index": start + len(chunk),
            "n": len(chunk),
            "kickoff_start": chunk[0].get("kickoff_time"),
            "kickoff_end": chunk[-1].get("kickoff_time"),
            "outcome_fractional_rate": stats["outcome_fractional_rate"],
            "profit": stats["profit"],
            "roi": stats["roi"],
            "brier_segment": stats["brier_segment"],
            "brier_model": stats["brier_model"],
            "brier_market": stats["brier_market"],
            "log_loss_segment": stats["log_loss_segment"],
            "log_loss_model": stats["log_loss_model"],
            "log_loss_market": stats["log_loss_market"],
            "ece_segment": stats["ece_segment"],
            "clv_n": stats["clv_n"],
            "clv_mean": stats["clv_mean"],
        })
    return blocks


def evaluate_conf_segment_forward(history_df, pending_df=None,
                                  dataset_df=None) -> dict:
    """Evaluator forward conf segmen exact source='save' pre-kickoff.

    Snapshot Pending hanya dihitung menunggu. Outcome, Brier/log-loss,
    ECE, ROI flat, CLV same-line, dan blok kronologis hanya dari match
    settle di history/dataset_with_goal. Match sama di beberapa sumber
    dihitung sekali per pasar.
    """
    records, excluded = _collect_records(history_df, pending_df, dataset_df)
    pending_by_market = {market: [] for market in MARKETS}
    settled_by_market = {market: [] for market in MARKETS}
    incomplete_market_n = {market: 0 for market in MARKETS}
    unsettled_history_n = 0

    for record in records:
        has_ft = (
            record["home_goals"] is not None
            and record["away_goals"] is not None)
        if not has_ft and not record["pending_source"]:
            unsettled_history_n += 1
        for market in MARKETS:
            base = record["entries"][market]
            if not _is_exact_entry(base):
                incomplete_market_n[market] += 1
                continue
            entry = dict(base)
            entry.update({
                "match": record["match"],
                "home_team": record["home_team"],
                "away_team": record["away_team"],
                "league_name": record["league_name"],
                "kickoff_time": record["kickoff_time"],
                "kickoff_utc": record["kickoff_utc"],
                "snapshot_at": record["snapshot_at"],
                "snapshot_source": record["snapshot_source"],
                "snapshot_version": record["snapshot_version"],
                "seg_bucket": segment_bucket(entry["seg_n"]),
            })
            if has_ft:
                profit, label, outcome = settle_conf_segment(
                    market, entry["side"], entry["line"], entry["odds"],
                    record["home_goals"], record["away_goals"])
                if label is None:
                    incomplete_market_n[market] += 1
                    continue
                entry.update({
                    "home_goals": record["home_goals"],
                    "away_goals": record["away_goals"],
                    "result": label,
                    "profit": profit,
                    "outcome_fraction": outcome,
                    "clv": _clv(record, entry),
                })
                settled_by_market[market].append(entry)
            elif record["pending_source"]:
                entry.update({
                    "result": None, "profit": None,
                    "outcome_fraction": None, "clv": None,
                })
                pending_by_market[market].append(entry)

    result = {
        "version": CONF_SEGMENT_FORWARD_VERSION,
        "stake_per_bet": CONF_SEGMENT_FORWARD_STAKE,
        "total_snapshot_match_n": len(records),
        "excluded": excluded,
        "incomplete_market_n": incomplete_market_n,
        "unsettled_history_n": unsettled_history_n,
        "markets": {},
    }
    total_pending = 0
    total_settled = 0
    for market in MARKETS:
        pending = pending_by_market[market]
        settled = settled_by_market[market]
        total_pending += len(pending)
        total_settled += len(settled)
        market_result = {
            "pending_n": len(pending),
            "settled_n": len(settled),
            "total_n": len(pending) + len(settled),
            "statuses": {},
            "chronological_blocks": {},
        }
        for status in (*STATUSES, "all"):
            status_pending = [
                entry for entry in pending
                if status == "all" or entry["status"] == status]
            status_settled = [
                entry for entry in settled
                if status == "all" or entry["status"] == status]
            buckets = {}
            for bucket in (*SEGMENT_BUCKETS, "all"):
                bucket_pending = [
                    entry for entry in status_pending
                    if bucket == "all" or entry["seg_bucket"] == bucket]
                bucket_settled = [
                    entry for entry in status_settled
                    if bucket == "all" or entry["seg_bucket"] == bucket]
                buckets[bucket] = _group_stats(
                    bucket_pending, bucket_settled)
            market_result["statuses"][status] = buckets
            market_result["chronological_blocks"][status] = (
                _chronological_blocks(status_settled))
        result["markets"][market] = market_result
        # Alias langsung result['ah']/result['ou'] untuk pemanggil UI.
        result[market] = market_result
    result["pending_n"] = total_pending
    result["settled_n"] = total_settled
    result["total_n"] = total_pending + total_settled
    return result
