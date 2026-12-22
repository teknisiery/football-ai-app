"""Ringkasan informasi seragam semua tab pasar (22 Des 2026).

Permintaan Ery: tampilkan total match settlement, akumulasi per
bulan, dan minggu ini, termasuk total match + W/P/L, seragam di
tab Settlement, 1X2, OU, AH, BTTS, OU HT; warna hasil
dipertahankan; "Rp0" tidak ditonjolkan (label Paper kecil saja).

Modul tampilan saja: tidak mengubah keputusan, threshold, stake,
atau data tersimpan. Agregat dihitung satu pass dari history
settle; periode kickoff WIB. Dua lapis utama: Akumulasi Total
Keseluruhan dan 7 Hari Terakhir, ditambah bulan berjalan dan
minggu Senin-Minggu. W/P/L fraksional: HALF WIN W0,5+P0,5,
HALF LOSE P0,5+L0,5.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

try:
    from services.outcome_colors import OUTCOME_COLORS, NEUTRAL_BG
except Exception:  # partial redeploy: warna cadangan identik
    OUTCOME_COLORS = {
        "FULL WIN": "#16a34a", "HALF WIN": "#65a30d",
        "PUSH": "#eab308", "HALF LOSE": "#f97316",
        "FULL LOSE": "#ef4444",
    }
    NEUTRAL_BG = "#334155"

FLAT_STAKE = 100000.0
WIB = timezone(timedelta(hours=7))
CATEGORIES = ("FULL WIN", "HALF WIN", "PUSH", "HALF LOSE", "FULL LOSE")
MARKETS = (
    ("settlement", "Settlement OU+AH · Paper"),
    ("x12", "1X2 · Taruhan tercatat"),
    ("ou", "OU · Paper"),
    ("ah", "AH · Paper"),
    ("btts_rec", "BTTS · Rekomendasi lama"),
    ("btts_shadow", "BTTS · Shadow sharp"),
    ("ou_ht", "OU HT · Hipotetis Over garis"),
    ("ou_ht05", "OU HT 0,5 · Hipotetis Over"),
)
MONTH_ID = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei",
            6: "Jun", 7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt",
            11: "Nov", 12: "Des"}


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _flag(row, key):
    value = row.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value == value and value != 0)
    return str(value or "").strip().lower() in ("true", "1", "1.0", "yes", "ya")


def _text(row, key):
    value = row.get(key)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def kickoff_wib_date(row):
    """Tanggal kickoff WIB; naive dianggap WIB, aware dikonversi."""
    raw = row.get("kickoff_time")
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        raw = row.get("htbtts_kickoff_utc")
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(WIB).date()
    if isinstance(raw, datetime):
        dt = raw
    else:
        try:
            dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(WIB)
    return dt.date()


def _split_line(line):
    frac = round((abs(line) % 1) * 4) / 4
    if frac in (0.25, 0.75):
        return [line - 0.25, line + 0.25]
    return [line]


def _fraction(margin_parts):
    scores = [1.0 if m > 0 else 0.5 if m == 0 else 0.0
              for m in margin_parts]
    return sum(scores) / len(scores)


def _category(frac):
    return {1.0: "FULL WIN", 0.75: "HALF WIN", 0.5: "PUSH",
            0.25: "HALF LOSE", 0.0: "FULL LOSE"}.get(round(frac, 2))


def _profit(frac, odds):
    if frac is None or not odds or odds <= 1:
        return None
    mult = {1.0: odds, 0.75: (odds + 1) / 2, 0.5: 1.0,
            0.25: 0.5, 0.0: 0.0}.get(round(frac, 2))
    return None if mult is None else FLAT_STAKE * (mult - 1.0)


def _bet_ou(row, baseline_uids):
    if str(row.get("match_uid") or "") in baseline_uids:
        return None
    if not _flag(row, "ou_paper_mode"):
        return None
    rec = _text(row, "recommendation").upper()
    side = {"TARUHAN OVER": "OVER", "OVER": "OVER",
            "TARUHAN UNDER": "UNDER", "UNDER": "UNDER"}.get(rec)
    home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
    line = _num(row.get("ou_model_line"))
    if line is None:
        line = _num(row.get("current_ou"))
    odds = _num(row.get("ou_selected_odds"))
    if odds is None and side:
        odds = _num(row.get("current_over_odds" if side == "OVER"
                            else "current_under_odds"))
    if side is None or None in (home, away, line):
        return None
    total = home + away
    frac = _fraction([(total - p) if side == "OVER" else (p - total)
                      for p in _split_line(line)])
    profit = _profit(frac, odds)
    return None if profit is None else (_category(frac), profit)


def _bet_ah(row, baseline_uids):
    if str(row.get("match_uid") or "") in baseline_uids:
        return None
    if not _flag(row, "ah_paper_mode"):
        return None
    side = _text(row, "prediction_ah").upper()
    if side not in ("HOME", "AWAY"):
        active = ((_num(row.get("ah_paper_stake_hypothetical")) or 0) > 0
                  or (_num(row.get("ah_stake_would_be")) or 0) > 0)
        side = _text(row, "ah_model_side").upper() if active else ""
    home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
    line = _num(row.get("ah_line"))
    odds = _num(row.get("ah_selected_odds"))
    if odds is None and side in ("HOME", "AWAY"):
        odds = _num(row.get("ah_home_odds" if side == "HOME"
                            else "ah_away_odds"))
    if side not in ("HOME", "AWAY") or None in (home, away, line):
        return None
    diff = home - away
    frac = _fraction([(diff - p) if side == "HOME" else (p - diff)
                      for p in _split_line(line)])
    profit = _profit(frac, odds)
    return None if profit is None else (_category(frac), profit)


def _bet_x12(row, _baseline_uids):
    side = _text(row, "prediction_1x2").upper()
    stake = _num(row.get("stake_1x2")) or 0
    home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
    if side not in ("HOME", "DRAW", "AWAY") or stake <= 0 \
            or None in (home, away):
        return None
    actual = "HOME" if home > away else "DRAW" if home == away else "AWAY"
    odds = _num(row.get(f"market_odds_1x2_{side.lower()}"))
    frac = 1.0 if side == actual else 0.0
    profit = _profit(frac, odds)
    return None if profit is None else (_category(frac), profit)


def _btts_actual(row):
    home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
    if None in (home, away):
        return None
    return home > 0 and away > 0


def _bet_btts_rec(row, _baseline_uids):
    side = _text(row, "recommendation_btts").upper()
    stake = _num(row.get("stake_btts")) or 0
    actual = _btts_actual(row)
    if side not in ("YES", "NO") or stake <= 0 or actual is None:
        return None
    odds = _num(row.get("market_odds_btts_yes" if side == "YES"
                        else "market_odds_btts_no"))
    frac = 1.0 if actual == (side == "YES") else 0.0
    profit = _profit(frac, odds)
    return None if profit is None else (_category(frac), profit)


def _bet_btts_shadow(row, _baseline_uids):
    if _text(row, "htbtts_status").lower() == "after_kickoff":
        return None
    side = _text(row, "htbtts_btts_side").upper()
    actual = _btts_actual(row)
    if side not in ("YES", "NO") or actual is None:
        return None
    odds = _num(row.get("htbtts_btts_yes_price" if side == "YES"
                        else "htbtts_btts_no_price"))
    frac = 1.0 if actual == (side == "YES") else 0.0
    profit = _profit(frac, odds)
    return None if profit is None else (_category(frac), profit)


def _ht_total(row):
    home = _num(row.get("home_ht_goals"))
    away = _num(row.get("away_ht_goals"))
    return None if None in (home, away) else home + away


def _bet_ou_ht(row, _baseline_uids):
    if _text(row, "htbtts_status").lower() != "complete":
        return None
    total, line = _ht_total(row), _num(row.get("htbtts_ou_ht_line"))
    odds = _num(row.get("htbtts_ou_ht_over_price"))
    if None in (total, line):
        return None
    frac = _fraction([total - p for p in _split_line(line)])
    profit = _profit(frac, odds)
    return None if profit is None else (_category(frac), profit)


def _bet_ou_ht05(row, _baseline_uids):
    if _text(row, "htbtts_status").lower() == "after_kickoff":
        return None
    total = _ht_total(row)
    odds = _num(row.get("htbtts_ou_ht05_over_price"))
    if total is None or odds is None:
        return None
    frac = 1.0 if total >= 1 else 0.0
    profit = _profit(frac, odds)
    return None if profit is None else (_category(frac), profit)


_BET_FUNCS = {
    "ou": _bet_ou, "ah": _bet_ah, "x12": _bet_x12,
    "btts_rec": _bet_btts_rec, "btts_shadow": _bet_btts_shadow,
    "ou_ht": _bet_ou_ht, "ou_ht05": _bet_ou_ht05,
}


def _empty():
    return {"match": 0, "taruhan": 0, "W": 0, "P": 0, "L": 0,
            "FULL WIN": 0, "HALF WIN": 0, "PUSH": 0,
            "HALF LOSE": 0, "FULL LOSE": 0,
            "profit": 0.0, "incomplete": 0}


def week_bounds(today):
    monday = today - timedelta(days=today.weekday())
    return monday, monday + timedelta(days=6)


def aggregate_info_summary(records, baseline_uids=(), today=None):
    """Agregat semua pasar x periode dari baris history settle."""
    today = today or datetime.now(WIB).date()
    monday, sunday = week_bounds(today)
    start7 = today - timedelta(days=6)
    baseline_uids = {str(u) for u in baseline_uids}
    settled = []
    months = set()
    for row in records or []:
        if not hasattr(row, "get"):
            continue
        if _num(row.get("home_goals")) is None \
                or _num(row.get("away_goals")) is None:
            continue
        ko = kickoff_wib_date(row)
        settled.append((row, ko))
        if ko:
            months.add((ko.year, ko.month))
    periods = [
        ("total", "Akumulasi Total Keseluruhan", lambda ko: True),
        ("tujuh_hari",
         f"7 Hari Terakhir {start7.day} {MONTH_ID[start7.month]}–"
         f"{today.day} {MONTH_ID[today.month]} {today.year}",
         lambda ko: bool(ko) and start7 <= ko <= today),
    ]
    for year, month in sorted(months):
        periods.append((
            f"{year}-{month:02d}", f"{MONTH_ID[month]} {year}",
            lambda ko, y=year, m=month: bool(ko) and (ko.year, ko.month) == (y, m)))
    periods.append((
        "minggu_ini",
        f"Minggu ini {monday.day} {MONTH_ID[monday.month]}–"
        f"{sunday.day} {MONTH_ID[sunday.month]} {sunday.year}",
        lambda ko: bool(ko) and monday <= ko <= sunday))

    result = {"today": today.isoformat(),
              "week": (monday.isoformat(), sunday.isoformat()),
              "seven_days": (start7.isoformat(), today.isoformat()),
              "periods": [(k, label) for k, label, _ in periods],
              "markets": {}}
    for market, _label in MARKETS:
        result["markets"][market] = {k: _empty() for k, _, _ in periods}
    for row, ko in settled:
        bets = {}
        for market, func in _BET_FUNCS.items():
            try:
                bets[market] = func(row, baseline_uids)
            except Exception:
                bets[market] = None
        incomplete = _text(row, "htbtts_status").lower() in (
            "incomplete", "partial", "after_kickoff")
        for key, _label, in_period in periods:
            if not in_period(ko):
                continue
            for market, _mlabel in MARKETS:
                agg = result["markets"][market][key]
                agg["match"] += 1
                if incomplete and market in ("btts_shadow", "ou_ht",
                                             "ou_ht05"):
                    agg["incomplete"] += 1
                market_bets = []
                if market == "settlement":
                    market_bets = [bets["ou"], bets["ah"]]
                elif bets.get(market):
                    market_bets = [bets[market]]
                for bet in market_bets:
                    if not bet:
                        continue
                    category, profit = bet
                    agg["taruhan"] += 1
                    agg[category] += 1
                    agg["profit"] += profit
    for market in result["markets"].values():
        for agg in market.values():
            agg["W"] = agg["FULL WIN"] + 0.5 * agg["HALF WIN"]
            agg["P"] = (agg["PUSH"] + 0.5 * agg["HALF WIN"]
                        + 0.5 * agg["HALF LOSE"])
            agg["L"] = agg["FULL LOSE"] + 0.5 * agg["HALF LOSE"]
            agg["roi"] = (agg["profit"] / (FLAT_STAKE * agg["taruhan"])
                          if agg["taruhan"] else None)
    return result


def fmt_int(value):
    return f"{int(value):,}".replace(",", ".")


def fmt_rp(value):
    sign = "−" if value < 0 else "+" if value > 0 else ""
    return f"{sign}Rp{fmt_int(abs(round(value)))}"


def fmt_roi(roi):
    return "—" if roi is None else f"{roi * 100:+.2f}%".replace(".", ",")


def fmt_frac(value):
    text = f"{float(value):.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return text.replace(".", ",")


def _chip(label, count, color):
    return (f"<span style='background:{color};color:white;"
            f"padding:2px 8px;border-radius:10px;font-weight:700'>"
            f"{label} {fmt_frac(count)}</span>")


def render_info_summary(st, summary, market, title=None):
    """Satu komponen kartu seragam untuk semua tab informasi."""
    labels = dict(MARKETS)
    title = title or labels.get(market, market)
    data = summary["markets"][market]
    total = data["total"]
    today = date.fromisoformat(summary["today"])
    current_key = f"{today.year}-{today.month:02d}"
    chips = " ".join([
        _chip("W", total["W"], OUTCOME_COLORS["FULL WIN"]),
        _chip("P", total["P"], OUTCOME_COLORS["PUSH"]),
        _chip("L", total["L"], OUTCOME_COLORS["FULL LOSE"]),
    ])
    st.markdown(
        f"#### {title} &nbsp; {chips}", unsafe_allow_html=True)
    cols = st.columns(4)
    st.caption("Akumulasi Total Keseluruhan")
    cols[0].metric("Match settlement (total)", fmt_int(total["match"]))
    cols[1].metric("Taruhan Paper (total)", fmt_int(total["taruhan"]))
    cols[2].metric("Profit flat (total)", fmt_rp(total["profit"])
                   if total["taruhan"] else "—")
    cols[3].metric("ROI (total)", fmt_roi(total["roi"]))

    def row_html(key, label):
        agg = data[key]
        grey = "color:#94a3b8;" if not agg["taruhan"] else ""
        cells = [label, fmt_int(agg["match"]), fmt_int(agg["taruhan"])]
        for cat, short in (("W", "W"), ("P", "P"), ("L", "L")):
            color = {"W": OUTCOME_COLORS["FULL WIN"],
                     "P": OUTCOME_COLORS["PUSH"],
                     "L": OUTCOME_COLORS["FULL LOSE"]}[cat]
            cells.append(
                f"<span style='background:{color};color:white;"
                f"padding:1px 7px;border-radius:8px;font-weight:700'>"
                f"{fmt_frac(agg[cat])}</span>" if agg[cat]
                else fmt_frac(agg[cat]))
        profit_color = (OUTCOME_COLORS["FULL WIN"] if agg["profit"] > 0
                        else OUTCOME_COLORS["FULL LOSE"]
                        if agg["profit"] < 0 else OUTCOME_COLORS["PUSH"])
        cells.append(
            f"<span style='color:{profit_color};font-weight:700'>"
            f"{fmt_rp(agg['profit'])}</span>" if agg["taruhan"] else "—")
        cells.append(fmt_roi(agg["roi"]))
        return ("<tr style='" + grey + "'>" + "".join(
            f"<td style='padding:4px 8px'>{c}</td>" for c in cells)
            + "</tr>")

    period_labels = dict(summary["periods"])
    visible = [("total", period_labels["total"]),
               ("tujuh_hari", period_labels["tujuh_hari"])]
    if current_key in data:
        visible.append((current_key,
                        f"{MONTH_ID[today.month]} {today.year}"))
    visible.append(("minggu_ini", period_labels["minggu_ini"]))
    header = ("<tr>" + "".join(
        f"<th style='padding:4px 8px;text-align:left'>{h}</th>"
        for h in ("Periode", "Match", "Taruhan", "W", "P", "L",
                  "Profit flat", "ROI")) + "</tr>")
    st.markdown(
        "<table style='border-collapse:collapse'>" + header
        + "".join(row_html(k, label) for k, label in visible)
        + "</table>", unsafe_allow_html=True)
    month_rows = [(k, label) for k, label in summary["periods"]
                  if k not in ("total", "tujuh_hari", "minggu_ini")]
    if month_rows:
        with st.expander("Per bulan"):
            st.markdown(
                "<table style='border-collapse:collapse'>" + header
                + "".join(row_html(k, label) for k, label in month_rows)
                + "</table>", unsafe_allow_html=True)
    rincian = " · ".join(
        f"<span style='color:{OUTCOME_COLORS[cat]};font-weight:700'>"
        f"{cat} {fmt_int(total[cat])}</span>" for cat in CATEGORIES)
    st.markdown(rincian, unsafe_allow_html=True)
    extra = (f" · incomplete {fmt_int(total['incomplete'])}"
             if total["incomplete"] else "")
    st.caption(
        "Dua lapis utama: Akumulasi Total Keseluruhan dan "
        "7 Hari Terakhir; periode kickoff WIB. Paper flat "
        "Rp100.000 hipotetis · stake nyata Rp0" + extra)


def daily_bets(records, market, baseline_uids=()):
    """(kategori, profit_flat) taruhan satu pasar dari baris history.

    Dipakai label riwayat harian; definisi taruhan sama persis
    kartu informasi seragam (_BET_FUNCS), flat Paper Rp100.000.
    """
    func = _BET_FUNCS.get(market)
    if func is None:
        return [], 0.0
    baseline = {str(u) for u in baseline_uids}
    categories, profit = [], 0.0
    for row in records or []:
        if not hasattr(row, "get"):
            continue
        try:
            bet = func(row, baseline)
        except Exception:
            bet = None
        if bet:
            categories.append(bet[0])
            profit += bet[1]
    return categories, profit
