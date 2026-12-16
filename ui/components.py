# ui/components.py
"""Komponen UI yang dapat digunakan kembali untuk Football AI V2."""
import streamlit as st
from services.ah_decision import display_ah_line
from utils import safe_html, round_stake
try:
    from services.confidence_rd import confidence_display_range, confidence_display_text
except Exception:
    confidence_display_range = lambda value: None
    confidence_display_text = lambda row, market: None


def _render_horizontal_metric_row(cards, allow_html=False):
    """Render baris metrik horizontal di dalam prediction card."""
    divs = []
    for icon, label, value, bg in cards:
        val = value if allow_html else safe_html(str(value))
        divs.append(
            f'<div class="brain-card" style="background:{bg};">'
            f'<div class="icon">{icon}</div>'
            f'<div class="label">{safe_html(label)}</div>'
            f'<div class="badge-value">{val}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="brain-row">{"".join(divs)}</div>', unsafe_allow_html=True)


def cs_top_title(count):
    """Judul kartu CS dinamis sesuai jumlah skor yang ditampilkan."""
    return f"{int(count)} Top kemungkinan skor (info — tanpa taruhan)"


def _num(value, default=0.0):
    try:
        out = float(value)
    except Exception:
        return default
    return out if out == out else default


def render_prediction_card(summary: dict):
    """Tampilkan kartu prediksi lengkap untuk satu pertandingan."""
    if not isinstance(summary, dict) or not summary:
        return

    home = safe_html(summary.get('home', ''))
    away = safe_html(summary.get('away', ''))
    league = safe_html(summary.get('league', ''))
    ou_pred = safe_html(summary.get('ou_pred', ''))
    ou_line = summary.get('ou_line', '')
    rec = safe_html(summary.get('recommendation', ''))
    rec_color = summary.get('rec_color', 'd')
    over_odds = _num(summary.get('over_odds', 0))
    under_odds = _num(summary.get('under_odds', 0))

    # Header pertandingan
    st.markdown(
        f"""<div class="prediction-card"><div style="text-align:center;">
        <h3>⚽ {home} vs {away}</h3>
        <p style="color:#a0a0b0; margin:0;">{league}</p>
        <p style="font-size:1.2rem; font-weight:700; margin:4px 0 8px 0;">
            <span class="badge badge-{rec_color}">{ou_pred} {ou_line} — {rec}</span>
        </p>
    </div>""",
        unsafe_allow_html=True
    )

    # Fungsi bantu warna
    def eg_c(v):
        return "#16a34a" if v >= 2.8 else "#eab308" if v >= 2.0 else "#ef4444"

    def ev_c(v):
        return "#16a34a" if v > 0.02 else "#eab308" if v > 0 else "#ef4444"

    def conf_color(pct, rd_era=False):
        # Skala R&D realistis ~48-55%; legacy match lama skala lama.
        if rd_era:
            if pct >= 55: return "#16a34a"
            elif pct >= 52: return "#65a30d"
            elif pct >= 50: return "#eab308"
            else: return "#334155"
        if pct >= 80: return "#16a34a"
        elif pct >= 70: return "#65a30d"
        elif pct >= 60: return "#eab308"
        else: return "#334155"

    def btts_c(p):
        return "#16a34a" if p > 0.6 else "#eab308" if p > 0.4 else "#ef4444"

    def btts_card_color(rec):
        if rec == 'YES': return "#16a34a"
        elif rec == 'NO': return "#eab308"
        elif rec == 'NO BET': return "#ef4444"
        else: return btts_c(max(prob_btts, 1-prob_btts) if prob_btts is not None else 0.5)

    expected_goal = _num(summary.get('expected_goal', 0))
    # Confidence utama: R&D match baru, legacy match lama.
    _rd_era = str(summary.get('confidence_rd_version') or '') == 'confidence-rd-v1'
    confidence_ou = summary.get('confidence_ou')
    if confidence_ou is None:
        confidence_ou = summary.get('confidence_ou_rd')
    ev_over = _num(summary.get('ev_over', 0))
    ev_under = _num(summary.get('ev_under', 0))
    confidence_ou = _num(confidence_ou, None) if confidence_ou is not None else None

    # Baris pertama metrik
    _render_horizontal_metric_row([
        ("⚽", "Expected Goal", f"{expected_goal:.2f}", eg_c(expected_goal)),
        ("📈", "Confidence OU (R&D)" if _rd_era else "Confidence OU (legacy)",
         (confidence_display_text(summary, 'ou') or confidence_display_range(confidence_ou) or "-") if _rd_era else (f"{confidence_ou:.0%}" if confidence_ou is not None else "-"),
         conf_color((confidence_ou or 0) * 100, _rd_era)),
        ("💰", "EV Over", f"{ev_over:+.3f}<br>Odds: {over_odds:.2f}", ev_c(ev_over)),
        ("💰", "EV Under", f"{ev_under:+.3f}<br>Odds: {under_odds:.2f}", ev_c(ev_under)),
    ], allow_html=True)

    # Baris kedua: AH (pasar sisi pengganti 1X2), Stake AH, BTTS, Stake OU
    stake_val = summary.get('stake', 0)
    rec_ah = summary.get('prediction_ah')
    stake_ah = summary.get('stake_ah', 0)
    ah_line = summary.get('ah_line')
    if rec_ah and rec_ah != 'NO BET' and ah_line is not None:
        try:
            # Tampilkan line konvensi bandar (+ = tim menerima voor),
            # bukan line internal (positif = home memberi voor).
            ah_label = f"{rec_ah} {display_ah_line(float(ah_line), rec_ah):+.2f}"
        except (TypeError, ValueError):
            ah_label = str(rec_ah)
    else:
        ah_label = rec_ah if rec_ah else "N/A"
    rec_btts = summary.get('recommendation_btts')
    stake_btts = summary.get('stake_btts', 0)
    prob_btts = summary.get('prob_btts')

    if rec_btts:
        btts_value = f"{rec_btts}"
        if rec_btts != 'NO BET' and stake_btts > 0:
            btts_value += f"<br><small>Stake: Rp{stake_btts:,.0f}</small>"
        elif prob_btts is not None:
            # BTTS dijeda: tetap tampilkan persentase model Yes/No.
            btts_value += f"<br><small>Yes {float(prob_btts):.0%} / No {1 - float(prob_btts):.0%}</small>"
    else:
        btts_value = safe_html(str(summary.get('btts_pred', 'N/A')))
        if prob_btts is not None:
            btts_value += f"<br><small>Yes {float(prob_btts):.0%} / No {1 - float(prob_btts):.0%}</small>"

    cards_row2 = [
        ("🎯", "AH",
         ah_label,
         "#16a34a" if rec_ah and rec_ah != 'NO BET' else ("#ef4444" if rec_ah == 'NO BET' else "#334155")),
        ("💵", "Stake AH",
         f"Rp{stake_ah:,.0f}" if (rec_ah and rec_ah != 'NO BET') else "Rp0",
         "#16a34a" if stake_ah > 0 else "#6b7280"),
        ("🤝", "BTTS",
         btts_value,
         btts_card_color(rec_btts) if rec_btts else btts_c(
             max(prob_btts, 1-prob_btts) if prob_btts is not None else 0.5)),
        ("💲", "Stake",
         f"Rp{stake_val:,.0f}" if stake_val > 0 else "Rp0",
         "#16a34a" if stake_val > 0 else "#6b7280"),
    ]
    _render_horizontal_metric_row(cards_row2, allow_html=True)

    # Confidence utama AH/OU: match baru hanya R&D yang tampil;
    # match lama dilabeli legacy + shadow terkalibrasi apa adanya.
    cc = summary.get('confidence_calibration_shadow') or {}
    if isinstance(cc, dict) and 'error' not in cc:
        parts = []
        for market in ('ou', 'ah'):
            production = cc.get(f'cc_{market}_confidence_production')
            shadow = cc.get(f'cc_{market}_confidence_shadow')
            if _rd_era:
                rd = summary.get(f'confidence_{market}_rd')
                if rd is None:
                    rd = shadow
                if rd is None:
                    continue
                _row = dict(summary); _row[f'confidence_{market}_rd'] = rd
                _disp = confidence_display_text(_row, market) or confidence_display_range(rd)
                parts.append(f"{market.upper()} R&D {_disp}")
            else:
                if production is None and shadow is None:
                    continue
                production_txt = (
                    f"{float(production):.0%}" if production is not None else '-')
                shadow_txt = (
                    f"{float(shadow):.0%}" if shadow is not None else '-')
                parts.append(
                    f"{market.upper()} legacy {production_txt} · "
                    f"shadow terkalibrasi {shadow_txt}")
        if parts:
            st.caption(
                ("Confidence R&D (blend pasar 80% + model 20%, "
                 "rentang tampil cap 60%, zona NO BET 48–52% "
                 "shadow/display): " if _rd_era else "Confidence: ")
                + " | ".join(parts))

    # Baris ketiga: Correct Score top 3 (skor top-3 model).
    # Bila CS dijeda, skor teratas tetap tampil sebagai info
    # tanpa stake; judul dinamis mengikuti jumlah skor tampil.
    if summary.get('top3_scores'):
        top3 = summary['top3_scores']
        cs_recs = summary.get('cs_recommendations')
        cs_betting = summary.get('cs_betting_enabled', True)
        if cs_recs and not cs_betting:
            st.caption(cs_top_title(len(top3)))
        colors = ["#16a34a", "#2563eb", "#eab308"]
        cards_cs = []
        for i, (h, a, prob) in enumerate(top3):
            label = f"{h}-{a}"
            # prob bisa None pada kartu hasil rekonstruksi baris lama
            # (top3_scores_json tidak ada) — tampilkan strip, bukan error.
            value = f"{prob*100:.1f}%" if prob is not None else "—"
            odds_str = ""
            if cs_recs and i < len(cs_recs):
                rec = cs_recs[i]
                if rec[0] == h and rec[1] == a:
                    odds = rec[2]
                    if cs_betting:
                        stake_cs = round_stake(200000.0 / (odds - 1)) if odds > 1 else 0
                        odds_str = f"Odds: {odds:.2f} | Stake: Rp{stake_cs:,.0f}"
                    elif prob is not None:
                        odds_str = f"Odds: {odds:.2f} | EV: {prob * odds - 1:+.0%}"
                    else:
                        odds_str = f"Odds: {odds:.2f}"
            full_label = f"{label}  {odds_str}" if odds_str else label
            color = colors[i] if i < len(colors) else "#1e293b"
            cards_cs.append(("⚽", full_label, value, color))
        _render_horizontal_metric_row(cards_cs)

    # Movement 1X2
    movement = summary.get('movement')
    if movement:
        parts = []
        for outcome, label in [('home', 'Home'), ('draw', 'Draw'), ('away', 'Away')]:
            val = movement.get(outcome, 0)
            if val < -0.05:
                icon = "↓"; color = "#16a34a"
            elif val > 0.05:
                icon = "↑"; color = "#ef4444"
            else:
                icon = "→"; color = "#a0a0b0"
            parts.append(f"{label} {icon} {val:+.2f}")
        st.markdown(
            f"<p style='text-align:center; font-size:0.7rem; color:#a0a0b0;'>📊 Movement: {' | '.join(parts)}</p>",
            unsafe_allow_html=True
        )

    # Fair odds BTTS dengan indikator warna
    market_yes = summary.get('market_odds_btts_yes')
    market_no = summary.get('market_odds_btts_no')
    prob_btts_val = summary.get('prob_btts')
    if market_yes is not None and market_no is not None and prob_btts_val is not None and 0 < prob_btts_val < 1:
        fair_yes = 1.0 / prob_btts_val
        fair_no = 1.0 / (1.0 - prob_btts_val)
        
        color_yes = "#16a34a" if market_yes > fair_yes else "#ef4444"
        color_no = "#16a34a" if market_no > fair_no else "#ef4444"
        
        st.markdown(
            f"<p style='text-align:center; font-size:0.75rem; margin:4px 0;'>"
            f"<span style='color:{color_yes}; font-weight:600;'>Fair YES: {fair_yes:.2f}</span>"
            f" (Market: {market_yes:.2f}) | "
            f"<span style='color:{color_no}; font-weight:600;'>Fair NO: {fair_no:.2f}</span>"
            f" (Market: {market_no:.2f})"
            f"</p>",
            unsafe_allow_html=True
        )

    # Alasan NO BET (coherence veto) — tampilkan keterangannya, jangan
    # hanya "NO BET". Mis. 1X2 HOME yang bertentangan dengan top-3 CS.
    # Pesan default "Data skor tidak tersedia..." bukan veto, jadi tidak ditampilkan.
    coh_reason = summary.get('coherence_reason')
    if isinstance(coh_reason, str) and coh_reason.strip() and coh_reason != "Data skor tidak tersedia untuk coherence check.":
        st.markdown(
            f"<p style='text-align:center; font-size:0.85rem; color:#f59e0b; margin:6px 0;'>"
            f"⚠️ Alasan NO BET: {safe_html(coh_reason)}</p>",
            unsafe_allow_html=True
        )
    coh_warnings = summary.get('coherence_warnings') or []
    if coh_warnings:
        warn_txt = "; ".join(str(w) for w in coh_warnings)
        st.markdown(
            f"<p style='text-align:center; font-size:0.75rem; color:#a0a0b0; margin:4px 0;'>"
            f"ℹ️ {safe_html(warn_txt)}</p>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)
