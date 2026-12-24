"""Tampilan rekomendasi pre-match snapshot T-12/T-7/T-2/T-XI (Paper).

Riset prospektif Ery 24 Des 2026: probabilitas/pick diterbitkan 12, 7, dan
2 jam sebelum kickoff, plus segmen T-XI sesudah lineup rilis, dinilai
Brier/CLV per horizon terhadap penutupan. Modul ini hanya membaca manifest
kecil hasil ekspor ledger lokal (agregat + rekomendasi terakhir) untuk tab
Parlay OU. Fail-open: manifest hilang/rusak/basi tidak menjatuhkan tab.
Tidak mengubah gate, keputusan, threshold, stake, atau data tersimpan.
Paper stake nyata Rp0, belum terbukti, bukan tips berbayar.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

TITLE = "Rekomendasi Pre-match — Snapshot 12/7/2 Jam (Paper)"
LABEL = "Paper stake nyata Rp0 — riset belum terbukti, bukan tips berbayar"
HORIZONS = ("T-12", "T-7", "T-2", "T-XI")
MANIFEST_PATH = Path(__file__).resolve().parent / "snapshot_horizon_manifest.json"
WIB = timezone(timedelta(hours=7))


def _num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _fmt_wib(value):
    if not value:
        return "-"
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(WIB).strftime("%d %b %Y %H:%M WIB")


def _pct(value, digits=1):
    number = _num(value)
    return "-" if number is None else f"{number * 100:.{digits}f}%"


def _signed_pct(value, digits=2):
    number = _num(value)
    return "-" if number is None else f"{number * 100:+.{digits}f}%"


def load_manifest(path=None):
    """Manifest dict, atau None bila hilang/rusak/bentuk salah."""
    try:
        data = json.loads(Path(path or MANIFEST_PATH).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("horizons"), dict):
        return None
    return data


def horizon_rows(manifest):
    """Ringkasan denominator + gerbang per horizon, urutan tetap."""
    rows = []
    horizons = (manifest or {}).get("horizons") or {}
    for horizon in HORIZONS:
        stats = horizons.get(horizon) or {}
        gate_n = int(_num(stats.get("gate_n")) or 0)
        gate_target = int(_num(stats.get("gate_target")) or 1300)
        rows.append({
            "Horizon": horizon,
            "Universe": int(_num(stats.get("universe")) or 0),
            "Eligible": int(_num(stats.get("eligible")) or 0),
            "Missed window": int(_num(stats.get("missed_window")) or 0),
            "Prediksi": int(_num(stats.get("predictions")) or 0),
            "Prob. complete": int(_num(stats.get("probability_complete")) or 0),
            "Pick": int(_num(stats.get("picks")) or 0),
            "NO BET": int(_num(stats.get("no_bet")) or 0),
            "Settle pick": int(_num(stats.get("settled_picks")) or 0),
            "W": _num(stats.get("wins")) or 0,
            "P": _num(stats.get("pushes")) or 0,
            "L": _num(stats.get("losses")) or 0,
            "Profit flat": _num(stats.get("flat_profit_idr")) or 0,
            "ROI flat": _signed_pct(stats.get("roi_flat")),
            "CLV": _signed_pct(stats.get("clv_mean")),
            "CLV n": int(_num(stats.get("clv_n")) or 0),
            "Brier diff": (
                "-" if _num(stats.get("brier_diff")) is None
                else f"{_num(stats.get('brier_diff')):+.6f}"),
            "Gerbang": f"{gate_n}/{gate_target}",
            "Status": str(stats.get("gate_status") or "belum_terbukti"),
        })
    return rows


def recommendation_rows(manifest):
    """Baris rekomendasi terakhir lengkap pick/NO BET untuk tabel."""
    rows = []
    for rec in (manifest or {}).get("recommendations") or []:
        if not isinstance(rec, dict):
            continue
        pick = str(rec.get("pick") or "NO BET")
        line = _num(rec.get("line"))
        pick_text = pick
        if pick != "NO BET" and line is not None:
            pick_text = f"{rec.get('market') or ''} {pick} {line:g}".strip()
        reasons = rec.get("incomplete_reasons") or []
        reason = str(rec.get("reason") or "")
        if reasons:
            reason = (reason + ": " if reason else "") + ", ".join(
                str(r) for r in reasons)
        rows.append({
            "Match": f"{rec.get('home') or '-'} vs {rec.get('away') or '-'}",
            "Liga": rec.get("league_name") or "-",
            "Kickoff": _fmt_wib(rec.get("kickoff_utc")),
            "Horizon": rec.get("horizon") or "-",
            "Terbit": _fmt_wib(rec.get("published_at_utc")),
            "Pick": pick_text,
            "Odds": _num(rec.get("odds")),
            "Bandar": rec.get("bookmaker") or "-",
            "Prob. anchor": _pct(rec.get("probability")),
            "Fair pasar": _pct(rec.get("fair_probability")),
            "EV anchor": _signed_pct(rec.get("ev_anchor")),
            "Hasil": str(rec.get("result_label") or "BELUM SETTLE"),
            "Alasan": reason or "-",
        })
    return rows


def render_snapshot_horizon(st, style_table=None):
    """Render bagian snapshot di atas evaluator parlay lama. Fail-open."""
    st.markdown(f"**{TITLE}**")
    st.caption(
        LABEL + ". Pra-registrasi primer h12/h07/h02/close toleransi sempit "
        "sumber Bet365, sampel berpasangan 4 snapshot valid; baris pilot "
        "pagi 24 Des dikeluarkan dari sampel primer, T-XI deskriptif "
        "terpisah. H1 OU exact fixed-sequence T-12→T-7→T-2 alpha 0,05 "
        "satu sisi: lulus n berpasangan ≥1.300, batas bawah CI90 "
        "ΔBrier>0, kontrol positif/placebo/bobot-nol, edge ≤3 poin, satu "
        "hash model, rantai hash utuh. H2 CLV vs kontrol acak ≥+1,0 poin "
        "CI90 bawah >0. Fase A 7 hari cakupan saja, hasil belum dinilai; "
        "bukan rekomendasi taruhan uang nyata.")
    manifest = load_manifest()
    if manifest is None:
        st.info(
            "Manifest snapshot horizon belum tersedia pada deploy ini. "
            "Evaluator parlay OU di bawah tetap jalan; keputusan OU/AH "
            "Paper tidak berubah.")
        return
    st.caption(
        f"Manifest ekspor {_fmt_wib(manifest.get('exported_at_utc'))} · "
        f"{manifest.get('label') or LABEL}")
    try:
        import pandas as pd
        summary = pd.DataFrame(horizon_rows(manifest))
        st.dataframe(
            style_table(summary) if style_table else summary,
            hide_index=True)
        recs = recommendation_rows(manifest)
        if recs:
            st.markdown("**Rekomendasi snapshot terakhir**")
            frame = pd.DataFrame(recs)
            st.dataframe(
                style_table(frame) if style_table else frame,
                hide_index=True)
        else:
            st.info("Belum ada rekomendasi snapshot tercatat pada manifest ini.")
    except Exception as exc:  # tampilan gagal tidak menjatuhkan tab
        st.info(f"Ringkasan snapshot horizon belum dapat ditampilkan ({exc}).")
