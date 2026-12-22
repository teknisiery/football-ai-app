"""Tiga keputusan Ery 2026-12-14: Paper AH, registri shadow, dan
keputusan probabilitas menyusut sebagai shadow.

- AH produksi dijeda taruhan nyata: rekomendasi tetap dicatat paper
  trading, stake nyata Rp0, stake hipotetis flat Rp100.000 terpisah.
- Metrik utama semua shadow: selisih Brier fraksional berpasangan
  melawan pasar (shadow - pasar; positif = shadow lebih buruk,
  negatif = shadow lebih baik).
  Gerbang sekunder wajib: ROI stake flat dan CLV disesuaikan garis.
- Shadow keputusan memakai probabilitas blend pasar 80% + model 20%
  disusutkan sigmoid(0,75*logit) ke 50%, aturan beku EV shadow >2%.
- CLV disesuaikan garis = EV taruhan terhadap distribusi penutupan
  tanpa margin (bukan hanya garis sama). close_quality valid hanya
  record 1-30 menit sebelum kickoff; exact_kickoff dipisah; setelah kickoff dikeluarkan
  dari metrik utama; >60 menit sebelum kickoff ditandai stale.
- Timestamp snapshot baru eksplisit UTC (akhiran Z). Migrasi skema
  bertahap dual-write; tidak ada cutover pada modul ini.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Optional

try:
    from services.provenance import resolve_stats_provenance
except Exception:  # redeploy sebagian: modul lama belum punya helper
    resolve_stats_provenance = None

PAPER_AH_VERSION = "paper-ah-v1-20261214"
PAPER_AH_STAKE_HYPOTHETICAL = 100000.0
# OU Paper sementara (persetujuan Ery 2026-12-15): stake nyata Rp0
# seperti Paper AH sampai gerbang anchor80 lolos.
PAPER_OU_VERSION = "paper-ou-v1-20261215"
PAPER_OU_STAKE_HYPOTHETICAL = 100000.0
PAPER_OU_GATE = ("anchor80 n>=1300 complete prospektif settle + "
                 "Brier mengalahkan pasar + ROI flat positif + "
                 "CLV bersih positif")
SHRUNK_DECISION_VERSION = "shrunk-decision-shadow-v1-20261214"
SHRUNK_EV_THRESHOLD = 0.02
SHRUNK_STAKE = 100000.0
PRIMARY_METRIC = "paired_fractional_brier_diff_vs_market"
_WIB = timezone(timedelta(hours=7))

PAPER_AH_COLUMNS = [
    "ah_paper_mode", "ah_paper_version", "ah_paper_since_utc",
    "ah_paper_label", "ah_stake_real", "ah_stake_would_be",
    "ah_paper_stake_hypothetical", "ah_paper_would_be_active",
]
PAPER_OU_COLUMNS = [
    "ou_paper_mode", "ou_paper_version", "ou_paper_since_utc",
    "ou_paper_label", "ou_stake_real", "ou_stake_would_be",
    "ou_paper_stake_hypothetical", "ou_paper_would_be_active",
    "ou_paper_gate",
]
_SHRUNK_FIELDS = (
    "side", "line", "display_line", "odds", "decision",
    "p_market_fractional", "p_blend_fractional", "p_shadow_fractional",
    "p_shadow_win", "p_shadow_push", "p_shadow_lose", "ev_shadow",
    "stake_hypothetical", "status", "status_reason",
)
SHRUNK_DECISION_COLUMNS = [
    "shrunk_version", "shrunk_snapshot_at_utc", "shrunk_kickoff_utc",
    "shrunk_rule", "shrunk_ev_threshold",
] + [f"shrunk_{m}_{f}" for m in ("ou", "ah") for f in _SHRUNK_FIELDS]
CLV_ADJUSTED_COLUMNS = [
    "clv_adj_ou", "clv_adj_ah", "close_quality_ou", "close_quality_ah",
    "close_ou_minutes_before_kickoff", "close_ah_minutes_before_kickoff",
    "clv_same_line_ou", "clv_same_line_ah",
    "clv_baseline_margin_ou", "clv_baseline_margin_ah",
    "clv_adj_minus_baseline_ou", "clv_adj_minus_baseline_ah",
    "clv_adj_method",
]
UTC_COLUMNS = [
    "kickoff_utc", "prediction_time_utc", "odds_snapshot_at_utc",
    "stats_snapshot_at_utc", "close_ou_record_at_utc",
    "close_ah_record_at_utc", "settlement_time_utc",
]
GOVERNANCE_COLUMNS = (
    PAPER_AH_COLUMNS + PAPER_OU_COLUMNS + SHRUNK_DECISION_COLUMNS
    + CLV_ADJUSTED_COLUMNS
    + UTC_COLUMNS)

# Registri shadow existing + baru. hypotheses = jumlah hipotesis yang
# diuji dalam keluarga shadow itu; Holm alpha = 0,05 / rank keluarga
# (konservatif memakai total hipotesis registri sebagai penyebut awal).
SHADOW_REGISTRY = [
    {"shadow": "market_anchor", "freeze_date": "2026-12-09",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "400 OU / 700 AH settle", "hypotheses": 5},
    {"shadow": "confidence_rd", "freeze_date": "2026-12-12",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "400 OU / 700 AH settle", "hypotheses": 2},
    {"shadow": "opposite_ah", "freeze_date": "2026-12-13",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "700 AH settle", "hypotheses": 2},
    {"shadow": "pure_fair_odds_a_b", "freeze_date": "2026-12-13",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "400 OU / 700 AH settle", "hypotheses": 8},
    {"shadow": "ou_ev_threshold_forward", "freeze_date": "2026-12-13",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "400 OU settle", "hypotheses": 10},
    {"shadow": "conf_segment_forward", "freeze_date": "2026-12-13",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "400 OU / 700 AH settle", "hypotheses": 6},
    {"shadow": "ou_parlay_3_4_5", "freeze_date": "2026-12-14",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "200 parlay per ukuran settle", "hypotheses": 3},
    {"shadow": "shrunk_decision_80_20", "freeze_date": "2026-12-14",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "400 OU / 700 AH settle", "hypotheses": 2},
    {"shadow": "ou_line_up_v1", "freeze_date": "2026-12-14",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "200 kandidat settle lintas >=4 pekan",
     "hypotheses": 1},
    {"shadow": "ah_v3_residual_paper", "freeze_date": "2026-12-14",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "700 paper AH settle", "hypotheses": 1},
    {"shadow": "other_3_5_under", "freeze_date": "2026-12-15",
     "primary_metric": "ROI flat UNDER stratum Other 3-<5 CI90 cluster liga",
     "secondary_gates": "Brier model vs pasar + CLV disesuaikan garis",
     "min_sample": "200 kandidat settle (lihat pertama 100)",
     "hypotheses": 1},
    {"shadow": "xgb_shrink_anchor80", "freeze_date": "2026-12-15",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis; panel e-process pemantauan primer e>=20 alpha 0,05 batch frac_quarter_v2 (bukan gerbang promosi)",
     "min_sample": "1300 complete prospektif OU settle",
     "hypotheses": 1},
    {"shadow": "anchor_reverse_line_weight", "freeze_date": "2026-12-16",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "1300 complete prospektif OU settle",
     "hypotheses": 1},
    {"shadow": "dc_xg_anchor80", "freeze_date": "2026-12-16",
     "primary_metric": PRIMARY_METRIC,
     "secondary_gates": "ROI flat + CLV disesuaikan garis",
     "min_sample": "1300 complete prospektif OU settle",
     "hypotheses": 1},
    {"shadow": "line_shopping_best_price", "freeze_date": "2026-12-16",
     "primary_metric": "gain harga terbaik vs Bet365 + CLV harga terbaik",
     "secondary_gates": "coverage complete snapshot pra-kickoff",
     "min_sample": "1300 complete prospektif snapshot",
     "hypotheses": 1},
    {"shadow": "home_factor_1240", "freeze_date": "2026-12-16",
     "primary_metric": "selisih logloss CS shadow-baseline berpasangan",
     "secondary_gates": "selisih Brier CS + Brier AH vs baseline",
     "min_sample": "1300 complete prospektif settle",
     "hypotheses": 1},
    {"shadow": "shin_1x2_fair", "freeze_date": "2026-12-17",
     "primary_metric": "selisih Brier 1X2 Shin-proporsional berpasangan",
     "secondary_gates": "selisih logloss 1X2 Shin-proporsional",
     "min_sample": "1300 complete prospektif settle",
     "hypotheses": 1},
    {"shadow": "home1240_biv_c05", "freeze_date": "2026-12-17",
     "primary_metric": "selisih logloss CS shadow-baseline berpasangan",
     "secondary_gates": "selisih Brier CS + Brier AH + Brier OU vs baseline",
     "min_sample": "1300 complete prospektif settle",
     "hypotheses": 1},
    {"shadow": "ou_ht_sharp_fair", "freeze_date": "2026-12-20",
     "primary_metric": "Brier fair sharp OU HT garis utama + Over 0,5 HT",
     "secondary_gates": "coverage complete snapshot pra-kickoff",
     "min_sample": "1300 complete prospektif settle",
     "hypotheses": 1},
    {"shadow": "btts_sharp_model", "freeze_date": "2026-12-20",
     "primary_metric": "selisih Brier BTTS model-fair sharp berpasangan",
     "secondary_gates": "ROI flat hipotetis EV>2% + CLV closing sharp",
     "min_sample": "1300 complete prospektif settle",
     "hypotheses": 1},
]
TOTAL_HYPOTHESES = sum(r["hypotheses"] for r in SHADOW_REGISTRY)
# Hipotesis primer + eksploratori (Ery 2026-12-17, kritik eksternal
# terverifikasi): satu primer xgb_shrink_anchor80 Brier OU alpha 0,05
# satu sisi; sisanya eksploratori FDR (Benjamini-Hochberg q=0,05),
# bukan Holm keluarga yang sangat konservatif untuk varian berkorelasi.
# Gerbang promosi tidak dilonggarkan: n>=1300 complete prospektif
# settle + Brier mengalahkan pasar + ROI flat positif + CLV bersih
# positif tetap wajib untuk primer.
PRIMARY_SHADOW = "xgb_shrink_anchor80"
PRIMARY_ALPHA = 0.05
EXPLORATORY_FDR_Q = 0.05
for _row in SHADOW_REGISTRY:
    _row["holm_alpha_family"] = 0.05 / TOTAL_HYPOTHESES
    if _row["shadow"] == PRIMARY_SHADOW:
        _row.update({
            "role": "primer", "alpha": PRIMARY_ALPHA,
            "test": "satu sisi Brier OU blend-pasar < 0",
            "multiplicity": "primer alpha 0,05 satu sisi",
        })
    else:
        _row.update({
            "role": "eksploratori", "alpha": None,
            "test": "eksploratori",
            "multiplicity": "FDR Benjamini-Hochberg q=0,05",
        })


def benjamini_hochberg(pvalues, q=EXPLORATORY_FDR_Q):
    """BH-FDR: daftar dict p/adjusted/reject urutan input dipertahankan."""
    vals = []
    for p in pvalues:
        try:
            v = float(p)
        except (TypeError, ValueError):
            v = None
        vals.append(v if v is not None and 0.0 <= v <= 1.0 else None)
    ranked = sorted((v, i) for i, v in enumerate(vals) if v is not None)
    m = len(ranked)
    adjusted = [None] * len(vals)
    running = 1.0
    for rank in range(m, 0, -1):
        v, i = ranked[rank - 1]
        running = min(running, v * m / rank)
        adjusted[i] = min(1.0, running)
    return [{"p": vals[i], "p_adjusted_fdr": adjusted[i],
             "reject_fdr": bool(adjusted[i] is not None
                                and adjusted[i] <= q)}
            for i in range(len(vals))]

SCHEMA_MIGRATION_DESIGN = {
    "status": "dual_write_design_no_cutover",
    "tables": {
        "matches": "match_uid PK, home, away, league, kickoff_utc",
        "odds_snapshots": "append-only: match_uid, market, line, odds, "
                          "source, bookmaker, snapshot_at_utc, kind",
        "predictions": "immutable: match_uid, version, prediction_time_utc, "
                       "side/line/odds/EV/confidence R&D, paper flag",
        "shadows": "match_uid, shadow name/version, snapshot_at_utc, payload",
        "results": "match_uid, HT/FT, settlement_time_utc, closing + "
                   "close_quality",
    },
    "steps": [
        "1 tambah field UTC eksplisit + close_quality (sekarang)",
        "2 dual-write tabel ternormalisasi dari Save Pending/settlement",
        "3 rekonsiliasi harian CSV vs tabel (count, profit, Brier, CLV)",
        "4 cutover hanya setelah paralel cocok dan koleksi tak terganggu",
    ],
}


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _prob(value) -> Optional[float]:
    out = _num(value)
    return out if out is not None and 0.0 <= out <= 1.0 else None


def _text(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") else None


def parse_time_utc(value, naive_timezone=_WIB):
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
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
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


def iso_utc(value, naive_timezone=_WIB):
    parsed = parse_time_utc(value, naive_timezone=naive_timezone)
    if parsed is None:
        return None
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def ou_bet_side(row):
    """Sisi taruhan OU aktif dari rekomendasi tersimpan, atau None.

    Decision engine menulis "TARUHAN OVER"/"TARUHAN UNDER" (bukan
    "OVER"/"UNDER"); cek startswith lama membuat would_be_active
    selalu False. NO BET/kosong -> None, arah model tidak dipakai
    karena NO BET tetap punya ou_model_direction.
    """
    if not hasattr(row, "get"):
        return None
    rec = str(row.get("recommendation") or "").strip().upper()
    if rec in ("TARUHAN OVER", "OVER"):
        return "OVER"
    if rec in ("TARUHAN UNDER", "UNDER"):
        return "UNDER"
    return None


def paper_ou_hypothetical_stake(row):
    """Stake hipotetis Paper OU, defensif untuk baris lama rusak.

    Baris lama TARUHAN tersimpan would_be_active False + hipotetis 0
    akibat bug parsing di atas; turunkan flat Rp100.000 dari
    rekomendasi TARUHAN tersimpan tanpa mengubah data/keputusan.
    NO BET tetap 0.
    """
    if not hasattr(row, "get"):
        return 0.0
    stake = _num(row.get("ou_paper_stake_hypothetical")) or 0.0
    if stake > 0:
        return stake
    if ou_bet_side(row) is not None:
        return PAPER_OU_STAKE_HYPOTHETICAL
    return 0.0


def ah_bet_side(row):
    """Sisi taruhan AH aktif; prediction_ah kosong lama -> None.

    Fallback ah_model_side hanya bila stake would-be/hipotetis >0
    membuktikan taruhan aktif (model_side juga ada pada NO BET).
    """
    if not hasattr(row, "get"):
        return None
    pred = str(row.get("prediction_ah") or "").strip().upper()
    if pred in ("HOME", "AWAY"):
        return pred
    if pred == "NO BET":
        return None
    active = ((_num(row.get("ah_paper_stake_hypothetical")) or 0.0) > 0
              or (_num(row.get("ah_stake_would_be")) or 0.0) > 0)
    side = str(row.get("ah_model_side") or "").strip().upper()
    return side if active and side in ("HOME", "AWAY") else None


def paper_ah_hypothetical_stake(row):
    if not hasattr(row, "get"):
        return 0.0
    stake = _num(row.get("ah_paper_stake_hypothetical")) or 0.0
    if stake > 0:
        return stake
    if ah_bet_side(row) is not None and (
            (_num(row.get("ah_stake_would_be")) or 0.0) > 0):
        return PAPER_AH_STAKE_HYPOTHETICAL
    return 0.0


def apply_paper_ah_to_summary(summary, now=None):
    """Jeda taruhan nyata AH pada summary match baru (paper trading)."""
    summary = summary if isinstance(summary, dict) else {}
    prediction = str(summary.get("prediction_ah") or "").strip().upper()
    would_be = _num(summary.get("stake_ah")) or 0.0
    would_active = prediction in ("HOME", "AWAY") and would_be > 0
    now_utc = parse_time_utc(now, naive_timezone=timezone.utc) \
        if now is not None else datetime.now(timezone.utc)
    summary.update({
        "ah_paper_mode": True,
        "ah_paper_version": PAPER_AH_VERSION,
        "ah_paper_since_utc": iso_utc(now_utc, timezone.utc),
        "ah_paper_label": "Paper AH",
        "ah_stake_real": 0.0,
        "ah_stake_would_be": would_be,
        "ah_paper_stake_hypothetical": (
            PAPER_AH_STAKE_HYPOTHETICAL if would_active else 0.0),
        "ah_paper_would_be_active": bool(would_active),
        "stake_ah": 0.0,
    })
    return summary


def _paper_truthy(value) -> bool:
    """Flag paper tersimpan: bool/1/1.0/'1.0'/'true' semua sah.

    History CSV campuran bool+float membuat pandas membaca kolom
    ou_paper_mode sebagai 1.0; cek string lama menolaknya sehingga
    baris TARUHAN tampil NO BET. NaN/None/0 tetap False.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value == value and value != 0)
    return str(value or "").strip().lower() in (
        "true", "1", "1.0", "yes", "ya")


def is_paper_ah(row) -> bool:
    # Terima dict maupun pandas Series (punya .get).
    if not hasattr(row, "get"):
        return False
    return _paper_truthy(row.get("ah_paper_mode"))


def apply_paper_ou_to_summary(summary, now=None):
    """Jeda taruhan nyata OU (paper); rekomendasi/EV/probabilitas tetap.

    Dipanggil sesudah semua shadow dihitung agar definisi beku shadow
    (yang membaca rekomendasi/stake would-be) tidak berubah. Stake
    nyata 0; hipotetis flat Rp100.000 terpisah untuk evaluator.
    """
    summary = summary if isinstance(summary, dict) else {}
    would_be = _num(summary.get("stake")) or 0.0
    would_active = ou_bet_side(summary) is not None and would_be > 0
    now_utc = parse_time_utc(now, naive_timezone=timezone.utc) \
        if now is not None else datetime.now(timezone.utc)
    summary.update({
        "ou_paper_mode": True,
        "ou_paper_version": PAPER_OU_VERSION,
        "ou_paper_since_utc": iso_utc(now_utc, timezone.utc),
        "ou_paper_label": "Paper OU",
        "ou_stake_real": 0.0,
        "ou_stake_would_be": would_be,
        "ou_paper_stake_hypothetical": (
            PAPER_OU_STAKE_HYPOTHETICAL if would_active else 0.0),
        "ou_paper_would_be_active": bool(would_active),
        "ou_paper_gate": PAPER_OU_GATE,
        "stake": 0.0,
        "stake_ou": 0.0,
    })
    return summary


def is_paper_ou(row) -> bool:
    # Terima dict maupun pandas Series (punya .get).
    if not hasattr(row, "get"):
        return False
    return _paper_truthy(row.get("ou_paper_mode"))


def _shrink(probability):
    p = _prob(probability)
    if p is None:
        return None
    p = min(max(p, 0.001), 0.999)
    return 1.0 / (1.0 + math.exp(-0.75 * math.log(p / (1.0 - p))))


def _categories(ma, market, side):
    if not isinstance(ma, dict) or ma.get("error") or not side:
        return None, None
    if market == "ou":
        win_key = "p_over" if side == "OVER" else "p_under"
        lose_key = "p_under" if side == "OVER" else "p_over"
        push_key = "p_ou_push"
    else:
        win_key = "p_ah_home" if side == "HOME" else "p_ah_away"
        lose_key = "p_ah_away" if side == "HOME" else "p_ah_home"
        push_key = "p_ah_push"
    out = {}
    for variant in ("market", "prod20"):
        win = _prob(ma.get(f"ma_{variant}_{win_key}"))
        push = _prob(ma.get(f"ma_{variant}_{push_key}"))
        lose = _prob(ma.get(f"ma_{variant}_{lose_key}"))
        if None in (win, push, lose) or abs(win + push + lose - 1.0) > 1e-4:
            out[variant] = None
        else:
            total = win + push + lose
            out[variant] = (win / total, push / total, lose / total)
    return out["market"], out["prod20"]


def compute_shrunk_decision_shadow(summary, row=None, kickoff_time=None,
                                   now=None):
    """Snapshot shadow keputusan 80/20 menyusut, aturan beku EV>2%."""
    summary = summary or {}
    row = row or {}
    now_utc = parse_time_utc(now, naive_timezone=timezone.utc) \
        if now is not None else datetime.now(timezone.utc)
    kickoff_raw = kickoff_time or row.get("kickoff_time") \
        or summary.get("kickoff_time")
    kickoff_utc = parse_time_utc(kickoff_raw)
    ma = summary.get("market_anchor_shadow") or {}
    out = {c: None for c in SHRUNK_DECISION_COLUMNS}
    out.update({
        "shrunk_version": SHRUNK_DECISION_VERSION,
        "shrunk_snapshot_at_utc": iso_utc(now_utc, timezone.utc),
        "shrunk_kickoff_utc": iso_utc(kickoff_utc, timezone.utc),
        "shrunk_rule": "blend80_20_sigmoid0.75_ev_shadow_gt_2pct_flat100k",
        "shrunk_ev_threshold": SHRUNK_EV_THRESHOLD,
    })
    specs = {
        "ou": {
            "side": str(summary.get("ou_model_direction") or "").upper(),
            "line": _num(summary.get("ou_model_line")),
            "display_line": _num(summary.get("ou_model_line")),
            "odds": _num(summary.get("ou_selected_odds")),
            "ma_line": _num(ma.get("ma_ou_line")) if isinstance(ma, dict) else None,
        },
        "ah": {
            "side": str(summary.get("ah_model_side") or "").upper(),
            "line": _num(summary.get("ah_line")),
            "display_line": _num(summary.get("ah_display_line")),
            "odds": _num(summary.get("ah_selected_odds")),
            "ma_line": _num(ma.get("ma_ah_line")) if isinstance(ma, dict) else None,
        },
    }
    for market, spec in specs.items():
        prefix = f"shrunk_{market}_"
        side = spec["side"] if spec["side"] in (
            "OVER", "UNDER", "HOME", "AWAY") else None
        line, odds = spec["line"], spec["odds"]
        market_cat, blend_cat = _categories(ma, market, side)
        # Kategori hanya sah bila garis market_anchor sama garis leg.
        if spec["ma_line"] is None or line is None \
                or abs(spec["ma_line"] - line) > 1e-9:
            market_cat = blend_cat = None
        p_market = market_cat[0] + 0.5 * market_cat[1] if market_cat else None
        p_blend = blend_cat[0] + 0.5 * blend_cat[1] if blend_cat else None
        p_shadow = _shrink(p_blend)
        shadow_cat = None
        if blend_cat and p_shadow is not None:
            win = p_shadow - 0.5 * blend_cat[1]
            lose = 1.0 - win - blend_cat[1]
            if win >= -1e-9 and lose >= -1e-9:
                shadow_cat = (max(0.0, win), blend_cat[1], max(0.0, lose))
        ev = None
        if shadow_cat and odds and odds > 1:
            ev = shadow_cat[0] * (odds - 1.0) - shadow_cat[2]
        missing = []
        if side is None:
            missing.append("side")
        if line is None:
            missing.append("line")
        if not odds or odds <= 1:
            missing.append("odds")
        if market_cat is None or blend_cat is None:
            missing.append("categories")
        if ev is None:
            missing.append("ev_shadow")
        if kickoff_utc is None:
            missing.append("kickoff")
        if kickoff_utc and now_utc > kickoff_utc:
            status = "after_kickoff"
        elif missing:
            status = "incomplete"
        else:
            status = "complete"
        decision = None
        stake = 0.0
        if status == "complete":
            decision = "BET" if ev > SHRUNK_EV_THRESHOLD else "NO BET"
            stake = SHRUNK_STAKE if decision == "BET" else 0.0
        out.update({
            prefix + "side": side,
            prefix + "line": line,
            prefix + "display_line": spec["display_line"],
            prefix + "odds": odds,
            prefix + "decision": decision,
            prefix + "p_market_fractional": p_market,
            prefix + "p_blend_fractional": p_blend,
            prefix + "p_shadow_fractional": p_shadow,
            prefix + "p_shadow_win": shadow_cat[0] if shadow_cat else None,
            prefix + "p_shadow_push": shadow_cat[1] if shadow_cat else None,
            prefix + "p_shadow_lose": shadow_cat[2] if shadow_cat else None,
            prefix + "ev_shadow": ev,
            prefix + "stake_hypothetical": stake,
            prefix + "status": status,
            prefix + "status_reason": ",".join(missing) or None,
        })
    return out


def _split_line(line):
    line = float(line)
    base = math.floor(line)
    rem = round(line - base, 2)
    if rem == 0.25:
        return (float(base), base + 0.5)
    if rem == 0.75:
        return (base + 0.5, base + 1.0)
    return (line,)


def fractional_outcome(market, side, line, home_goals, away_goals):
    line = _num(line)
    if line is None or home_goals is None or away_goals is None:
        return None
    scores = []
    for part in _split_line(line):
        if market == "ou":
            margin = (home_goals + away_goals) - part
            if side == "UNDER":
                margin = -margin
        else:
            # line internal AH positif = home memberi voor.
            margin = (home_goals - away_goals) - part
            if side == "AWAY":
                margin = -margin
        scores.append(1.0 if margin > 0 else 0.5 if margin == 0 else 0.0)
    return sum(scores) / len(scores)


def _profit_fractional(outcome, odds, stake):
    # outcome 1/0,75/0,5/0,25/0 -> multiplier odds/half/push/half/0.
    if outcome is None or not odds or odds <= 1:
        return None
    multiplier = {1.0: odds, 0.75: (odds + 1) / 2, 0.5: 1.0,
                  0.25: 0.5, 0.0: 0.0}.get(round(float(outcome), 2))
    if multiplier is None:
        return None
    return stake * (multiplier - 1.0)


def close_quality(kickoff_time, record_at):
    """(quality, minutes_before_kickoff). Valid 1-30m sebelum kickoff; exact_kickoff terpisah."""
    kickoff = parse_time_utc(kickoff_time)
    record = parse_time_utc(record_at, naive_timezone=timezone.utc)
    if kickoff is None or record is None:
        return "unknown", None
    minutes = (kickoff - record).total_seconds() / 60.0
    if minutes < 0:
        return "after_kickoff", minutes
    if minutes == 0:
        return "exact_kickoff", minutes
    if minutes <= 30:
        return "valid", minutes
    if minutes <= 60:
        return "early_30_60m", minutes
    return "stale_gt_60m", minutes


def _devig_pair(odds_a, odds_b):
    a, b = _num(odds_a), _num(odds_b)
    if not a or not b or a <= 1 or b <= 1:
        return None, None
    pa, pb = 1.0 / a, 1.0 / b
    return pa / (pa + pb), pb / (pa + pb)


def clv_adjusted(row):
    """EV taruhan terhadap distribusi penutupan tanpa margin.

    Memakai probabilitas fraksional penutupan de-vig pada garis closing
    yang tersedia; untuk garis berbeda ini pendekatan EV terhadap
    distribusi penutupan (bukan CLV same-line lama). Hanya dihitung
    bila close_quality valid untuk metrik utama; nilai mentah tetap
    dikembalikan bersama quality agar evaluator bisa memfilter.
    """
    row = row or {}
    out = {c: None for c in CLV_ADJUSTED_COLUMNS}
    out["clv_adj_method"] = "ev_vs_devig_closing_fractional"
    # OU
    quality, minutes = close_quality(
        row.get("kickoff_time"), _text(row.get("close_ou_record_at_utc")) or row.get("close_ou_record_at"))
    out["close_quality_ou"] = quality
    out["close_ou_minutes_before_kickoff"] = minutes
    side = str(row.get("ou_model_direction") or "").upper()
    if side not in ("OVER", "UNDER"):
        pred = str(row.get("prediction") or "").upper()
        side = "OVER" if pred.startswith("OVER") else \
            "UNDER" if pred.startswith("UNDER") else None
    odds = _num(row.get("ou_selected_odds"))
    p_over, p_under = _devig_pair(
        row.get("close_over_odds"), row.get("close_under_odds"))
    p_close = p_over if side == "OVER" else p_under if side == "UNDER" else None
    if p_close is not None and odds and odds > 1:
        # EV fraksional pendekatan: p*(odds-1) - (1-p), push diabaikan
        # pada distribusi penutupan de-vig dua arah.
        out["clv_adj_ou"] = p_close * (odds - 1.0) - (1.0 - p_close)
    bet_line = _num(row.get("ou_model_line"))
    if bet_line is None:
        bet_line = _num(row.get("current_ou"))
    close_line = _num(row.get("close_ou_line"))
    close_selected = _num(row.get(
        "close_over_odds" if side == "OVER" else "close_under_odds"))
    if (bet_line is not None and close_line is not None
            and abs(bet_line - close_line) < 1e-9
            and odds and odds > 1 and close_selected and close_selected > 1):
        out["clv_same_line_ou"] = odds / close_selected - 1.0
    current_over = _num(row.get("ou_over_odds"))
    if current_over is None:
        current_over = _num(row.get("current_over_odds"))
    current_under = _num(row.get("ou_under_odds"))
    if current_under is None:
        current_under = _num(row.get("current_under_odds"))
    pc_over, pc_under = _devig_pair(current_over, current_under)
    p_current = pc_over if side == "OVER" else pc_under if side == "UNDER" else None
    if p_current is not None and odds and odds > 1:
        out["clv_baseline_margin_ou"] = (
            p_current * (odds - 1.0) - (1.0 - p_current))
    if out["clv_adj_ou"] is not None and out["clv_baseline_margin_ou"] is not None:
        out["clv_adj_minus_baseline_ou"] = (
            out["clv_adj_ou"] - out["clv_baseline_margin_ou"])
    # AH
    quality, minutes = close_quality(
        row.get("kickoff_time"), _text(row.get("close_ah_record_at_utc")) or row.get("close_ah_record_at"))
    out["close_quality_ah"] = quality
    out["close_ah_minutes_before_kickoff"] = minutes
    side = str(row.get("prediction_ah") or "").upper()
    if side not in ("HOME", "AWAY"):
        side = str(row.get("ah_model_side") or "").upper()
    odds = _num(row.get("ah_selected_odds"))
    p_home, p_away = _devig_pair(
        row.get("close_ah_home_odds"), row.get("close_ah_away_odds"))
    p_close = p_home if side == "HOME" else p_away if side == "AWAY" else None
    if p_close is not None and odds and odds > 1:
        out["clv_adj_ah"] = p_close * (odds - 1.0) - (1.0 - p_close)
    bet_line = _num(row.get("ah_line"))
    close_line = _num(row.get("close_ah_line_internal"))
    close_selected = _num(row.get(
        "close_ah_home_odds" if side == "HOME" else "close_ah_away_odds"))
    if (bet_line is not None and close_line is not None
            and abs(bet_line - close_line) < 1e-9
            and odds and odds > 1 and close_selected and close_selected > 1):
        out["clv_same_line_ah"] = odds / close_selected - 1.0
    pc_home, pc_away = _devig_pair(
        row.get("ah_home_odds"), row.get("ah_away_odds"))
    p_current = pc_home if side == "HOME" else pc_away if side == "AWAY" else None
    if p_current is not None and odds and odds > 1:
        out["clv_baseline_margin_ah"] = (
            p_current * (odds - 1.0) - (1.0 - p_current))
    if out["clv_adj_ah"] is not None and out["clv_baseline_margin_ah"] is not None:
        out["clv_adj_minus_baseline_ah"] = (
            out["clv_adj_ah"] - out["clv_baseline_margin_ah"])
    return out


def utc_fields(row):
    row = row or {}
    return {
        "kickoff_utc": iso_utc(row.get("kickoff_time")),
        "prediction_time_utc": iso_utc(
            row.get("prediction_time"), timezone.utc),
        "odds_snapshot_at_utc": iso_utc(
            row.get("odds_snapshot_at"), timezone.utc),
        # 60 baris lama: timestamp nyangkut di stats_source dibaca
        # sebagai snapshot; data tersimpan tidak diubah.
        "stats_snapshot_at_utc": iso_utc(
            (resolve_stats_provenance(row)["stats_snapshot_at"]
             if resolve_stats_provenance is not None
             else row.get("stats_snapshot_at")), timezone.utc),
        "close_ou_record_at_utc": iso_utc(
            _text(row.get("close_ou_record_at_utc")) or row.get("close_ou_record_at"), timezone.utc),
        "close_ah_record_at_utc": iso_utc(
            _text(row.get("close_ah_record_at_utc")) or row.get("close_ah_record_at"), timezone.utc),
        "settlement_time_utc": iso_utc(
            row.get("settlement_time"), timezone.utc),
    }


def _records(df):
    if df is None or getattr(df, "empty", True):
        return []
    return [r.to_dict() for _, r in df.iterrows()]


def evaluate_shrunk_decision_shadow(history_df, pending_df=None,
                                    dataset_df=None):
    """Evaluator: Brier shadow vs pasar (utama), ROI flat, CLV adj."""
    seen = {}
    for df in (pending_df, dataset_df, history_df):
        for row in _records(df):
            if row.get("shrunk_version") != SHRUNK_DECISION_VERSION:
                continue
            uid = _text(row.get("match_uid")) or str(id(row))
            seen[uid] = row  # history terakhir menang (settle)
    result = {"total_snapshot_n": len(seen)}
    for market in ("ou", "ah"):
        prefix = f"shrunk_{market}_"
        pending = settled = bets = 0
        brier_shadow = brier_market = 0.0
        brier_n = 0
        profit = modal = 0.0
        clv_values = []
        for row in seen.values():
            if row.get(prefix + "status") != "complete":
                continue
            home = _num(row.get("home_goals"))
            away = _num(row.get("away_goals"))
            if home is None or away is None:
                pending += 1
                continue
            settled += 1
            outcome = fractional_outcome(
                market, row.get(prefix + "side"), row.get(prefix + "line"),
                int(home), int(away))
            p_shadow = _prob(row.get(prefix + "p_shadow_fractional"))
            p_market = _prob(row.get(prefix + "p_market_fractional"))
            if outcome is not None and p_shadow is not None \
                    and p_market is not None:
                brier_shadow += (p_shadow - outcome) ** 2
                brier_market += (p_market - outcome) ** 2
                brier_n += 1
            if row.get(prefix + "decision") == "BET":
                bets += 1
                stake = _num(row.get(prefix + "stake_hypothetical")) or 0.0
                modal += stake
                p = _profit_fractional(
                    outcome, _num(row.get(prefix + "odds")), stake)
                if p is not None:
                    profit += p
                adj = clv_adjusted(row)
                if adj.get(f"close_quality_{market}") == "valid" \
                        and adj.get(f"clv_adj_{market}") is not None:
                    clv_values.append(adj[f"clv_adj_{market}"])
        result[market] = {
            "pending_n": pending, "settled_n": settled, "bets": bets,
            "brier_n": brier_n,
            "brier_shadow": brier_shadow / brier_n if brier_n else None,
            "brier_market": brier_market / brier_n if brier_n else None,
            "brier_diff_shadow_minus_market": (
                (brier_shadow - brier_market) / brier_n if brier_n else None),
            "profit_flat": profit, "modal_flat": modal,
            "roi_flat": profit / modal if modal else None,
            "clv_adj_n": len(clv_values),
            "clv_adj_mean": (
                sum(clv_values) / len(clv_values) if clv_values else None),
        }
    return result


def _baseline_uids():
    """UID baseline 109 backtest; terpisah dari Paper dataset seragam."""
    try:
        import json as _json
        from pathlib import Path as _Path
        path = _Path(__file__).resolve().parent.parent / "baseline_109.json"
        with open(path, encoding="utf-8") as fh:
            return {str(u) for u in _json.load(fh).get("match_uids", [])}
    except Exception:
        return set()


def evaluate_paper_ah(history_df, pending_df=None, dataset_df=None):
    """ROI paper AH flat Rp100.000; profit nyata selalu Rp0.

    Baseline 109 backtest dikecualikan (terpisah sejak 22 Des 2026).
    """
    _base = _baseline_uids()
    seen = {}
    for df in (pending_df, dataset_df, history_df):
        for row in _records(df):
            if is_paper_ah(row):
                _uid = _text(row.get("match_uid")) or str(id(row))
                if _uid in _base:
                    continue
                seen[_uid] = row
    pending = settled = bets = 0
    profit = modal = 0.0
    for row in seen.values():
        home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
        if home is None or away is None:
            pending += 1
            continue
        settled += 1
        stake = paper_ah_hypothetical_stake(row)
        side = ah_bet_side(row)
        if stake <= 0 or side is None:
            continue
        bets += 1
        modal += stake
        outcome = fractional_outcome(
            "ah", side,
            row.get("ah_line"), int(home), int(away))
        odds = _num(row.get("ah_selected_odds"))
        if odds is None:
            # Baris nyata lama (dikonversi Paper retro 22 Des 2026)
            # sebagian tidak punya ah_selected_odds; odds eksekusi
            # tersimpan di ah_home_odds/ah_away_odds.
            odds = _num(row.get(
                "ah_home_odds" if side == "HOME" else "ah_away_odds"))
        p = _profit_fractional(outcome, odds, stake)
        if p is not None:
            profit += p
    return {
        "pending_n": pending, "settled_n": settled, "paper_bets": bets,
        "modal_hypothetical": modal, "profit_paper": profit,
        "roi_paper": profit / modal if modal else None,
        "profit_real": 0.0,
    }


def evaluate_paper_ou(history_df, pending_df=None, dataset_df=None):
    """ROI Paper OU flat Rp100.000; profit nyata selalu Rp0.

    Terpisah dari akumulasi OU nyata: baris paper stake tersimpan 0
    sehingga tidak masuk profit/taruhan nyata, profit hipotetis
    dihitung di sini dari arah/garis/odds tersimpan + skor FT.
    """
    _base = _baseline_uids()
    seen = {}
    for df in (pending_df, dataset_df, history_df):
        for row in _records(df):
            if is_paper_ou(row):
                _uid = _text(row.get("match_uid")) or str(id(row))
                if _uid in _base:
                    continue
                seen[_uid] = row
    pending = settled = bets = 0
    profit = modal = 0.0
    for row in seen.values():
        home, away = _num(row.get("home_goals")), _num(row.get("away_goals"))
        if home is None or away is None:
            pending += 1
            continue
        settled += 1
        stake = paper_ou_hypothetical_stake(row)
        side = ou_bet_side(row)
        if stake <= 0 or side is None:
            continue
        bets += 1
        modal += stake
        # NaN ou_model_line baris lama bukan garis: fallback current_ou
        # (garis eksekusi tersimpan), sama seperti evaluator lokal app.
        _line = _num(row.get("ou_model_line"))
        if _line is None:
            _line = _num(row.get("current_ou"))
        outcome = fractional_outcome(
            "ou", side, _line, int(home), int(away))
        odds = _num(row.get("ou_selected_odds"))
        if odds is None:
            odds = _num(row.get(
                "current_over_odds" if side == "OVER"
                else "current_under_odds"))
        p = _profit_fractional(outcome, odds, stake)
        if p is not None:
            profit += p
    return {
        "pending_n": pending, "settled_n": settled, "paper_bets": bets,
        "modal_hypothetical": modal, "profit_paper": profit,
        "roi_paper": profit / modal if modal else None,
        "profit_real": 0.0, "gate": PAPER_OU_GATE,
    }
