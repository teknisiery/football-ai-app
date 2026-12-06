# services/coherence_filter.py
"""
Market Coherence Filter – deteksi kontradiksi antar pasar.
Versi 2.1 (2026-12-04): veto PER-PASAR + veto 1X2 vs top-3 Correct Score.

Masalah v1: SATU flag apa pun (mis. "Strong Market Bias" karena pasar
menilai favorit berbeda dari rata-rata liga — hal yang NORMAL) langsung
membatalkan SEMUA pasar (OU, 1X2, BTTS). Akibatnya hampir setiap match
berakhir NO BET padahal EV-nya positif. Bukti: Bali (EV Under +0,173),
Syunik (EV Over +0,050), BKMA (EV Under +0,121) semuanya di-veto.

Prinsip v2:
- Veto HANYA untuk kontradiksi nyata, dan HANYA untuk pasar yang
  bersangkutan. Pasar lain tetap jalan.
- Perbedaan pasar vs RATA-RATA LIGA bukan kontradiksi: rata-rata liga
  adalah baseline, pasar menilai match spesifik. Itu info, bukan veto.
- Ambang distribusi gol dinaikkan 5% -> 10%: tiga metode estimasi
  (model Poisson, odds CS, odds 1X2) wajar berselisih beberapa persen;
  hanya selisih besar yang menandakan data tidak konsisten.

DIHAPUS 2026-12-06 (evaluasi R2, backtest 105 match): Veto 2 (spread
distribusi >10%) terbukti MERUGIKAN di semua ambang — tanpa veto OU
+Rp17.000 (impas), dengan veto 10% OU -Rp468.000 karena 50 taruhan
yang dibuang justru pemenang bersih (+Rp385.000). Selisih 10-20%
adalah keadaan normal (hanya 2/87 taruhan selisihnya <=5%), bukan
tanda data tidak konsisten. Veto 2 dihapus; selisih >5% tetap
ditampilkan sebagai PERINGATAN (bukan veto). Veto 1 (matematis:
Under <= 2.0 + BTTS YES) tetap dipertahankan.

Tambahan v2.1: veto bila keputusan 1X2 tidak punya satu pun skor
pendukung di top-3 Correct Score model (Zira vs Sabah: 1X2 HOME padahal
top-3 adalah 1:1, 0:1, 1:2). Keputusan 1X2 didongkrak rata-rata liga
via hybrid model x liga; bila distribusi skor model sendiri tidak
menempatkan outcome itu di 3 skor paling mungkin, keduanya bertentangan.
"""
from typing import Dict, Any, Tuple, Optional, List, Set
from services.distribution_analysis import (
    marginal_distribution,
    market_marginal_distribution,
    distribution_from_1x2,
    compare_distributions,
    enrich_1x2_analysis,
    enrich_ou_analysis,
    ou_market_implied_prob,
)

# Ambang peringatan (ditampilkan, tidak mem-veto).
# (DIST_SPREAD_VETO dihapus 2026-12-06 — lihat docstring di atas.)
DIST_SPREAD_WARN = 0.05


def _score_outcome(h: int, a: int) -> str:
    """Outcome 1X2 dari sebuah skor: 'HOME' / 'DRAW' / 'AWAY'."""
    if h > a:
        return "HOME"
    if h < a:
        return "AWAY"
    return "DRAW"


def evaluate_coherence(
    ou_pred: str,
    ou_line: float,
    recommendation_btts: Optional[str],
    prediction_1x2: Optional[str],
    prob_over_model: float,
    score_probs: List[Tuple[int, int, float]],
    fair_probs_cs: Optional[Dict[str, float]],
    fair_1x2: Optional[Dict[str, float]],
    league_profile: Dict[str, Any],
    over_odds: Optional[float] = None,
    under_odds: Optional[float] = None,
    top3_scores: Optional[List[Tuple[int, int, float]]] = None,
) -> Tuple[Set[str], str, List[str]]:
    """
    Evaluasi koherensi antar sinyal pasar.

    Returns:
        (vetoed, reason, warnings):
        - vetoed: subset dari {'ou', '1x2', 'btts'} — pasar yang
          dibatalkan. Himpunan kosong = tidak ada veto.
        - reason: gabungan alasan veto ("" bila tidak ada veto).
        - warnings: daftar peringatan (ditampilkan, tidak mem-veto).

    Aturan veto (hanya kontradiksi nyata):
    - UNDER + BTTS YES dengan line <= 2.0 -> mustahil matematis
      (Under 2.0 berarti total gol < 2, tidak mungkin BTTS 1-1).
      Veto {'ou', 'btts'}.
    - Selisih distribusi gol 0/1 antar tiga sumber > 10% ->
      data tidak konsisten. Veto {'ou'} (pasar total gol).
    - Keputusan 1X2 (HOME/DRAW/AWAY) tidak punya SATU PUN skor pendukung
      di top-3 Correct Score model -> keputusan 1X2 (yang didongkrak
      rata-rata liga via hybrid) bertentangan dengan distribusi skor
      model sendiri. Veto {'1x2'}. Contoh Zira vs Sabah: 1X2 HOME padahal
      top-3 adalah 1:1, 0:1, 1:2 (seri/tandang semua).

    Aturan peringatan (bukan veto):
    - Strong Market Bias (pasar 1X2 vs rata-rata liga > 10%).
    - Model/Market vs League discrepancy OU > 15%.
    - Selisih distribusi gol 0/1 > 5% (tapi <= 10%).
    - 1X2 HOME tetapi probabilitas Over sangat rendah (< 0.35).
    """
    vetoed: Set[str] = set()
    reasons: List[str] = []
    warnings: List[str] = []

    # --- Veto 1: kontradiksi matematis Under + BTTS ---
    if (
        ou_pred == "UNDER"
        and recommendation_btts == "YES"
        and ou_line <= 2.0  # Mustahil: Under 2.0 berarti total gol < 2, tidak mungkin BTTS (min 1-1)
    ):
        vetoed.update({"ou", "btts"})
        reasons.append(
            "Sinyal pasar bertentangan: OU/UNDER <= 2.0 vs BTTS/YES (mustahil secara matematis)"
        )
    # Untuk line > 2.0, tidak diblokir (mis. 1-1 untuk Under 2.5 masih mungkin)

    # --- Veto 3: keputusan 1X2 bertentangan dengan top-3 Correct Score ---
    # Rekomendasi CS memakai top-3 skor model. Bila keputusan 1X2 tidak
    # punya SATU PUN skor pendukung di top-3, maka model sendiri menilai
    # outcome itu bukan termasuk 3 skor paling mungkin — keputusan 1X2
    # (yang didongkrak rata-rata liga via hybrid model x liga) bertentangan
    # dengan distribusi skor model. Contoh Zira vs Sabah: 1X2 HOME padahal
    # top-3 adalah 1:1, 0:1, 1:2 — tidak ada kemenangan kandang sama sekali.
    # Bila top3_scores tidak diberikan, hitung top-3 dari score_probs mentah.
    if prediction_1x2 in ("HOME", "DRAW", "AWAY"):
        top3 = top3_scores
        if top3 is None:
            top3 = sorted(score_probs, key=lambda x: x[2], reverse=True)[:3]
        outcomes = {_score_outcome(h, a) for h, a, _p in top3}
        if prediction_1x2 not in outcomes:
            vetoed.add("1x2")
            top3_str = ", ".join(f"{h}:{a}" for h, a, _p in top3)
            reasons.append(
                f"1X2 {prediction_1x2} tidak didukung top-3 Correct Score model "
                f"({top3_str}) — tidak ada skor {prediction_1x2} di 3 skor paling mungkin"
            )

    # --- Peringatan: 1X2 HOME + prob_over_model < 0.35 ---
    if prediction_1x2 == "HOME" and prob_over_model < 0.35:
        warnings.append(
            "1X2 HOME tetapi probabilitas Over sangat rendah (<0.35) – potensi kontradiksi"
        )

    # --- Peringatan: enrichment flags (bukan veto) ---
    # Perbedaan pasar vs rata-rata liga adalah hal normal: rata-rata liga
    # adalah baseline, pasar menilai match spesifik. Bukan kontradiksi.
    if fair_1x2 is not None:
        enrich_1x2 = enrich_1x2_analysis(fair_1x2, league_profile)
        for flag in enrich_1x2.get("flags", []):
            warnings.append(flag)

    market_ou = None
    if over_odds is not None and under_odds is not None:
        market_ou = ou_market_implied_prob(over_odds, under_odds)
    enrich_ou = enrich_ou_analysis(prob_over_model, market_ou, league_profile)
    if enrich_ou.get("model_league_flag"):
        warnings.append("Model‑League Discrepancy pada Over/Under (selisih >15%)")
    if enrich_ou.get("market_league_flag"):
        warnings.append("Market‑League Discrepancy pada Over/Under (selisih >15%)")

    # --- Peringatan (BUKAN veto): selisih distribusi gol 0 atau 1 ---
    # Dulu ini Veto 2 (spread >10% membatalkan OU). Dihapus 2026-12-06
    # karena evaluasi R2 membuktikan veto ini merugikan di semua ambang.
    # Selisih >5% kini hanya peringatan — data tetap dipakai.
    model_home = marginal_distribution(score_probs, 'home')
    model_away = marginal_distribution(score_probs, 'away')

    if fair_probs_cs is not None:
        market_home, market_away = market_marginal_distribution(fair_probs_cs, score_probs)
        for side, dist_model, dist_market in [
            ("Home", model_home, market_home),
            ("Away", model_away, market_away),
        ]:
            for g in (0, 1):
                spread = abs(dist_model.get(g, 0.0) - dist_market.get(g, 0.0))
                if spread > DIST_SPREAD_WARN:
                    warnings.append(
                        f"Perbedaan distribusi gol {side} {g} >5% antara model dan pasar "
                        f"({spread:.1%}) → ketidakpastian tinggi"
                    )
    else:
        market_home, market_away = model_home, model_away

    # Peringatan tambahan: selisih tiga sumber (termasuk turunan 1X2).
    if fair_1x2 is not None:
        x12_home, x12_away = distribution_from_1x2(fair_1x2, league_profile)
    else:
        x12_home, x12_away = model_home, model_away

    comp = compare_distributions(model_home, model_away, market_home, market_away, x12_home, x12_away)

    for side, table in [("Home", comp["home"]), ("Away", comp["away"])]:
        for row in table:
            if row["goals"] in ("0", "1") and row["significant"]:
                warnings.append(
                    f"Perbedaan distribusi gol {side} {row['goals']} >5% antar tiga sumber "
                    f"({row['max_diff']:.1%}) → ketidakpastian tinggi"
                )

    reason = "; ".join(reasons)
    return vetoed, reason, warnings
