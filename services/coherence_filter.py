# services/coherence_filter.py
"""
Market Coherence Filter – deteksi kontradiksi antar pasar.
Versi 2.0 (2026-12-04): veto PER-PASAR, bukan all-or-nothing.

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

# Ambang veto: hanya selisih sebesar ini yang membatalkan sebuah pasar.
DIST_SPREAD_VETO = 0.10
# Ambang peringatan (ditampilkan, tidak mem-veto).
DIST_SPREAD_WARN = 0.05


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

    # --- Veto 2 / peringatan: selisih distribusi gol 0 atau 1 ---
    # VETO hanya membandingkan MODEL vs PASAR CS (dua estimasi langsung
    # distribusi gol). Distribusi turunan 1X2 TIDAK ikut mem-veto: itu
    # estimasi kasar (λ digeser selisih odds vs liga) dan terbukti mem-veto
    # match bagus — contoh Bali: Away 0 berselisih 11,5% antar tiga sumber
    # padahal model vs pasar konsisten.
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
                if spread > DIST_SPREAD_VETO:
                    vetoed.add("ou")
                    reasons.append(
                        f"Perbedaan distribusi gol {side} {g} >10% antara model dan pasar "
                        f"({spread:.1%}) → data tidak konsisten"
                    )
                elif spread > DIST_SPREAD_WARN:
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
