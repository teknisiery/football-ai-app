# tests/test_coherence_filter.py
"""
Tes coherence filter v2 (veto PER-PASAR, bukan all-or-nothing).

Latar: v1 mem-veto SEMUA pasar (OU, 1X2, BTTS) bila SATU flag muncul,
termasuk "Strong Market Bias" — padahal pasar menilai favorit berbeda
dari rata-rata liga adalah hal NORMAL. Akibatnya Bali (EV Under +0,173),
Syunik (EV Over +0,050) dan BKMA (EV Under +0,121) semuanya NO BET.
"""
import math
import pytest
from scipy.stats import poisson

from services.coherence_filter import evaluate_coherence


def _poisson_score_probs(lam_h, lam_a, h_max=5, a_max=5):
    """Distribusi skor (h, a, p) dari dua Poisson independen, ternormalisasi."""
    out = []
    total = 0.0
    for h in range(h_max + 1):
        for a in range(a_max + 1):
            p = poisson.pmf(h, lam_h) * poisson.pmf(a, lam_a)
            out.append((h, a, p))
            total += p
    return [(h, a, p / total) for h, a, p in out]


def _poisson_cs_probs(lam_h, lam_a, h_max=5, a_max=5):
    """Dict 'h:a' -> prob dari dua Poisson independen, ternormalisasi."""
    out = {}
    total = 0.0
    for h in range(h_max + 1):
        for a in range(a_max + 1):
            p = poisson.pmf(h, lam_h) * poisson.pmf(a, lam_a)
            out[f"{h}:{a}"] = p
            total += p
    return {k: v / total for k, v in out.items()}


LEAGUE = {
    'league_avg_goals': 2.5,
    'league_over25_pct': 0.5,
    'league_btts_pct': 0.5,
    'league_under35_pct': 0.7,
    'home_win_pct': 0.40,
    'away_win_pct': 0.30,
    'draw_pct': 0.30,
}


def _call(**over):
    """Panggil evaluate_coherence dengan default yang konsisten (tanpa veto)."""
    kw = dict(
        ou_pred="OVER",
        ou_line=2.5,
        recommendation_btts="NO",
        prediction_1x2="HOME",
        prob_over_model=0.50,
        score_probs=_poisson_score_probs(1.5, 1.0),
        fair_probs_cs=_poisson_cs_probs(1.5, 1.0),
        fair_1x2={'home': 0.40, 'draw': 0.30, 'away': 0.30},
        league_profile=dict(LEAGUE),
        over_odds=2.0,
        under_odds=2.0,
    )
    kw.update(over)
    return evaluate_coherence(**kw)


def test_clean_case_no_veto_no_warning():
    """Tidak ada kontradiksi -> tidak ada veto, tidak ada warning."""
    vetoed, reason, warnings = _call()
    assert vetoed == set()
    assert reason == ""
    assert warnings == []


def test_strong_market_bias_is_warning_not_veto():
    """
    Pasar menilai favorit kuat (Home 0,65 vs rata-rata liga 0,40) adalah
    hal NORMAL, bukan kontradiksi. Harus jadi warning, BUKAN veto.
    Distribusi dibuat konsisten dengan odds 1X2 supaya tidak ada veto
    distribusi yang mengacaukan tes ini.
    """
    # 1X2-derived: home_exp = 2.5*(0.40+0.15) + (0.65-0.40)*2.5 = 2.0
    #              away_exp = 2.5*(0.30+0.15) + (0.17-0.30)*2.5 = 0.8
    # Model + pasar CS dibuat sama persis dengan itu -> spread 0.
    vetoed, reason, warnings = _call(
        score_probs=_poisson_score_probs(2.0, 0.8),
        fair_probs_cs=_poisson_cs_probs(2.0, 0.8),
        fair_1x2={'home': 0.65, 'draw': 0.18, 'away': 0.17},
    )
    assert vetoed == set(), f"seharusnya tidak ada veto, dapat: {reason}"
    assert any("Strong Market Bias toward HOME" in w for w in warnings)
    # Away pasar 0,17 vs liga 0,30: selisihnya negatif, jadi pasar
    # menjauhi away — tidak boleh dilabeli bias KE away.
    assert not any("Strong Market Bias toward AWAY" in w for w in warnings)
    assert not any("Strong Market Bias toward DRAW" in w for w in warnings)


def test_math_impossibility_vetoes_ou_and_btts_only():
    """Under <= 2.0 + BTTS YES mustahil -> veto OU dan BTTS saja, 1X2 aman."""
    vetoed, reason, warnings = _call(
        ou_pred="UNDER", ou_line=2.0, recommendation_btts="YES",
    )
    assert vetoed == {"ou", "btts"}
    assert "mustahil" in reason
    assert "1x2" not in vetoed


def test_math_impossibility_not_triggered_above_2():
    """Under 2.5 + BTTS YES masih mungkin (skor 1-1) -> tidak ada veto."""
    vetoed, reason, warnings = _call(
        ou_pred="UNDER", ou_line=2.5, recommendation_btts="YES",
    )
    assert "ou" not in vetoed
    assert "btts" not in vetoed


def test_large_distribution_spread_warns_not_vetoes():
    """
    DIUBAH 2026-12-06 (evaluasi R2, Veto 2 dihapus): model (home
    produktif) vs pasar CS (home mandul) berselisih jauh pada P(Home 0).
    Dulu ini mem-veto OU; sekarang hanya PERINGATAN — OU tidak dibatalkan.
    Backtest 105 membuktikan veto ini merugikan di semua ambang.
    """
    vetoed, reason, warnings = _call(
        score_probs=_poisson_score_probs(2.0, 1.0),
        fair_probs_cs=_poisson_cs_probs(0.5, 2.0),
    )
    assert vetoed == set(), f"spread besar tidak boleh mem-veto, dapat: {reason}"
    assert "1x2" not in vetoed
    assert "btts" not in vetoed
    assert any("ketidakpastian tinggi" in w for w in warnings)


def test_model_league_discrepancy_is_warning_not_veto():
    """Model P(Over) jauh dari rata-rata liga -> warning, bukan veto."""
    vetoed, reason, warnings = _call(prob_over_model=0.80)
    assert vetoed == set(), f"seharusnya tidak ada veto, dapat: {reason}"
    assert any("Model‑League Discrepancy" in w for w in warnings)


def test_1x2_derived_distribution_does_not_veto():
    """
    Regresi kasus Bali: model dan pasar CS konsisten, tapi distribusi
    turunan 1X2 menyimpang >10% (karena favorit kuat menggeser lambda).
    Distribusi turunan 1X2 adalah estimasi kasar — TIDAK boleh mem-veto.
    """
    vetoed, reason, warnings = _call(
        score_probs=_poisson_score_probs(1.5, 1.0),
        fair_probs_cs=_poisson_cs_probs(1.5, 1.0),
        fair_1x2={'home': 0.70, 'draw': 0.20, 'away': 0.10},
    )
    assert vetoed == set(), f"turunan 1X2 tidak boleh mem-veto, dapat: {reason}"


def test_home_low_over_prob_is_warning_not_veto():
    """1X2 HOME + prob_over < 0.35 -> warning, bukan veto."""
    vetoed, reason, warnings = _call(prob_over_model=0.20)
    assert vetoed == set()
    assert any("1X2 HOME" in w for w in warnings)


# --- Veto 3 (v2.1): 1X2 vs top-3 Correct Score ---

def test_zira_regression_1x2_home_vs_cs_top3_vetoes_1x2_only():
    """
    Regresi Zira vs Sabah: 1X2 HOME padahal top-3 model adalah
    1:1, 0:1, 1:2 (seri/tandang semua) — tidak ada kemenangan kandang.
    Veto 1X2 saja; OU dan BTTS tidak ikut dibatalkan.
    """
    vetoed, reason, warnings = _call(
        prediction_1x2="HOME",
        top3_scores=[(1, 1, 0.073), (0, 1, 0.037), (1, 2, 0.057)],
    )
    assert vetoed == {"1x2"}, f"1X2 seharusnya di-veto, dapat: {reason}"
    assert "1X2 HOME" in reason and "top-3" in reason


def test_1x2_supported_by_cs_top3_no_veto():
    """1X2 HOME dan top-3 berisi kemenangan kandang -> tidak ada veto."""
    vetoed, reason, warnings = _call(
        prediction_1x2="HOME",
        top3_scores=[(1, 1, 0.062), (2, 1, 0.053), (2, 0, 0.048)],
    )
    assert "1x2" not in vetoed


def test_1x2_draw_supported_by_cs_top3_no_veto():
    """1X2 DRAW dan top-3 berisi hasil seri -> tidak ada veto."""
    vetoed, reason, warnings = _call(
        prediction_1x2="DRAW",
        top3_scores=[(1, 1, 0.073), (0, 1, 0.037), (1, 2, 0.057)],
    )
    assert "1x2" not in vetoed


def test_1x2_away_supported_by_cs_top3_no_veto():
    """1X2 AWAY dan top-3 berisi kemenangan tandang -> tidak ada veto."""
    vetoed, reason, warnings = _call(
        prediction_1x2="AWAY",
        top3_scores=[(1, 1, 0.073), (0, 1, 0.037), (1, 2, 0.057)],
    )
    assert "1x2" not in vetoed


def test_1x2_no_bet_not_vetoed_by_cs_rule():
    """prediction_1x2 NO BET -> aturan ini tidak mem-veto apa pun."""
    vetoed, reason, warnings = _call(
        prediction_1x2="NO BET",
        top3_scores=[(1, 1, 0.073), (0, 1, 0.037), (1, 2, 0.057)],
    )
    assert "1x2" not in vetoed


def test_1x2_vs_cs_fallback_computes_top3_from_score_probs():
    """
    Bila top3_scores tidak diberikan, top-3 dihitung dari score_probs.
    Di sini score_probs didominasi tandang (lam_a > lam_h) sehingga
    1X2 HOME tidak punya pendukung -> veto 1X2.
    """
    vetoed, reason, warnings = _call(
        prediction_1x2="HOME",
        score_probs=_poisson_score_probs(1.1, 1.7),
        fair_probs_cs=_poisson_cs_probs(1.1, 1.7),
    )
    assert "1x2" in vetoed, f"fallback harus mem-veto 1X2, dapat: {reason}"
