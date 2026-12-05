"""Rekomendasi Correct Score memakai top-3 SKOR MODEL (bukan hybrid),
tapi MAKSIMAL 2 skor yang dipasang (R1, 2026-12-05 — Ery memilih 2).

Regresi kasus Bali United vs PSM (2026-12-04): model menebak 1:1 sebagai
skor top-1 (6,2%), tapi rekomendasi CS lama memakai hybrid model x pasar
(get_hybrid_top3) yang membuang 1:1 dan mempromosikan 1:0 — padahal FT 1-1.
Sejak perbaikan ini, rekomendasi CS = top-3 model (top3_scores) dengan odds
diambil dari file CS; top-1 model selalu jadi rekomendasi CS #1.
"""
from utils import get_cs_recommendations


# Odds CS Bali United vs PSM (dari file CS asli, bagian Correct Score)
BALI_ODDS = {
    "1:0": 6.9, "2:0": 5.6, "2:1": 7.2, "3:0": 7.2, "3:1": 9.0,
    "3:2": 24.0, "4:0": 12.0, "4:1": 16.0, "4:2": 41.0, "4:3": 149.0,
    "0:1": 22.0, "0:2": 59.0, "1:2": 23.0, "0:3": 194.0, "1:3": 89.0,
    "2:3": 74.0, "0:4": 199.0, "1:4": 199.0, "2:4": 199.0, "3:4": 194.0,
    "0:0": 18.0, "1:1": 8.8, "2:2": 19.0, "3:3": 94.0, "4:4": 199.0,
    "OTHER": 6.8,
}

# Top-3 model Bali (BTTS-weighted, dari Predictor): 1:1 6,2%, 2:1 5,3%, 2:0 4,8%
BALI_MODEL_TOP3 = [(1, 1, 0.062), (2, 1, 0.053), (2, 0, 0.048)]


def test_bali_regression_model_top1_is_first_cs_rec():
    """Regresi Bali: 1:1 (top-1 model) harus jadi rekomendasi CS #1."""
    recs = get_cs_recommendations(BALI_MODEL_TOP3, BALI_ODDS)
    assert recs == [(1, 1, 8.8), (2, 1, 7.2)]
    assert recs[0] == (1, 1, 8.8)


def test_cs_recs_preserve_model_order_despite_odds():
    """Urutan rekomendasi mengikuti prob model, bukan odds bandar.

    2:0 punya odds terendah (5,6) tapi prob model terendah di top-3 — ia
    tetap di urutan terakhir, bukan pertama (seperti yang dilakukan hybrid).
    """
    recs = get_cs_recommendations(BALI_MODEL_TOP3, BALI_ODDS)
    assert [r[0:2] for r in recs] == [(1, 1), (2, 1)]


def test_cs_recs_other_fallback_when_score_missing():
    """Skor top model yang tidak ada di tabel CS memakai odds OTHER."""
    odds_no_11 = {k: v for k, v in BALI_ODDS.items() if k != "1:1"}
    recs = get_cs_recommendations(BALI_MODEL_TOP3, odds_no_11)
    assert recs[0] == (1, 1, 6.8)  # fallback ke OTHER
    assert len(recs) == 2


def test_cs_recs_max_two():
    """R1 (2026-12-05): CS maksimal 2 skor — skor ke-3 model tidak dipasang.

    Backtest 26 match: 3 skor P/L -Rp88.620, 2 skor +Rp334.134, 1 skor
    +Rp691.895. Ery memilih 2 skor.
    """
    recs = get_cs_recommendations(BALI_MODEL_TOP3, BALI_ODDS)
    assert len(recs) == 2
    assert (2, 0) not in [r[0:2] for r in recs]


def test_cs_recs_empty_when_no_odds():
    recs = get_cs_recommendations(BALI_MODEL_TOP3, {})
    assert recs == []
