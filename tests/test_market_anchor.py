"""Uji unit services/market_anchor.py (kompatibel pytest: `pytest test_market_anchor.py`)."""
import numpy as np
from services import market_anchor as ma

G = ma.score_grid(1.6, 1.2)


def test_grid_normalized():
    assert abs(G.sum() - 1) < 1e-9 and (G >= 0).all()


def test_ou_wpl_sums_and_quarter_split():
    for line in (2.0, 2.25, 2.5, 2.75, 3.0):
        w, p, l = ma.ou_wpl(G, line)
        assert abs(w + p + l - 1) < 1e-9
    a, b, c = ma.ou_wpl(G, 2.0), ma.ou_wpl(G, 2.5), ma.ou_wpl(G, 2.25)
    assert all(abs(c[i] - (a[i] + b[i]) / 2) < 1e-9 for i in range(3))
    assert ma.ou_wpl(G, 2.5)[1] == 0.0 and ma.ou_wpl(G, 3.0)[1] > 0


def test_ah_zero_line_is_draw_no_bet():
    w, p, l = ma.ah_wpl(G, 0.0)
    ph, pd, pa = ma.p_1x2(G)
    assert abs(w - ph) < 1e-9 and abs(p - pd) < 1e-9 and abs(l - pa) < 1e-9
    w2, p2, l2 = ma.ah_wpl(G, -0.25)
    # -0,25 = setengah stake di -0,5 dan setengah di 0: seri berarti kalah setengah
    assert abs(w2 - ph) < 1e-9 and abs(p2 - pd / 2) < 1e-9 and abs(l2 - (pa + pd / 2)) < 1e-9


def test_devig_power_vs_proportional():
    odds = [1.5, 4.1, 6.5]
    pw, pr = ma.devig(odds, "power"), ma.devig(odds, "proportional")
    assert abs(sum(pw) - 1) < 1e-9 and abs(sum(pr) - 1) < 1e-9
    assert pw[2] < pr[2] and pw[0] > pr[0]  # bias favorit-unggulan


def test_hk_to_decimal():
    assert ma.hk_to_decimal([0.85, 0.95]) == [1.85, 1.95]
    assert ma.hk_to_decimal([1.85, 1.95]) == [1.85, 1.95]      # desimal tidak dirusak
    assert ma.hk_to_decimal([2.05, 0.9]) == [3.05, 1.9]         # satu odds >= 2 tetap dikonversi
    assert ma.hk_to_decimal([1.85, 1.95], "hk") == [2.85, 2.95]


def test_ah_orientation_follows_1x2_favorite():
    assert ma.ah_home_handicap(1.0, {"home": 1.5, "away": 6.5}) == -1.0
    assert ma.ah_home_handicap(1.0, {"home": 6.5, "away": 1.5}) == 1.0   # garis dibalik mengikuti favorit
    assert ma.ah_home_handicap(-0.25, {"home": 3.1, "away": 2.0}) == 0.25


def _fair(g, line, hl):
    w, p, l = ma.ou_wpl(g, line); ph, pd, pa = ma.p_1x2(g); aw, ap, al = ma.ah_wpl(g, hl)
    return ({"line": line, "over": 1 / (w / (w + l)), "under": 1 / (l / (w + l))},
            {"home": 1 / ph, "draw": 1 / pd, "away": 1 / pa},
            {"home_line": hl, "home": 1 / (aw / (aw + al)), "away": 1 / (al / (aw + al))})


def test_fit_recovers_lambdas_from_fair_odds():
    g = ma.score_grid(1.7, 1.1)
    ou, x12, ah = _fair(g, 2.5, -0.5)
    r = ma.fit_market_lambdas(ou, x12, ah)
    assert abs(r["lh"] - 1.7) < 0.03 and abs(r["la"] - 1.1) < 0.03 and r["rms"] < 0.005
    assert abs(ma.fit_market_lambdas(ou)["total"] - 2.8) < 0.03    # hanya O/U: total tetap tepat


def test_market_only_gives_no_bet():
    kw = dict(ou={"line": 2.5, "over": 1.80, "under": 2.00}, x12={"home": 1.5, "draw": 4.1, "away": 6.5},
              ah={"home_line": -1.0, "home": 1.85, "away": 1.95})
    r = ma.analyze_match(**kw)
    assert r["decision"] == "NO BET" and all(s["ev"] < 0 for s in r["selections"])


def test_inputs_from_parsed_roundtrip():
    parsed = {"1x2": {"home": 1.5, "draw": 4.1, "away": 6.5},
              "ah": {"current_line": 1.0, "current_home": 1.85, "current_away": 1.95}}
    kw = ma.inputs_from_parsed(parsed, 2.5, 1.80, 2.00)
    assert kw["ah"]["home_line"] == -1.0
    r = ma.analyze_match(**kw)
    assert 2.5 < r["market"]["total"] < 3.1 and r["probs"]["1x2"]["home"] > 0.55


def test_weight_gate_rejects_noise_and_accepts_signal():
    rng = np.random.default_rng(1); n = 1500
    pt = rng.uniform(0.3, 0.7, n); y = (rng.random(n) < pt).astype(float)
    pm = np.clip(pt + rng.normal(0, 0.08, n), 0.05, 0.95)
    noise = ma.evaluate_model_weight(pm, rng.uniform(0.3, 0.7, n), y)
    sig = ma.evaluate_model_weight(pm, pt, y)
    assert noise["w_final"] == 0.0 and not noise["gate_passed"]
    assert sig["gate_passed"] and 0 < sig["w_final"] <= 0.5
    assert ma.evaluate_model_weight(pm[:50], pt[:50], y[:50])["w_final"] == 0.0   # sampel kecil


def test_devig_rejects_non_decimal_odds():
    for bad in ([1.95, 0.88], [1.0, 2.0]):
        try:
            ma.devig(bad)
        except ValueError:
            continue
        raise AssertionError("devig harus menolak odds <= 1,0")
