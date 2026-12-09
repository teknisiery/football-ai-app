"""services/market_anchor.py: probabilitas berjangkar pasar.

Ide: harga pasar (O/U, 1X2, AH) adalah estimasi probabilitas terbaik yang tersedia.
Model Anda hanya boleh MENGGESER harga itu, dan hanya sebesar bukti statistik yang
terbukti out-of-sample.

Alur:
  1. fit_market_lambdas   : cari (lambda_home, lambda_away) yang mereproduksi odds pasar
                            (margin dibuang dengan metode power).
  2. pool_grids           : gabungkan distribusi skor pasar dengan distribusi model
                            (logarithmic opinion pool) berbobot w_model.
  3. evaluate_model_weight: pelajari w_model lewat walk-forward + bootstrap. Bila model
                            tidak terbukti menambah info, w_model = 0 (pasar murni).
  4. analyze_match        : hitung probabilitas, EV (dengan push dan garis kuarter),
                            lalu rekomendasi konservatif (EV minimum, 1/4 Kelly, batas stake).

Konvensi: odds desimal. Handicap AH 'home_line' standar: NEGATIF = tuan rumah memberi voor.
Hanya bergantung pada numpy dan scipy (pandas opsional untuk build_ou_frame).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import poisson

MAX_GOALS = 10
DEFAULT_RHO = -0.10


# ------------------------------------------------------------------ odds
def hk_to_decimal(odds: Sequence[float], fmt: str = "auto") -> List[float]:
    """Konversi odds Hong Kong ke desimal (+1).

    fmt='hk'     : selalu +1 (aman bila sumber memang selalu HK).
    fmt='decimal': tidak diubah.
    fmt='auto'   : HK bila ada odds < 1,0 (mustahil untuk desimal), selain itu desimal.
    Heuristik lama 'semua < 2,0' salah: odds desimal 1,85/1,95 ikut ditambah 1, dan
    satu odds HK >= 2,0 membuat seluruh konversi dilewati.
    """
    o = [float(x) for x in odds]
    if fmt == "decimal":
        return o
    if fmt == "hk" or (fmt == "auto" and min(o) < 1.0):
        return [x + 1.0 for x in o]
    return o


def devig(odds: Sequence[float], method: str = "power") -> List[float]:
    """Buang margin bandar. 'power' mengurangi bias favorit-unggulan; 'proportional' sederhana."""
    if any(float(o) <= 1.0 for o in odds):
        raise ValueError(f"Odds desimal harus > 1,0 (diterima {list(odds)}): kemungkinan format Hong Kong atau salah input.")
    q = np.array([1.0 / float(o) for o in odds])
    if method == "proportional" or q.sum() <= 1.0:
        return list(q / q.sum())
    k = brentq(lambda k: float((q ** k).sum() - 1.0), 1.0, 20.0)
    p = q ** k
    return list(p / p.sum())


# ------------------------------------------------------------------ distribusi skor
def score_grid(lh: float, la: float, rho: float = DEFAULT_RHO, n: int = MAX_GOALS) -> np.ndarray:
    """Grid P(home=i, away=j): Poisson independen + koreksi Dixon-Coles."""
    i = np.arange(n + 1)
    g = np.outer(poisson.pmf(i, lh), poisson.pmf(i, la))
    g[0, 0] *= max(0.0, 1.0 - lh * la * rho)
    g[0, 1] *= max(0.0, 1.0 + lh * rho)
    g[1, 0] *= max(0.0, 1.0 + la * rho)
    g[1, 1] *= max(0.0, 1.0 - rho)
    return g / g.sum()


def pool_grids(g_market: np.ndarray, g_model: np.ndarray, w_model: float) -> np.ndarray:
    """Logarithmic opinion pool: P ∝ P_pasar^(1-w) * P_model^w."""
    w = float(min(max(w_model, 0.0), 1.0))
    if w == 0.0:
        return g_market
    if w == 1.0:
        return g_model
    p = np.exp((1 - w) * np.log(g_market + 1e-15) + w * np.log(g_model + 1e-15))
    return p / p.sum()


def total_dist(g: np.ndarray) -> np.ndarray:
    n = g.shape[0]
    idx = np.add.outer(np.arange(n), np.arange(n)).ravel()
    return np.bincount(idx, weights=g.ravel(), minlength=2 * n - 1)


def margin_dist(g: np.ndarray) -> np.ndarray:
    """Indeks m + (n-1) untuk selisih gol m = home - away."""
    n = g.shape[0]
    idx = (np.subtract.outer(np.arange(n), np.arange(n)) + (n - 1)).ravel()
    return np.bincount(idx, weights=g.ravel(), minlength=2 * n - 1)


def p_1x2(g: np.ndarray) -> Tuple[float, float, float]:
    return float(np.tril(g, -1).sum()), float(np.trace(g)), float(np.triu(g, 1).sum())


def p_btts(g: np.ndarray) -> float:
    return float(g[1:, 1:].sum())


def split_line(line: float) -> List[float]:
    """Garis kuarter dipecah dua (math.floor aman untuk garis negatif)."""
    base = math.floor(line)
    r = round(line - base, 2)
    if r == 0.25:
        return [float(base), base + 0.5]
    if r == 0.75:
        return [base + 0.5, base + 1.0]
    return [float(line)]


def ou_wpl(g: np.ndarray, line: float) -> Tuple[float, float, float]:
    """(menang, push, kalah) untuk taruhan OVER pada garis `line` (termasuk kuarter)."""
    t = total_dist(g)
    k = np.arange(len(t))
    subs = split_line(line)
    w = sum(t[k > s + 1e-9].sum() for s in subs) / len(subs)
    p = sum(t[np.abs(k - s) < 1e-9].sum() for s in subs) / len(subs)
    return float(w), float(p), float(max(0.0, 1.0 - w - p))


def ah_wpl(g: np.ndarray, home_line: float) -> Tuple[float, float, float]:
    """(menang, push, kalah) untuk sisi HOME dengan handicap `home_line` (negatif = home memberi)."""
    m = margin_dist(g)
    d = np.arange(len(m)) - (g.shape[0] - 1)
    subs = split_line(home_line)
    w = sum(m[d + s > 1e-9].sum() for s in subs) / len(subs)
    p = sum(m[np.abs(d + s) < 1e-9].sum() for s in subs) / len(subs)
    return float(w), float(p), float(max(0.0, 1.0 - w - p))


# ------------------------------------------------------------------ kalibrasi lambda dari pasar
def fit_market_lambdas(ou: Optional[dict] = None, x12: Optional[dict] = None, ah: Optional[dict] = None,
                       rho: float = DEFAULT_RHO, prior_home_share: float = 0.54,
                       prior_weight: float = 0.02, devig_method: str = "power") -> dict:
    """Cari (lh, la) yang mereproduksi pasar.

    ou  = {'line', 'over', 'under'}          x12 = {'home', 'draw', 'away'}
    ah  = {'home_line', 'home', 'away'}      (home_line standar: negatif = home memberi voor)
    prior_home_share: bagian gol tuan rumah dari liga (home_avg/(home_avg+away_avg));
                      hanya prior lemah untuk menentukan pembagian bila data pasar kurang.
    """
    if not (ou or x12 or ah):
        raise ValueError("Minimal satu pasar (ou/x12/ah) harus diberikan.")
    t: dict = {"margins": {}}
    if ou:
        t["ou"] = (float(ou["line"]), devig([ou["over"], ou["under"]], devig_method)[0])
        t["margins"]["ou"] = 1 / ou["over"] + 1 / ou["under"] - 1
    if x12:
        t["x12"] = devig([x12["home"], x12["draw"], x12["away"]], devig_method)
        t["margins"]["x12"] = sum(1 / x12[k] for k in ("home", "draw", "away")) - 1
    if ah:
        t["ah"] = (float(ah["home_line"]), devig([ah["home"], ah["away"]], devig_method)[0])
        t["margins"]["ah"] = 1 / ah["home"] + 1 / ah["away"] - 1
    ratio = prior_home_share / (1 - prior_home_share)

    def resid(theta):
        lh, la = np.exp(theta)
        g = score_grid(lh, la, rho)
        r: List[float] = []
        if "ou" in t:
            w, _, l = ou_wpl(g, t["ou"][0]); r.append(w / (w + l) - t["ou"][1])
        if "x12" in t:
            ph, pd_, _ = p_1x2(g); r += [ph - t["x12"][0], pd_ - t["x12"][1]]
        if "ah" in t:
            w, _, l = ah_wpl(g, t["ah"][0]); r.append(w / (w + l) - t["ah"][1])
        r.append(prior_weight * (math.log(lh / la) - math.log(ratio)))
        return np.array(r)

    total0 = t["ou"][0] + 0.1 if "ou" in t else 2.6
    share0 = (t["x12"][0] + 0.5 * t["x12"][1]) if "x12" in t else prior_home_share
    x0 = np.log([max(0.1, total0 * share0), max(0.1, total0 * (1 - share0))])
    sol = least_squares(resid, x0, bounds=(math.log(0.05), math.log(6.0)))
    lh, la = np.exp(sol.x)
    return {"lh": float(lh), "la": float(la), "total": float(lh + la),
            "rms": float(np.sqrt(np.mean(sol.fun[:-1] ** 2))), "margins": t["margins"],
            "grid": score_grid(lh, la, rho)}


# ------------------------------------------------------------------ model xG
_XG_KEYS = ["home_xg", "away_xg", "home_xga", "away_xga", "last5_home_xg", "last5_away_xg",
            "last5_home_xga", "last5_away_xga", "last5_home_avg_goals", "last5_away_avg_goals",
            "last5_home_conceded", "last5_away_conceded"]


def xg_lambdas(row) -> Optional[Tuple[float, float]]:
    """Lambda sederhana dari CSV pertandingan (musim 45%, 5 laga xG 35%, 5 laga gol 20%)."""
    try:
        v = {k: float(row[k]) for k in _XG_KEYS}
    except (KeyError, TypeError, ValueError):
        return None
    if any(x != x for x in v.values()):
        return None
    lh = .45 * (v["home_xg"] + v["away_xga"]) / 2 + .35 * (v["last5_home_xg"] + v["last5_away_xga"]) / 2 \
        + .2 * (v["last5_home_avg_goals"] + v["last5_away_conceded"]) / 2
    la = .45 * (v["away_xg"] + v["home_xga"]) / 2 + .35 * (v["last5_away_xg"] + v["last5_home_xga"]) / 2 \
        + .2 * (v["last5_away_avg_goals"] + v["last5_home_conceded"]) / 2
    return lh, la


# ------------------------------------------------------------------ gerbang bobot model
def evaluate_model_weight(p_market, p_model, y, order=None, n_folds: int = 5, n_boot: int = 2000,
                          seed: int = 0, min_n: int = 150, alpha: float = 0.10, w_cap: float = 0.5) -> dict:
    """Apakah model menambah info di atas pasar? Walk-forward + bootstrap pada Brier.

    Blend: p = p_pasar + w * (p_model - p_pasar). w dipilih pada data lampau, diuji pada data
    berikutnya (expanding window). w_final > 0 hanya bila batas bawah (kuantil `alpha`) dari
    keuntungan Brier out-of-sample > 0; selain itu 0 (pasar murni). w_final dibatasi w_cap.
    """
    pm = np.clip(np.asarray(p_market, float), 1e-4, 1 - 1e-4)
    px = np.clip(np.asarray(p_model, float), 1e-4, 1 - 1e-4)
    yy = np.asarray(y, float)
    if order is not None:
        o = np.argsort(np.asarray(order))
        pm, px, yy = pm[o], px[o], yy[o]
    n = len(yy)
    out = {"n": n, "w_final": 0.0, "w_all": 0.0, "gate_passed": False, "gain": None, "ci_low": None,
           "ci_high": None, "p_value": None, "brier_market": float(np.mean((pm - yy) ** 2)) if n else None,
           "brier_blend_oof": None, "reason": ""}
    if n < min_n:
        out["reason"] = f"Sampel {n} < {min_n}: pakai pasar murni."
        return out
    grid = np.linspace(0, 1, 21)

    def best_w(a, b, c):
        return grid[int(np.argmin([np.mean((a + w * (b - a) - c) ** 2) for w in grid]))]

    chunks = np.array_split(np.arange(n), n_folds + 1)
    te_idx, blends = [], []
    for k in range(1, n_folds + 1):
        tr = np.concatenate(chunks[:k]); te = chunks[k]
        w = best_w(pm[tr], px[tr], yy[tr])
        te_idx.append(te); blends.append(pm[te] + w * (px[te] - pm[te]))
    te = np.concatenate(te_idx); pb = np.concatenate(blends)
    d = (pm[te] - yy[te]) ** 2 - (pb - yy[te]) ** 2  # > 0: blend lebih baik dari pasar
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    out.update(w_all=float(best_w(pm, px, yy)), gain=float(d.mean()),
               ci_low=float(np.quantile(boots, alpha)), ci_high=float(np.quantile(boots, 1 - alpha)),
               p_value=float((boots <= 0).mean()), brier_blend_oof=float(np.mean((pb - yy[te]) ** 2)))
    out["gate_passed"] = out["ci_low"] > 0
    out["w_final"] = float(min(out["w_all"], w_cap)) if out["gate_passed"] else 0.0
    out["reason"] = ("Model terbukti menambah info out-of-sample." if out["gate_passed"] else
                     "Model belum terbukti mengalahkan pasar: bobot model 0 (pasar murni).")
    return out


def build_ou_frame(df, p_model_col: Optional[str] = None):
    """Siapkan data O/U garis x,5 dari history_ou.csv untuk evaluate_model_weight.

    p_model_col: kolom probabilitas model Anda (mis. 'prob_over'); None memakai model xG sederhana.
    Mengembalikan DataFrame [p_market, p_model, y, order].
    """
    import pandas as pd
    need = ["home_goals", "away_goals", "current_ou", "current_over_odds", "current_under_odds"]
    d = df.copy()
    for c in need:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=need)
    d = d[(d["current_ou"] * 2) % 2 == 1]
    rows = []
    for _, r in d.iterrows():
        try:
            pmk = devig([r["current_over_odds"], r["current_under_odds"]])[0]
        except ValueError:
            continue  # odds tidak valid: lewati baris ini
        if p_model_col:
            pmo = pd.to_numeric(r.get(p_model_col), errors="coerce")
        else:
            lam = xg_lambdas(r)
            pmo = float(poisson.sf(math.floor(r["current_ou"]), sum(lam))) if lam else float("nan")
        rows.append((pmk, pmo, float(r["home_goals"] + r["away_goals"] > r["current_ou"]),
                     r.get("kickoff_time", len(rows))))
    out = pd.DataFrame(rows, columns=["p_market", "p_model", "y", "order"])
    return out.dropna(subset=["p_market", "p_model"]).reset_index(drop=True)


# ------------------------------------------------------------------ adaptor ke format aplikasi
def ah_home_handicap(displayed_line: float, x12: Optional[dict] = None) -> float:
    """Garis AH gaya CSV (positif = tuan rumah memberi voor) -> handicap tuan rumah standar.

    Meniru aturan aplikasi: siapa yang memberi voor ditentukan dari odds 1X2 (odds terkecil).
    Bila tanda garis bertentangan dengan favorit 1X2, tanda garis dibalik.
    """
    v = float(displayed_line)
    if x12 and v != 0:
        fav_home = float(x12["home"]) < float(x12["away"])
        if (v > 0) != fav_home:
            v = -v
    return -v


def inputs_from_parsed(parsed: dict, ou_line: float, over_odds: float, under_odds: float) -> dict:
    """Ubah hasil utils.parse_combined_odds_csv + garis O/U menjadi argumen analyze_match."""
    kw: dict = {"ou": {"line": float(ou_line), "over": float(over_odds), "under": float(under_odds)}}
    if parsed.get("1x2"):
        kw["x12"] = dict(parsed["1x2"])
    a = parsed.get("ah")
    if a:
        kw["ah"] = {"home_line": ah_home_handicap(a["current_line"], kw.get("x12")),
                    "home": a["current_home"], "away": a["current_away"]}
    return kw


# ------------------------------------------------------------------ keputusan
def analyze_match(ou: Optional[dict] = None, x12: Optional[dict] = None, ah: Optional[dict] = None,
                  model_lambdas: Optional[Tuple[float, float]] = None, w_model: float = 0.0,
                  rho: float = DEFAULT_RHO, prior_home_share: float = 0.54, ev_min: float = 0.03,
                  kelly_fraction: float = 0.25, max_stake_frac: float = 0.01, min_odds: float = 1.30) -> dict:
    """Probabilitas berjangkar pasar + rekomendasi konservatif.

    w_model = 0 (default) berarti probabilitas = pasar tanpa margin, sehingga EV selalu sekitar
    -margin dan keputusan hampir pasti NO BET. Naikkan w_model HANYA dari hasil
    evaluate_model_weight()['w_final'].
    """
    mk = fit_market_lambdas(ou, x12, ah, rho, prior_home_share)
    g = mk["grid"]
    if model_lambdas and w_model > 0:
        g = pool_grids(g, score_grid(model_lambdas[0], model_lambdas[1], rho), w_model)
    sel: List[dict] = []

    def add(market: str, side: str, odds: float, w: float, p: float, l: float):
        if not odds or odds <= 1.0:
            return
        ev = w * (odds - 1) - l
        stake = min(max_stake_frac, kelly_fraction * ev / (odds - 1)) if ev > 0 else 0.0
        sel.append({"market": market, "side": side, "odds": float(odds), "p_win": w, "p_push": p, "p_lose": l,
                    "fair_odds": (1 + l / w) if w > 0 else None, "ev": ev, "stake_fraction": stake})

    if ou:
        w, p, l = ou_wpl(g, ou["line"])
        add("OU", f"OVER {ou['line']:g}", ou["over"], w, p, l)
        add("OU", f"UNDER {ou['line']:g}", ou["under"], l, p, w)
    if x12:
        ph, pd_, pa = p_1x2(g)
        for side, pr in (("HOME", ph), ("DRAW", pd_), ("AWAY", pa)):
            add("1X2", side, x12[side.lower()], pr, 0.0, 1 - pr)
    if ah:
        w, p, l = ah_wpl(g, ah["home_line"])
        add("AH", f"HOME {ah['home_line']:+g}", ah["home"], w, p, l)
        add("AH", f"AWAY {-ah['home_line']:+g}", ah["away"], l, p, w)

    best: Dict[str, dict] = {}
    for s in sel:
        if s["ev"] >= ev_min and s["odds"] >= min_odds and (s["market"] not in best or s["ev"] > best[s["market"]]["ev"]):
            best[s["market"]] = s
    recs = sorted(best.values(), key=lambda s: -s["ev"])
    top = sorted(((int(i), int(j), float(g[i, j])) for i in range(6) for j in range(6)), key=lambda t: -t[2])[:5]
    return {"market": {k: v for k, v in mk.items() if k != "grid"},
            "w_model": float(w_model if model_lambdas else 0.0),
            "probs": {"1x2": dict(zip(("home", "draw", "away"), p_1x2(g))), "btts_yes": p_btts(g),
                      "total_expected": float((total_dist(g) * np.arange(2 * g.shape[0] - 1)).sum()), "top_scores": top},
            "selections": sorted(sel, key=lambda s: -s["ev"]), "recommendations": recs,
            "decision": "BET" if recs else "NO BET",
            "reason": ("Bobot model 0: probabilitas = pasar tanpa margin, EV ≈ -margin." if w_model <= 0 or not model_lambdas
                       else (f"{len(recs)} seleksi dengan EV >= {ev_min:.0%}." if recs
                             else f"Tidak ada seleksi dengan EV >= {ev_min:.0%}."))}
