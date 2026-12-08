"""Confidence shadow dari rekor W/P/L segmen (Ery, 2026-12-08).

Confidence model terbukti overconfident; rekor empiris segmen spesifik
(AH: sisi+garis, OU: arah+garis) dipakai sebagai penentu tambahan.
Rumus: rate segmen di-shrink ke prior 50% dengan kekuatan k=20 taruhan,
lalu di-blend dengan confidence model berbobot w = n/(n+30) — segmen
kecil hanya menggeser sedikit, segmen besar makin menentukan.
SHADOW: hanya ditampilkan, tidak mengubah keputusan taruhan.
"""


def segment_rate(w: int, p: int, l: int, prior: float = 0.5,
                 k: float = 20.0) -> float:
    n = w + p + l
    return (w + 0.5 * p + k * prior) / (n + k)


def shadow_confidence(model_conf: float, w: int, p: int, l: int) -> float:
    """Blend confidence model dengan rate segmen empiris."""
    n = w + p + l
    if n == 0:
        return float(model_conf)
    weight = n / (n + 30.0)
    return weight * segment_rate(w, p, l) + (1 - weight) * float(model_conf)
