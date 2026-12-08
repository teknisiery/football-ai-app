"""Confidence shadow dari rekor W/P/L segmen (Ery, 2026-12-08).

Confidence model terbukti overconfident; rekor empiris segmen spesifik
(AH: sisi+garis, OU: arah+garis) dipakai sebagai penentu tambahan.
Rumus: rate segmen di-shrink ke prior 50% dengan kekuatan k=20 taruhan,
lalu di-blend dengan confidence model berbobot w = n/(n+30) — segmen
kecil hanya menggeser sedikit, segmen besar makin menentukan.

Hasil setengah dihitung setengah: HALF WIN = W0,5 + P0,5 dan
HALF LOSE = P0,5 + L0,5, sehingga satu taruhan tetap berjumlah satu
dalam W+P+L dan nilai hasilnya masing-masing 0,75 / 0,25.

SHADOW: hanya ditampilkan/disimpan sebagai snapshot evaluasi, tidak
mengubah keputusan taruhan.
"""

import math
from typing import Iterable, List, Optional, Sequence, Tuple


def segment_rate(w: float, p: float, l: float, prior: float = 0.5,
                 k: float = 20.0) -> float:
    n = w + p + l
    return (w + 0.5 * p + k * prior) / (n + k)


def shadow_confidence(model_conf: float, w: float, p: float,
                      l: float) -> float:
    """Blend confidence model dengan rate segmen empiris."""
    n = w + p + l
    if n == 0:
        return float(model_conf)
    weight = n / (n + 30.0)
    return weight * segment_rate(w, p, l) + (1 - weight) * float(model_conf)


def result_weights(status: object) -> Optional[Tuple[float, float, float]]:
    """Bobot (W, P, L) untuk status settlement.

    HALF WIN/LOSE adalah setengah taruhan menang/kalah dan setengah
    push, bukan menang/kalah penuh.
    """
    normalized = str(status or "").strip().upper()
    return {
        "FULL WIN": (1.0, 0.0, 0.0),
        "HALF WIN": (0.5, 0.5, 0.0),
        "PUSH": (0.0, 1.0, 0.0),
        "HALF LOSE": (0.0, 0.5, 0.5),
        "FULL LOSE": (0.0, 0.0, 1.0),
    }.get(normalized)


def add_result(counts: List[float], status: object) -> bool:
    """Tambahkan status ke counts [W, P, L]; False bila status tak dikenal."""
    weights = result_weights(status)
    if weights is None:
        return False
    for i, weight in enumerate(weights):
        counts[i] += weight
    return True


def _format_count(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.1f}".rstrip("0").rstrip(".")


def format_wpl(w: float, p: float, l: float) -> str:
    """Format rekor, mis. W19.5/P2/L12.5."""
    return f"W{_format_count(w)}/P{_format_count(p)}/L{_format_count(l)}"


def status_outcome_score(status: object) -> Optional[float]:
    """Nilai hasil 0..1: full win 1, half win 0,75, push 0,5, dst."""
    weights = result_weights(status)
    if weights is None:
        return None
    w, p, _l = weights
    return w + 0.5 * p


def _split_quarter_line(line: float) -> List[Tuple[float, float]]:
    base = math.floor(line)
    remainder = round(line - base, 2)
    if remainder == 0.25:
        return [(float(base), 0.5), (base + 0.5, 0.5)]
    if remainder == 0.75:
        return [(base + 0.5, 0.5), (base + 1.0, 0.5)]
    return [(float(line), 1.0)]


def ou_outcome_score(total_goals: int, line: float,
                     direction: object) -> Optional[float]:
    """Nilai hasil OU untuk satu skor: menang 1, push 0,5, kalah 0.

    Garis quarter dihitung sebagai dua setengah taruhan, jadi hasil
    setengah bernilai 0,75 / 0,25.
    """
    normalized = str(direction or "").strip().upper()
    if normalized not in ("OVER", "UNDER"):
        return None
    try:
        total = int(total_goals)
        ou_line = float(line)
    except (TypeError, ValueError):
        return None
    score = 0.0
    for sub_line, weight in _split_quarter_line(ou_line):
        if total == sub_line:
            outcome = 0.5
        elif normalized == "OVER":
            outcome = 1.0 if total > sub_line else 0.0
        else:
            outcome = 1.0 if total < sub_line else 0.0
        score += weight * outcome
    return score


def _market_weight(rate: Optional[float],
                   outcome_score: Optional[float]) -> float:
    """Faktor satu pasar untuk satu skor.

    Rate segmen di atas 50% menaikkan skor yang sejalan dengan pilihan
    AH/OU dan menurunkan skor yang bertentangan; rate di bawah 50%
    melakukan kebalikannya. Push tidak mengubah bobot.
    """
    if rate is None or outcome_score is None:
        return 1.0
    bounded_rate = min(max(float(rate), 0.01), 0.99)
    exponent = 2.0 * float(outcome_score) - 1.0
    return (bounded_rate / 0.5) ** exponent


def weighted_score_probabilities(
        score_probs: Iterable[Tuple[int, int, float]],
        ah_rate: Optional[float] = None,
        ah_outcome_scores: Optional[Sequence[Optional[float]]] = None,
        ou_rate: Optional[float] = None,
        ou_outcome_scores: Optional[Sequence[Optional[float]]] = None,
) -> List[Tuple[int, int, float]]:
    """Timbang distribusi skor lalu renormalisasi totalnya ke 100%.

    Setiap skor ditimbang menurut kesesuaiannya dengan pilihan AH dan
    OU serta rate history segmen masing-masing. Faktor gabungan per
    skor dibatasi 0,5-1,5 kali sebelum renormalisasi.
    """
    scores = [(int(h), int(a), max(float(p), 0.0))
              for h, a, p in score_probs]
    if not scores:
        return []
    ah_scores = list(ah_outcome_scores or [None] * len(scores))
    ou_scores = list(ou_outcome_scores or [None] * len(scores))
    weighted = []
    for i, (home, away, prob) in enumerate(scores):
        factor = (
            _market_weight(ah_rate, ah_scores[i] if i < len(ah_scores) else None)
            * _market_weight(ou_rate, ou_scores[i] if i < len(ou_scores) else None)
        )
        factor = min(max(factor, 0.5), 1.5)
        weighted.append((home, away, prob * factor))
    total = sum(prob for _h, _a, prob in weighted)
    if total <= 0:
        return scores
    return [(home, away, prob / total) for home, away, prob in weighted]


def renormalize_selected_probabilities(
        probabilities: Sequence[float], factor: float) -> List[float]:
    """Renormalisasi probabilitas terpilih terhadap sisa distribusi.

    Dipakai hanya bila distribusi skor lengkap tidak tersedia: skor
    terpilih ditimbang factor, sisa probabilitas skor lain tidak, lalu
    total keduanya dinormalisasi kembali ke 100%.
    """
    selected = [max(float(p), 0.0) for p in probabilities]
    selected_total = sum(selected)
    remainder = max(0.0, 1.0 - selected_total)
    bounded_factor = min(max(float(factor), 0.5), 1.5)
    denominator = bounded_factor * selected_total + remainder
    if denominator <= 0:
        return selected
    return [bounded_factor * p / denominator for p in selected]
