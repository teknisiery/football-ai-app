import pytest

from services.segment_confidence import (
    add_result,
    format_wpl,
    ou_outcome_score,
    renormalize_selected_probabilities,
    segment_rate,
    shadow_confidence,
    status_outcome_score,
    weighted_score_probabilities,
)


def test_no_history_returns_model_conf():
    assert shadow_confidence(0.65, 0, 0, 0) == 0.65


def test_bad_segment_pulls_confidence_down():
    # HOME +0.25: W3/L6 dari 9 taruhan.
    assert shadow_confidence(0.65, 3, 0, 6) < 0.65


def test_good_segment_pulls_confidence_up():
    # AWAY +1.00: W10/P1/L5.
    assert shadow_confidence(0.55, 10, 1, 5) > 0.55


def test_small_segment_moves_less_than_large():
    small = abs(shadow_confidence(0.65, 0, 0, 3) - 0.65)
    large = abs(shadow_confidence(0.65, 0, 0, 60) - 0.65)
    assert small < large


def test_segment_rate_shrinks_to_prior():
    assert 0.4 < segment_rate(0, 0, 3) < 0.5


def test_half_results_count_half_not_full():
    counts = [0.0, 0.0, 0.0]
    assert add_result(counts, "HALF WIN")
    assert counts == [0.5, 0.5, 0.0]
    assert add_result(counts, "HALF LOSE")
    assert counts == [0.5, 1.0, 0.5]
    assert sum(counts) == 2.0
    assert format_wpl(*counts) == "W0.5/P1/L0.5"
    assert status_outcome_score("HALF WIN") == 0.75
    assert status_outcome_score("HALF LOSE") == 0.25


def test_ou_outcome_score_quarter_line():
    assert ou_outcome_score(3, 2.75, "OVER") == 0.75
    assert ou_outcome_score(2, 2.75, "OVER") == 0.0
    assert ou_outcome_score(2, 2.75, "UNDER") == 1.0
    assert ou_outcome_score(3, 3.0, "OVER") == 0.5


def test_weighted_score_probabilities_renormalize_to_one():
    scores = [(1, 1, 0.50), (2, 1, 0.30), (0, 0, 0.20)]
    weighted = weighted_score_probabilities(
        scores,
        ah_rate=0.60,
        ah_outcome_scores=[0.75, 1.0, 0.0],
        ou_rate=0.60,
        ou_outcome_scores=[0.0, 1.0, 0.0],
    )
    assert sum(p for _h, _a, p in weighted) == pytest.approx(1.0)
    # Skor yang sejalan dengan segmen AH bagus naik relatif terhadap
    # skor yang bertentangan dengan kedua pilihan.
    assert weighted[1][2] > scores[1][2]
    assert weighted[2][2] < scores[2][2]


def test_renormalize_selected_probabilities_against_remainder():
    weighted = renormalize_selected_probabilities([0.06, 0.05], 1.5)
    remainder = 0.89 / (1.5 * 0.11 + 0.89)
    assert sum(weighted) + remainder == pytest.approx(1.0)
    assert weighted[0] > 0.06
