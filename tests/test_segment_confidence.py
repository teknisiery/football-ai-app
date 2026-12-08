from services.segment_confidence import segment_rate, shadow_confidence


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
