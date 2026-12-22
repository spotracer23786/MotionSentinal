from safety.collision_risk import calculate_ttc


def test_ttc():

    assert calculate_ttc(30, 10) == 3


def test_no_collision():

    assert calculate_ttc(30, 0) == float("inf")