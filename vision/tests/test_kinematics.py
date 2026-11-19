from vision_module.kinematics import normalized_distance


def test_normalized_distance() -> None:
    assert normalized_distance((0.0, 0.0), (0.3, 0.4)) == 0.5
