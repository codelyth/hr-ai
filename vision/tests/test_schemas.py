import pytest
from pydantic import ValidationError

from vision_module.schemas import BoundingBox, LabelScores


def test_all_required_prediction_fields_are_supported() -> None:
    scores = LabelScores(
        neutral=0.1,
        happy=0.2,
        sad=0.3,
        angry=0.4,
        fear=0.5,
        disgust=0.6,
        surprise=0.7,
        contempt=0.8,
        stress=0.9,
        lie=0.65,
        truth=0.35,
        other=0.05,
    )

    assert scores.lie == 0.65
    assert scores.truth == 0.35
    assert scores.valid_for_employment_decision is False


def test_prediction_probability_must_be_bounded() -> None:
    with pytest.raises(ValidationError):
        LabelScores(lie=1.1)


def test_bbox_cannot_leave_image() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x=0.8, y=0.2, width=0.3, height=0.4)
