from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class SourceMode(str, Enum):
    VIDEO = "video"
    LIVE = "live"


class Point3D(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    z: float = 0.0
    visibility: Probability | None = None


class BoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: Annotated[float, Field(ge=0.0, le=1.0)]
    y: Annotated[float, Field(ge=0.0, le=1.0)]
    width: Annotated[float, Field(gt=0.0, le=1.0)]
    height: Annotated[float, Field(gt=0.0, le=1.0)]

    @model_validator(mode="after")
    def validate_bounds(self) -> BoundingBox:
        if self.x + self.width > 1.000001 or self.y + self.height > 1.000001:
            raise ValueError("Bounding box must remain inside normalized image coordinates")
        return self


class FrameQuality(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    brightness_mean: float
    contrast_std: float
    blur_variance: float
    warnings: list[str] = Field(default_factory=list)


class LabelScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    neutral: Probability | None = None
    happy: Probability | None = None
    sad: Probability | None = None
    angry: Probability | None = None
    fear: Probability | None = None
    disgust: Probability | None = None
    surprise: Probability | None = None
    contempt: Probability | None = None
    stress: Probability | None = None
    lie: Probability | None = None
    truth: Probability | None = None
    other: Probability | None = None
    uncertainty: Probability | None = None
    active_labels: list[str] = Field(default_factory=list)
    primary_emotion: str | None = None
    valid_for_employment_decision: bool = False

    @model_validator(mode="after")
    def reject_decision_flag(self) -> LabelScores:
        if self.valid_for_employment_decision:
            raise ValueError("Research predictions cannot be marked valid for employment decisions")
        return self


class PersonObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    track_id: str
    role: str | None = None
    role_confidence: Probability | None = None
    face_bbox: BoundingBox | None = None
    face_landmarks: list[Point3D] = Field(default_factory=list)
    pose_landmarks: list[Point3D] = Field(default_factory=list)
    left_hand_landmarks: list[Point3D] = Field(default_factory=list)
    right_hand_landmarks: list[Point3D] = Field(default_factory=list)
    blendshapes: dict[str, Probability] = Field(default_factory=dict)
    head_pose: dict[str, float] = Field(default_factory=dict)
    face_visible: bool = False
    body_visible: bool = False
    left_hand_visible: bool = False
    right_hand_visible: bool = False
    predictions: LabelScores | None = None


class FrameObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    session_id: str
    source_mode: SourceMode
    frame_index: Annotated[int, Field(ge=0)]
    timestamp_ms: Annotated[int, Field(ge=0)]
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    quality: FrameQuality
    people: list[PersonObservation] = Field(default_factory=list)
    candidate_track_id: str | None = None
    provisional: bool = True
