"""What a detector must be able to do, and the checks that keep it honest.

A detector turns image bytes into boxes with labels. Everything downstream
(tracking, reclassification, context, the HUD) is written against this
protocol, so a detector can be swapped without touching any of it, and the
whole backend can run against `FakeDetector` with no models installed.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .live import Detection


class DetectorSpec(BaseModel):
    """How a detector's output should be read.

    `model` names the detector, so detections from different models are never
    compared or merged.
    """

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    labels: tuple[str, ...] = Field(description="Every label this detector can emit.")
    confidence_floor: float = Field(
        gt=0.0, lt=1.0, description="Below this a detection is dropped entirely."
    )
    confirm_threshold: float = Field(
        gt=0.0,
        lt=1.0,
        description="At or above this a detection is CONFIRMED and gets a full tag.",
    )
    tentative_threshold: float = Field(
        gt=0.0, lt=1.0, description="At or above this, but below confirm, it is TENTATIVE."
    )

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> DetectorSpec:
        """A floor above the tentative threshold would make tentative unreachable."""
        if not self.confidence_floor <= self.tentative_threshold <= self.confirm_threshold:
            raise ValueError(
                f"thresholds must satisfy floor <= tentative <= confirm, got "
                f"{self.confidence_floor} / {self.tentative_threshold} / {self.confirm_threshold}"
            )
        return self

    def state_for(self, confidence: float) -> str:
        """Which DetectionState a confidence maps to."""
        from .live import DetectionState

        if confidence >= self.confirm_threshold:
            return DetectionState.CONFIRMED
        if confidence >= self.tentative_threshold:
            return DetectionState.TENTATIVE
        return DetectionState.UNKNOWN


@runtime_checkable
class Detector(Protocol):
    """The one thing a detector has to be able to do."""

    @property
    def spec(self) -> DetectorSpec: ...

    def detect(self, image: bytes) -> list[Detection]:
        """Find everything in one encoded image (JPEG or PNG bytes)."""
        ...


def check_detector(detector: object) -> DetectorSpec:
    """Fail loudly at startup rather than silently at the first frame.

    Raises TypeError when the object is not a detector and ValueError when its
    spec is unusable.
    """
    if not isinstance(detector, Detector):
        raise TypeError(f"{type(detector).__name__} does not implement the Detector protocol")
    spec = detector.spec
    if not spec.labels:
        raise ValueError("detector declares no labels")
    if any(not label.strip() for label in spec.labels):
        raise ValueError("detector declares a blank label")
    return spec


def validate_detections(detections: list[Detection], spec: DetectorSpec) -> list[Detection]:
    """Drop detections a detector should never have produced.

    A label outside the declared set, a non-finite confidence, or a box that
    starts outside the frame means the detector is broken; those are removed
    here so they never reach the wire. A label the spec does not know is the
    dangerous case: it would render as a class the system cannot explain.
    """
    clean: list[Detection] = []
    known = set(spec.labels)
    for detection in detections:
        if detection.label not in known:
            continue
        if not math.isfinite(detection.confidence):
            continue
        if detection.box.x < 0 or detection.box.y < 0:
            continue
        clean.append(detection)
    return clean
