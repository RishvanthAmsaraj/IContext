"""What the optional stages must be able to do.

Declared as protocols so `Pipeline` is type-safe without importing the real
implementations (which pull in mediapipe and torch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .interaction import Hand


@dataclass
class PoseResult:
    """What the pose stage saw in one frame."""

    hands: list[Hand] = field(default_factory=list)
    nose: tuple[float, float] | None = None
    has_face: bool = False
    people: list = field(default_factory=list)
    # Raw landmarks, for the stages that read posture and facial geometry.
    # MediaPipe returns normalized coordinates, so callers scale by frame size.
    pose_landmarks: object | None = None
    face_landmarks: object | None = None
    # One entry per person found. MediaPipe's pose model reads a single body per
    # image, so several people are found by running it on each person's crop.
    bodies: list = field(default_factory=list)


@runtime_checkable
class PoseStage(Protocol):
    """Pose, hand and face landmarks for one frame."""

    @property
    def name(self) -> str: ...

    def analyse(self, image: bytes, person_boxes: list | None = None) -> PoseResult:
        """Landmarks for one frame.

        `person_boxes` lets the stage crop to a head to find a face; without
        them a wide shot hides every face from face mesh.
        """
        ...


@runtime_checkable
class DescriberStage(Protocol):
    """A vision-language model that describes a frame."""

    @property
    def name(self) -> str: ...

    def describe(self, image: bytes, detailed: bool = True) -> tuple[str, list[str]]:
        """Returns (caption, objects the caption mentions)."""
        ...
