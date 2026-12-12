"""A detector that needs no models.

Deterministic: the same bytes always produce the same detections. That makes it
safe for tests (a snapshot is stable) and for the mock server (the frontend can
be built with no models, no weights and no network).
"""

from __future__ import annotations

import hashlib
import struct

from .detector import DetectorSpec
from .geometry import Box
from .live import Detection, DetectionState

FAKE_LABELS: tuple[str, ...] = (
    "person",
    "laptop",
    "keyboard",
    "mouse",
    "cell phone",
    "remote",
    "cup",
    "book",
    "chair",
    "dining table",
    "tv",
    "bottle",
)

FAKE_SPEC = DetectorSpec(
    model="fake-1",
    labels=FAKE_LABELS,
    confidence_floor=0.25,
    tentative_threshold=0.45,
    confirm_threshold=0.62,
)

# Each detection draws from indices i..i+28, so the highest uint32 read is
# (count - 1 + 28). Size the digest from that rather than a fixed constant, so
# raising `count` can never read past the end.
_INDEX_SPAN = 29


def _digest(image: bytes, count: int) -> bytes:
    needed = (count + _INDEX_SPAN) * 4
    out = b""
    counter = 0
    while len(out) < needed:
        out += hashlib.sha256(image + counter.to_bytes(4, "big")).digest()
        counter += 1
    return out


def _unit(digest: bytes, index: int) -> float:
    """One reproducible float in [0, 1) from a digest."""
    (raw,) = struct.unpack_from(">I", digest, index * 4)
    return raw / 0xFFFFFFFF


class FakeDetector:
    """Finds a stable set of boxes for any image, derived from its hash.

    The boxes are laid out on a grid so they never overlap, and they move
    slightly between frames only if the bytes change: a fixed test image gives
    a fixed result.
    """

    def __init__(self, spec: DetectorSpec = FAKE_SPEC, count: int = 4) -> None:
        self._spec = spec
        self._count = count

    @property
    def spec(self) -> DetectorSpec:
        return self._spec

    def detect(self, image: bytes) -> list[Detection]:
        if not image:
            return []
        digest = _digest(image, self._count)
        detections: list[Detection] = []
        for i in range(self._count):
            label = self._spec.labels[int(_unit(digest, i) * len(self._spec.labels)) % len(self._spec.labels)]
            confidence = round(0.35 + 0.6 * _unit(digest, i + 8), 3)
            # A 2x2 grid keeps boxes apart, so a fake frame is never a pile.
            column, row = i % 2, i // 2
            width = 120 + int(60 * _unit(digest, i + 16))
            height = 110 + int(60 * _unit(digest, i + 20))
            x = 20 + column * 320 + int(30 * _unit(digest, i + 24))
            y = 20 + row * 220 + int(30 * _unit(digest, i + 28))
            state = DetectionState(self._spec.state_for(confidence))
            detections.append(
                Detection(
                    track_id=i + 1,
                    label=label,
                    display_name=label,
                    confidence=confidence,
                    box=Box(x=x, y=y, width=width, height=height),
                    state=state,
                )
            )
        return detections


class NullDetector:
    """Finds nothing. For tests that care about the plumbing, not the vision."""

    def __init__(self, spec: DetectorSpec | None = None) -> None:
        self._spec = spec or FAKE_SPEC

    @property
    def spec(self) -> DetectorSpec:
        return self._spec

    def detect(self, image: bytes) -> list[Detection]:
        return []


def make_detection(
    label: str = "person",
    confidence: float = 0.9,
    box: Box | None = None,
    track_id: int | None = 1,
    display_name: str | None = None,
) -> Detection:
    """A single detection, for tests that need one without a detector."""
    spec = FAKE_SPEC
    shown = display_name or label
    return Detection(
        track_id=track_id,
        label=label,
        display_name=shown,
        confidence=confidence,
        box=box or Box(x=10, y=10, width=100, height=120),
        state=DetectionState(spec.state_for(confidence)),
        reclassified=shown != label,
    )
