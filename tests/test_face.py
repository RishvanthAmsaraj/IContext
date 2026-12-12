"""Facial geometry: what the face is doing, from landmarks.

The property that matters most is the one that is easy to get wrong: the output
must describe a visible shape, never an emotion. A camera sees a mouth curve;
whether that reflects happiness is not something it can observe.
"""

from __future__ import annotations

from icontext.backend.perception import face as face_geometry
from icontext.contract.scene import Expression


class Mark:
    """A stand-in for a MediaPipe landmark."""

    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x, self.y, self.z = x, y, z


class Landmarks:
    def __init__(self, points: dict[int, tuple[float, float]]) -> None:
        filler = Mark(0.5, 0.5)
        self.landmark = [
            Mark(*points.get(i, (filler.x, filler.y))) for i in range(468)
        ]


def neutral_face() -> dict[int, tuple[float, float]]:
    """A face at rest: mouth closed, eyes open, brows at rest."""
    return {
        face_geometry.UPPER_LIP: (0.50, 0.60),
        face_geometry.LOWER_LIP: (0.50, 0.61),
        face_geometry.MOUTH_LEFT: (0.44, 0.605),
        face_geometry.MOUTH_RIGHT: (0.56, 0.605),
        face_geometry.NOSE_BRIDGE: (0.50, 0.45),
        159: (0.45, 0.42), 145: (0.45, 0.44), 33: (0.42, 0.43), 133: (0.48, 0.43),
        386: (0.55, 0.42), 374: (0.55, 0.44), 362: (0.52, 0.43), 263: (0.58, 0.43),
        70: (0.44, 0.38), 105: (0.46, 0.37),
        300: (0.54, 0.37), 334: (0.56, 0.38),
    }


def test_a_resting_face_reads_neutral():
    expressions, strengths = face_geometry.read_face(Landmarks(neutral_face()))
    assert expressions == [Expression.NEUTRAL]


def test_an_open_mouth_is_reported():
    points = neutral_face()
    points[face_geometry.LOWER_LIP] = (0.50, 0.66)
    expressions, _ = face_geometry.read_face(Landmarks(points))
    assert Expression.MOUTH_OPEN in expressions


def test_raised_mouth_corners_read_as_a_smile_shape():
    """Corners lifted above the lip centre is the geometric signature."""
    points = neutral_face()
    points[face_geometry.MOUTH_LEFT] = (0.42, 0.58)
    points[face_geometry.MOUTH_RIGHT] = (0.58, 0.58)
    expressions, strengths = face_geometry.read_face(Landmarks(points))
    assert Expression.SMILE_SHAPE in expressions
    assert strengths[Expression.SMILE_SHAPE.value] > 0


def test_a_wide_mouth_needs_a_baseline_to_be_a_smile():
    """Without a baseline, a wide mouth is just a wide face, not a smile."""
    points = neutral_face()
    points[face_geometry.MOUTH_LEFT] = (0.40, 0.605)
    points[face_geometry.MOUTH_RIGHT] = (0.60, 0.605)
    without, _ = face_geometry.read_face(Landmarks(points))
    baseline = face_geometry.measurements(Landmarks(neutral_face()))
    with_baseline, _ = face_geometry.read_face(Landmarks(points), baseline)
    assert Expression.SMILE_SHAPE not in without
    assert Expression.SMILE_SHAPE in with_baseline


def test_closed_eyes_are_reported():
    points = neutral_face()
    points[145] = (0.45, 0.425)  # lower lid nearly meets the upper
    points[374] = (0.55, 0.425)
    expressions, _ = face_geometry.read_face(Landmarks(points))
    assert Expression.EYES_CLOSED in expressions


def test_a_raised_brow_needs_a_baseline():
    """A high brow means nothing until you know where this face's brows sit."""
    points = neutral_face()
    points[70] = (0.44, 0.33)
    points[105] = (0.46, 0.32)
    points[300] = (0.54, 0.32)
    points[334] = (0.56, 0.33)
    without, _ = face_geometry.read_face(Landmarks(points))
    baseline = face_geometry.measurements(Landmarks(neutral_face()))
    with_baseline, strengths = face_geometry.read_face(Landmarks(points), baseline)
    assert Expression.BROW_RAISED not in without
    assert Expression.BROW_RAISED in with_baseline


def test_a_degenerate_face_does_not_crash():
    """A collapsed mouth has no width, so no ratio can be computed."""
    points = neutral_face()
    points[face_geometry.MOUTH_LEFT] = (0.5, 0.605)
    points[face_geometry.MOUTH_RIGHT] = (0.5, 0.605)
    expressions, strengths = face_geometry.read_face(Landmarks(points))
    assert expressions == []
    assert strengths == {}


def test_measurements_are_all_finite():
    measured = face_geometry.measurements(Landmarks(neutral_face()))
    assert all(isinstance(v, float) for v in measured.values())
    assert set(measured) == {"mouth_width", "mouth_ratio", "eye_ratio", "brow_height"}


def test_facing_the_camera():
    assert face_geometry.facing(Landmarks(neutral_face())) == "camera"


def test_facing_left_and_right():
    points = neutral_face()
    points[face_geometry.NOSE_BRIDGE] = (0.46, 0.45)
    assert face_geometry.facing(Landmarks(points)) == "left"
    points[face_geometry.NOSE_BRIDGE] = (0.54, 0.45)
    assert face_geometry.facing(Landmarks(points)) == "right"


def test_no_expression_is_ever_named_for_an_emotion():
    """The vocabulary must stay about visible shape."""
    forbidden = {"happy", "sad", "angry", "afraid", "surprised", "disgusted", "calm", "excited"}
    names = {e.value for e in Expression}
    assert not (names & forbidden), "expressions must describe shape, never a feeling"


def test_describe_never_claims_a_feeling():
    text = face_geometry.describe([Expression.SMILE_SHAPE])
    assert "smile" in text
    for word in ("happy", "glad", "cheerful", "joy"):
        assert word not in text.lower()


def test_describe_is_empty_for_a_neutral_face():
    assert face_geometry.describe([Expression.NEUTRAL]) == ""
