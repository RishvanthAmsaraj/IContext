"""Reading a face from landmark geometry.

MediaPipe's face mesh gives 468 landmarks. This module turns a subset of them
into ratios that describe what the face is *doing*: the mouth's shape, the
brows' height, how open the eyes are.

The output is deliberately about visible shape. A raised mouth corner is a
measurement; "happy" is a claim about an inner state no camera can observe, so
this module never makes it. Callers get `SMILE_SHAPE`, not an emotion.
"""

from __future__ import annotations

import math

from ...contract.scene import Expression

# --- MediaPipe face mesh landmark indices -----------------------------------
# Mouth.
UPPER_LIP = 13
LOWER_LIP = 14
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
# Eyes: upper lid, lower lid, outer and inner corners.
LEFT_EYE = (159, 145, 33, 133)
RIGHT_EYE = (386, 374, 362, 263)
# Brows: the points that move most when a brow raises or lowers.
LEFT_BROW = (70, 105)
RIGHT_BROW = (300, 334)
# Nose bridge, used as the fixed reference the brows move against.
NOSE_BRIDGE = 6

# --- Thresholds -------------------------------------------------------------
# Mouth aspect ratio: lip gap over mouth width. A closed mouth is well under
# 0.1; a clearly open one is above 0.25.
MOUTH_OPEN = 0.22
# A smile widens the mouth relative to its height, so the ratio drops while the
# corners lift. Measured against the neutral ratio for the same face.
SMILE_WIDTH_RATIO = 0.42
# Eye aspect ratio: lid gap over eye width. A blink lands well below 0.2.
EYES_CLOSED = 0.18
EYES_WIDE = 0.36
# Brow height over eye height. Lower than the face's own neutral means lowered.
BROW_RAISED = 1.75
BROW_LOWERED = 1.15
# A smile lifts the mouth corners above the lip centre by this much of the mouth
# width, which separates a smile from a flat mouth.
SMILE_CORNER_LIFT = 0.035
# How far the head must turn, as a fraction of face width, to count as facing
# away from the camera.
HEAD_TURN = 0.22
# How many frames of history a per-face baseline needs before it is trusted.
BASELINE_FRAMES = 8


def _distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _midpoint(a, b):
    class _Point:
        x = (a.x + b.x) / 2
        y = (a.y + b.y) / 2
        z = (getattr(a, "z", 0.0) + getattr(b, "z", 0.0)) / 2

    return _Point()


def read_face(landmarks, baseline: dict | None = None) -> tuple[list[Expression], dict[str, float]]:
    """Expressions visible on one face, and how strongly each reads.

    `baseline` is this face's own neutral measurements from earlier frames.
    Comparing against the same face's neutral is what makes a wide mouth a
    smile rather than simply a wide face.
    """
    points = landmarks.landmark
    strengths: dict[str, float] = {}

    mouth_width = _distance(points[MOUTH_LEFT], points[MOUTH_RIGHT])
    if mouth_width <= 1e-6:
        return [], strengths
    lip_gap = _distance(points[UPPER_LIP], points[LOWER_LIP])
    mouth_ratio = lip_gap / mouth_width

    # Mouth corners above the lip centre is the geometric signature of a smile.
    lip_centre = _midpoint(points[UPPER_LIP], points[LOWER_LIP])
    corner_y = (points[MOUTH_LEFT].y + points[MOUTH_RIGHT].y) / 2
    # Image y grows downward, so a corner higher than the centre is a smaller y.
    corner_lift = (lip_centre.y - corner_y) / mouth_width

    neutral_width = (baseline or {}).get("mouth_width")
    width_gain = (mouth_width / neutral_width) if neutral_width else 1.0

    if mouth_ratio > MOUTH_OPEN:
        strengths[Expression.MOUTH_OPEN.value] = min(1.0, (mouth_ratio - MOUTH_OPEN) / 0.25 + 0.4)

    smile = max(corner_lift / SMILE_CORNER_LIFT, (width_gain - 1.0) / 0.12)
    if smile > 1.0 and mouth_ratio < MOUTH_OPEN:
        strengths[Expression.SMILE_SHAPE.value] = min(1.0, smile / 2.5)

    # Eyes.
    left_ratio = _eye_ratio(points, LEFT_EYE)
    right_ratio = _eye_ratio(points, RIGHT_EYE)
    eye_ratio = (left_ratio + right_ratio) / 2
    neutral_eye = (baseline or {}).get("eye_ratio")
    if eye_ratio < EYES_CLOSED:
        strengths[Expression.EYES_CLOSED.value] = min(1.0, (EYES_CLOSED - eye_ratio) / 0.1 + 0.5)
    elif neutral_eye is not None and eye_ratio > neutral_eye * 1.25 and eye_ratio > EYES_WIDE:
        strengths[Expression.EYES_WIDE.value] = min(1.0, (eye_ratio / neutral_eye - 1.25) / 0.4 + 0.4)

    # Brows, measured against the face's own neutral height.
    brow_height = _brow_height(points)
    neutral_brow = (baseline or {}).get("brow_height")
    if neutral_brow is not None and neutral_brow > 1e-6:
        change = brow_height / neutral_brow
        if change > BROW_RAISED / 1.6:
            strengths[Expression.BROW_RAISED.value] = min(1.0, (change - 1.1) / 0.5 + 0.3)
        elif change < BROW_LOWERED / 1.15:
            strengths[Expression.BROW_LOWERED.value] = min(1.0, (1.0 - change) / 0.3 + 0.3)

    expressions = [Expression(name) for name in strengths]
    if not expressions:
        expressions = [Expression.NEUTRAL]
        strengths[Expression.NEUTRAL.value] = 1.0
    return expressions, strengths


def measurements(landmarks) -> dict[str, float]:
    """The raw numbers a baseline is built from."""
    points = landmarks.landmark
    mouth_width = _distance(points[MOUTH_LEFT], points[MOUTH_RIGHT])
    return {
        "mouth_width": mouth_width,
        "mouth_ratio": (_distance(points[UPPER_LIP], points[LOWER_LIP]) / mouth_width)
        if mouth_width > 1e-6
        else 0.0,
        "eye_ratio": (_eye_ratio(points, LEFT_EYE) + _eye_ratio(points, RIGHT_EYE)) / 2,
        "brow_height": _brow_height(points),
    }


def facing(landmarks) -> str:
    """Which way the head is turned, from the nose's offset within the face.

    The nose sits at the centre of the face when it looks at the camera and
    shifts toward the edge as the head turns, so its offset is a usable
    yaw estimate without a 3D model.
    """
    points = landmarks.landmark
    left = points[MOUTH_LEFT]
    right = points[MOUTH_RIGHT]
    nose = points[NOSE_BRIDGE]
    width = abs(right.x - left.x)
    if width < 1e-6:
        return "camera"
    centre = (left.x + right.x) / 2
    offset = (nose.x - centre) / width
    if offset > HEAD_TURN:
        return "right"
    if offset < -HEAD_TURN:
        return "left"
    return "camera"


def _eye_ratio(points, indices) -> float:
    upper, lower, outer, inner = indices
    width = _distance(points[outer], points[inner])
    if width < 1e-6:
        return 0.0
    return _distance(points[upper], points[lower]) / width


def _brow_height(points) -> float:
    """Brow-to-eye distance over eye height, averaged across both sides."""
    left_brow = _midpoint(points[LEFT_BROW[0]], points[LEFT_BROW[1]])
    right_brow = _midpoint(points[RIGHT_BROW[0]], points[RIGHT_BROW[1]])
    left_eye = _midpoint(points[LEFT_EYE[0]], points[LEFT_EYE[1]])
    right_eye = _midpoint(points[RIGHT_EYE[0]], points[RIGHT_EYE[1]])
    eye_height = (_distance(points[LEFT_EYE[0]], points[LEFT_EYE[1]]) + _distance(
        points[RIGHT_EYE[0]], points[RIGHT_EYE[1]]
    )) / 2
    if eye_height < 1e-6:
        return 0.0
    brow = (_distance(left_brow, left_eye) + _distance(right_brow, right_eye)) / 2
    return brow / eye_height


def describe(expressions: list[Expression]) -> str:
    """A short phrase for the HUD, or '' when the face reads neutral."""
    visible = [e for e in expressions if e is not Expression.NEUTRAL]
    if not visible:
        return ""
    names = [e.value.replace("_", " ") for e in visible]
    if len(names) == 1:
        return f"their {names[0].replace('smile shape', 'mouth is smile-shaped')}"
    return "their " + ", ".join(names[:-1]) + " and " + names[-1]
