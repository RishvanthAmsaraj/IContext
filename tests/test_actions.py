"""Body reading: posture from geometry, movement from history.

The properties worth pinning are the ones that separate a single frame from a
sequence: a raised hand is not a wave, and standing still is not walking.
"""

from __future__ import annotations

from icontext.backend.perception.actions import BodyReader
from icontext.contract.scene import BodyAction, Movement


class Mark:
    def __init__(self, x: float, y: float, visibility: float = 0.9) -> None:
        self.x, self.y, self.visibility = x, y, visibility


class Landmarks:
    def __init__(self, points: dict[int, tuple[float, float]], hidden: set[int] | None = None):
        hidden = hidden or set()
        self.landmark = [
            Mark(*points.get(i, (0.5, 0.5)), 0.0 if i in hidden else 0.9) for i in range(33)
        ]


# MediaPipe pose indices.
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28


def standing(shift: float = 0.0) -> dict[int, tuple[float, float]]:
    """An upright figure with straight legs. `shift` slides it sideways."""
    return {
        NOSE: (0.50 + shift, 0.10),
        L_SH: (0.44 + shift, 0.20), R_SH: (0.56 + shift, 0.20),
        L_EL: (0.42 + shift, 0.32), R_EL: (0.58 + shift, 0.32),
        L_WR: (0.42 + shift, 0.44), R_WR: (0.58 + shift, 0.44),
        L_HIP: (0.45 + shift, 0.50), R_HIP: (0.55 + shift, 0.50),
        L_KNEE: (0.45 + shift, 0.70), R_KNEE: (0.55 + shift, 0.70),
        L_ANK: (0.45 + shift, 0.92), R_ANK: (0.55 + shift, 0.92),
    }


def sitting(shift: float = 0.0) -> dict[int, tuple[float, float]]:
    """Hips and knees at the same height: a seated posture."""
    points = standing(shift)
    points[L_KNEE] = (0.36 + shift, 0.52)
    points[R_KNEE] = (0.64 + shift, 0.52)
    points[L_ANK] = (0.36 + shift, 0.90)
    points[R_ANK] = (0.64 + shift, 0.90)
    return points


def arms_up(shift: float = 0.0) -> dict[int, tuple[float, float]]:
    points = standing(shift)
    points[L_EL] = (0.40 + shift, 0.10)
    points[R_EL] = (0.60 + shift, 0.10)
    points[L_WR] = (0.40 + shift, 0.00)
    points[R_WR] = (0.60 + shift, 0.00)
    return points


# --- posture ----------------------------------------------------------------


def test_an_upright_figure_with_straight_legs_is_standing():
    reader = BodyReader()
    action, confidence, _, _ = reader.read(Landmarks(standing()), 0.0, 640)
    assert action is BodyAction.STANDING
    assert confidence >= 0.5


def test_bent_knees_read_as_sitting():
    reader = BodyReader()
    action, _, _, _ = reader.read(Landmarks(sitting()), 0.0, 640)
    assert action is BodyAction.SITTING


def test_a_raised_arm_is_reported_rather_than_ignored():
    reader = BodyReader()
    action, _, _, _ = reader.read(Landmarks(arms_up()), 0.0, 640)
    assert action in (BodyAction.ARMS_RAISED, BodyAction.WAVING)


def test_a_single_raised_frame_is_not_a_wave():
    """Waving needs oscillation; one frame of a raised hand is just a raised hand."""
    reader = BodyReader()
    action, _, _, _ = reader.read(Landmarks(arms_up()), 0.0, 640)
    assert action is not BodyAction.WAVING


def test_an_oscillating_raised_hand_is_a_wave():
    reader = BodyReader()
    action = BodyAction.UNKNOWN
    for index in range(14):
        # Alternate the wrists left and right while they stay above the shoulders.
        offset = 0.04 if index % 2 == 0 else -0.04
        points = arms_up()
        points[L_WR] = (0.40 + offset, 0.00)
        points[R_WR] = (0.60 + offset, 0.00)
        action, _, _, _ = reader.read(Landmarks(points), index * 0.1, 640)
    assert action is BodyAction.WAVING


def test_hidden_landmarks_are_not_used():
    """A landmark the model is unsure about must not drive a decision."""
    reader = BodyReader()
    action, confidence, _, _ = reader.read(
        Landmarks(standing(), hidden=set(range(33))), 0.0, 640
    )
    assert action is BodyAction.UNKNOWN
    assert confidence == 0.0


def test_a_degenerate_torso_is_unknown():
    """Shoulders on top of hips leave no body to reason about."""
    points = standing()
    points[L_SH] = points[L_HIP]
    points[R_SH] = points[R_HIP]
    reader = BodyReader()
    action, _, _, _ = reader.read(Landmarks(points), 0.0, 640)
    assert action is BodyAction.UNKNOWN


# --- movement ---------------------------------------------------------------


def test_a_still_figure_reads_still():
    reader = BodyReader()
    for index in range(6):
        _, _, movement, speed = reader.read(Landmarks(standing()), index * 0.1, 640)
    assert movement is Movement.STILL
    assert speed == 0.0


def test_a_drifting_figure_reads_moving():
    reader = BodyReader()
    movement = Movement.STILL
    for index in range(8):
        _, _, movement, speed = reader.read(Landmarks(standing(shift=index * 0.02)), index * 0.1, 640)
    assert movement in (Movement.MOVING, Movement.FAST)
    assert speed > 0


def test_speed_is_resolution_independent():
    """Landmarks are normalized, so the same motion reads the same at any size."""
    small, large = BodyReader(), BodyReader()
    for index in range(8):
        _, _, small_movement, small_speed = small.read(
            Landmarks(standing(shift=index * 0.02)), index * 0.1, 320
        )
        _, _, large_movement, large_speed = large.read(
            Landmarks(standing(shift=index * 0.02)), index * 0.1, 3840
        )
    assert small_speed == large_speed
    assert small_movement is large_movement


def test_walking_needs_sustained_drift():
    """One sideways step is not walking."""
    reader = BodyReader()
    reader.read(Landmarks(standing()), 0.0, 640)
    action, _, _, _ = reader.read(Landmarks(standing(shift=0.01)), 0.1, 640)
    assert action is not BodyAction.WALKING


def test_reset_clears_history():
    reader = BodyReader()
    for index in range(8):
        reader.read(Landmarks(standing(shift=index * 0.02)), index * 0.1, 640)
    reader.reset()
    _, _, movement, _ = reader.read(Landmarks(standing()), 10.0, 640)
    assert movement is Movement.STILL


def test_two_people_keep_separate_histories():
    """One person's movement must never be read as another's."""
    first, second = BodyReader(), BodyReader()
    for index in range(8):
        first.read(Landmarks(standing(shift=index * 0.03)), index * 0.1, 640)
        second.read(Landmarks(standing()), index * 0.1, 640)
    _, _, first_movement, _ = first.read(Landmarks(standing(shift=0.3)), 1.0, 640)
    _, _, second_movement, _ = second.read(Landmarks(standing()), 1.0, 640)
    assert second_movement is Movement.STILL
    assert first_movement is not Movement.STILL
