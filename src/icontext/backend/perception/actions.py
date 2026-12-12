"""Reading a body from pose geometry over time.

MediaPipe's pose model gives 33 landmarks with a visibility score. This module
turns them into a posture (are they sitting, standing, crouching?) and a
movement (are they still, walking, waving?).

Posture comes from the current frame's geometry. Movement needs history: a
waving hand and a raised hand differ only in whether the wrist oscillates, and
"walking" is a sustained horizontal drift of the hips. Both are decided by
comparing against a short buffer of earlier frames, never by a single frame.
"""

from __future__ import annotations

import math
from collections import deque

from ...contract.scene import BodyAction, Movement

# --- MediaPipe pose landmark indices -----------------------------------------
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

# Below this a landmark is a guess and must not drive a decision.
VISIBLE = 0.5

# --- Thresholds -------------------------------------------------------------
# How many frames of history a person's movement is judged on.
HISTORY = 12
# A knee angle this open means the leg is straight, which is standing.
KNEE_STRAIGHT = 150
# A knee angle this closed, with the hips low, reads as crouching.
KNEE_CROUCH = 100
# Wrist above the shoulder by this fraction of the torso length.
ARM_RAISED = 0.15
# A waving wrist changes direction this many times within the history buffer.
WAVE_REVERSALS = 2
# Wrist extended from the shoulder by this many torso lengths reads as reaching.
REACH_EXTENT = 0.85
# Torso lean, as the horizontal offset of the shoulders over the hips in torso
# lengths. Beyond this the person is leaning rather than upright.
LEAN = 0.28
# Movement, as the fraction of the frame width moved per second.
SPEED_SLOW = 0.02
SPEED_MOVING = 0.10
SPEED_FAST = 0.35


class _Point:
    __slots__ = ("x", "y", "v")

    def __init__(self, x: float, y: float, v: float) -> None:
        self.x, self.y, self.v = x, y, v


def _angle(a: _Point, b: _Point, c: _Point) -> float:
    """The angle at b, in degrees, between the lines to a and to c."""
    ab = (a.x - b.x, a.y - b.y)
    cb = (c.x - b.x, c.y - b.y)
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    norm = math.hypot(*ab) * math.hypot(*cb)
    if norm < 1e-9:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / norm))))


def _torso_length(points: dict[int, _Point]) -> float:
    """Shoulder-to-hip distance, the natural unit for a body in frame."""
    if LEFT_SHOULDER in points and LEFT_HIP in points:
        return math.hypot(
            points[LEFT_SHOULDER].x - points[LEFT_HIP].x,
            points[LEFT_SHOULDER].y - points[LEFT_HIP].y,
        )
    return 0.0


class BodyReader:
    """Reads posture and movement for one person across frames.

    One instance per tracked person, so one person's movement history is never
    mixed with another's.
    """

    def __init__(self, history: int = HISTORY) -> None:
        self._hips: deque[tuple[float, float, float]] = deque(maxlen=history)
        self._left_wrist: deque[tuple[float, float]] = deque(maxlen=history)
        self._right_wrist: deque[tuple[float, float]] = deque(maxlen=history)
        self._history = history

    def read(self, landmarks, now: float, frame_width: int = 1) -> tuple[BodyAction, float, Movement, float]:
        """(action, action_confidence, movement, speed) for this frame.

        Landmarks are MediaPipe's normalized 0..1 coordinates. Because they are
        normalized, every threshold here is resolution-independent: the same
        motion reads the same way in a 320px frame and a 4K one. `frame_width`
        is accepted for interface symmetry and is not needed.
        """
        points = _visible(landmarks)
        if not points:
            return BodyAction.UNKNOWN, 0.0, Movement.STILL, 0.0

        torso = _torso_length(points)
        if torso < 1e-6:
            return BodyAction.UNKNOWN, 0.0, Movement.STILL, 0.0

        movement, speed = self._movement(points, now)
        action, confidence = self._posture(points, torso)
        return action, confidence, movement, speed

    # --- posture ------------------------------------------------------------

    def _posture(self, points: dict[int, _Point], torso: float) -> tuple[BodyAction, float]:
        action, confidence = BodyAction.STANDING, 0.5

        knee = _average_angle(points, (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE))
        if knee is not None:
            if knee < KNEE_CROUCH:
                action, confidence = BodyAction.CROUCHING, _ramp(KNEE_CROUCH - knee, 30)
            elif knee < KNEE_STRAIGHT:
                action, confidence = BodyAction.SITTING, _ramp(KNEE_STRAIGHT - knee, 40)

        # A raised arm overrides a seated or standing posture: what the arms do
        # is more specific than what the legs do.
        raised = self._arms_raised(points, torso)
        if raised:
            if self._is_waving(points):
                return BodyAction.WAVING, min(1.0, 0.6 + 0.1 * raised)
            return BodyAction.ARMS_RAISED, min(1.0, 0.55 + 0.1 * raised)

        if self._is_reaching(points, torso):
            return BodyAction.REACHING, 0.6

        if self._is_leaning(points, torso):
            return BodyAction.LEANING, 0.6

        if action is BodyAction.STANDING and self._is_walking(points):
            return BodyAction.WALKING, 0.65

        return action, confidence

    def _arms_raised(self, points: dict[int, _Point], torso: float) -> int:
        """How many wrists are above the shoulders, 0 to 2."""
        count = 0
        for wrist, shoulder in ((LEFT_WRIST, LEFT_SHOULDER), (RIGHT_WRIST, RIGHT_SHOULDER)):
            # Image y grows downward, so "above" is a smaller y.
            if (
                wrist in points
                and shoulder in points
                and points[shoulder].y - points[wrist].y > ARM_RAISED * torso
            ):
                count += 1
        return count

    def _is_reaching(self, points: dict[int, _Point], torso: float) -> bool:
        """A wrist extended well away from the shoulder, level with it."""
        for wrist, shoulder in ((LEFT_WRIST, LEFT_SHOULDER), (RIGHT_WRIST, RIGHT_SHOULDER)):
            if wrist in points and shoulder in points:
                extent = math.hypot(
                    points[wrist].x - points[shoulder].x, points[wrist].y - points[shoulder].y
                )
                if extent > REACH_EXTENT * torso and abs(points[wrist].y - points[shoulder].y) < 0.5 * torso:
                    return True
        return False

    def _is_leaning(self, points: dict[int, _Point], torso: float) -> bool:
        """Shoulders offset sideways from the hips, by more than a lean's worth."""
        if not {LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP} <= points.keys():
            return False
        shoulder_x = (points[LEFT_SHOULDER].x + points[RIGHT_SHOULDER].x) / 2
        hip_x = (points[LEFT_HIP].x + points[RIGHT_HIP].x) / 2
        return abs(shoulder_x - hip_x) > LEAN * torso

    # --- movement -----------------------------------------------------------

    def _movement(self, points: dict[int, _Point], now: float) -> tuple[Movement, float]:
        hips = _centre(points, LEFT_HIP, RIGHT_HIP)
        if hips is None:
            return Movement.STILL, 0.0
        self._hips.append((hips[0], hips[1], now))
        for wrist, buffer in ((LEFT_WRIST, self._left_wrist), (RIGHT_WRIST, self._right_wrist)):
            if wrist in points:
                buffer.append((points[wrist].x, points[wrist].y))

        if len(self._hips) < 2:
            return Movement.STILL, 0.0
        first = self._hips[0]
        last = self._hips[-1]
        elapsed = last[2] - first[2]
        if elapsed <= 1e-6:
            return Movement.STILL, 0.0
        # MediaPipe landmarks are normalized to 0..1, so a displacement is
        # already a fraction of the frame. Dividing by the frame width again
        # would make speed hundreds of times too small, and every threshold
        # would read as "still".
        speed = math.hypot(last[0] - first[0], last[1] - first[1]) / elapsed

        if speed >= SPEED_FAST:
            return Movement.FAST, speed
        if speed >= SPEED_MOVING:
            return Movement.MOVING, speed
        if speed >= SPEED_SLOW:
            return Movement.SLOW, speed
        return Movement.STILL, speed

    def _is_walking(self, points: dict[int, _Point]) -> bool:
        """Sustained horizontal drift of the hips while upright."""
        if len(self._hips) < 4:
            return False
        first, last = self._hips[0], self._hips[-1]
        elapsed = last[2] - first[2]
        if elapsed <= 1e-6:
            return False
        drift = abs(last[0] - first[0]) / max(1e-6, abs(last[1] - first[1]) + 1e-6)
        return drift > 0.15 and (abs(last[0] - first[0]) / elapsed) > SPEED_SLOW

    def _is_waving(self, points: dict[int, _Point]) -> bool:
        """A raised wrist whose horizontal motion reverses direction repeatedly.

        A hand held up and still is not waving; a hand that swings back and
        forth is. Reversal counting separates the two without a gesture model.
        """
        for buffer in (self._left_wrist, self._right_wrist):
            if len(buffer) < self._history:
                continue
            xs = [p[0] for p in buffer]
            reversals = 0
            direction = 0
            for before, after in zip(xs, xs[1:], strict=False):
                step = after - before
                if abs(step) < 1e-4:
                    continue
                new_direction = 1 if step > 0 else -1
                if direction and new_direction != direction:
                    reversals += 1
                direction = new_direction
            if reversals >= WAVE_REVERSALS:
                return True
        return False

    def reset(self) -> None:
        self._hips.clear()
        self._left_wrist.clear()
        self._right_wrist.clear()


def _visible(landmarks) -> dict[int, _Point]:
    """The landmarks the model is actually confident about, in pixel coords."""
    points: dict[int, _Point] = {}
    for index, mark in enumerate(landmarks.landmark):
        if getattr(mark, "visibility", 0.0) >= VISIBLE:
            points[index] = _Point(mark.x, mark.y, mark.visibility)
    return points


def _average_angle(points: dict[int, _Point], *triples) -> float | None:
    angles = [
        _angle(points[a], points[b], points[c])
        for a, b, c in triples
        if {a, b, c} <= points.keys()
    ]
    return sum(angles) / len(angles) if angles else None


def _centre(points: dict[int, _Point], *indices) -> tuple[float, float] | None:
    present = [points[i] for i in indices if i in points]
    if not present:
        return None
    return (sum(p.x for p in present) / len(present), sum(p.y for p in present) / len(present))


def _ramp(value: float, span: float) -> float:
    """Map a margin past a threshold onto a 0.5 to 1.0 confidence."""
    return max(0.5, min(1.0, 0.5 + value / max(span, 1e-6) * 0.5))


def describe(action: BodyAction, movement: Movement) -> str:
    """A short phrase for the HUD."""
    if action is BodyAction.UNKNOWN:
        return ""
    parts = [action.value.replace("_", " ")]
    if movement in (Movement.MOVING, Movement.FAST):
        parts.append("and moving")
    elif movement is Movement.SLOW:
        parts.append("and shifting")
    return "a person is " + " ".join(parts)
