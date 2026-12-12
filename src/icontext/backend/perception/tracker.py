"""Identity across frames, and the policy that decides when to trust a label.

Two separate jobs live here:

* `Tracker` keeps a stable identity for an object across frames, so a box that
  flickers, is briefly occluded, or loses its track ID keeps its history. This
  is what lets the reclassification engine accumulate evidence.
* `decide()` is the never-a-wrong-label policy: a name is only shown when the
  detector is confident *and* the runner-up is clearly worse. Ambiguity is
  silent, never a guess.

The stickiness rule matters for how the HUD feels. A tag that blinks out every
time the detector hesitates reads as broken even when it is accurate, so a label
held recently survives a few uncertain frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...contract import Box, Detection, DetectionState
from ...contract.detector import DetectorSpec

# A detection unseen for this many frames stops being drawn. About a second at 30 fps.
MAX_LOST_FRAMES = 30
# How long a gone object's history stays reclaimable, so one that reappears after
# a brief occlusion keeps its identity. Longer than the draw window on purpose:
# a tag should not linger on screen long after the object left, but the history
# is still worth having if it comes back. About three seconds at 30 fps.
REIDENTIFY_FRAMES = 90
# A label confirmed within this many seconds survives ambiguous frames.
STICKY_SECONDS = 2.0
# A returning detection only re-attaches to a lost track if its centre moved
# less than this many of its own widths. Bigger than that and it is a new object.
STICKY_DISTANCE = 0.6
# The runner-up must be at least this much less confident than the winner.
DEFAULT_MARGIN = 0.12


@dataclass
class Track:
    """One object the pipeline is following."""

    track_id: int
    label: str
    display_name: str
    box: Box
    confidence: float
    state: DetectionState
    frames_lost: int = 0
    last_seen: float = 0.0
    last_confirmed: float = -math.inf
    reclassified: bool = False
    reason: str | None = None
    votes: dict[str, int] = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        return self.box.center

    def as_detection(self) -> Detection:
        return Detection(
            track_id=self.track_id,
            label=self.label,
            display_name=self.display_name,
            confidence=round(self.confidence, 3),
            box=self.box,
            state=self.state,
            reclassified=self.reclassified,
        )


def decide(
    candidates: list[tuple[str, float]],
    spec: DetectorSpec,
    margin: float = DEFAULT_MARGIN,
) -> tuple[str | None, DetectionState, str]:
    """Pick a label, or decline to.

    `candidates` is `(label, confidence)` for every detection overlapping the
    region in question. Returns `(label or None, state, reason)`.

    The margin rule is the point: if the best and second-best are close, the
    honest answer is that we do not know, and a system that guesses here is
    worse than one that stays quiet.
    """
    if not candidates:
        return None, DetectionState.UNKNOWN, "no candidates"

    best_label, best_conf = max(candidates, key=lambda c: c[1])
    if best_conf < spec.tentative_threshold:
        return None, DetectionState.UNKNOWN, f"below tentative threshold ({best_conf:.2f})"

    if best_conf < spec.confirm_threshold:
        return None, DetectionState.TENTATIVE, f"below confirm threshold ({best_conf:.2f})"

    runner_up = max((c for label, c in candidates if label != best_label), default=0.0)
    # The gap must exceed the margin, not merely reach it, and a hair of
    # tolerance absorbs float error: two floats exactly `margin` apart can
    # subtract a few ulps short and would otherwise look unambiguous.
    if best_conf - runner_up <= margin + 1e-9:
        return None, DetectionState.TENTATIVE, (
            f"ambiguous: {best_label} {best_conf:.2f} vs runner-up {runner_up:.2f}"
        )

    return best_label, DetectionState.CONFIRMED, "confident and unambiguous"


class Tracker:
    """Follows objects across frames and holds labels through uncertainty.

    Call `update()` once per frame with that frame's detections and a monotonic
    clock. It returns the tracks that are currently live.
    """

    def __init__(
        self,
        max_lost_frames: int = MAX_LOST_FRAMES,
        sticky_seconds: float = STICKY_SECONDS,
        sticky_distance: float = STICKY_DISTANCE,
        reidentify_frames: int = REIDENTIFY_FRAMES,
    ) -> None:
        self._tracks: dict[int, Track] = {}
        self._lost: dict[int, Track] = {}
        self._max_lost = max_lost_frames
        self._sticky_seconds = sticky_seconds
        self._sticky_distance = sticky_distance
        self._reidentify_frames = reidentify_frames

    @property
    def tracks(self) -> dict[int, Track]:
        return self._tracks

    def update(self, detections: list[Detection], now: float) -> list[Track]:
        """Fold one frame's detections into the tracked set.

        Returns every track still being drawn, which includes tracks that were
        missed on this frame but have not been lost long enough to forget. A
        tag that vanishes the instant the detector misses a frame reads as
        broken even when the detector is right.
        """
        seen: set[int] = set()
        for detection in detections:
            track_id = detection.track_id
            if track_id is None:
                continue
            seen.add(track_id)
            existing = self._tracks.get(track_id)
            if existing is None:
                existing = self._reidentify(detection, now)
            if existing is None:
                self._tracks[track_id] = Track(
                    track_id=track_id,
                    label=detection.label,
                    display_name=detection.display_name,
                    box=detection.box,
                    confidence=detection.confidence,
                    state=detection.state,
                    last_seen=now,
                    last_confirmed=now if detection.state is DetectionState.CONFIRMED else -math.inf,
                    reclassified=detection.reclassified,
                )
                continue

            was_confirmed = existing.state is DetectionState.CONFIRMED
            # Keep the previous box: stickiness is judged on how far the object
            # moved, and the box is about to be overwritten.
            previous_box = existing.box
            existing.box = detection.box
            existing.confidence = detection.confidence
            existing.last_seen = now
            existing.frames_lost = 0

            if detection.state is DetectionState.CONFIRMED:
                existing.label = detection.label
                # A reclassification earned earlier survives the detector
                # confirming the same raw label again; only a genuinely new
                # label from the detector clears it.
                if existing.reclassified and detection.display_name == detection.label:
                    pass
                else:
                    existing.display_name = detection.display_name
                    existing.reclassified = detection.reclassified
                existing.state = DetectionState.CONFIRMED
                existing.last_confirmed = now
            elif self._is_sticky(existing, previous_box, detection.box, now):
                # Hold the label we already trust rather than flickering to unsure.
                existing.state = DetectionState.CONFIRMED
            else:
                existing.state = detection.state
                existing.reclassified = False
                if was_confirmed:
                    existing.display_name = existing.label

        self._age(seen)
        return list(self._tracks.values())

    def _is_sticky(self, track: Track, previous: Box, current: Box, now: float) -> bool:
        """True when a recently confirmed label should survive this frame.

        Compares where the object was against where it is now: a box that
        jumped is a different object and must not inherit the label.
        """
        if now - track.last_confirmed > self._sticky_seconds:
            return False
        px, py = previous.center
        cx, cy = current.center
        allowed = self._sticky_distance * max(current.width, previous.width)
        return math.hypot(cx - px, cy - py) <= allowed

    def _reidentify(self, detection: Detection, now: float) -> Track | None:
        """Adopt a lost track's history when the same thing comes back.

        Only same-label tracks are considered, and only the most recently lost
        one. Matching on label alone is coarse, but the alternative (appearance
        embeddings) costs a model we do not want on the hot path.

        The adopted track takes the *new* track ID: the detector has decided
        what this object is called now, and leaving it under the old ID would
        make `_age` treat a visible object as missing.
        """
        if detection.track_id is None:
            return None
        best: Track | None = None
        for lost in self._lost.values():
            if lost.label != detection.label:
                continue
            if best is None or lost.frames_lost < best.frames_lost:
                best = lost
        if best is None:
            return None
        del self._lost[best.track_id]
        best.track_id = detection.track_id
        best.frames_lost = 0
        best.last_seen = now
        self._tracks[best.track_id] = best
        return best

    def _age(self, seen: set[int]) -> None:
        """Count missed frames, and forget a track once it has been gone too long.

        A missed track stays in `_tracks` and keeps being drawn until it exceeds
        `max_lost_frames`; only then does it move to `_lost`, where a returning
        detection can still re-adopt its history for `reidentify_frames` more.

        The two pools are aged in one pass, oldest first, so a track moved into
        `_lost` on this frame is not aged again on the same frame and deleted
        before it can ever be reclaimed.
        """
        for track_id in list(self._lost):
            self._lost[track_id].frames_lost += 1
            if self._lost[track_id].frames_lost > self._reidentify_frames:
                del self._lost[track_id]
        for track_id in list(self._tracks):
            if track_id in seen:
                continue
            track = self._tracks[track_id]
            track.frames_lost += 1
            if track.frames_lost > self._max_lost:
                del self._tracks[track_id]
                self._lost[track_id] = track

    def clear(self) -> None:
        self._tracks.clear()
        self._lost.clear()
