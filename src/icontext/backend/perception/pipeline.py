"""The frame pipeline: bytes in, a `PresentMessage` and events out.

Every optional stage degrades instead of failing. No pose model, no VLM, no
interaction engine: the pipeline still answers every frame, and `health()`
reports which rungs are live. Nothing optional is allowed to stop startup.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from ...contract import (
    DetectionState,
    EventMessage,
    FrameGeometry,
    PersonState,
    PresentMessage,
)
from ...contract.detector import Detector, DetectorSpec, validate_detections
from ..context import rules
from .interaction import Hand, InteractionEngine
from .stages import DescriberStage, PoseStage
from .tracker import Tracker

log = logging.getLogger(__name__)

# A label must be confirmed for this many frames before it may change. A single
# confident frame is not evidence that an object became something else.
MIN_CONFIRM_FRAMES = 2


@dataclass
class PipelineResult:
    """What one frame produced."""

    present: PresentMessage
    events: list[EventMessage] = field(default_factory=list)


class Pipeline:
    """Runs every stage that is available, in order, for one frame."""

    def __init__(
        self,
        detector: Detector,
        pose: PoseStage | None = None,
        describer: DescriberStage | None = None,
        interaction: InteractionEngine | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        self.detector = detector
        self.pose = pose
        self.describer = describer
        self.interaction = interaction
        self.tracker = tracker or Tracker()
        self._frames = 0
        self._start = time.monotonic()

    @property
    def spec(self) -> DetectorSpec:
        return self.detector.spec

    @property
    def frames(self) -> int:
        return self._frames

    def health(self) -> dict[str, str]:
        """Which optional stages are live. Drives the HUD's status pill."""
        return {
            "detector": self.spec.model,
            "pose": getattr(self.pose, "name", "off") if self.pose else "off",
            "describer": getattr(self.describer, "name", "off") if self.describer else "off",
            "interaction": "on" if self.interaction else "off",
            "frames": str(self._frames),
        }

    def process(self, image: bytes, geometry: FrameGeometry, ts: int) -> PipelineResult:
        """Analyse one frame. Never raises for a bad frame: it answers instead.

        The client counts frames in flight and waits for an answer to each one,
        so returning a `present` with no detections is always better than
        letting the socket go quiet.
        """
        started = time.perf_counter()
        events: list[EventMessage] = []

        try:
            raw = self.detector.detect(image)
        except Exception as exc:  # noqa: BLE001 - a bad frame must not kill the session
            log.warning("detector failed on a frame: %s", exc)
            return PipelineResult(
                present=PresentMessage(
                    ts=ts,
                    geometry=geometry,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                )
            )

        detections = validate_detections(raw, self.spec)
        self._frames += 1
        now = time.monotonic()

        hands: list[Hand] = []
        nose: tuple[float, float] | None = None
        people: list[PersonState] = []
        has_face = False

        if self.pose is not None:
            try:
                pose_result = self.pose.analyse(image)
                hands = pose_result.hands
                nose = pose_result.nose
                has_face = pose_result.has_face
                people = pose_result.people
            except Exception as exc:  # noqa: BLE001
                log.warning("pose stage failed on a frame: %s", exc)

        tracks = self.tracker.update(detections, now)
        by_id = {track.track_id: track for track in tracks if track.track_id is not None}

        if self.interaction is not None and hands:
            # The pixel thresholds were tuned at 640px wide; scale them so the
            # same rules hold at any frame size.
            scale = geometry.frame_width / 640
            objects = {
                track_id: (track.label, track.box)
                for track_id, track in by_id.items()
                if track.label != "person"
            }
            for track_id, before, after, action in self.interaction.update(
                hands, objects, nose, scale
            ):
                track = by_id.get(track_id)
                if track is None:
                    continue
                track.display_name = after
                track.reclassified = True
                track.reason = action.value
                events.append(
                    EventMessage(
                        kind="reclassify",
                        ts=time.time(),
                        track_id=track_id,
                        before=before,
                        after=after,
                        reason=action.value,
                    )
                )

        out = [track.as_detection() for track in tracks]
        names = [d.display_name for d in out if d.state is not DetectionState.UNKNOWN]
        context = rules.describe(names, [p.description for p in people], has_face)

        return PipelineResult(
            present=PresentMessage(
                ts=ts,
                geometry=geometry,
                detections=out,
                people=people,
                objects=sorted(set(names)),
                context=context,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            ),
            events=events,
        )

    def describe(self, image: bytes, detailed: bool = True) -> tuple[str, list[str]]:
        """Ask the VLM what it sees. Returns ('', []) when there is no VLM."""
        if self.describer is None:
            return "", []
        return self.describer.describe(image, detailed=detailed)

    def reset(self) -> None:
        self.tracker.clear()
        if self.interaction is not None:
            self.interaction.reset()
        self._frames = 0
        self._start = time.monotonic()
