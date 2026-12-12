"""The frame pipeline: bytes in, a `PresentMessage` and events out.

Two tiers, and the split is the whole design:

* **Fast tier, every frame.** Detection, tracking, pose, face geometry, hand
  interaction and depth. These are cheap enough to run at video rate and
  together produce a full reading of the scene.
* **Escalation tier, on a keyframe.** Florence-2 open-vocabulary detection and
  region captions. These take seconds, so they never touch the hot path; they
  run off the event loop and their results are merged in as a weaker claim.

Every optional stage degrades instead of failing. No pose model, no VLM, no
depth, no interaction engine: the pipeline still answers every frame, and
`health()` reports which rungs are live. Nothing optional is allowed to stop
startup.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from ...contract import (
    DetectionState,
    EventMessage,
    FrameGeometry,
    PresentMessage,
)
from ...contract.detector import Detector, DetectorSpec, validate_detections
from ...contract.scene import PersonRead, SceneEdge, SceneObject
from ..context import reasoning
from . import face as face_geometry
from . import scene_graph
from .actions import BodyReader
from .depth import depth_for_box
from .interaction import Hand, InteractionEngine
from .stages import DescriberStage, PoseStage
from .tracker import Tracker

log = logging.getLogger(__name__)

# How often the slow open-vocabulary tier may run, in seconds. It costs seconds
# per frame, so running it more often than this would starve the fast tier.
ESCALATION_INTERVAL = 12.0


def _as_landmarks(marks):
    """Wrap a list of landmarks so readers can use `.landmark` either way.

    MediaPipe hands back a protobuf with a `.landmark` list; the crop path
    builds a plain list. Both must look the same to everything downstream.
    """
    if marks is None:
        return None
    if hasattr(marks, "landmark"):
        return marks

    class _Landmarks:
        def __init__(self, items):
            self.landmark = items

    return _Landmarks(marks)


@dataclass
class PipelineResult:
    """What one frame produced."""

    present: PresentMessage
    events: list[EventMessage] = field(default_factory=list)
    scene_objects: list[SceneObject] = field(default_factory=list)
    scene_edges: list[SceneEdge] = field(default_factory=list)
    people: list[PersonRead] = field(default_factory=list)


class Pipeline:
    """Runs every stage that is available, in order, for one frame."""

    def __init__(
        self,
        detector: Detector,
        pose: PoseStage | None = None,
        describer: DescriberStage | None = None,
        interaction: InteractionEngine | None = None,
        tracker: Tracker | None = None,
        depth=None,
        open_vocab=None,
    ) -> None:
        self.detector = detector
        self.pose = pose
        self.describer = describer
        self.interaction = interaction
        self.tracker = tracker or Tracker()
        self.depth = depth
        self.open_vocab = open_vocab
        self._frames = 0
        self._start = time.monotonic()
        # Per-person state, keyed by a stable identity. A person's movement
        # history must never be mixed with another's.
        self._bodies: dict[str, BodyReader] = {}
        self._face_baselines: dict[str, dict] = {}
        self._face_counts: dict[str, int] = {}
        self._last_escalation = -ESCALATION_INTERVAL
        self._open_objects: list[SceneObject] = []
        self._depth_cache: dict[int, float] = {}
        self._depth_map = None

    @property
    def spec(self) -> DetectorSpec:
        return self.detector.spec

    @property
    def frames(self) -> int:
        return self._frames

    def _slow_due(self, now: float) -> bool:
        """True when the slow tier may run again.

        Measured from when the last slow pass *finished*, not when it started.
        Measuring from the start means a pass that itself takes longer than the
        interval is due again on the very next frame, so the slow tier would run
        on every frame and starve the fast one.
        """
        return now - self._last_escalation >= ESCALATION_INTERVAL

    def health(self) -> dict[str, str]:
        """Which optional stages are live. Drives the HUD's status pill."""
        return {
            "detector": self.spec.model,
            "pose": getattr(self.pose, "name", "off") if self.pose else "off",
            "describer": getattr(self.describer, "name", "off") if self.describer else "off",
            "interaction": "on" if self.interaction else "off",
            "depth": getattr(self.depth, "name", "off") if self.depth else "off",
            "open_vocab": getattr(self.open_vocab, "name", "off") if self.open_vocab else "off",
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

        # --- pose, hands, faces -------------------------------------------
        hands: list[Hand] = []
        nose: tuple[float, float] | None = None
        bodies: list = []

        if self.pose is not None:
            try:
                # Person boxes let the stage crop to each body, which is how a
                # second person is read at all: MediaPipe's pose model reads
                # one body per image.
                person_boxes = [d.box for d in detections if d.label == "person"]
                pose_result = self.pose.analyse(image, person_boxes)
                hands = pose_result.hands
                nose = pose_result.nose
                bodies = getattr(pose_result, "bodies", None) or []
            except Exception as exc:  # noqa: BLE001
                log.warning("pose stage failed on a frame: %s", exc)

        # --- tracking and reclassification --------------------------------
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

        # --- depth ---------------------------------------------------------
        # Depth costs seconds on a CPU, so it belongs to the slow tier: it is
        # recomputed on a keyframe and cached, never run per frame.
        depths: dict[int, float] = {}
        if self.depth is not None and self._slow_due(now):
            depth_map = self.depth.estimate(image)
            if depth_map is not None:
                self._depth_map = depth_map
                for track in tracks:
                    if track.track_id is None:
                        continue
                    value = depth_for_box(depth_map, track.box)
                    if value is not None:
                        depths[track.track_id] = value
                self._depth_cache = depths
        else:
            depths = dict(self._depth_cache)

        # --- people: posture, movement, face -------------------------------
        people = self._read_people(bodies, now, geometry, depths, hands)

        # --- the scene graph ----------------------------------------------
        scene_objects = scene_graph.build_objects(out, depths)
        scene_objects = self._escalate(image, scene_objects, now)
        edges = scene_graph.relations(
            scene_objects, geometry.frame_width, geometry.frame_height
        )

        names = [d.display_name for d in out if d.state is not DetectionState.UNKNOWN]
        context = reasoning.summarise(scene_objects, edges, people)

        return PipelineResult(
            present=PresentMessage(
                ts=ts,
                geometry=geometry,
                detections=out,
                people=[],
                objects=sorted(set(names)),
                context=context,
                reads=people,
                edges=edges,
                scene=scene_objects,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            ),
            events=events,
            scene_objects=scene_objects,
            scene_edges=edges,
            people=people,
        )

    def _read_people(
        self, bodies, now: float, geometry: FrameGeometry, depths, hands
    ) -> list[PersonRead]:
        """Posture, movement and face for every person in the frame.

        Each person's movement history is keyed on where they stand, so two
        people in one frame never share a history and one person's walking is
        never read as the other's stillness.
        """
        from .actions import describe as describe_body

        reads: list[PersonRead] = []
        for index, body in enumerate(bodies):
            pose_landmarks = _as_landmarks(body.pose)
            if pose_landmarks is None:
                continue
            key = self._person_key(body.box, index)
            reader = self._bodies.setdefault(key, BodyReader())
            action, confidence, movement, speed = reader.read(
                pose_landmarks, now, geometry.frame_width
            )

            expressions: list = []
            strengths: dict[str, float] = {}
            facing = None
            face_landmarks = _as_landmarks(body.face) if body.face is not None else None
            if face_landmarks is not None:
                try:
                    baseline = self._face_baselines.get(key)
                    expressions, strengths = face_geometry.read_face(face_landmarks, baseline)
                    facing = face_geometry.facing(face_landmarks)
                    # Learn this face's neutral from its own quietest frames, so a
                    # wide mouth is read as a smile rather than as a wide face.
                    count = self._face_counts.get(key, 0)
                    if count < face_geometry.BASELINE_FRAMES and not [
                        e for e in expressions if e.value != "neutral"
                    ]:
                        self._face_baselines[key] = face_geometry.measurements(face_landmarks)
                        self._face_counts[key] = count + 1
                except Exception as exc:  # noqa: BLE001
                    log.warning("face reading failed: %s", exc)

            depth_value = self._depth_for_box(body.box)
            read = PersonRead(
                action=action,
                action_confidence=round(confidence, 3),
                movement=movement,
                movement_speed=round(speed, 4),
                expressions=expressions,
                expression_strength={k: round(v, 3) for k, v in strengths.items()},
                facing=facing,
                depth=scene_graph.depth_band(depth_value),
                hands=len(hands),
            )
            if not read.description:
                read = read.model_copy(
                    update={"description": describe_body(action, movement)}
                )
            reads.append(read)
        return reads

    @staticmethod
    def _person_key(box, index: int) -> str:
        """A stable key for a person, so their history follows them.

        Coarse position is used rather than a detector track ID because a crop's
        identity has to survive the detector losing a track for a few frames.
        """
        if box is None:
            return f"person:{index}"
        cx = round((getattr(box, "x", 0) + getattr(box, "width", 0) / 2) / 0.12)
        return f"person:{cx}"

    def _depth_for_box(self, box) -> float | None:
        """Relative depth of a person, sampled from the cached depth map.

        Sampled from the map rather than looked up by track id, because a
        person read from a crop is not tied to any one detector track.
        """
        if box is None or self._depth_map is None:
            return None
        try:
            return depth_for_box(self._depth_map, box)
        except Exception:  # noqa: BLE001 - a bad box must not lose the person
            return None

    def _escalate(self, image: bytes, scene_objects: list[SceneObject], now: float) -> list[SceneObject]:
        """Run the slow open-vocabulary tier at most every ESCALATION_INTERVAL.

        Its results are cached between runs, so a frame that does not trigger a
        new pass still shows the last open-vocabulary findings.
        """
        if self.open_vocab is None:
            return scene_objects
        from .open_vocab import merge_with_detections

        if not self._slow_due(now):
            return merge_with_detections(scene_objects, self._open_objects)
        try:
            from .open_vocab import to_scene_objects

            found = self.open_vocab.detect_all(image)
            self._open_objects = to_scene_objects(found)
            return merge_with_detections(scene_objects, self._open_objects)
        except Exception as exc:  # noqa: BLE001 - an escalation failure loses nothing
            log.warning("open-vocabulary escalation failed: %s", exc)
            return scene_objects
        finally:
            # Marked when the pass ends, so a slow pass cannot make the next
            # frame due immediately.
            self._last_escalation = time.monotonic()

    def describe(self, image: bytes, detailed: bool = True) -> tuple[str, list[str]]:
        """Ask the VLM what it sees. Returns ('', []) when there is no VLM."""
        if self.describer is None:
            return "", []
        return self.describer.describe(image, detailed=detailed)

    def reset(self) -> None:
        self.tracker.clear()
        if self.interaction is not None:
            self.interaction.reset()
        self._bodies.clear()
        self._face_baselines.clear()
        self._face_counts.clear()
        self._open_objects = []
        self._depth_cache = {}
        self._last_escalation = -ESCALATION_INTERVAL
        self._frames = 0
        self._start = time.monotonic()
