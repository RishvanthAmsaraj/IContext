"""MediaPipe pose, hand and face landmarks.

Reduces a frame to what the rules downstream actually need: where each hand is,
how many fingers are curled, where the nose is, and whether a face is visible.
Everything here is a heuristic on landmark geometry, so the thresholds are
named and commented rather than buried.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ...contract import PersonState
from .interaction import Hand
from .stages import PoseResult

log = logging.getLogger(__name__)

# Landmark indices in MediaPipe's hand model.
WRIST = 0
MIDDLE_FINGER_MCP = 9
FINGER_TIPS = (8, 12, 16, 20)
FINGER_BASES = (5, 9, 13, 17)

# Landmark index in MediaPipe's pose model.
NOSE = 0
LEFT_WRIST = 15
RIGHT_WRIST = 16
# MediaPipe reports a landmark's visibility; below this it is a guess.
VISIBLE = 0.5


class MediaPipePose:
    """Runs pose, hands and face mesh on one frame.

    MediaPipe's legacy `solutions` API is used because the Tasks API needs a
    model file on disk and a delegate that is not available everywhere. The
    legacy API ships its models inside the wheel, which keeps setup to one pip
    install.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
        max_hands: int = 4,
    ) -> None:
        """Confidence defaults to 0.3, not MediaPipe's 0.5.

        At 0.5 the pose model silently fails on anything but a full, unobstructed
        body: a person behind a desk, or cropped at the waist, returns no
        landmarks at all, which looks exactly like nobody being there. Measured
        on a photo of two people framed from the waist up, 0.5 finds nothing and
        0.3 finds both.
        """
        import mediapipe as mp

        self._mp = mp
        self._pose = mp.solutions.pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._hands = mp.solutions.hands.Hands(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            max_num_hands=max_hands,
        )
        self._face = mp.solutions.face_mesh.FaceMesh(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        log.info("MediaPipe pose stage ready")

    @property
    def name(self) -> str:
        return "mediapipe"

    def analyse(self, image: bytes, person_boxes: list | None = None) -> PoseResult:
        """Landmarks for one encoded frame.

        `person_boxes` are the detector's person boxes. Face mesh only finds a
        face that fills a good part of its input, so on a wide shot it finds
        nothing; it is therefore run on a crop around each person's head as well
        as on the whole frame.
        """
        import cv2

        buffer = np.frombuffer(image, np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode the frame as an image")

        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False  # lets MediaPipe skip a copy
        try:
            pose = self._pose.process(rgb)
            hands = self._hands.process(rgb)
            face = self._face.process(rgb)
        finally:
            rgb.flags.writeable = True

        result = PoseResult()
        result.has_face = bool(face.multi_face_landmarks)
        if face.multi_face_landmarks:
            result.face_landmarks = face.multi_face_landmarks[0]

        # A wide shot hides faces from face mesh. Try each person's head region.
        if result.face_landmarks is None and person_boxes:
            result.face_landmarks, result.has_face = self._face_in_boxes(
                frame, person_boxes, height, width
            )

        if hands.multi_hand_landmarks:
            for landmarks in hands.multi_hand_landmarks:
                result.hands.append(_hand(landmarks, width, height))

        if pose.pose_landmarks:
            marks = pose.pose_landmarks.landmark
            result.pose_landmarks = pose.pose_landmarks
            nose = marks[NOSE]
            if nose.visibility > VISIBLE:
                result.nose = (nose.x * width, nose.y * height)
            result.people.append(PersonState(description=_person_state(marks), has_face=result.has_face))

        # One body per person. The whole-frame pass above sees only the most
        # prominent body, so each person's crop is read separately and the
        # landmarks are mapped back into whole-frame coordinates.
        if person_boxes:
            for box in person_boxes:
                body = self._body_in_box(frame, box, height, width)
                if body is not None:
                    result.bodies.append(body)
        if not result.bodies and pose.pose_landmarks:
            # No boxes to crop from: fall back to the single whole-frame body.
            result.bodies.append(
                BodyRead(
                    pose=pose.pose_landmarks.landmark,
                    face=result.face_landmarks.landmark
                    if result.face_landmarks is not None
                    else None,
                    box=None,
                )
            )
        return result

    def close(self) -> None:
        self._pose.close()
        self._hands.close()
        self._face.close()

    def _body_in_box(self, frame, box, height: int, width: int):
        """Read one person's body and face from a crop of their box.

        Coordinates are mapped back into whole-frame normalized space, so
        everything downstream reads one consistent coordinate system whether the
        landmarks came from a crop or from the full frame.
        """
        import cv2

        pad_x = int(getattr(box, "width", 0) * 0.15)
        pad_y = int(getattr(box, "height", 0) * 0.08)
        x1 = int(max(0, getattr(box, "x", 0) - pad_x))
        y1 = int(max(0, getattr(box, "y", 0) - pad_y))
        x2 = int(min(width, getattr(box, "right", width) + pad_x))
        y2 = int(min(height, getattr(box, "bottom", height) + pad_y))
        if x2 - x1 < 32 or y2 - y1 < 32:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        crop_h, crop_w = crop.shape[:2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        try:
            pose = self._pose.process(rgb)
        finally:
            rgb.flags.writeable = True

        if not pose.pose_landmarks:
            return None

        # The face is read from the head region only. Face mesh needs a face
        # that fills much of its input, and in a tall body crop the face is a
        # small part of the picture, so it would find nothing.
        face_marks = self._face_in_region(frame, x1, y1, x2, y2, height, width)

        region = (x1, y1, x2 - x1, y2 - y1, width, height)
        return BodyRead(
            pose=_remap(pose.pose_landmarks.landmark, region),
            # Already in whole-frame coordinates: it was remapped against the
            # head region it was actually found in, not this body region.
            face=face_marks,
            box=box,
        )

    def _face_in_region(self, frame, x1: int, y1: int, x2: int, y2: int, height: int, width: int):
        """Face landmarks for the head at the top of a box, in whole-frame
        coordinates, or None.
        """
        import cv2

        if x2 - x1 < 24 or y2 - y1 < 24:
            return None
        # A head occupies roughly the top third of a person box.
        head_bottom = y1 + int((y2 - y1) * 0.42)
        crop = frame[y1:head_bottom, x1:x2]
        if crop.size == 0:
            return None
        # Upscale small crops: a 150px face is hard for the model, a 300px one
        # is not.
        scale = max(1.0, min(3.0, 320 / max(crop.shape[0], 1)))
        if scale > 1.05:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        try:
            found = self._face.process(rgb)
        finally:
            rgb.flags.writeable = True
        if not found.multi_face_landmarks:
            return None
        head_region = (x1, y1, x2 - x1, head_bottom - y1, width, height)
        return _remap(found.multi_face_landmarks[0].landmark, head_region)

    def _face_in_boxes(self, frame, person_boxes, height: int, width: int):
        """Find a face in the head region of each person box.

        Face mesh needs a face that fills much of its input, so it misses faces
        in a wide shot. Cropping to the top of a person box and upscaling gives
        it the framing it expects. Returns (landmarks, found).
        """
        import cv2

        for box in person_boxes:
            x1 = int(max(0, getattr(box, "x", 0)))
            y1 = int(max(0, getattr(box, "y", 0)))
            x2 = int(min(width, getattr(box, "right", width)))
            y2 = int(min(height, getattr(box, "bottom", height)))
            if x2 - x1 < 24 or y2 - y1 < 24:
                continue
            # A head occupies roughly the top third of a person box.
            head_bottom = y1 + int((y2 - y1) * 0.42)
            crop = frame[y1:head_bottom, x1:x2]
            if crop.size == 0:
                continue
            # Upscale small crops: a 150px face is hard for the model, a 300px
            # one is not.
            scale = max(1.0, min(3.0, 320 / max(crop.shape[0], 1)))
            if scale > 1.05:
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            try:
                found = self._face.process(rgb)
            finally:
                rgb.flags.writeable = True
            if found.multi_face_landmarks:
                return found.multi_face_landmarks[0], True
        return None, False


@dataclass
class _Mark:
    """One landmark. Stands in for MediaPipe's protobuf landmark."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class BodyRead:
    """One person's landmarks, in whole-frame normalized coordinates."""

    pose: list
    face: list | None
    box: object | None


def _remap(landmarks, region) -> list[_Mark]:
    """Move crop-normalized landmarks into whole-frame normalized coordinates.

    A landmark at (u, v) inside a crop that starts at pixel (x, y) and is
    (w, h) wide sits at (x + u*w) / frame_width in the full frame.
    """
    x, y, crop_w, crop_h, frame_w, frame_h = region
    marks = []
    for mark in landmarks:
        marks.append(
            _Mark(
                x=(x + mark.x * crop_w) / max(frame_w, 1),
                y=(y + mark.y * crop_h) / max(frame_h, 1),
                z=getattr(mark, "z", 0.0),
                visibility=getattr(mark, "visibility", 1.0),
            )
        )
    return marks


def _hand(landmarks, width: int, height: int) -> Hand:
    """One hand, reduced to its centre and how many fingers are curled."""
    points = landmarks.landmark
    wrist = points[WRIST]
    middle = points[MIDDLE_FINGER_MCP]
    center = ((wrist.x + middle.x) / 2 * width, (wrist.y + middle.y) / 2 * height)

    curled = 0
    for tip, base in zip(FINGER_TIPS, FINGER_BASES, strict=True):
        # A finger pointing down in the image has its tip below its base. This
        # is true for a curled hand seen from the camera, and false for an open
        # palm, which is the distinction the typing rule needs.
        if points[tip].y > points[base].y:
            curled += 1
    return Hand(center=center, curled_fingers=curled)


def _person_state(marks) -> str:
    """A short phrase describing what the pose landmarks show."""
    nose = marks[NOSE]
    left = marks[LEFT_WRIST]
    right = marks[RIGHT_WRIST]

    if left.y < nose.y and right.y < nose.y:
        return "a person has their hands near their face"
    if left.visibility > VISIBLE and right.visibility > VISIBLE:
        return "a person appears to be interacting with something in front of them"
    return "a person is visible"
