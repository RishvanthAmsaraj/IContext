"""MediaPipe pose, hand and face landmarks.

Reduces a frame to what the rules downstream actually need: where each hand is,
how many fingers are curled, where the nose is, and whether a face is visible.
Everything here is a heuristic on landmark geometry, so the thresholds are
named and commented rather than buried.
"""

from __future__ import annotations

import logging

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
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        max_hands: int = 4,
    ) -> None:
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

    def analyse(self, image: bytes) -> PoseResult:
        """Landmarks for one encoded frame."""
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

        if hands.multi_hand_landmarks:
            for landmarks in hands.multi_hand_landmarks:
                result.hands.append(_hand(landmarks, width, height))

        if pose.pose_landmarks:
            marks = pose.pose_landmarks.landmark
            nose = marks[NOSE]
            if nose.visibility > VISIBLE:
                result.nose = (nose.x * width, nose.y * height)
            result.people.append(PersonState(description=_person_state(marks), has_face=result.has_face))

        return result

    def close(self) -> None:
        self._pose.close()
        self._hands.close()
        self._face.close()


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
