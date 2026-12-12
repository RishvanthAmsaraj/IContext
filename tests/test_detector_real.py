"""The real detector and pose stage, against real weights.

These run only when the extras are installed, and skip otherwise. That keeps the
suite runnable on a machine with nothing installed while still catching the
bugs that only appear with real models, which is exactly where the two that
this file guards against lived.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from icontext.contract import DetectionState

pytest.importorskip("ultralytics", reason="the detect extra is not installed")

from icontext.backend.perception.detectors import YoloDetector  # noqa: E402


@pytest.fixture(scope="module")
def detector() -> YoloDetector:
    return YoloDetector()


def frame(width: int = 640, height: int = 480) -> bytes:
    """A synthetic frame with a bright rectangle, as encoded JPEG bytes."""
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = (40, 60, 80)
    cv2.rectangle(image, (100, 100), (300, 300), (200, 200, 200), -1)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


def test_the_detector_declares_the_coco_labels(detector: YoloDetector):
    assert "person" in detector.spec.labels
    assert len(detector.spec.labels) == 80


def test_the_first_frame_of_a_fresh_detector_is_not_empty():
    """Ultralytics' tracker returns nothing on its first call unless the tracker
    is named explicitly, which looks exactly like a model that sees nothing.

    This is the regression that made the detector look broken: the first frame of
    every session silently showed zero objects.
    """
    import pathlib

    photo = pathlib.Path(__file__).resolve().parents[1] / "zidane.jpg"
    if not photo.exists():
        pytest.skip("the sample photo is not present")
    ok, buffer = cv2.imencode(".jpg", cv2.imread(str(photo)))
    assert ok

    fresh = YoloDetector()
    first = fresh.detect(buffer.tobytes())
    assert first, "the very first frame must already produce detections"


def test_a_real_photo_yields_detections(detector: YoloDetector):
    """The end-to-end proof that channel order and the tracker are both right."""
    import pathlib

    photo = pathlib.Path(__file__).resolve().parents[1] / "zidane.jpg"
    if not photo.exists():
        pytest.skip("the sample photo is not present")
    ok, buffer = cv2.imencode(".jpg", cv2.imread(str(photo)))
    assert ok
    detections = detector.detect(buffer.tobytes())
    assert detections, "a photo of two people must produce detections"
    assert any(d.label == "person" for d in detections)


def test_detections_are_inside_the_frame(detector: YoloDetector):
    ok, buffer = cv2.imencode(".jpg", cv2.imread("zidane.jpg"))
    assert ok
    height, width = 720, 1280
    for detection in detector.detect(buffer.tobytes()):
        assert detection.box.x >= 0 and detection.box.y >= 0
        assert detection.box.x + detection.box.width <= width
        assert detection.box.y + detection.box.height <= height


def test_states_follow_the_spec(detector: YoloDetector):
    ok, buffer = cv2.imencode(".jpg", cv2.imread("zidane.jpg"))
    assert ok
    for detection in detector.detect(buffer.tobytes()):
        expected = detector.spec.state_for(detection.confidence)
        assert detection.state == DetectionState(expected)


def test_track_ids_are_stable_across_frames(detector: YoloDetector):
    """The same object in consecutive frames must keep its ID, or the HUD flickers."""
    ok, buffer = cv2.imencode(".jpg", cv2.imread("zidane.jpg"))
    assert ok
    data = buffer.tobytes()
    first = {d.track_id for d in detector.detect(data)}
    second = {d.track_id for d in detector.detect(data)}
    assert first and (first & second), "identical frames must share track IDs"


def test_a_bad_frame_raises_rather_than_returning_nothing(detector: YoloDetector):
    """Garbage in must be an error, not an empty result that looks like a clean scene."""
    with pytest.raises(ValueError, match="decode"):
        detector.detect(b"this is not an image")


def test_detections_survive_validation(detector: YoloDetector):
    """Anything the detector emits must pass the contract's own validator."""
    from icontext.contract.detector import validate_detections

    ok, buffer = cv2.imencode(".jpg", cv2.imread("zidane.jpg"))
    assert ok
    raw = detector.detect(buffer.tobytes())
    assert len(validate_detections(raw, detector.spec)) == len(raw)
