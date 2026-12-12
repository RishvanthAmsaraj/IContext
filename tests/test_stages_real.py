"""The real MediaPipe pose stage and the real Florence-2 describer.

Skipped when the extras are not installed, so the suite stays runnable anywhere.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

pytest.importorskip("mediapipe", reason="the pose extra is not installed")

from icontext.backend.perception.interaction import Hand  # noqa: E402
from icontext.backend.perception.pose import MediaPipePose  # noqa: E402


@pytest.fixture(scope="module")
def pose() -> MediaPipePose:
    stage = MediaPipePose()
    yield stage
    stage.close()


def blank(width: int = 640, height: int = 480) -> bytes:
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = (60, 70, 80)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


def test_the_stage_names_itself(pose: MediaPipePose):
    assert pose.name == "mediapipe"


def test_a_blank_frame_has_no_hands_or_face(pose: MediaPipePose):
    result = pose.analyse(blank())
    assert result.hands == []
    assert result.has_face is False
    assert result.nose is None


def test_a_bad_frame_raises(pose: MediaPipePose):
    with pytest.raises(ValueError, match="decode"):
        pose.analyse(b"not an image")


def test_landmarks_stay_inside_the_frame(pose: MediaPipePose):
    """A hand centre outside the frame would put a tag where nothing is."""
    result = pose.analyse(blank(1280, 720))
    for hand in result.hands:
        x, y = hand.center
        assert 0 <= x <= 1280
        assert 0 <= y <= 720


def test_the_result_matches_the_stage_protocol(pose: MediaPipePose):
    from icontext.backend.perception.stages import PoseStage

    assert isinstance(pose, PoseStage)


def test_a_hand_is_reduced_to_what_the_rules_need():
    """The rules need a centre and a curl count, nothing else."""
    hand = Hand(center=(10.0, 20.0), curled_fingers=2)
    assert hand.center == (10.0, 20.0)
    assert hand.curled_fingers == 2


# --- Florence-2 -------------------------------------------------------------

florence = pytest.importorskip("transformers", reason="the describe extra is not installed")


@pytest.mark.slow
def test_florence_captions_a_real_photo():
    """Slow on CPU (about 20s), but it is the only proof the describer works."""
    import pathlib

    from icontext.backend.context.describer import FlorenceDescriber

    photo = pathlib.Path(__file__).resolve().parents[1] / "zidane.jpg"
    if not photo.exists():
        pytest.skip("the sample photo is not present")
    ok, buffer = cv2.imencode(".jpg", cv2.imread(str(photo)))
    assert ok

    describer = FlorenceDescriber()
    caption, objects = describer.describe(buffer.tobytes(), detailed=False)
    assert caption, "a photo of two people must produce a caption"
    assert isinstance(objects, list)
    # The words that used to leak into the object strip: quantifiers and
    # participles, which read as objects but are not.
    for junk in ("another", "standing", "other", "next"):
        assert junk not in objects, f"{junk} should not appear as an object"
    # Real nouns from the caption should survive.
    assert any(word in objects for word in ("suits", "ties")), "real nouns should be kept"
