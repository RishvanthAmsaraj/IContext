"""Tracker behaviour: identity across frames, and the never-a-wrong-label policy."""

from __future__ import annotations

import pytest

from icontext.contract import Box, DetectionState
from icontext.contract.detector import DetectorSpec
from icontext.contract.fakes import FAKE_SPEC, make_detection
from icontext.backend.perception.tracker import DEFAULT_MARGIN, Tracker, decide


def confirmed(label="laptop", track_id=1, box=None, confidence=0.9):
    return make_detection(label=label, confidence=confidence, box=box, track_id=track_id)


# --- decide(): the policy ----------------------------------------------------


def test_confident_and_unambiguous_is_named():
    label, state, _ = decide([("laptop", 0.9), ("tv", 0.3)], FAKE_SPEC)
    assert label == "laptop"
    assert state is DetectionState.CONFIRMED


def test_close_runner_up_is_not_guessed():
    """Two candidates within the margin must produce silence, not a coin flip."""
    label, state, reason = decide([("laptop", 0.80), ("tv", 0.78)], FAKE_SPEC)
    assert label is None
    assert state is DetectionState.TENTATIVE
    assert "ambiguous" in reason


def test_exactly_at_the_margin_is_refused():
    """The margin is a floor, not a hint: landing on it is not enough."""
    label, state, _ = decide(
        [("laptop", 0.90), ("tv", 0.90 - DEFAULT_MARGIN)], FAKE_SPEC
    )
    assert label is None
    assert state is DetectionState.TENTATIVE


def test_below_confirm_threshold_is_tentative_not_named():
    label, state, _ = decide([("laptop", FAKE_SPEC.confirm_threshold - 0.01)], FAKE_SPEC)
    assert label is None
    assert state is DetectionState.TENTATIVE


def test_below_tentative_threshold_is_unknown():
    label, state, _ = decide([("laptop", FAKE_SPEC.tentative_threshold - 0.01)], FAKE_SPEC)
    assert label is None
    assert state is DetectionState.UNKNOWN


def test_no_candidates_is_unknown():
    label, state, reason = decide([], FAKE_SPEC)
    assert label is None
    assert state is DetectionState.UNKNOWN
    assert reason == "no candidates"


def test_single_candidate_needs_no_margin():
    label, state, _ = decide([("laptop", 0.7)], FAKE_SPEC)
    assert label == "laptop"
    assert state is DetectionState.CONFIRMED


# --- Tracker: identity across frames ----------------------------------------


def test_same_id_keeps_one_track():
    tracker = Tracker()
    first = tracker.update([confirmed()], 0.0)
    second = tracker.update([confirmed()], 0.1)
    assert len(first) == len(second) == 1
    assert first[0].track_id == second[0].track_id == 1


def test_a_missed_frame_does_not_erase_the_tag():
    """One dropout must not blank the HUD; the track is held, not forgotten."""
    tracker = Tracker(max_lost_frames=30)
    tracker.update([confirmed()], 0.0)
    held = tracker.update([], 0.033)
    assert len(held) == 1, "a single missed frame should keep the track alive"


def test_a_track_is_forgotten_after_max_lost_frames():
    tracker = Tracker(max_lost_frames=3)
    tracker.update([confirmed()], 0.0)
    for i in range(1, 4):
        assert len(tracker.update([], i * 0.033)) == 1, f"still held at frame {i}"
    assert tracker.update([], 4 * 0.033) == []


def test_untracked_detections_are_ignored():
    """A detection with no ID cannot be followed, so it must not create a track."""
    tracker = Tracker()
    assert tracker.update([make_detection(track_id=None)], 0.0) == []


def test_sticky_label_survives_an_unsure_frame():
    """A label confirmed a moment ago must not flicker to unsure."""
    tracker = Tracker(sticky_seconds=2.0)
    tracker.update([confirmed(confidence=0.9)], 0.0)
    unsure = make_detection(label="laptop", confidence=0.4, track_id=1)
    tracks = tracker.update([unsure], 0.2)
    assert tracks[0].state is DetectionState.CONFIRMED
    assert tracks[0].display_name == "laptop"


def test_sticky_label_expires():
    tracker = Tracker(sticky_seconds=1.0)
    tracker.update([confirmed(confidence=0.9)], 0.0)
    unsure = make_detection(label="laptop", confidence=0.4, track_id=1)
    tracks = tracker.update([unsure], 5.0)
    assert tracks[0].state is not DetectionState.CONFIRMED


def test_sticky_label_breaks_when_the_object_jumps():
    """A box that teleports is a different object, so the label must not follow."""
    tracker = Tracker(sticky_seconds=5.0, sticky_distance=0.6)
    tracker.update([confirmed(box=Box(x=0, y=0, width=100, height=100))], 0.0)
    far = make_detection(
        label="laptop", confidence=0.4, track_id=1, box=Box(x=900, y=900, width=100, height=100)
    )
    tracks = tracker.update([far], 0.1)
    assert tracks[0].state is not DetectionState.CONFIRMED


def test_a_returning_object_reclaims_its_history():
    """After being lost, the same label coming back keeps its reclassification."""
    tracker = Tracker(max_lost_frames=2, reidentify_frames=30)
    reclassified = make_detection(label="remote", confidence=0.9, track_id=1, display_name="cell phone")
    tracker.update([reclassified], 0.0)
    for i in range(1, 6):
        tracker.update([], i * 0.033)
    # Comes back under a new track ID, as it would after an occlusion.
    returning = make_detection(label="remote", confidence=0.9, track_id=99)
    tracks = tracker.update([returning], 1.0)
    assert len(tracks) == 1
    assert tracks[0].display_name == "cell phone"
    assert tracks[0].track_id == 99, "the reclaimed track adopts the detector's new ID"


def test_history_is_not_reclaimable_forever():
    """A long-gone object is a new object; its old label must not resurrect."""
    tracker = Tracker(max_lost_frames=2, reidentify_frames=5)
    tracker.update(
        [make_detection(label="remote", confidence=0.9, track_id=1, display_name="cell phone")], 0.0
    )
    for i in range(1, 20):
        tracker.update([], i * 0.033)
    tracks = tracker.update([make_detection(label="remote", confidence=0.9, track_id=99)], 1.0)
    assert tracks[0].display_name == "remote"


def test_a_different_label_does_not_reclaim_a_lost_track():
    tracker = Tracker(max_lost_frames=2, reidentify_frames=30)
    tracker.update([confirmed(label="laptop", track_id=1)], 0.0)
    for i in range(1, 6):
        tracker.update([], i * 0.033)
    tracks = tracker.update([confirmed(label="cup", track_id=99)], 1.0)
    assert tracks[0].display_name == "cup"


def test_clear_drops_everything():
    tracker = Tracker()
    tracker.update([confirmed()], 0.0)
    tracker.clear()
    assert tracker.tracks == {}


def test_spec_rejects_unordered_thresholds():
    """A floor above the tentative threshold would make tentative unreachable."""
    with pytest.raises(ValueError, match="thresholds must satisfy"):
        DetectorSpec(
            model="bad",
            labels=("a",),
            confidence_floor=0.9,
            tentative_threshold=0.4,
            confirm_threshold=0.6,
        )
