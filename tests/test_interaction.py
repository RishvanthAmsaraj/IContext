"""Hand-object interaction: the reclassification engine.

The point of these tests is that a label change needs accumulated evidence. A
single frame that looks like "held to ear" must never be enough.
"""

from __future__ import annotations

from icontext.backend.perception.interaction import (
    VOTES_PHONE_TO_EAR,
    VOTES_TYPING,
    Hand,
    InteractionEngine,
    classify,
)
from icontext.contract import Box, Interaction


def hand(x=100, y=100, curled=0) -> Hand:
    return Hand(center=(x, y), curled_fingers=curled)


def box_at(x=100, y=100, size=60) -> Box:
    return Box(x=x - size // 2, y=y - size // 2, width=size, height=size)


# --- classify(): one hand, one object ---------------------------------------


def test_a_far_hand_is_not_interacting():
    assert classify(hand(0, 0), box_at(400, 400), None) is None


def test_a_near_hand_with_no_nose_is_holding():
    assert classify(hand(), box_at(), None) is Interaction.HOLDING


def test_a_curled_hand_is_typing():
    assert classify(hand(curled=3), box_at(), None) is Interaction.TYPING


def test_a_hand_at_the_head_is_phone_to_ear():
    """The nose cue wins over typing: a hand at the ear is not typing."""
    assert classify(hand(curled=4), box_at(), (100, 90)) is Interaction.PHONE_TO_EAR


def test_thresholds_scale_with_the_frame():
    """A hand 300px away touches nothing at 640px wide but does at 1280px."""
    far = hand(100, 100)
    target = box_at(400, 100)
    assert classify(far, target, None, scale=1.0) is None
    assert classify(far, target, None, scale=2.0) is Interaction.HOLDING


# --- the engine: evidence must accumulate -----------------------------------


def test_one_frame_never_reclassifies():
    engine = InteractionEngine()
    objects = {1: ("remote", box_at())}
    changed = engine.update([hand()], objects, (100, 90))
    assert changed == []


def test_enough_consistent_frames_reclassify_a_remote_as_a_phone():
    engine = InteractionEngine()
    objects = {1: ("remote", box_at())}
    changed = []
    for _ in range(VOTES_PHONE_TO_EAR + 1):
        changed = engine.update([hand()], objects, (100, 90))
        if changed:
            break
    assert changed, "sustained phone-to-ear should reclassify"
    track_id, before, after, action = changed[0]
    assert (track_id, before, after) == (1, "remote", "cell phone")
    assert action is Interaction.PHONE_TO_EAR


def test_typing_needs_more_evidence_than_phone_to_ear():
    """Typing is the weaker signal, so it has the higher vote threshold."""
    assert VOTES_TYPING > VOTES_PHONE_TO_EAR


def test_sustained_typing_reclassifies_a_remote_as_a_keyboard():
    engine = InteractionEngine()
    objects = {1: ("remote", box_at())}
    changed = []
    for _ in range(VOTES_TYPING + 1):
        changed = engine.update([hand(curled=4)], objects, None)
        if changed:
            break
    assert changed and changed[0][2] == "keyboard"


def test_votes_decay_so_a_stopped_action_stops_counting():
    """Evidence of a past action must fade, or one gesture would label forever."""
    engine = InteractionEngine()
    objects = {1: ("remote", box_at())}
    for _ in range(10):
        engine.update([hand()], objects, (100, 90))
    # The hand goes away for long enough to decay every vote.
    for _ in range(40):
        engine.update([], objects, (100, 90))
    changed = []
    for _ in range(5):
        changed = engine.update([hand()], objects, (100, 90))
    assert changed == [], "decayed votes must not carry over"


def test_a_person_is_never_reclassified():
    engine = InteractionEngine()
    objects = {1: ("person", box_at())}
    changed = []
    for _ in range(VOTES_PHONE_TO_EAR + 5):
        changed = engine.update([hand()], objects, (100, 90))
    assert changed == []


def test_an_unknown_label_is_never_reclassified():
    """The engine only knows the mappings it was given; it must not invent one."""
    engine = InteractionEngine()
    objects = {1: ("banana", box_at())}
    changed = []
    for _ in range(VOTES_PHONE_TO_EAR + 5):
        changed = engine.update([hand()], objects, (100, 90))
    assert changed == []


def test_votes_for_a_vanished_object_are_dropped():
    engine = InteractionEngine()
    for _ in range(10):
        engine.update([hand()], {1: ("remote", box_at())}, (100, 90))
    engine.update([hand()], {}, (100, 90))
    assert engine._votes == {}


def test_reset_clears_everything():
    engine = InteractionEngine()
    for _ in range(10):
        engine.update([hand()], {1: ("remote", box_at())}, (100, 90))
    engine.reset()
    assert engine._votes == {}
