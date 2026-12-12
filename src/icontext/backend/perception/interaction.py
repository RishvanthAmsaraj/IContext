"""Hand-object interaction: the part that makes IContext more than a detector.

A phone lying on a table looks like a remote to any COCO detector. What makes it
a phone is what someone does with it. This module watches hands and pose
landmarks, scores an action per object, and lets evidence accumulate before a
label changes.

The voting is deliberate. A single frame that looks like "held to ear" proves
nothing, so a reclassification needs many consistent frames, and old votes decay
so a behaviour that stops also stops counting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...contract import Box, Interaction

# A hand further than this from an object's centre is not touching it. Pixels,
# tuned at 640x480 on a laptop webcam; scale by frame width for larger frames.
PROXIMITY_PIXELS = 150
# A hand this close to the nose is at the head: the "phone to ear" cue.
NOSE_PIXELS = 100
# Votes needed before a label changes. At ~30 fps these are roughly half a second.
VOTES_PHONE_TO_EAR = 15
VOTES_TYPING = 20
VOTES_HELD = 10
# Votes decay by one per frame, so evidence of a past action fades.
VOTE_DECAY = 1
# Finger tips below their bases on this many fingers reads as typing.
CURL_THRESHOLD = 3

# What a label may become, and what evidence justifies it.
RECLASSIFICATIONS: dict[tuple[str, Interaction], tuple[str, int]] = {
    ("remote", Interaction.PHONE_TO_EAR): ("cell phone", VOTES_PHONE_TO_EAR),
    ("remote", Interaction.TYPING): ("keyboard", VOTES_TYPING),
    ("cell phone", Interaction.PHONE_TO_EAR): ("cell phone", VOTES_HELD),
    ("remote", Interaction.HOLDING): ("cell phone", VOTES_HELD),
}


@dataclass
class Hand:
    """One detected hand, reduced to what the rules need."""

    center: tuple[float, float]
    curled_fingers: int


@dataclass
class Votes:
    """Accumulated evidence for one object."""

    counts: dict[Interaction, int] = field(
        default_factory=lambda: {i: 0 for i in Interaction}
    )

    def add(self, action: Interaction) -> None:
        self.counts[action] += 1

    def decay(self, action: Interaction) -> None:
        """Age one action's evidence. Only called for actions not seen this frame."""
        self.counts[action] = max(0, self.counts[action] - VOTE_DECAY)

    def clear(self) -> None:
        for action in self.counts:
            self.counts[action] = 0


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify(
    hand: Hand, box: Box, nose: tuple[float, float] | None, scale: float = 1.0
) -> Interaction | None:
    """What one hand is doing to one object, or None if it is not involved.

    `scale` multiplies the pixel thresholds, so the same rules work at any
    frame size.
    """
    if distance(hand.center, box.center) > PROXIMITY_PIXELS * scale:
        return None
    if nose is not None and distance(hand.center, nose) < NOSE_PIXELS * scale:
        return Interaction.PHONE_TO_EAR
    if hand.curled_fingers >= CURL_THRESHOLD:
        return Interaction.TYPING
    return Interaction.HOLDING


class InteractionEngine:
    """Scores hand-object contact and decides when a label should change.

    Feed it every frame with the hands and tracked objects; it returns the
    reclassifications that just became certain, so the caller can log them.
    """

    def __init__(self) -> None:
        self._votes: dict[int, Votes] = {}

    def update(
        self,
        hands: list[Hand],
        objects: dict[int, tuple[str, Box]],
        nose: tuple[float, float] | None,
        scale: float = 1.0,
    ) -> list[tuple[int, str, str, Interaction]]:
        """Fold one frame in. Returns `(track_id, before, after, action)` for
        each label that changed on this frame.

        `scale` multiplies the pixel thresholds, so the same rules work at any
        frame size rather than only at the 640px they were tuned on.
        """
        changed: list[tuple[int, str, str, Interaction]] = []
        observed: set[tuple[int, Interaction]] = set()
        for hand in hands:
            for track_id, (label, box) in objects.items():
                action = classify(hand, box, nose, scale)
                if action is None:
                    continue
                observed.add((track_id, action))
                votes = self._votes.setdefault(track_id, Votes())
                votes.add(action)
                target = RECLASSIFICATIONS.get((label, action))
                if target is None:
                    continue
                new_label, needed = target
                if new_label != label and votes.counts[action] >= needed:
                    changed.append((track_id, label, new_label, action))

        # Only evidence that was *not* seen this frame decays. Decaying an
        # action that is still happening would cancel its own vote and no
        # label could ever change.
        for track_id, votes in self._votes.items():
            for action in votes.counts:
                if (track_id, action) not in observed:
                    votes.decay(action)
        for track_id in list(self._votes):
            if track_id not in objects:
                del self._votes[track_id]
        return changed

    def reset(self) -> None:
        self._votes.clear()
