"""A scene graph: what is in the frame, and how the parts relate.

This is what replaces a rule table. Six hardcoded rules can say "a keyboard and
a mouse make a workstation"; they cannot say "a person is holding a phone to
their ear, facing the camera, with a laptop to their left and a window behind
them". A graph can, because it stores the relations rather than pre-baked
conclusions, and any number of questions can be asked of it afterwards.

Relations are computed from geometry, so they are cheap and explainable: a
relation can always be traced back to the two boxes and one threshold that
produced it.
"""

from __future__ import annotations

import math

from ...contract.geometry import Box
from ...contract.scene import DepthBand, Relation, SceneEdge, SceneObject

# Two boxes count as overlapping past this intersection-over-union.
OVERLAP = 0.12
# Gap between the *edges* of two boxes, as a fraction of the frame, below which
# they are "near". Measured edge to edge because two large boxes side by side
# have centres far apart and nothing between them.
NEAR = 0.15
# Edge gap beyond which two things are far from each other.
FAR = 0.40
# Depth difference, in relative depth units, that separates "in front" from
# "behind". Relative depth is not metric, so the band is coarse by necessity.
DEPTH_SEPARATION = 0.12


def build_objects(detections, depths: dict[int, float] | None = None) -> list[SceneObject]:
    """Scene nodes from the frame's detections.

    `depths` maps a track ID to its relative depth, where a larger number is
    further away. Detections without one are assumed to be at mid depth.
    """
    objects: list[SceneObject] = []
    for detection in detections:
        depth = (depths or {}).get(detection.track_id)
        objects.append(
            SceneObject(
                id=f"obj:{detection.track_id if detection.track_id is not None else detection.label}",
                label=detection.label,
                display_name=detection.display_name,
                confidence=detection.confidence,
                box=detection.box.model_dump(),
                depth=depth_band(depth),
                source="detector",
            )
        )
    return objects


def depth_band(depth: float | None) -> DepthBand:
    """A coarse band from a relative depth value.

    Monocular depth is relative, not metric, so the output is a band rather
    than a distance in metres. Claiming "2.3 m away" from a single camera would
    be false precision.
    """
    if depth is None:
        return DepthBand.MID
    if depth > 0.75:
        return DepthBand.VERY_NEAR
    if depth > 0.55:
        return DepthBand.NEAR
    if depth > 0.3:
        return DepthBand.MID
    return DepthBand.FAR


def relations(objects: list[SceneObject], frame_width: int, frame_height: int) -> list[SceneEdge]:
    """Every spatial relation worth stating between the scene's objects."""
    edges: list[SceneEdge] = []
    for i, subject in enumerate(objects):
        for target in objects[i + 1 :]:
            a = _box(subject.box)
            b = _box(target.box)
            if a is None or b is None:
                continue
            edges.extend(_pair(a, b, subject, target, frame_width, frame_height))
    return edges


def _pair(
    a: Box,
    b: Box,
    subject: SceneObject,
    target: SceneObject,
    frame_width: int,
    frame_height: int,
) -> list[SceneEdge]:
    edges: list[SceneEdge] = []
    ax, ay = a.center
    bx, by = b.center
    gap_x = abs(ax - bx) / max(frame_width, 1)
    gap_y = abs(ay - by) / max(frame_height, 1)

    # Left and right are symmetric, so both directions are stated.
    if gap_x > 0.04:
        if ax < bx:
            edges.append(SceneEdge(subject=subject.id, relation=Relation.LEFT_OF, target=target.id))
            edges.append(SceneEdge(subject=target.id, relation=Relation.RIGHT_OF, target=subject.id))
        else:
            edges.append(SceneEdge(subject=subject.id, relation=Relation.RIGHT_OF, target=target.id))
            edges.append(SceneEdge(subject=target.id, relation=Relation.LEFT_OF, target=subject.id))

    if gap_y > 0.04:
        # Image y grows downward, so a smaller y is higher in the frame.
        if ay < by:
            edges.append(SceneEdge(subject=subject.id, relation=Relation.ABOVE, target=target.id))
            edges.append(SceneEdge(subject=target.id, relation=Relation.BELOW, target=subject.id))
        else:
            edges.append(SceneEdge(subject=subject.id, relation=Relation.BELOW, target=target.id))
            edges.append(SceneEdge(subject=target.id, relation=Relation.ABOVE, target=subject.id))

    overlap = a.iou(b)
    if overlap > OVERLAP:
        edges.append(
            SceneEdge(
                subject=subject.id,
                relation=Relation.OVERLAPPING,
                target=target.id,
                strength=min(1.0, overlap * 3),
            )
        )
    else:
        # Nearness is about the space between the two things, not between their
        # centres. Two large boxes touching edge to edge have centres far apart
        # but nothing between them, and centre distance would call them distant.
        edge_gap_x = max(0, max(a.x, b.x) - min(a.right, b.right)) / max(frame_width, 1)
        edge_gap_y = max(0, max(a.y, b.y) - min(a.bottom, b.bottom)) / max(frame_height, 1)
        edge_gap = max(edge_gap_x, edge_gap_y)
        if edge_gap < NEAR:
            edges.append(
                SceneEdge(
                    subject=subject.id,
                    relation=Relation.NEAR,
                    target=target.id,
                    strength=1.0 - edge_gap / NEAR,
                )
            )
        elif edge_gap > FAR:
            edges.append(SceneEdge(subject=subject.id, relation=Relation.FAR_FROM, target=target.id))

    # Depth ordering only means something when the two are not side by side:
    # a depth map cannot reliably order two things at the same image position.
    depth_order = _depth_order(subject, target)
    if depth_order is not None:
        nearer, further, difference = depth_order
        edges.append(
            SceneEdge(
                subject=nearer,
                relation=Relation.IN_FRONT_OF,
                target=further,
                strength=min(1.0, difference / DEPTH_SEPARATION),
            )
        )
        edges.append(SceneEdge(subject=further, relation=Relation.BEHIND, target=nearer))
    return edges


def _depth_order(subject: SceneObject, target: SceneObject):
    """(nearer id, further id, difference) or None when depth cannot decide."""
    rank = {
        DepthBand.VERY_NEAR: 0,
        DepthBand.NEAR: 1,
        DepthBand.MID: 2,
        DepthBand.FAR: 3,
    }
    a, b = rank[subject.depth], rank[target.depth]
    if abs(a - b) < 1:
        return None
    nearer, further = (subject, target) if a < b else (target, subject)
    return nearer.id, further.id, abs(a - b) * DEPTH_SEPARATION


def _box(data: dict) -> Box | None:
    try:
        return Box(**data)
    except Exception:  # noqa: BLE001 - a malformed box must not break the graph
        return None


def neighbours(edges: list[SceneEdge], node_id: str, relation: Relation | None = None) -> list[str]:
    """Everything related to a node, optionally filtered by relation."""
    return [
        edge.target
        for edge in edges
        if edge.subject == node_id and (relation is None or edge.relation is relation)
    ]


def describe_pair(subject: SceneObject, edge: SceneEdge, target: SceneObject) -> str:
    """One relation as a readable phrase."""
    verbs = {
        Relation.LEFT_OF: "is to the left of",
        Relation.RIGHT_OF: "is to the right of",
        Relation.ABOVE: "is above",
        Relation.BELOW: "is below",
        Relation.NEAR: "is near",
        Relation.FAR_FROM: "is far from",
        Relation.OVERLAPPING: "overlaps",
        Relation.IN_FRONT_OF: "is in front of",
        Relation.BEHIND: "is behind",
    }
    return f"the {subject.display_name} {verbs[edge.relation]} the {target.display_name}"


def distance_between(a: Box, b: Box, frame_width: int) -> float:
    """Centre distance as a fraction of the frame width."""
    ax, ay = a.center
    bx, by = b.center
    return math.hypot(ax - bx, ay - by) / max(frame_width, 1)
