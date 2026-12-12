"""Turning a scene graph into sentences.

This replaces a rule table. A rule can only say what its author thought of in
advance; reading a graph can say what is actually there. The same scene graph
answers "what is this person doing", "what is near them" and "what is furthest
away" without any of those questions being written down beforehand.

Every sentence is generated from a relation that was computed from geometry, so
a claim can always be traced back to the boxes and thresholds behind it.
"""

from __future__ import annotations

from ...contract.scene import (
    BodyAction,
    DepthBand,
    Expression,
    Movement,
    PersonRead,
    Relation,
    SceneEdge,
    SceneObject,
)
from ..perception.scene_graph import neighbours

# Relations worth saying out loud. Left and right are included because where
# something sits in the frame is real information; "far from" is excluded because
# describing two things as distant from each other says almost nothing.
NARRATIVE_RELATIONS = (
    Relation.NEAR,
    Relation.ABOVE,
    Relation.BELOW,
    Relation.IN_FRONT_OF,
    Relation.LEFT_OF,
    Relation.RIGHT_OF,
)

DEPTH_WORDS = {
    DepthBand.VERY_NEAR: "very close to the camera",
    DepthBand.NEAR: "close to the camera",
    DepthBand.MID: "at mid distance",
    DepthBand.FAR: "far from the camera",
}

MOVEMENT_WORDS = {
    Movement.STILL: "still",
    Movement.SLOW: "shifting slightly",
    Movement.MOVING: "moving",
    Movement.FAST: "moving quickly",
    Movement.ENTERING: "coming into view",
    Movement.LEAVING: "leaving the frame",
}


def summarise(
    objects: list[SceneObject],
    edges: list[SceneEdge],
    people: list[PersonRead],
    caption: str | None = None,
) -> str:
    """A readable account of the scene, most important first.

    Order matters: what a person is doing comes before what furniture is where,
    because that is what a viewer wants first.
    """
    parts: list[str] = []

    for person in people:
        parts.append(_person_sentence(person))

    if objects:
        parts.append(_inventory(objects))

    relations = _key_relations(objects, edges)
    if relations:
        parts.append(relations)

    if caption:
        parts.append(caption.strip())

    if not parts:
        return "Nothing recognisable in view."
    return "  ".join(part for part in parts if part)


def _person_sentence(person: PersonRead) -> str:
    """One sentence about a person, from what the geometry actually shows."""
    pieces: list[str] = []
    if person.action is not BodyAction.UNKNOWN:
        pieces.append(person.action.value.replace("_", " "))
    if person.movement is not Movement.STILL:
        pieces.append(MOVEMENT_WORDS.get(person.movement, ""))
    if person.facing and person.facing != "camera":
        pieces.append(f"facing {person.facing}")

    subject = "A person is " + " ".join(p for p in pieces if p) if pieces else "A person is visible"

    detail: list[str] = []
    expression = _expression_phrase(person.expressions)
    if expression:
        detail.append(expression)
    if person.hands:
        detail.append(f"{person.hands} hand{'s' if person.hands != 1 else ''} visible")
    if person.depth is not DepthBand.MID:
        detail.append(DEPTH_WORDS[person.depth])

    if detail:
        return f"{subject}, {', '.join(detail)}."
    return f"{subject}."


def _expression_phrase(expressions: list[Expression]) -> str:
    """What the face is doing, described as a visible shape.

    Never an emotion. "Their mouth is smile-shaped" is a measurement; "they are
    happy" is not something a camera can see.
    """
    visible = [e for e in expressions if e is not Expression.NEUTRAL]
    if not visible:
        return ""
    phrases = {
        Expression.MOUTH_OPEN: "mouth open",
        Expression.SMILE_SHAPE: "mouth in a smile shape",
        Expression.BROW_RAISED: "brows raised",
        Expression.BROW_LOWERED: "brows lowered",
        Expression.EYES_CLOSED: "eyes closed",
        Expression.EYES_WIDE: "eyes wide",
    }
    named = [phrases.get(e, e.value.replace("_", " ")) for e in visible]
    return "with " + " and ".join(named)


def _inventory(objects: list[SceneObject]) -> str:
    """What is in the scene, counted, nearest first."""
    counts: dict[str, int] = {}
    for obj in objects:
        counts[obj.display_name] = counts.get(obj.display_name, 0) + 1
    order = {
        DepthBand.VERY_NEAR: 0,
        DepthBand.NEAR: 1,
        DepthBand.MID: 2,
        DepthBand.FAR: 3,
    }
    nearest = min(objects, key=lambda o: order[o.depth])
    items = [_plural(name, count) for name, count in sorted(counts.items())]
    if len(items) == 1:
        listing = items[0]
    elif len(items) == 2:
        listing = f"{items[0]} and {items[1]}"
    else:
        listing = ", ".join(items[:-1]) + f" and {items[-1]}"
    return f"In view: {listing}. The nearest is the {nearest.display_name}."


def _plural(name: str, count: int) -> str:
    if count == 1:
        return f"one {name}"
    if name.endswith("s") or name.endswith("x"):
        return f"{count} {name}"
    return f"{count} {name}s"


def _key_relations(objects: list[SceneObject], edges: list[SceneEdge]) -> str:
    """The few relations worth saying out loud, strongest first."""
    by_id = {obj.id: obj for obj in objects}
    names = _distinguish(objects)
    stated: list[str] = []
    seen: set[tuple[str, str]] = set()
    ranked = sorted(
        (e for e in edges if e.relation in NARRATIVE_RELATIONS),
        key=lambda e: e.strength,
        reverse=True,
    )
    for edge in ranked:
        subject = by_id.get(edge.subject)
        target = by_id.get(edge.target)
        if subject is None or target is None:
            continue
        # Saying "the person is above the person" is worse than saying nothing:
        # two things with the same name cannot be told apart.
        if names[edge.subject] == names[edge.target]:
            continue
        # Say each pair once, whichever direction reads better.
        key = tuple(sorted((edge.subject, edge.target)))
        if key in seen:
            continue
        seen.add(key)
        if edge.relation is Relation.IN_FRONT_OF:
            stated.append(f"the {names[edge.subject]} is in front of the {names[edge.target]}")
        elif edge.relation is Relation.ABOVE:
            stated.append(f"the {names[edge.subject]} is above the {names[edge.target]}")
        elif edge.relation is Relation.BELOW:
            stated.append(f"the {names[edge.subject]} is below the {names[edge.target]}")
        elif edge.relation is Relation.NEAR:
            stated.append(f"the {names[edge.subject]} is near the {names[edge.target]}")
        elif edge.relation is Relation.LEFT_OF:
            stated.append(f"the {names[edge.subject]} is left of the {names[edge.target]}")
        elif edge.relation is Relation.RIGHT_OF:
            stated.append(f"the {names[edge.subject]} is right of the {names[edge.target]}")
        if len(stated) >= 3:
            break
    if not stated:
        return ""
    return _sentence_list(stated) + "."


def _distinguish(objects: list[SceneObject]) -> dict[str, str]:
    """A name per node that tells duplicates apart.

    Two people in one frame are both "person"; calling them "the person on the
    left" and "the person on the right" is what makes a relation between them
    readable. Position is used because it is the one thing always available.
    """
    groups: dict[str, list[SceneObject]] = {}
    for obj in objects:
        groups.setdefault(obj.display_name, []).append(obj)

    names: dict[str, str] = {}
    for display_name, group in groups.items():
        if len(group) == 1:
            names[group[0].id] = display_name
            continue
        ordered = sorted(group, key=lambda o: o.box.get("x", 0))
        for index, obj in enumerate(ordered):
            if index == 0:
                names[obj.id] = f"{display_name} on the left"
            elif index == len(ordered) - 1:
                names[obj.id] = f"{display_name} on the right"
            else:
                names[obj.id] = f"{display_name} in the middle"
    return names


def _sentence_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0].capitalize()
    return items[0].capitalize() + ", and " + ", ".join(items[1:])


def explain(objects: list[SceneObject], edges: list[SceneEdge], node_id: str) -> list[str]:
    """Everything the graph says about one node, for the "why" panel.

    This is what makes a claim checkable: it lists the relations, not a
    conclusion.
    """
    by_id = {obj.id: obj for obj in objects}
    node = by_id.get(node_id)
    if node is None:
        return []
    names = _distinguish(objects)
    lines = [
        f"{names[node.id]} ({round(node.confidence * 100)}% confident, {DEPTH_WORDS[node.depth]})"
    ]
    for edge in edges:
        if edge.subject != node_id:
            continue
        target = by_id.get(edge.target)
        if target is None:
            continue
        lines.append(f"  {edge.relation.value.replace('_', ' ')} the {names[target.id]}")
    return lines


def nearby(objects: list[SceneObject], edges: list[SceneEdge], node_id: str) -> list[str]:
    """Names of everything near a node."""
    by_id = {obj.id: obj for obj in objects}
    return [
        by_id[target].display_name
        for target in neighbours(edges, node_id, Relation.NEAR)
        if target in by_id
    ]
