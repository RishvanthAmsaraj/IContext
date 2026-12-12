"""The scene graph and the sentences read from it.

The graph is what replaces a rule table, so the tests are about relations that a
rule could never express: which of two things is nearer the camera, what is
beside what, and whether a summary says something a person would agree with.
"""

from __future__ import annotations

from icontext.backend.context import reasoning
from icontext.backend.perception import scene_graph
from icontext.contract.scene import (
    BodyAction,
    DepthBand,
    Expression,
    Movement,
    PersonRead,
    Relation,
    SceneObject,
)


def obj(name: str, x: int, y: int, w: int = 100, h: int = 100, depth=DepthBand.MID) -> SceneObject:
    return SceneObject(
        id=f"obj:{name}:{x}",
        label=name,
        display_name=name,
        confidence=0.9,
        box={"x": x, "y": y, "width": w, "height": h},
        depth=depth,
    )


def has(edges, subject, relation, target) -> bool:
    return any(
        e.subject == subject and e.relation is relation and e.target == target for e in edges
    )


# --- depth bands ------------------------------------------------------------


def test_a_missing_depth_is_mid():
    assert scene_graph.depth_band(None) is DepthBand.MID


def test_depth_bands_are_ordered():
    assert scene_graph.depth_band(0.9) is DepthBand.VERY_NEAR
    assert scene_graph.depth_band(0.6) is DepthBand.NEAR
    assert scene_graph.depth_band(0.4) is DepthBand.MID
    assert scene_graph.depth_band(0.1) is DepthBand.FAR


# --- relations --------------------------------------------------------------


def test_left_and_right_are_stated_both_ways():
    left, right = obj("cup", 0, 0), obj("book", 500, 0)
    edges = scene_graph.relations([left, right], 640, 480)
    assert has(edges, left.id, Relation.LEFT_OF, right.id)
    assert has(edges, right.id, Relation.RIGHT_OF, left.id)


def test_above_and_below_are_stated_both_ways():
    top, bottom = obj("lamp", 0, 0), obj("desk", 0, 400)
    edges = scene_graph.relations([top, bottom], 640, 480)
    assert has(edges, top.id, Relation.ABOVE, bottom.id)
    assert has(edges, bottom.id, Relation.BELOW, top.id)


def test_nearby_things_are_near():
    a, b = obj("cup", 100, 100), obj("book", 180, 120)
    edges = scene_graph.relations([a, b], 640, 480)
    assert has(edges, a.id, Relation.NEAR, b.id)


def test_distant_things_are_far():
    a, b = obj("cup", 0, 0), obj("book", 600, 400)
    edges = scene_graph.relations([a, b], 640, 480)
    assert has(edges, a.id, Relation.FAR_FROM, b.id)


def test_overlapping_boxes_are_reported():
    a, b = obj("cup", 100, 100), obj("hand", 110, 110)
    edges = scene_graph.relations([a, b], 640, 480)
    assert has(edges, a.id, Relation.OVERLAPPING, b.id)


def test_depth_orders_only_when_it_decides():
    near = obj("cup", 0, 0, depth=DepthBand.VERY_NEAR)
    far = obj("book", 500, 0, depth=DepthBand.FAR)
    same = obj("pen", 0, 300, depth=DepthBand.VERY_NEAR)
    edges = scene_graph.relations([near, far, same], 640, 480)
    assert has(edges, near.id, Relation.IN_FRONT_OF, far.id)
    assert has(edges, far.id, Relation.BEHIND, near.id)
    # Two things in the same depth band cannot be ordered.
    assert not has(edges, near.id, Relation.IN_FRONT_OF, same.id)
    assert not has(edges, same.id, Relation.IN_FRONT_OF, near.id)


def test_a_malformed_box_is_skipped_not_fatal():
    good = obj("cup", 0, 0)
    broken = good.model_copy(update={"box": {"x": "not a number"}})
    edges = scene_graph.relations([good, broken], 640, 480)
    assert edges == []


def test_no_self_relations():
    only = obj("cup", 0, 0)
    assert scene_graph.relations([only], 640, 480) == []


# --- reading the graph ------------------------------------------------------


def test_a_summary_names_what_is_in_view():
    objects = [obj("cup", 0, 0), obj("book", 400, 0)]
    edges = scene_graph.relations(objects, 640, 480)
    text = reasoning.summarise(objects, edges, [])
    assert "cup" in text and "book" in text


def test_a_summary_counts_duplicates():
    objects = [obj("person", 0, 0), obj("person", 300, 0)]
    edges = scene_graph.relations(objects, 640, 480)
    text = reasoning.summarise(objects, edges, [])
    assert "2 persons" in text


def test_duplicates_are_told_apart_in_a_relation():
    """Two people are both 'person'; a relation between them must say which."""
    left = obj("person", 0, 0)
    right = obj("person", 500, 0)
    edges = scene_graph.relations([left, right], 640, 480)
    text = reasoning.summarise([left, right], edges, [])
    assert "on the left" in text or "on the right" in text


def test_a_person_is_described_before_the_furniture():
    objects = [obj("desk", 0, 300)]
    edges = scene_graph.relations(objects, 640, 480)
    person = PersonRead(action=BodyAction.STANDING, movement=Movement.STILL)
    text = reasoning.summarise(objects, edges, [person])
    assert text.index("person") < text.index("desk")


def test_an_empty_scene_says_so():
    assert reasoning.summarise([], [], []) == "Nothing recognisable in view."


def test_a_person_sentence_states_action_and_movement():
    person = PersonRead(action=BodyAction.WALKING, movement=Movement.MOVING)
    text = reasoning.summarise([], [], [person])
    assert "walking" in text
    assert "moving" in text


def test_a_face_is_described_as_a_shape_not_a_feeling():
    person = PersonRead(action=BodyAction.STANDING, expressions=[Expression.SMILE_SHAPE])
    text = reasoning.summarise([], [], [person])
    assert "smile" in text.lower()
    for feeling in ("happy", "glad", "cheerful", "joy"):
        assert feeling not in text.lower()


def test_explain_lists_the_relations_behind_a_claim():
    a, b = obj("cup", 0, 0), obj("book", 500, 0)
    edges = scene_graph.relations([a, b], 640, 480)
    lines = reasoning.explain([a, b], edges, a.id)
    assert lines[0].startswith("cup")
    assert any("left of" in line for line in lines[1:])


def test_explain_of_an_unknown_node_is_empty():
    assert reasoning.explain([], [], "nope") == []


def test_nearby_lists_only_neighbours():
    a, b, c = obj("cup", 100, 100), obj("book", 180, 120), obj("lamp", 600, 400)
    edges = scene_graph.relations([a, b, c], 640, 480)
    assert reasoning.nearby([a, b, c], edges, a.id) == ["book"]
