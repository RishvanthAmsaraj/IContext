"""The store: sessions, sightings, the label-later queue and the fact log.

The properties that matter are the ones that keep the queue usable: a sighting
can only be named once, facts never duplicate, and nothing is lost on restart.
"""

from __future__ import annotations

import pytest

from icontext.backend.store import Store


@pytest.fixture
def store() -> Store:
    return Store(":memory:")


def box(x=10, y=10):
    return {"x": x, "y": y, "width": 100, "height": 120}


# --- sessions ---------------------------------------------------------------


def test_a_session_is_created_and_closed(store: Store):
    session_id = store.start_session("fake-1")
    store.end_session(session_id, frames=42)
    sessions = store.sessions()
    assert len(sessions) == 1
    assert sessions[0]["frames"] == 42
    assert sessions[0]["ended_at"] is not None


def test_sessions_come_back_newest_first(store: Store):
    first = store.start_session("fake-1")
    second = store.start_session("fake-1")
    ids = [s["id"] for s in store.sessions()]
    assert ids[0] == second
    assert first in ids


# --- the label-later queue --------------------------------------------------


def test_a_new_sighting_is_unlabelled(store: Store):
    session_id = store.start_session("fake-1")
    store.add_sighting(session_id, "remote", "remote", 0.8, box())
    queue = store.unlabelled()
    assert len(queue) == 1
    assert queue[0].label == "remote"
    assert queue[0].owner is None


def test_labelling_removes_it_from_the_queue(store: Store):
    session_id = store.start_session("fake-1")
    sighting_id = store.add_sighting(session_id, "remote", "remote", 0.8, box())
    assert store.label_sighting(sighting_id, "my phone") is True
    assert store.unlabelled() == []
    assert store.labelled("my phone")[0].id == sighting_id


def test_a_sighting_can_only_be_named_once(store: Store):
    """A second name would make the queue ambiguous, so it is refused."""
    session_id = store.start_session("fake-1")
    sighting_id = store.add_sighting(session_id, "remote", "remote", 0.8, box())
    assert store.label_sighting(sighting_id, "my phone") is True
    assert store.label_sighting(sighting_id, "the clicker") is False
    assert store.labelled("my phone")[0].id == sighting_id
    assert store.labelled("the clicker") == []


def test_labelling_an_unknown_sighting_is_false(store: Store):
    assert store.label_sighting(9999, "anything") is False


def test_discarding_removes_the_sighting(store: Store):
    session_id = store.start_session("fake-1")
    sighting_id = store.add_sighting(session_id, "cup", "cup", 0.5, box())
    store.discard_sighting(sighting_id)
    assert store.unlabelled() == []


def test_the_queue_is_newest_first(store: Store):
    session_id = store.start_session("fake-1")
    store.add_sighting(session_id, "first", "first", 0.8, box())
    store.add_sighting(session_id, "second", "second", 0.8, box())
    labels = [s.label for s in store.unlabelled()]
    assert labels == ["second", "first"]


def test_the_queue_is_bounded(store: Store):
    session_id = store.start_session("fake-1")
    for i in range(20):
        store.add_sighting(session_id, f"thing{i}", f"thing{i}", 0.8, box())
    assert len(store.unlabelled(limit=5)) == 5


def test_a_reclassified_sighting_keeps_both_names(store: Store):
    """The raw detector label and what was shown are both worth keeping."""
    session_id = store.start_session("fake-1")
    sighting_id = store.add_sighting(
        session_id, "remote", "cell phone", 0.9, box(), reclassified=True
    )
    sighting = store.unlabelled()[0]
    assert sighting.id == sighting_id
    assert sighting.label == "remote"
    assert sighting.display_name == "cell phone"
    assert sighting.reclassified is True


def test_the_box_survives_a_round_trip(store: Store):
    session_id = store.start_session("fake-1")
    store.add_sighting(session_id, "cup", "cup", 0.5, {"x": 5, "y": 6, "width": 7, "height": 8})
    assert store.unlabelled()[0].box == {"x": 5, "y": 6, "width": 7, "height": 8}


# --- facts ------------------------------------------------------------------


def test_a_fact_is_stored_and_read_back(store: Store):
    assert store.add_fact("desk", "A laptop sits on the desk.") is True
    facts = store.facts("desk")
    assert len(facts) == 1
    assert facts[0]["text"] == "A laptop sits on the desk."


def test_a_repeated_fact_is_not_duplicated(store: Store):
    store.add_fact("desk", "A laptop sits on the desk.")
    assert store.add_fact("desk", "A laptop sits on the desk.") is False
    assert len(store.facts("desk")) == 1


def test_whitespace_does_not_make_a_fact_new(store: Store):
    store.add_fact("desk", "A laptop sits on the desk.")
    assert store.add_fact("desk", "A  laptop   sits on the desk.") is False


def test_an_empty_fact_is_refused(store: Store):
    assert store.add_fact("desk", "   ") is False


def test_the_same_text_for_a_different_subject_is_allowed(store: Store):
    store.add_fact("desk", "A cup is here.")
    assert store.add_fact("kitchen", "A cup is here.") is True


def test_facts_are_scoped_to_their_subject(store: Store):
    store.add_fact("desk", "A laptop is here.")
    store.add_fact("kitchen", "A kettle is here.")
    assert [f["text"] for f in store.facts("desk")] == ["A laptop is here."]
    assert sorted(store.subjects()) == ["desk", "kitchen"]


# --- persistence ------------------------------------------------------------


def test_data_survives_reopening(tmp_path):
    """A restart must not lose the queue: that is the whole point of storing it."""
    path = tmp_path / "icontext.db"
    first = Store(path)
    session_id = first.start_session("fake-1")
    sighting_id = first.add_sighting(session_id, "remote", "remote", 0.8, box())
    first.add_fact("desk", "A laptop is here.")
    first.close()

    second = Store(path)
    assert len(second.unlabelled()) == 1
    assert second.label_sighting(sighting_id, "my phone") is True
    assert len(second.facts("desk")) == 1
    second.close()
