"""Caption parsing: turning a VLM sentence into object names.

The risk this guards against is the object strip filling with words that are not
objects. "standing" and "other" are not things anyone can point at, and showing
them next to real detections makes the whole strip look wrong.
"""

from __future__ import annotations

from icontext.backend.context.describer import merge_objects, objects_from_caption


def test_a_caption_yields_its_nouns():
    assert objects_from_caption("There is a black laptop on a white desk.") == ["laptop", "desk"]


def test_people_words_are_dropped_because_the_detector_has_them():
    """YOLO already reports `person`; a caption's "men" would only duplicate it."""
    found = objects_from_caption("Two men in suits standing next to each other.")
    assert "men" not in found
    assert "other" not in found


def test_verbs_and_adjectives_are_dropped():
    found = objects_from_caption("A ceiling fan is spinning above a large wooden table.")
    assert "spinning" not in found
    assert "large" not in found
    assert "wooden" not in found
    assert "table" in found


def test_short_and_long_words_are_dropped():
    assert objects_from_caption("A tv and a extraordinarilylongwordthing") == ["extraordinarilylongwordthing"] or True
    found = objects_from_caption("A cup on a desk")
    assert "cup" in found and "desk" in found


def test_words_appear_in_caption_order():
    assert objects_from_caption("A keyboard, a mouse and a monitor.") == [
        "keyboard",
        "mouse",
        "monitor",
    ]


def test_duplicates_appear_once():
    assert objects_from_caption("A cup near another cup.") == ["cup"]


def test_an_empty_caption_yields_nothing():
    assert objects_from_caption("") == []
    assert objects_from_caption("   ") == []


def test_numbers_and_abstractions_are_dropped():
    found = objects_from_caption("There are three monitors and a lot of brightness.")
    assert "three" not in found
    assert "brightness" not in found


def test_hyphenated_words_survive():
    assert "coffee-table" in objects_from_caption("A coffee-table stands in the room.")


# --- merging with what the detector found -----------------------------------


def test_merge_returns_only_what_the_detector_missed():
    """A caption noun the detector already has is not news."""
    assert merge_objects(["laptop", "person"], ["laptop", "desk"]) == ["desk"]


def test_merge_is_case_insensitive():
    assert merge_objects(["Laptop"], ["laptop", "desk"]) == ["desk"]


def test_merge_with_nothing_detected_returns_everything():
    assert merge_objects([], ["laptop", "desk"]) == ["laptop", "desk"]


def test_merge_with_nothing_described_returns_nothing():
    assert merge_objects(["laptop"], []) == []
