"""Rule-derived scene context from the objects in view.

Deliberately simple and inspectable: a rule is a set of objects and the
sentences that follow from seeing them. A VLM writes better prose, but a rule
is auditable and never hallucinates, so both are kept.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """Objects that, seen together, imply a context."""

    requires: frozenset[str]
    sentences: tuple[str, ...]
    # When true the rule fires if the scene is a subset of `requires` too, which
    # lets a sparse scene (one cup) still read as a kitchen-ish place.
    allow_subset: bool = False


RULES: tuple[Rule, ...] = (
    Rule(
        frozenset({"keyboard", "mouse"}),
        (
            "This looks like a computer workstation.",
            "Someone is likely working at a desk with a keyboard and mouse.",
        ),
    ),
    Rule(
        frozenset({"keyboard", "mouse", "laptop", "monitor", "tv"}),
        ("This appears to be a computer or gaming setup.",),
    ),
    Rule(
        frozenset({"book", "pen", "pencil", "notebook", "laptop"}),
        ("Someone was likely doing homework or studying.",),
    ),
    Rule(
        frozenset({"cup", "bottle", "wine glass", "bowl", "spoon", "fork", "knife", "dining table"}),
        ("Someone might be having a meal or a drink.",),
        allow_subset=True,
    ),
    Rule(
        frozenset({"apple", "orange", "banana", "broccoli", "carrot"}),
        ("There is fresh produce here, possibly being prepared for a meal.",),
    ),
    Rule(
        frozenset({"backpack", "handbag", "suitcase"}),
        ("Someone might be travelling or getting ready to leave.",),
    ),
)


def analyze(objects: list[str]) -> list[str]:
    """Every sentence the objects in view justify, in rule order.

    Returns an empty list when nothing matches, so the caller can decide what an
    unexplained scene should say rather than being handed filler.
    """
    seen = {obj.lower().strip() for obj in objects}
    if not seen:
        return []
    sentences: list[str] = []
    for rule in RULES:
        fires = rule.requires.issubset(seen) or (rule.allow_subset and seen.issubset(rule.requires))
        if fires:
            sentences.extend(rule.sentences)
    return list(dict.fromkeys(sentences))


def describe(objects: list[str], people: list[str], has_face: bool) -> str:
    """One line for the HUD: rule sentences, then what the people are doing."""
    parts = analyze(objects)
    if has_face:
        parts.append("A person's face is visible.")
    for state in people:
        parts.append(state[0].upper() + state[1:] + ".")
    if not parts:
        return "Nothing recognisable in view." if objects else "Analysing the scene."
    return "  ".join(dict.fromkeys(parts))
