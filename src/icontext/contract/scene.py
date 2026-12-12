"""What the pipeline understands about a scene beyond "there is a box here".

Everything in this module is an *observation*, not a conclusion. The distinction
matters: the system can say "the mouth corners are raised", which is a
measurement, but "this person is happy" would be a claim about an inner state
that no camera can see. So expressions are named for what is visible on the
face, never for an emotion.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class BodyAction(StrEnum):
    """What a body is doing, from pose geometry.

    These are postures and movements, not intentions. `WAVING` means a hand is
    raised and moving side to side; it does not mean a greeting.
    """

    STANDING = "standing"
    SITTING = "sitting"
    WALKING = "walking"
    ARMS_RAISED = "arms_raised"
    WAVING = "waving"
    REACHING = "reaching"
    LEANING = "leaning"
    CROUCHING = "crouching"
    UNKNOWN = "unknown"


class Expression(StrEnum):
    """What the face is doing, from landmark geometry.

    Deliberately named for the visible shape, not the feeling. A camera sees a
    mouth curve; whether that reflects happiness is not something it can know,
    and a system that claims otherwise is overclaiming.
    """

    NEUTRAL = "neutral"
    MOUTH_OPEN = "mouth_open"
    SMILE_SHAPE = "smile_shape"
    BROW_RAISED = "brow_raised"
    BROW_LOWERED = "brow_lowered"
    EYES_CLOSED = "eyes_closed"
    EYES_WIDE = "eyes_wide"


class Movement(StrEnum):
    """How a tracked thing is moving through the frame."""

    STILL = "still"
    SLOW = "slow"
    MOVING = "moving"
    FAST = "fast"
    ENTERING = "entering"
    LEAVING = "leaving"


class Relation(StrEnum):
    """A spatial relation between two things in one frame."""

    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    NEAR = "near"
    FAR_FROM = "far_from"
    OVERLAPPING = "overlapping"
    IN_FRONT_OF = "in_front_of"
    BEHIND = "behind"


class DepthBand(StrEnum):
    """A coarse depth band, for reasoning about layout without metric scale."""

    VERY_NEAR = "very_near"
    NEAR = "near"
    MID = "mid"
    FAR = "far"


class PersonRead(BaseModel):
    """Everything the pipeline can say about one person in one frame."""

    model_config = ConfigDict(frozen=True)

    track_id: int | None = None
    box: dict | None = Field(default=None, description="The person's box, when they have one.")
    action: BodyAction = BodyAction.UNKNOWN
    action_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    movement: Movement = Movement.STILL
    movement_speed: float = Field(
        default=0.0, ge=0.0, description="Fraction of the frame width moved per second."
    )
    expressions: list[Expression] = Field(default_factory=list)
    expression_strength: dict[str, float] = Field(
        default_factory=dict, description="How strongly each expression reads, 0 to 1."
    )
    facing: str | None = Field(
        default=None, description="'camera', 'left', 'right' or 'away', from head geometry."
    )
    depth: DepthBand = DepthBand.MID
    hands: int = Field(default=0, ge=0)
    description: str = Field(default="", description="A short phrase for the HUD.")


class SceneObject(BaseModel):
    """One object in the scene graph, with what is known about it."""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    display_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: dict
    depth: DepthBand = DepthBand.MID
    movement: Movement = Movement.STILL
    source: str = Field(
        default="detector", description="'detector' or 'open_vocab'; the latter is a weaker claim."
    )


class SceneEdge(BaseModel):
    """A relation between two scene nodes."""

    model_config = ConfigDict(frozen=True)

    subject: str
    relation: Relation
    target: str
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
