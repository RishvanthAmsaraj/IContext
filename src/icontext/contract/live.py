"""The /live WebSocket protocol, both directions.

One discriminated union each way, keyed on `type`. The client sends frames; the
server answers every frame with a `present`, so the client's in-flight
accounting always resolves and a slow server can never make it fall behind.

The server composes every sentence the client will show or speak. Changing
wording is a server deploy, not an app update.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .geometry import Box, FrameGeometry
from .scene import PersonRead, SceneEdge, SceneObject


class DetectionState(StrEnum):
    """How sure the pipeline is about one detection.

    `CONFIRMED` is the only state the HUD draws a full tag for. `TENTATIVE` is
    drawn dimmed with no class name: a guess must never look like a fact.
    `UNKNOWN` is below the floor and is a candidate for the label-later queue.
    """

    CONFIRMED = "confirmed"
    TENTATIVE = "tentative"
    UNKNOWN = "unknown"


class Interaction(StrEnum):
    """What a hand is doing to an object, when it is doing anything."""

    HOLDING = "holding"
    TYPING = "typing"
    PHONE_TO_EAR = "phone_to_ear"


class Detection(BaseModel):
    """One tracked object in one frame."""

    model_config = ConfigDict(frozen=True)

    track_id: int | None = Field(
        default=None,
        description="Stable across frames while the object stays in view; None when untracked.",
    )
    label: str = Field(description="What the detector called it, e.g. 'remote'.")
    display_name: str = Field(
        description="What to show, after reclassification. Equals label when unchanged."
    )
    confidence: float = Field(ge=0.0, le=1.0)
    box: Box
    state: DetectionState
    reclassified: bool = Field(
        default=False, description="True when display_name differs from label."
    )
    interaction: Interaction | None = Field(
        default=None, description="The hand-object action seen on this frame, if any."
    )


class PersonState(BaseModel):
    """A pose-derived read on one person."""

    model_config = ConfigDict(frozen=True)

    track_id: int | None = None
    description: str = Field(description="A short phrase, e.g. 'hands near their face'.")
    has_face: bool = False


# --- Client -> server -------------------------------------------------------


class FrameMessage(BaseModel):
    """A camera frame, base64 JPEG, in the pixels the detector should see."""

    model_config = ConfigDict(frozen=True)

    type: Literal["frame"] = "frame"
    ts: int = Field(description="Client clock, milliseconds since the epoch.")
    jpeg: str = Field(min_length=1, description="Base64-encoded JPEG.")


class DescribeMessage(BaseModel):
    """Ask for a scene description of the latest frame."""

    model_config = ConfigDict(frozen=True)

    type: Literal["describe"] = "describe"
    detailed: bool = True


class EndSessionMessage(BaseModel):
    """Close the session cleanly, so derived state is persisted."""

    model_config = ConfigDict(frozen=True)

    type: Literal["end_session"] = "end_session"


ClientMessage = Annotated[
    FrameMessage | DescribeMessage | EndSessionMessage,
    Field(discriminator="type"),
]


# --- Server -> client -------------------------------------------------------


class PresentMessage(BaseModel):
    """The answer to one frame. Sent for every frame that decodes.

    `geometry` echoes the frame size the boxes were measured in, so the client
    can map them onto the video it is displaying.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["present"] = "present"
    ts: int = Field(description="The ts of the frame this answers.")
    geometry: FrameGeometry
    detections: list[Detection] = Field(default_factory=list)
    people: list[PersonState] = Field(default_factory=list)
    objects: list[str] = Field(
        default_factory=list, description="Distinct display names, for the object strip."
    )
    context: str = Field(default="", description="Rule-derived scene context.")
    reads: list[PersonRead] = Field(
        default_factory=list,
        description="Posture, movement and visible facial shape for each person.",
    )
    edges: list[SceneEdge] = Field(
        default_factory=list, description="Relations between scene objects."
    )
    scene: list[SceneObject] = Field(
        default_factory=list, description="Scene objects with depth and source."
    )
    latency_ms: float = Field(
        default=0.0, ge=0.0, description="Server-side time from frame in to this message out."
    )


class CaptionMessage(BaseModel):
    """A scene description. Partial ones replace each other while it is working."""

    model_config = ConfigDict(frozen=True)

    type: Literal["caption"] = "caption"
    text: str
    final: bool = Field(
        default=True, description="False while the description is still being written."
    )
    objects: list[str] = Field(
        default_factory=list, description="Objects the caption mentions that the detector missed."
    )


class EventMessage(BaseModel):
    """Something the pipeline decided that is worth showing in the log."""

    model_config = ConfigDict(frozen=True)

    type: Literal["event"] = "event"
    kind: Literal["reclassify", "reidentify", "unknown_object", "arrived", "departed"]
    ts: float = Field(description="Server clock, seconds since the epoch.")
    track_id: int | None = None
    before: str | None = None
    after: str | None = None
    reason: str | None = None
    previous_id: int | None = None


class HealthMessage(BaseModel):
    """Which optional pieces are actually live. Sent once on connect."""

    model_config = ConfigDict(frozen=True)

    type: Literal["health"] = "health"
    detector: str
    pose: str
    describer: str
    captions: Literal["on", "off"]
    detail: dict[str, str] = Field(default_factory=dict)


class SessionSavedMessage(BaseModel):
    """The session ended and its derived state was written."""

    model_config = ConfigDict(frozen=True)

    type: Literal["session_saved"] = "session_saved"
    frames: int = 0
    events: int = 0
    duration_s: float = 0.0


class ErrorMessage(BaseModel):
    """A problem the client should surface. The socket stays open."""

    model_config = ConfigDict(frozen=True)

    type: Literal["error"] = "error"
    message: str
    fatal: bool = Field(default=False, description="True only when the session cannot continue.")


ServerMessage = Annotated[
    PresentMessage | CaptionMessage | EventMessage | HealthMessage | SessionSavedMessage | ErrorMessage,
    Field(discriminator="type"),
]
