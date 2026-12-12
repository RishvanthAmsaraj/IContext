"""Geometry shared by every layer.

A box is in the pixels of the frame it was measured in, origin top-left, x and
y the top-left corner. Boxes never carry a frame size: the sender says how big
its frame was (see `FrameGeometry`), so a receiver can map the box onto whatever
it is drawing on.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Box(BaseModel):
    """An axis-aligned rectangle in frame pixels."""

    model_config = ConfigDict(frozen=True)

    x: int = Field(description="Left edge, in frame pixels.")
    y: int = Field(description="Top edge, in frame pixels.")
    width: int = Field(gt=0, description="Width in pixels; always positive.")
    height: int = Field(gt=0, description="Height in pixels; always positive.")

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)

    @property
    def area(self) -> int:
        return self.width * self.height

    def iou(self, other: Box) -> float:
        """Intersection over union, 0.0 when the boxes do not overlap."""
        w = min(self.right, other.right) - max(self.x, other.x)
        h = min(self.bottom, other.bottom) - max(self.y, other.y)
        if w <= 0 or h <= 0:
            return 0.0
        return (w * h) / (self.area + other.area - w * h)

    def clipped(self, frame_width: int, frame_height: int) -> Box | None:
        """The part of this box inside a frame, or None if nothing is left.

        Detectors return boxes that overhang the edge; a box with no area inside
        the frame cannot be drawn and must not reach the wire.
        """
        x = max(0, min(self.x, frame_width))
        y = max(0, min(self.y, frame_height))
        right = max(0, min(self.right, frame_width))
        bottom = max(0, min(self.bottom, frame_height))
        if right <= x or bottom <= y:
            return None
        return Box(x=x, y=y, width=right - x, height=bottom - y)


class FrameGeometry(BaseModel):
    """How big a frame was, so its boxes can be mapped onto a display.

    `frame_width`/`frame_height` are the pixels the detector saw. `video_width`/
    `video_height` are the stream's own size, which the client needs because the
    video is displayed with `object-fit: cover`.
    """

    model_config = ConfigDict(frozen=True)

    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    video_width: int = Field(gt=0)
    video_height: int = Field(gt=0)

    @model_validator(mode="after")
    def _aspect_matches(self) -> FrameGeometry:
        """The frame is a downscale of the video, so the aspect ratios must agree.

        A mismatch means the client drew a frame the detector never analysed, and
        every box would land in the wrong place.
        """
        frame_ratio = self.frame_width / self.frame_height
        video_ratio = self.video_width / self.video_height
        if abs(frame_ratio - video_ratio) > 0.02:
            raise ValueError(
                f"frame {self.frame_width}x{self.frame_height} and video "
                f"{self.video_width}x{self.video_height} disagree on aspect ratio"
            )
        return self
