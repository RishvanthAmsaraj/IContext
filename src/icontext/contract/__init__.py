"""The wire types every layer agrees on.

Change these and `frontend/src/api/contract.ts` together: the TypeScript copy is
the same shapes, and the two must not drift.
"""

from .detector import Detector, DetectorSpec, check_detector, validate_detections
from .geometry import Box, FrameGeometry
from .live import (
    CaptionMessage,
    ClientMessage,
    DescribeMessage,
    Detection,
    DetectionState,
    EndSessionMessage,
    ErrorMessage,
    EventMessage,
    FrameMessage,
    HealthMessage,
    Interaction,
    PersonState,
    PresentMessage,
    ServerMessage,
    SessionSavedMessage,
)

__all__ = [
    "Box",
    "CaptionMessage",
    "ClientMessage",
    "DescribeMessage",
    "Detection",
    "DetectionState",
    "Detector",
    "DetectorSpec",
    "EndSessionMessage",
    "ErrorMessage",
    "EventMessage",
    "FrameGeometry",
    "FrameMessage",
    "HealthMessage",
    "Interaction",
    "PersonState",
    "PresentMessage",
    "ServerMessage",
    "SessionSavedMessage",
    "check_detector",
    "validate_detections",
]
