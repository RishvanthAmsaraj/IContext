"""Detector backends. Everything upstream is written against `Detector`.

`YoloDetector` is the real one. `FakeDetector` (in `contract.fakes`) needs no
weights, so the whole backend runs without them.
"""

from __future__ import annotations

import logging

import numpy as np

from ...contract import Box, Detection, DetectionState
from ...contract.detector import DetectorSpec

log = logging.getLogger(__name__)

DEFAULT_WEIGHTS = "yolo26n.pt"


class YoloDetector:
    """Ultralytics YOLO, wrapped so nothing downstream imports ultralytics.

    Tracks as it detects (`persist=True`), so a detection carries the same ID
    across frames and the tracker's job stays small.
    """

    def __init__(
        self,
        weights: str = DEFAULT_WEIGHTS,
        confidence_floor: float = 0.25,
        tentative_threshold: float = 0.45,
        confirm_threshold: float = 0.62,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        self._model = YOLO(weights)
        self._device = device
        labels = tuple(sorted(self._model.names.values()))
        self._spec = DetectorSpec(
            model=f"ultralytics-{weights}",
            labels=labels,
            confidence_floor=confidence_floor,
            tentative_threshold=tentative_threshold,
            confirm_threshold=confirm_threshold,
        )
        log.info("YOLO detector ready: %s (%d labels)", weights, len(labels))

    @property
    def spec(self) -> DetectorSpec:
        return self._spec

    def detect(self, image: bytes) -> list[Detection]:
        import cv2

        buffer = np.frombuffer(image, np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode the frame as an image")

        height, width = frame.shape[:2]
        results = self._model.track(
            frame,
            conf=self._spec.confidence_floor,
            persist=True,
            verbose=False,
            device=self._device,
        )

        detections: list[Detection] = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                clipped = Box(x=x1, y=y1, width=x2 - x1, height=y2 - y1).clipped(width, height)
                if clipped is None:
                    continue
                label = self._model.names[int(box.cls[0].item())]
                confidence = float(box.conf[0].item())
                track_id = int(box.id[0].item()) if box.id is not None else None
                detections.append(
                    Detection(
                        track_id=track_id,
                        label=label,
                        display_name=label,
                        confidence=confidence,
                        box=clipped,
                        state=DetectionState(self._spec.state_for(confidence)),
                    )
                )
        return detections
