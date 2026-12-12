"""Monocular depth: how far things are from the camera, relatively.

Depth Anything V2 Small, Apache-2.0, loaded through transformers. The output is
**relative** depth: a map where larger means further, with no unit. That is
enough to say which of two objects is nearer, which is what scene reasoning
needs. It is not enough to say "2.3 m", and this module never pretends it is.
"""

from __future__ import annotations

import logging

import numpy as np

from ...contract.geometry import Box

log = logging.getLogger(__name__)

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthEstimator:
    """Relative depth for one frame, on demand.

    Loaded lazily because the weights are about 100 MB and most frames do not
    need depth at all.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None) -> None:
        import torch
        from transformers import pipeline

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = device
        self._torch = torch
        log.info("loading depth model (%s) on %s", model_name, device)
        self._pipe = pipeline("depth-estimation", model=model_name, device=device)
        log.info("depth model ready")

    @property
    def name(self) -> str:
        return "depth-anything-v2-small"

    def estimate(self, image: bytes) -> np.ndarray | None:
        """A relative depth map, normalised to 0..1, or None if it could not run.

        A failure returns None rather than raising: depth is an enhancement,
        and losing it must not lose the frame.
        """
        import cv2
        from PIL import Image

        try:
            buffer = np.frombuffer(image, np.uint8)
            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if frame is None:
                return None
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = self._pipe(pil)
            depth = np.asarray(result["predicted_depth"], dtype=np.float32)
            if depth.ndim == 3:
                depth = depth[0]
            lowest, highest = float(depth.min()), float(depth.max())
            if highest - lowest < 1e-6:
                return None
            # Normalise so callers compare on a fixed scale. Depth Anything
            # outputs *inverse* depth (larger is closer), so invert it here:
            # after this, larger means further away.
            normalised = (depth - lowest) / (highest - lowest)
            return 1.0 - normalised
        except Exception as exc:  # noqa: BLE001
            log.warning("depth estimation failed: %s", exc)
            return None


def depth_for_box(depth_map: np.ndarray, box: Box) -> float | None:
    """Mean relative depth inside a box, or None when the box is degenerate.

    Sampling the centre region rather than the whole box avoids picking up the
    background around a small object, which would make a near object read as
    far.
    """
    height, width = depth_map.shape[:2]
    x1 = max(0, min(box.x, width))
    y1 = max(0, min(box.y, height))
    x2 = max(0, min(box.right, width))
    y2 = max(0, min(box.bottom, height))
    if x2 <= x1 or y2 <= y1:
        return None
    # The middle half of the box.
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w, half_h = (x2 - x1) / 4, (y2 - y1) / 4
    region = depth_map[
        int(max(0, cy - half_h)) : int(min(height, cy + half_h)),
        int(max(0, cx - half_w)) : int(min(width, cx + half_w)),
    ]
    if region.size == 0:
        return None
    return float(region.mean())
