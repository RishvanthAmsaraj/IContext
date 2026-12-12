"""Open-vocabulary detection: finding things COCO never heard of.

YOLO knows 80 classes. Florence-2 knows none in particular: it can be asked for
anything by name and will ground it to boxes, and its open detection task
returns labels like "human face", "man" or "suit" rather than the 80 COCO names.

This is the escalation tier. It costs seconds per frame, so it never runs on
every frame; it runs on a keyframe, off the event loop, and its results are
merged into the scene as a weaker claim than a detector hit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ...contract.geometry import Box
from ...contract.scene import SceneObject

log = logging.getLogger(__name__)

# Florence-2 task prompts.
OPEN_DETECTION = "<OD>"
DENSE_REGION_CAPTION = "<DENSE_REGION_CAPTION>"
PHRASE_GROUNDING = "<CAPTION_TO_PHRASE_GROUNDING>"


@dataclass
class OpenDetection:
    """One thing the open-vocabulary pass found."""

    label: str
    box: Box
    score: float = 0.5


class OpenVocabularyDetector:
    """Florence-2 used as a detector for arbitrary names."""

    def __init__(self, describer) -> None:
        self._describer = describer

    @property
    def name(self) -> str:
        return "florence-2-open"

    def detect_all(self, image: bytes) -> list[OpenDetection]:
        """Everything the model can name, with boxes.

        Uses Florence-2's open detection task. Labels are free text, so they are
        not constrained to any class list.
        """
        return self._run(image, OPEN_DETECTION, text=None)

    def describe_regions(self, image: bytes) -> list[OpenDetection]:
        """A short caption for each region the model finds."""
        return self._run(image, DENSE_REGION_CAPTION, text=None)

    def find(self, image: bytes, phrase: str) -> list[OpenDetection]:
        """Boxes for a named thing: "a red mug", "the window", anything."""
        if not phrase.strip():
            return []
        return self._run(image, PHRASE_GROUNDING, text=phrase.strip())

    def _run(self, image: bytes, task: str, text: str | None) -> list[OpenDetection]:
        import cv2
        import numpy as np
        from PIL import Image

        try:
            buffer = np.frombuffer(image, np.uint8)
            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if frame is None:
                return []
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            width, height = pil.size

            prompt = task if text is None else task + text
            processor = self._describer._processor
            model = self._describer._model
            torch = self._describer._torch
            device = self._describer._device

            inputs = processor(text=prompt, images=pil, return_tensors="pt").to(
                device, torch.float32 if device == "cpu" else torch.bfloat16
            )
            with torch.no_grad():
                generated = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=256,
                    num_beams=3,
                    do_sample=False,
                )
            decoded = processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = processor.post_process_generation(
                decoded, task=task, image_size=(width, height)
            )
            result = parsed.get(task)
            if not isinstance(result, dict):
                return []

            labels = result.get("labels", [])
            boxes = result.get("bboxes", [])
            found: list[OpenDetection] = []
            for label, raw in zip(labels, boxes, strict=False):
                x1, y1, x2, y2 = (float(v) for v in raw)
                box = Box(
                    x=int(max(0, x1)),
                    y=int(max(0, y1)),
                    width=int(max(1, x2 - x1)),
                    height=int(max(1, y2 - y1)),
                ).clipped(width, height)
                if box is None:
                    continue
                found.append(OpenDetection(label=str(label).strip(), box=box))
            return found
        except Exception as exc:  # noqa: BLE001 - an escalation failure loses nothing
            log.warning("open-vocabulary pass failed (%s): %s", task, exc)
            return []


def to_scene_objects(detections: list[OpenDetection], prefix: str = "open") -> list[SceneObject]:
    """Open detections as scene nodes, marked as the weaker claim they are."""
    return [
        SceneObject(
            id=f"{prefix}:{index}",
            label=detection.label,
            display_name=detection.label,
            confidence=detection.score,
            box=detection.box.model_dump(),
            source="open_vocab",
        )
        for index, detection in enumerate(detections)
    ]


def merge_with_detections(
    detected: list[SceneObject], opened: list[SceneObject], overlap: float = 0.45
) -> list[SceneObject]:
    """Add open-vocabulary objects the detector did not already find.

    An open result that lands on a box the detector already has is dropped: the
    detector's label is the stronger claim, and showing two names for one thing
    reads as a bug.
    """
    kept: list[SceneObject] = []
    for candidate in opened:
        candidate_box = _box(candidate.box)
        if candidate_box is None:
            continue
        if any(
            (existing := _box(other.box)) is not None and candidate_box.iou(existing) > overlap
            for other in detected
        ):
            continue
        kept.append(candidate)
    return detected + kept


def _box(data: dict) -> Box | None:
    try:
        return Box(**data)
    except Exception:  # noqa: BLE001
        return None
