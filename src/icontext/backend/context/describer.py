"""Florence-2 scene descriptions.

Two things happen here, and the separation matters.

1. The model writes a raw caption of the frame. That text is apparatus-neutral
   evidence: it may be wrong, verbose, or mention things no detector saw.
2. `objects_from_caption` pulls object nouns out of it, so the HUD can show what
   the VLM noticed that YOLO missed.

Nothing in this module decides what a user should *do* about the scene. A raw
caption never becomes a user-facing instruction without passing through the
rule engine or a fact store first.
"""

from __future__ import annotations

import logging
import re

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "microsoft/Florence-2-base-ft"

# Florence-2 task prompts.
CAPTION = "<CAPTION>"
DETAILED_CAPTION = "<DETAILED_CAPTION>"
MORE_DETAILED_CAPTION = "<MORE_DETAILED_CAPTION>"

# Words that are never objects. Kept small on purpose: over-filtering drops real
# objects, and the cost of a stray noun in the object strip is low. But a word
# like "another" or "standing" in the strip reads as a bug, so the common
# offenders are listed.
STOP_WORDS = frozenset(
    ["the", "a", "an", "this", "that", "these", "those", "some", "any", "all", "each", "every", "no", "its", "their", "his", "her", "my", "your", "our", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did", "can", "could", "will", "would", "should", "may", "might", "must", "shall", "sit", "sits", "stand", "stands", "rest", "rests", "appear", "appears", "seem", "seems", "look", "looks", "in", "on", "at", "to", "for", "of", "with", "by", "from", "up", "into", "through", "during", "before", "after", "above", "below", "between", "out", "against", "around", "among", "off", "over", "under", "onto", "upon", "within", "without", "across", "behind", "beside", "beyond", "near", "next", "outside", "inside", "along", "and", "or", "but", "so", "because", "as", "until", "while", "if", "than", "which", "who", "whom", "whose", "not", "only", "also", "just", "now", "then", "here", "there", "where", "when", "very", "too", "still", "already", "always", "never", "often", "sometimes", "usually", "really", "quite", "almost", "top", "bottom", "side", "left", "right", "front", "back", "middle", "center", "edge", "corner", "end", "beginning", "first", "second", "third", "last", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "large", "small", "big", "little", "long", "short", "high", "low", "wide", "narrow", "deep", "shallow", "old", "new", "good", "bad", "great", "white", "black", "red", "blue", "green", "yellow", "brown", "gray", "grey", "pink", "purple", "orange", "open", "closed", "full", "empty", "clean", "dirty", "dark", "bright", "lit", "room", "place", "area", "space", "background", "foreground", "image", "picture", "photo", "scene", "view", "way", "kind", "type", "sort", "man", "woman", "person", "people", "guy", "girl", "boy", "child", "someone", "anyone", "everyone", "nobody", "men", "women", "children", "there", "made", "make", "color", "colored", "them", "it",
     # Quantifiers and comparatives that read as objects but are not.
     "another", "other", "others", "both", "few", "many", "much", "more", "most", "less", "least", "such", "same", "different", "several", "various",
     # Participles the caption uses as verbs.
     "spinning", "spin", "parked", "sitting", "standing", "running", "playing", "working", "holding", "wearing", "lying", "hanging", "facing", "looking",
     # Materials, which describe an object rather than being one.
     "wooden", "metal", "plastic", "glass", "cloth", "paper", "stone", "leather", "ceramic"]
)

MIN_WORD = 3
MAX_WORD = 30
# Suffixes that mark a word as an abstraction rather than a thing you can point at.
# "table" and "cable" end in -able and are real objects, so they are exempted:
# a suffix is a hint, not a verdict.
ABSTRACT_SUFFIXES = ("ness", "ment", "tion", "sion", "ous", "ive", "ible")
SUFFIX_EXCEPTIONS = frozenset(
    {"table", "cable", "stable", "able", "vegetable", "fable", "glove", "drive", "hive", "archive", "olive"}
)


def objects_from_caption(caption: str) -> list[str]:
    """Object nouns in a caption, in the order they appear, deduplicated."""
    if not caption:
        return []
    # A hyphenated compound ("coffee-table") is one thing, so it is matched as a
    # single token rather than split into two nouns.
    words = re.findall(r"\b[a-zA-Z][a-zA-Z\-]*[a-zA-Z]\b|\b[a-zA-Z]\b", caption)
    seen: set[str] = set()
    objects: list[str] = []
    for word in words:
        # A hyphenated compound ("coffee-table") is one thing, so it is kept as a
        # single token with the hyphen intact rather than split into two nouns.
        lowered = word.lower().strip("-")
        if lowered in seen or lowered in STOP_WORDS:
            continue
        if not MIN_WORD <= len(lowered) <= MAX_WORD:
            continue
        if lowered.isdigit():
            continue
        if lowered.endswith(ABSTRACT_SUFFIXES) and lowered not in SUFFIX_EXCEPTIONS:
            continue
        seen.add(lowered)
        objects.append(lowered)
    return objects


def merge_objects(detected: list[str], described: list[str]) -> list[str]:
    """Detected objects plus the ones only the caption mentions.

    The caption-only ones are returned separately rather than mixed in, so the
    UI can mark them as a weaker claim than a detector hit.
    """
    detected_set = {name.lower().strip() for name in detected}
    return [name for name in described if name not in detected_set]


class FlorenceDescriber:
    """Microsoft Florence-2, loaded lazily because it is about 1 GB.

    Runs on CPU by default. On Apple Silicon it will use MPS when available;
    on a machine with CUDA it will use that.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = device
        # float32 on CPU: bfloat16 matmuls are not supported there.
        dtype = torch.float32 if device == "cpu" else torch.bfloat16

        log.info("loading Florence-2 (%s) on %s", model_name, device)
        self._torch = torch
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
        self._processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        log.info("Florence-2 ready")

    @property
    def name(self) -> str:
        return "florence-2"

    def describe(self, image: bytes, detailed: bool = True) -> tuple[str, list[str]]:
        """Caption one encoded frame. Returns (caption, objects it mentions)."""
        import cv2
        from PIL import Image

        buffer = np.frombuffer(image, np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode the frame as an image")
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        task = MORE_DETAILED_CAPTION if detailed else CAPTION
        inputs = self._processor(text=task, images=pil, return_tensors="pt").to(
            self._device, self._torch.float32 if self._device == "cpu" else self._torch.bfloat16
        )
        with self._torch.no_grad():
            generated = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=256,
                num_beams=3,
                do_sample=False,
            )
        text = self._processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = self._processor.post_process_generation(
            text, task=task, image_size=(pil.width, pil.height)
        )
        caption = parsed.get(task, "")
        if not isinstance(caption, str):
            caption = str(caption)
        return caption, objects_from_caption(caption)
