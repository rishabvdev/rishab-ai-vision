"""Created by Rishab Vishwakarma."""

from functools import lru_cache

import cv2
from PIL import Image


@lru_cache(maxsize=1)
def _captioner():
    try:
        from transformers import pipeline

        return pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    except Exception:
        return None


def caption_frame(frame) -> str:
    captioner = _captioner()
    if captioner is None:
        return "BLIP captioning is ready when local model assets are available."
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    try:
        result = captioner(image, max_new_tokens=32)
        if result and isinstance(result, list):
            return str(result[0].get("generated_text", "")).strip()
    except Exception:
        return "BLIP captioning was unavailable for this frame."
    return "No BLIP caption generated."
