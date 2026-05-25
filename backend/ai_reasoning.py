"""Created by Rishab Vishwakarma."""

import json
import urllib.error
import urllib.request

from config import OLLAMA_ENDPOINT, OLLAMA_MODEL


MATERIAL_HINTS = {
    "cell phone": "glass, aluminum, and plastic",
    "laptop": "aluminum, glass, and composite plastic",
    "mouse": "molded plastic with rubber contact surfaces",
    "keyboard": "plastic keycaps with electronic components",
    "bottle": "plastic or glass",
    "cup": "ceramic, glass, paper, or plastic",
    "book": "paper and board",
    "chair": "wood, metal, plastic, or fabric",
    "person": "human subject",
    "tv": "glass, plastic, and metal",
}

CATEGORY_HINTS = {
    "cell phone": "Electronics",
    "laptop": "Electronics",
    "mouse": "Electronics",
    "keyboard": "Electronics",
    "tv": "Electronics",
    "book": "Document",
    "bottle": "Container",
    "cup": "Container",
    "chair": "Furniture",
    "person": "Human",
}


def _title_object(label: str) -> str:
    special = {
        "cell phone": "Smartphone",
        "tv": "Display Screen",
        "mouse": "Computer Mouse",
    }
    return special.get(label.lower(), label.replace("_", " ").title())


def local_description(label: str, confidence: float) -> dict[str, str]:
    name = _title_object(label)
    material = MATERIAL_HINTS.get(label.lower(), "mixed consumer-grade materials")
    category = CATEGORY_HINTS.get(label.lower(), "General Object")
    confidence_text = f"{round(confidence * 100)}%"
    return {
        "object_type": name,
        "description": f"Detected {name.lower()} with visual confidence of {confidence_text}.",
        "likely_material": material,
        "category": category,
        "ai_reasoning_summary": (
            f"The vision model identified this as {name.lower()} based on shape, edges, "
            f"relative scale, and appearance in the current camera frame."
        ),
    }


def enrich_with_ollama(label: str, confidence: float) -> dict[str, str]:
    fallback = local_description(label, confidence)
    prompt = (
        "Return compact JSON only with keys object_type, description, likely_material, "
        "category, ai_reasoning_summary. Analyze this detected object for a local AI "
        f"vision dashboard: label={label}, confidence={round(confidence * 100)}%."
    )
    payload = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 120},
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_ENDPOINT,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            raw = json.loads(response.read().decode("utf-8")).get("response", "{}")
            parsed = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            return {**fallback, **{key: str(value) for key, value in parsed.items() if value}}
    except (ValueError, KeyError, urllib.error.URLError, TimeoutError):
        return fallback
