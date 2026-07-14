from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np

try:
    from .categories import CATEGORIES
    from .text_model import CategoryScore, ModerationResult
except ImportError:
    from categories import CATEGORIES
    from text_model import CategoryScore, ModerationResult


IMAGE_KEYWORDS = {
    "hate_speech": ["swastika", "extremist", "hate", "supremacist"],
    "harassment": ["bully", "threat", "dox", "humiliate"],
    "explicit_content": ["nude", "nsfw", "porn", "adult", "explicit"],
    "misinformation": ["fake", "hoax", "conspiracy", "misinfo"],
    "spam": ["ad", "promo", "discount", "giveaway", "crypto"],
}


def _open_image(uploaded_file):
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on environment packaging
        raise RuntimeError("Pillow is required for image moderation. Install `pillow`.") from exc

    if hasattr(uploaded_file, "read"):
        data = uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        return Image.open(BytesIO(data)).convert("RGB")
    return Image.open(uploaded_file).convert("RGB")


def _keyword_probabilities(name: str) -> dict[str, float]:
    normalized = Path(name or "").stem.lower()
    probabilities = {category: 0.05 for category in CATEGORIES}
    for category, keywords in IMAGE_KEYWORDS.items():
        hits = sum(1 for keyword in keywords if keyword in normalized)
        if hits:
            probabilities[category] = min(0.82, 0.42 + hits * 0.18)
    return probabilities


def score_image(uploaded_file, threshold: float = 0.62, review_band: float = 0.12) -> ModerationResult:
    name = getattr(uploaded_file, "name", "uploaded_image")
    probabilities = _keyword_probabilities(name)
    image = _open_image(uploaded_file)
    arr = np.asarray(image).astype("float32") / 255.0
    red, green, blue = arr[..., 0], arr[..., 1], arr[..., 2]
    brightness = float(arr.mean())
    red_dominance = float(np.mean((red > 0.55) & (red > green * 1.25) & (red > blue * 1.25)))
    skin_proxy = float(np.mean((red > 0.45) & (green > 0.25) & (blue > 0.18) & (red > blue * 1.15)))

    if skin_proxy > 0.38 and brightness > 0.28:
        probabilities["explicit_content"] = max(probabilities["explicit_content"], min(0.75, 0.35 + skin_proxy))
    if red_dominance > 0.12:
        probabilities["harassment"] = max(probabilities["harassment"], min(0.66, 0.38 + red_dominance))
    if image.width < 280 or image.height < 180:
        probabilities["spam"] = max(probabilities["spam"], 0.36)

    max_probability = max(probabilities.values())
    if max_probability >= threshold:
        action = "block"
    elif max_probability >= threshold - review_band:
        action = "review"
    else:
        action = "allow"
    confidence = float(np.clip(abs(max_probability - threshold) / max(threshold, 1 - threshold), 0.0, 1.0))
    if action == "review":
        confidence = min(confidence, 0.55)

    rationale = [
        f"{category.replace('_', ' ')} visual signal {probability:.0%}"
        for category, probability in sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:3]
        if probability >= 0.35
    ]
    if not rationale:
        rationale = ["Image statistics and filename signals stayed below the review band."]

    return ModerationResult(
        content_type="image",
        action=action,
        confidence=confidence,
        max_probability=max_probability,
        scores=[
            CategoryScore(category=category, probability=probabilities[category], triggered=probabilities[category] >= threshold)
            for category in CATEGORIES
        ],
        rationale=rationale,
    )
