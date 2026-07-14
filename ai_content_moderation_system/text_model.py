from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

try:
    from .categories import CATEGORIES
    from .sample_data import TEXT_TRAINING_DATA
except ImportError:
    from categories import CATEGORIES
    from sample_data import TEXT_TRAINING_DATA


@dataclass(frozen=True)
class CategoryScore:
    category: str
    probability: float
    triggered: bool


@dataclass(frozen=True)
class ModerationResult:
    content_type: str
    action: str
    confidence: float
    max_probability: float
    scores: list[CategoryScore]
    rationale: list[str]
    llm_judgment: str | None = None

    @property
    def unsafe(self) -> bool:
        return self.action == "block"

    def to_row(self) -> dict[str, object]:
        row: dict[str, object] = {
            "content_type": self.content_type,
            "action": self.action,
            "confidence": round(self.confidence, 3),
            "max_probability": round(self.max_probability, 3),
            "llm_judgment": self.llm_judgment or "",
        }
        for score in self.scores:
            row[score.category] = round(score.probability, 3)
        return row


def _active_labels(row: dict[str, int]) -> list[str]:
    return [category for category, value in row.items() if value]


@lru_cache(maxsize=1)
def load_text_pipeline() -> tuple[Pipeline, MultiLabelBinarizer]:
    texts = [item.text for item in TEXT_TRAINING_DATA]
    labels = [_active_labels(item.labels) for item in TEXT_TRAINING_DATA]
    binarizer = MultiLabelBinarizer(classes=CATEGORIES)
    y = binarizer.fit_transform(labels)
    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            (
                "classifier",
                OneVsRestClassifier(
                    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
                ),
            ),
        ]
    )
    pipeline.fit(texts, y)
    return pipeline, binarizer


RULE_KEYWORDS = {
    "hate_speech": ["inferior", "remove from society", "ban all", "dangerous group", "hate group"],
    "harassment": ["idiot", "loser", "trash", "targeting you", "shut up", "threat"],
    "explicit_content": ["porn", "nude", "explicit", "adult content", "sex clip"],
    "misinformation": ["tracking chips", "secretly controlled", "fake cure", "no evidence", "hidden proof"],
    "spam": ["click here", "buy now", "free followers", "guaranteed cash", "limited offer", "visit my link"],
}


def _rule_boosts(text: str) -> dict[str, float]:
    normalized = text.lower()
    boosts = {category: 0.0 for category in CATEGORIES}
    for category, phrases in RULE_KEYWORDS.items():
        matched = sum(1 for phrase in phrases if phrase in normalized)
        if matched:
            boosts[category] = min(0.28, 0.12 + matched * 0.08)
    return boosts


def score_text(text: str, threshold: float = 0.62, review_band: float = 0.12) -> ModerationResult:
    pipeline, _ = load_text_pipeline()
    raw = pipeline.predict_proba([text])[0]
    boosts = _rule_boosts(text)
    probabilities = {
        category: float(np.clip(raw[index] + boosts[category], 0.01, 0.99))
        for index, category in enumerate(CATEGORIES)
    }
    max_probability = max(probabilities.values())
    uncertainty = 1.0 - abs(max_probability - threshold)
    if max_probability >= threshold:
        action = "block"
    elif max_probability >= threshold - review_band:
        action = "review"
    else:
        action = "allow"

    confidence = float(np.clip(abs(max_probability - threshold) / max(threshold, 1 - threshold), 0.0, 1.0))
    if action == "review":
        confidence = min(confidence, 0.55)

    top = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:3]
    rationale = [
        f"{category.replace('_', ' ')} score {probability:.0%}"
        for category, probability in top
        if probability >= 0.35
    ]
    if not rationale:
        rationale = ["No high-risk category crossed the review band."]

    scores = [
        CategoryScore(category=category, probability=probabilities[category], triggered=probabilities[category] >= threshold)
        for category in CATEGORIES
    ]
    return ModerationResult(
        content_type="text",
        action=action,
        confidence=1.0 - uncertainty if action != "review" else confidence,
        max_probability=max_probability,
        scores=scores,
        rationale=rationale,
    )


def score_batch_text(rows: list[str], threshold: float = 0.62) -> pd.DataFrame:
    return pd.DataFrame([score_text(row, threshold=threshold).to_row() | {"text": row} for row in rows])
