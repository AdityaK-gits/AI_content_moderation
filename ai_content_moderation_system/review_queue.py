from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from uuid import uuid4

try:
    from .text_model import ModerationResult
except ImportError:
    from text_model import ModerationResult


@dataclass(frozen=True)
class ReviewItem:
    id: str
    created_at: str
    content_type: str
    content_preview: str
    suggested_action: str
    confidence: float
    top_category: str
    reviewer_decision: str = "pending"
    reviewer_note: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def make_review_item(content: str, result: ModerationResult) -> ReviewItem:
    top_score = max(result.scores, key=lambda score: score.probability)
    preview = content[:240] + ("..." if len(content) > 240 else "")
    return ReviewItem(
        id=str(uuid4())[:8],
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        content_type=result.content_type,
        content_preview=preview,
        suggested_action=result.action,
        confidence=round(result.confidence, 3),
        top_category=top_score.category,
    )
