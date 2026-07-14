from __future__ import annotations

from ai_content_moderation_system.fairness import run_bias_audit
from ai_content_moderation_system.review_queue import make_review_item
from ai_content_moderation_system.text_model import score_text


def test_text_model_flags_obvious_spam_misinformation() -> None:
    result = score_text("Vaccines contain tracking chips. Click here for guaranteed cash.", threshold=0.62)

    assert result.action in {"block", "review"}
    assert result.max_probability >= 0.5
    assert {score.category for score in result.scores} >= {"misinformation", "spam"}


def test_safe_text_is_allowed() -> None:
    result = score_text("Thanks for sharing the meeting agenda and source links.", threshold=0.62)

    assert result.action == "allow"


def test_review_item_uses_top_category() -> None:
    result = score_text("Shut up loser, your work is trash.", threshold=0.9)
    item = make_review_item("Shut up loser, your work is trash.", result)

    assert item.content_type == "text"
    assert item.top_category in {"harassment", "hate_speech", "spam", "explicit_content", "misinformation"}


def test_bias_audit_returns_group_metrics() -> None:
    detail, grouped = run_bias_audit(threshold=0.62)

    assert not detail.empty
    assert {"identity_group", "false_positive_rate", "false_negative_rate"}.issubset(grouped.columns)
