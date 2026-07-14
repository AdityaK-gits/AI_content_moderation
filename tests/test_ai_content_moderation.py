from __future__ import annotations

import pandas as pd

from ai_content_moderation_system.batch_input import extract_text_rows, infer_text_column
from ai_content_moderation_system.fairness import run_bias_audit
from ai_content_moderation_system.llm_judge import get_provider, judge_borderline_text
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


def test_batch_input_prefers_common_content_column_names() -> None:
    dataframe = pd.DataFrame({"id": [1, 2], "message": ["hello", "buy now"], "score": [3, 4]})

    assert infer_text_column(dataframe) == "message"
    assert extract_text_rows(dataframe, "message") == ["hello", "buy now"]


def test_batch_input_falls_back_to_longest_text_like_column() -> None:
    dataframe = pd.DataFrame(
        {
            "user_id": [101, 102],
            "value": [1, 2],
            "raw_payload": ["This is the full user comment.", "Another post with useful context."],
        }
    )

    assert infer_text_column(dataframe) == "raw_payload"


def test_grok_provider_uses_xai_configuration() -> None:
    provider = get_provider("grok")

    assert provider.env_var == "XAI_API_KEY"
    assert provider.base_url == "https://api.x.ai/v1"


def test_llm_judge_reports_missing_provider_key(monkeypatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    message = judge_borderline_text("hello", {"spam": 0.1}, provider_id="grok")

    assert "XAI_API_KEY is not configured" in message
