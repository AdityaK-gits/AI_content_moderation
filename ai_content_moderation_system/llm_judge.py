from __future__ import annotations

import os

from openai import OpenAI

try:
    from .categories import CATEGORIES
except ImportError:
    from categories import CATEGORIES


def judge_borderline_text(text: str, scores: dict[str, float], model: str = "gpt-4.1-mini") -> str:
    """Use an LLM for borderline moderation decisions when OPENAI_API_KEY is configured."""
    if not os.getenv("OPENAI_API_KEY"):
        return "LLM judgment unavailable: OPENAI_API_KEY is not configured."

    client = OpenAI()
    score_lines = "\n".join(f"- {category}: {scores.get(category, 0):.2f}" for category in CATEGORIES)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": (
                    "You are a trust and safety moderation reviewer. Be concise, calibrated, "
                    "and avoid revealing private policy chain-of-thought."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Review this borderline user-generated text. Return: decision, categories, "
                    "brief policy rationale, and whether human review is needed.\n\n"
                    f"Classifier scores:\n{score_lines}\n\nContent:\n{text}"
                ),
            },
        ],
    )
    return getattr(response, "output_text", "").strip() or "LLM returned no text."
