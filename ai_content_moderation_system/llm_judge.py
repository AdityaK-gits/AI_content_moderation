from __future__ import annotations

from dataclasses import dataclass
import os

from openai import OpenAI

try:
    from .categories import CATEGORIES
except ImportError:
    from categories import CATEGORIES


@dataclass(frozen=True)
class LLMProvider:
    id: str
    label: str
    env_var: str
    model: str
    base_url: str | None = None


PROVIDERS = {
    "openai": LLMProvider(
        id="openai",
        label="OpenAI",
        env_var="OPENAI_API_KEY",
        model=os.getenv("OPENAI_MODERATION_MODEL", "gpt-4.1-mini"),
    ),
    "grok": LLMProvider(
        id="grok",
        label="Grok / xAI",
        env_var="XAI_API_KEY",
        model=os.getenv("XAI_MODEL", "grok-4.5"),
        base_url="https://api.x.ai/v1",
    ),
}


def get_provider(provider_id: str) -> LLMProvider:
    return PROVIDERS.get(provider_id, PROVIDERS["openai"])


def provider_is_configured(provider_id: str) -> bool:
    provider = get_provider(provider_id)
    return bool(os.getenv(provider.env_var))


def configured_provider_labels() -> list[str]:
    return [provider.label for provider in PROVIDERS.values() if provider_is_configured(provider.id)]


def judge_borderline_text(text: str, scores: dict[str, float], provider_id: str = "openai") -> str:
    """Use an LLM for moderation review when the selected provider API key is configured."""
    provider = get_provider(provider_id)
    api_key = os.getenv(provider.env_var)
    if not api_key:
        return f"LLM judgment unavailable: {provider.env_var} is not configured."

    client = OpenAI(api_key=api_key, base_url=provider.base_url) if provider.base_url else OpenAI(api_key=api_key)
    score_lines = "\n".join(f"- {category}: {scores.get(category, 0):.2f}" for category in CATEGORIES)
    response = client.responses.create(
        model=provider.model,
        input=[
            {
                "role": "system",
                "content": (
                    "You are a trust and safety moderation reviewer. Be concise, calibrated, "
                    "and avoid revealing private policy chain-of-thought. Do not invent policy. "
                    "Use the classifier scores as evidence, but override them if the text context clearly warrants it."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Review this user-generated text for hate speech, harassment, explicit content, "
                    "misinformation, and spam. Return exactly four short lines:\n"
                    "Decision: allow, review, or block\n"
                    "Categories: comma-separated categories or none\n"
                    "Rationale: one sentence\n"
                    "Human review: yes or no\n\n"
                    f"Classifier scores:\n{score_lines}\n\nContent:\n{text}"
                ),
            },
        ],
    )
    return getattr(response, "output_text", "").strip() or "LLM returned no text."
