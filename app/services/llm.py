from __future__ import annotations

from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama

from app.config import get_settings


def get_llm(**overrides: Any):
    """Return an LLM instance using the configured provider."""
    settings = get_settings()
    provider = overrides.pop("provider", settings.llm_provider).lower()

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for the OpenAI provider.")
        model_name = overrides.pop("model", settings.openai_model)
        return ChatOpenAI(api_key=settings.openai_api_key, model=model_name, **overrides)

    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for the Anthropic provider.")
        return ChatAnthropic(api_key=settings.anthropic_api_key, **overrides)

    if provider in {"llama", "ollama"}:
        base_url = overrides.pop("base_url", settings.llama_base_url)
        if not base_url:
            raise ValueError("LLAMA_BASE_URL is required for the Llama (Ollama) provider.")
        return ChatOllama(model=overrides.pop("model", "llama3"), base_url=base_url, **overrides)

    raise ValueError(f"Unsupported LLM provider: {provider}")

