from __future__ import annotations

from typing import Any

from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_settings


def get_embedding_model(**overrides: Any):
    settings = get_settings()
    backend = overrides.pop("backend", settings.vectorstore_backend)

    # Choose embeddings provider independently of vector backend
    embedding_model = overrides.pop("model", settings.embedding_model)
    provider = overrides.pop("provider", "huggingface").lower()

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings.")
        return OpenAIEmbeddings(model=embedding_model, api_key=settings.openai_api_key, **overrides)

    # Default to HuggingFace sentence transformers (works offline with cached weights)
    return HuggingFaceEmbeddings(model_name=embedding_model, **overrides)

