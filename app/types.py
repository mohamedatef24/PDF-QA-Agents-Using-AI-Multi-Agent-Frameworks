from __future__ import annotations

from typing import Dict, List, Optional, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict, total=False):
    pdf_path: str
    documents: List[Document]
    cleaned_documents: List[Document]
    chunks: List[Document]
    vectorstore: object
    vectorstore_path: str
    question: str
    answer: str
    citations: List[Dict[str, str]]
    metadata: Dict[str, str]


class LoaderPayload(TypedDict):
    documents: List[Document]
    metadata: Dict[str, str]


class EmbeddingPayload(TypedDict):
    chunks: List[Document]
    vectorstore_path: str

