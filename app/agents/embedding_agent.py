from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import get_settings
from app.services.embeddings import get_embedding_model
from app.services.vectorstore import VectorStoreManager
from app.types import AgentState


class EmbeddingAgent:
    """Agent that chunks documents, creates embeddings, and stores them in a vector DB."""

    def __init__(self):
        self.settings = get_settings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.embeddings = get_embedding_model()
        self.vector_manager = VectorStoreManager(self.embeddings)

    def __call__(self, state: AgentState) -> AgentState:
        documents = state.get("cleaned_documents") or state.get("documents")
        if not documents:
            raise ValueError("No documents found in state for embedding.")

        chunks = self._chunk_documents(documents)
        vectorstore, path = self.vector_manager.build(chunks)

        next_state = dict(state)
        next_state["chunks"] = chunks
        next_state["vectorstore_path"] = path
        next_state["vectorstore"] = vectorstore
        return next_state

    def _chunk_documents(self, documents: list[Document]) -> list[Document]:
        return self.text_splitter.split_documents(documents)

