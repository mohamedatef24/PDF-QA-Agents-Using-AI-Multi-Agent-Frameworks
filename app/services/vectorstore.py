from __future__ import annotations

import uuid
from pathlib import Path
from typing import Tuple

from langchain_community.vectorstores import FAISS, Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import get_settings


class VectorStoreManager:
    def __init__(self, embeddings: Embeddings, backend: str | None = None):
        self.embeddings = embeddings
        self.settings = get_settings()
        self.backend = (backend or self.settings.vectorstore_backend).lower()

    def build(
        self,
        documents: list[Document],
        index_id: str | None = None,
    ) -> Tuple[object, str]:
        """Create and persist a vector store, returning the store and path."""
        index_id = index_id or str(uuid.uuid4())
        persist_path = self.settings.index_storage_path / index_id
        persist_path.mkdir(parents=True, exist_ok=True)

        if self.backend == "chroma":
            vectordb = Chroma.from_documents(
                documents,
                self.embeddings,
                persist_directory=str(persist_path),
            )
            vectordb.persist()
            return vectordb, str(persist_path)

        vectordb = FAISS.from_documents(documents, self.embeddings)
        vectordb.save_local(str(persist_path))
        return vectordb, str(persist_path)

    def load(self, persist_path: str):
        path = Path(persist_path)
        if not path.exists():
            raise FileNotFoundError(f"Vector store path does not exist: {persist_path}")

        if self.backend == "chroma":
            return Chroma(persist_directory=str(path), embedding_function=self.embeddings)

        return FAISS.load_local(str(path), self.embeddings, allow_dangerous_deserialization=True)

