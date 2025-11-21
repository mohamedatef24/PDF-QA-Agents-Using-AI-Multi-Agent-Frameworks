from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from pypdf import PdfReader

from app.types import AgentState


class PDFLoaderAgent:
    """Agent responsible for reading and cleaning PDF content."""

    def __init__(self, min_characters: int = 10):
        self.min_characters = min_characters

    def __call__(self, state: AgentState) -> AgentState:
        pdf_path = state.get("pdf_path")
        if not pdf_path:
            raise ValueError("PDF path is required for the loader agent.")

        documents = self._load_pdf(pdf_path)
        cleaned_documents = [doc for doc in (self._clean_document(doc) for doc in documents) if doc]

        next_state = dict(state)
        next_state["documents"] = documents
        next_state["cleaned_documents"] = cleaned_documents
        next_state["metadata"] = {
            "pdf_name": Path(pdf_path).name,
            "total_pages": str(len(documents)),
        }
        return next_state

    def _load_pdf(self, pdf_path: str) -> List[Document]:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        reader = PdfReader(str(path))
        documents: List[Document] = []
        for page_number, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            documents.append(
                Document(
                    page_content=raw_text,
                    metadata={
                        "page": page_number,
                        "source": path.name,
                    },
                )
            )
        return documents

    def _clean_document(self, document: Document) -> Document | None:
        text = document.page_content
        text = text.replace("\u00a0", " ")
        text = " ".join(text.split())
        if len(text) < self.min_characters:
            return None

        return Document(page_content=text, metadata=document.metadata)

