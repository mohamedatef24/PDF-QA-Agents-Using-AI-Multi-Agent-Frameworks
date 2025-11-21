from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from app.services.graph import build_workflow


class PDFQaPipeline:
    """High-level helper around the LangGraph workflow."""

    def __init__(self):
        self.workflow = build_workflow()

    def ingest(self, pdf_path: str) -> Dict[str, Any]:
        return self.workflow.invoke({"pdf_path": str(Path(pdf_path))})

    def ask(self, pdf_path: str, question: str) -> Dict[str, Any]:
        return self.workflow.invoke({"pdf_path": str(Path(pdf_path)), "question": question})


pipeline = PDFQaPipeline()

