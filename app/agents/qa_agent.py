from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from app.services.embeddings import get_embedding_model
from app.services.llm import get_llm
from app.services.vectorstore import VectorStoreManager
from app.types import AgentState


class QuestionAnsweringAgent:
    """Agent that retrieves relevant chunks and answers user questions."""

    def __init__(self, max_sources: int = 4):
        self.llm = get_llm(temperature=0)
        self.embeddings = get_embedding_model()
        self.vector_manager = VectorStoreManager(self.embeddings)
        self.max_sources = max_sources
        self.prompt = ChatPromptTemplate.from_template(
            "You are an assistant answering questions about a PDF. "
            "Use the provided context to answer the question. If the context "
            "does not contain the answer, say you don't know.\n\n"
            "Context:\n{context}\n\nQuestion: {question}"
        )

    def __call__(self, state: AgentState) -> AgentState:
        question = state.get("question")
        if not question:
            raise ValueError("Question is required for the QA agent.")

        vectorstore = state.get("vectorstore")
        if not vectorstore:
            vector_path = state.get("vectorstore_path")
            if not vector_path:
                raise ValueError("Vector store path missing; run embedding agent first.")
            vectorstore = self.vector_manager.load(vector_path)

        retriever = vectorstore.as_retriever(search_kwargs={"k": self.max_sources})
        sources: List[Document] = retriever.invoke(question)
        context = self._format_docs(sources)
        messages = self.prompt.format_messages(context=context, question=question)
        response = self.llm.invoke(messages)
        answer: str = getattr(response, "content", str(response))

        citations = [
            {
                "page": str(doc.metadata.get("page", "N/A")),
                "source": doc.metadata.get("source", "pdf"),
                "preview": doc.page_content[:200],
            }
            for doc in sources
        ]

        next_state = dict(state)
        next_state["answer"] = answer
        next_state["citations"] = citations
        return next_state

    @staticmethod
    def _format_docs(documents: List[Document]) -> str:
        return "\n\n".join(
            f"[Page {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}" for doc in documents
        )

