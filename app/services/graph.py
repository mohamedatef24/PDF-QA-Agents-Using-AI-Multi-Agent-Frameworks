from __future__ import annotations

from langgraph.graph import END, StateGraph

from app.agents.embedding_agent import EmbeddingAgent
from app.agents.pdf_loader_agent import PDFLoaderAgent
from app.agents.qa_agent import QuestionAnsweringAgent
from app.types import AgentState


def build_workflow():
    loader = PDFLoaderAgent()
    embedder = EmbeddingAgent()
    qa_agent = QuestionAnsweringAgent()

    workflow = StateGraph(AgentState)
    workflow.add_node("pdf_loader", loader)
    workflow.add_node("embedder", embedder)
    workflow.add_node("qa", qa_agent)

    workflow.set_entry_point("pdf_loader")
    workflow.add_edge("pdf_loader", "embedder")

    def route_after_embedding(state: AgentState):
        if state.get("question"):
            return "qa"
        return "__end__"

    workflow.add_conditional_edges(
        "embedder",
        route_after_embedding,
        {
            "qa": "qa",
            "__end__": END,
        },
    )
    workflow.add_edge("qa", END)
    return workflow.compile()

