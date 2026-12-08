from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.vector_store import retrieve

MAX_QUERY_REWRITES = 2


class RAGState(TypedDict, total=False):
    question: str
    search_query: str
    retrieved_chunks: list[dict[str, Any]]
    is_relevant: bool
    rewrite_count: int
    answer: str


def build_rag_workflow(
    index,
    chunks,
    embedding_model,
    answer_generator,
    top_k=4,
    max_rewrites=MAX_QUERY_REWRITES,
):
    """Create a stateful retrieve-grade-rewrite-answer graph."""
    if max_rewrites < 0:
        raise ValueError("max_rewrites must not be negative")

    def retrieve_node(state: RAGState):
        return {
            "retrieved_chunks": retrieve(
                state["search_query"],
                index,
                chunks,
                embedding_model,
                top_k,
            )
        }

    def relevance_node(state: RAGState):
        return {
            "is_relevant": answer_generator.check_relevance(
                state["question"],
                state["retrieved_chunks"],
            )
        }

    def route_after_relevance(state: RAGState):
        if state["is_relevant"]:
            return "generate"
        if state["rewrite_count"] < max_rewrites:
            return "rewrite"
        return "no_answer"

    def rewrite_node(state: RAGState):
        return {
            "search_query": answer_generator.rewrite_query(
                state["question"],
                state["search_query"],
                state["retrieved_chunks"],
            ),
            "rewrite_count": state["rewrite_count"] + 1,
        }

    def generate_node(state: RAGState):
        return {
            "answer": answer_generator.answer(
                state["question"],
                state["retrieved_chunks"],
            )
        }

    def no_answer_node(state: RAGState):
        return {"answer": answer_generator.answer(state["question"], [])}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("check_relevance", relevance_node)
    graph.add_node("rewrite_query", rewrite_node)
    graph.add_node("generate_answer", generate_node)
    graph.add_node("no_relevant_answer", no_answer_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "check_relevance")
    graph.add_conditional_edges(
        "check_relevance",
        route_after_relevance,
        {
            "generate": "generate_answer",
            "rewrite": "rewrite_query",
            "no_answer": "no_relevant_answer",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)
    graph.add_edge("no_relevant_answer", END)
    return graph.compile()
