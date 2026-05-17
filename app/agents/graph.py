"""
app/agents/graph.py
LangGraph StateGraph. Confirm is now a separate node.

Flow:
  classify_intent
    ├─ clarify   → generate_clarify → END
    ├─ offtopic/injection → generate_offtopic → END
    ├─ compare   → retrieve → generate_compare → END
    ├─ confirm   → retrieve → generate_confirm → END
    └─ recommend/refine → retrieve → generate_recommend → END
"""
from __future__ import annotations
from typing import TypedDict
from langgraph.graph import END, StateGraph
from app.agents.nodes import (
    classify_intent, retrieve,
    generate_clarify, generate_compare,
    generate_confirm, generate_offtopic,
    generate_recommend,
)


class AgentState(TypedDict, total=False):
    messages: list[dict]
    intent: str
    extracted_role: str | None
    extracted_skills: list[str]
    extracted_job_levels: list[str]
    extracted_constraints: str | None
    names_mentioned: list[str]
    last_query: str
    retrieved_items: list[dict]
    reply: str
    recommendations: list[dict]
    end_of_conversation: bool
    turn_count: int


def _route(state: AgentState) -> str:
    intent = state.get("intent", "clarify")
    messages = state.get("messages", [])
    turn = len(messages)

    from app.config import MAX_TOTAL_TURNS
    # Force recommend on last turn
    if turn >= MAX_TOTAL_TURNS - 1 and intent in ("clarify", "compare"):
        return "retrieve"

    if intent in ("offtopic", "injection"):
        return "generate_offtopic"
    elif intent == "clarify":
        return "generate_clarify"
    elif intent == "compare":
        return "retrieve_compare"
    elif intent == "confirm":
        return "retrieve_confirm"
    else:
        # recommend or refine
        return "retrieve"


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("retrieve", retrieve)
    graph.add_node("retrieve_compare", retrieve)
    graph.add_node("retrieve_confirm", retrieve)
    graph.add_node("generate_clarify", generate_clarify)
    graph.add_node("generate_offtopic", generate_offtopic)
    graph.add_node("generate_recommend", generate_recommend)
    graph.add_node("generate_compare", generate_compare)
    graph.add_node("generate_confirm", generate_confirm)

    graph.set_entry_point("classify_intent")

    graph.add_conditional_edges("classify_intent", _route)
    graph.add_edge("retrieve", "generate_recommend")
    graph.add_edge("retrieve_compare", "generate_compare")
    graph.add_edge("retrieve_confirm", "generate_confirm")
    graph.add_edge("generate_clarify", END)
    graph.add_edge("generate_offtopic", END)
    graph.add_edge("generate_recommend", END)
    graph.add_edge("generate_compare", END)
    graph.add_edge("generate_confirm", END)

    return graph


_compiled_app = None


def get_compiled_app():
    global _compiled_app
    if _compiled_app is None:
        _compiled_app = build_graph().compile()
    return _compiled_app


def run_graph(messages: list[dict]) -> dict:
    app = get_compiled_app()
    initial_state: AgentState = {
        "messages": messages,
        "intent": "",
        "extracted_role": None,
        "extracted_skills": [],
        "extracted_job_levels": [],
        "extracted_constraints": None,
        "names_mentioned": [],
        "last_query": "",
        "retrieved_items": [],
        "reply": "",
        "recommendations": [],
        "end_of_conversation": False,
        "turn_count": len(messages),
    }
    result = app.invoke(initial_state)
    return {
        "reply": result.get("reply", ""),
        "recommendations": result.get("recommendations", []),
        "end_of_conversation": result.get("end_of_conversation", False),
    }
