"""Graph construction for the NutriGraph nutrition-suggestion agent.

Exposed factory:
- `get_suggestion_agent()` -> compiled two-node LangGraph

The graph runs `suggest_node -> resolve_citations_node` in sequence; it is
referenced from `langgraph.json` so the LangGraph CLI / Studio can serve
it alongside the food-parsing graph, and from `app/suggestions.py` for
the FastAPI endpoint.
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from nutrisuggestion_agent.utils.nodes import (
    resolve_citations_node,
    suggest_node,
)
from nutrisuggestion_agent.utils.state import SuggestionAgentState


@lru_cache(maxsize=1)
def get_suggestion_agent():
    """Return the compiled suggestion graph (singleton per process).

    Like the food agent, this is a one-shot pipeline — callers persist
    results themselves (see `app/suggestions.py`'s `insights.csv` append)
    — so no checkpointer is attached.
    """
    graph = StateGraph(SuggestionAgentState)
    graph.add_node("suggest", suggest_node)
    graph.add_node("resolve_citations", resolve_citations_node)
    graph.add_edge(START, "suggest")
    graph.add_edge("suggest", "resolve_citations")
    graph.add_edge("resolve_citations", END)
    return graph.compile()


__all__ = ["get_suggestion_agent"]
