"""Graph construction for the NutriGraph food-parsing agent.

Exposed factory:
- `get_food_agent()`  -> compiled one-shot meal-parsing graph

The food agent is referenced from `langgraph.json` so the LangGraph CLI /
Studio can serve it, and from `app/main.py` for the FastAPI endpoints.
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from nutrigraph_agent.utils.nodes import food_parse_node
from nutrigraph_agent.utils.state import FoodAgentState


@lru_cache(maxsize=1)
def get_food_agent():
    """Return the compiled food-parsing graph (singleton per process).

    The food agent is a one-shot pipeline — callers already store results in
    the CSV — so no checkpointer is attached.
    """
    graph = StateGraph(FoodAgentState)
    graph.add_node("parse", food_parse_node)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", END)
    return graph.compile()


__all__ = ["get_food_agent"]
