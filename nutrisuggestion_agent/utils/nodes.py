"""Node functions for the nutrition-suggestion graph."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from nutrisuggestion_agent.utils.citations import resolve_citations
from nutrisuggestion_agent.utils.state import SuggestionAgentState
from nutrisuggestion_agent.utils.tools import (
    SUGGESTION_SYSTEM_PROMPT,
    SuggestionBatch,
    build_suggestion_structured_model,
    build_user_message,
)


def suggest_node(state: SuggestionAgentState) -> dict:
    """Call the LLM with the four-section prompt; return raw suggestions.

    The structured-output binding on the model enforces the
    `SuggestionBatch` shape (exactly two non-empty strings); we surface
    the raw texts onto the state so the next node can run the citation
    resolver on them.
    """
    scores = state["scores"]
    raw_rows = state["raw_rows"]
    cluster = state["cluster"]

    messages = [
        SystemMessage(content=SUGGESTION_SYSTEM_PROMPT),
        HumanMessage(content=build_user_message(scores, raw_rows, cluster)),
    ]
    batch: SuggestionBatch = build_suggestion_structured_model().invoke(messages)
    return {"raw_suggestions": list(batch.suggestions)}


def resolve_citations_node(state: SuggestionAgentState) -> dict:
    """Validate inline `[[day:...]]` / `[[meal:...]]` markers.

    Inputs:
      - `raw_suggestions`  set by `suggest_node`
      - `scores["dates"]`  ISO dates that are legal `day` refs
      - `cluster` + `raw_rows`  catalog of legal `meal` refs

    Outputs (written to state):
      - `cleaned_texts`: same 2-item list with valid markers preserved and
        invalid markers downgraded to plain text (so the UI never renders
        a broken pill).
      - `citations`: parallel per-suggestion list of `Citation` objects
        describing every marker the LLM emitted (valid or not).
    """
    scores = state["scores"]
    raw_rows = state["raw_rows"]
    cluster = state["cluster"]
    raw_suggestions = state["raw_suggestions"]

    cluster_meals = [
        entry.get("meal", "") for entry in cluster.get("meal_history", [])
    ]
    raw_meals = [r.get("raw_input", "") for r in raw_rows]

    cleaned_texts, citations = resolve_citations(
        raw_suggestions,
        valid_dates=scores["dates"],
        cluster_meals=cluster_meals,
        raw_meals=raw_meals,
    )
    return {"cleaned_texts": cleaned_texts, "citations": citations}


__all__ = ["suggest_node", "resolve_citations_node"]
