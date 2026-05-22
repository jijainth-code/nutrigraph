"""State definition for the nutrition-suggestion graph.

The suggestion agent is a two-step pipeline:
  1. `suggest_node` calls the LLM, fills `raw_suggestions`
  2. `resolve_citations_node` validates inline markers, fills
     `cleaned_texts` + `citations`

`total=False` because each node only writes a partial dict into the state;
LangGraph merges the returned keys. Declaring each key makes it explicit
which node is expected to populate what.
"""

from __future__ import annotations

from typing import TypedDict

from nutrisuggestion_agent.utils.citations import Citation


class SuggestionAgentState(TypedDict, total=False):
    """Suggestion-graph state.

    Inputs (provided by the caller via `agent.invoke(...)`):
      - `scores`:    output of `weekly_per_day_scores` (7-day window).
      - `raw_rows`:  meal rows that fall inside the same window.
      - `cluster`:   full cluster dict (incl. diagnostics) for habit context.

    Populated by nodes:
      - `raw_suggestions`: LLM's 2-item list, possibly with `[[...]]` markers
      - `cleaned_texts`:   marker-validated text (invalid markers stripped)
      - `citations`:       parallel to `cleaned_texts`, one list per item
    """

    # Inputs
    scores: dict
    raw_rows: list[dict]
    cluster: dict

    # Node outputs
    raw_suggestions: list[str]
    cleaned_texts: list[str]
    citations: list[list[Citation]]


__all__ = ["SuggestionAgentState"]
