"""NutriGraph's nutrition-suggestion agent.

Public surface:
- `get_suggestion_agent` — compiled graph factory
- `Citation` — per-marker metadata the graph emits in its output
- `SuggestionBatch`, `SUGGESTION_MODEL` — re-exported for convenience
"""

from nutrisuggestion_agent.agent import get_suggestion_agent
from nutrisuggestion_agent.utils.citations import Citation, resolve_citations
from nutrisuggestion_agent.utils.tools import (
    SUGGESTION_MODEL,
    SUGGESTION_SYSTEM_PROMPT,
    SuggestionBatch,
    build_suggestion_structured_model,
    build_user_message,
)

__all__ = [
    "get_suggestion_agent",
    "Citation",
    "resolve_citations",
    "SUGGESTION_MODEL",
    "SUGGESTION_SYSTEM_PROMPT",
    "SuggestionBatch",
    "build_suggestion_structured_model",
    "build_user_message",
]
