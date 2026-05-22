"""State definitions for the NutriGraph graphs.

The chat graph uses LangGraph's built-in `MessagesState`, so there's nothing
custom to declare for it. The food graph has richer input/output than a
message list, so it gets its own `TypedDict`.
"""

from __future__ import annotations

from typing import TypedDict

from nutrigraph_agent.utils.tools import MealParseRequest, MealParseRow


class FoodAgentState(TypedDict):
    """Food-parsing graph state.

    - `request`: the caller's `MealParseRequest` (date + meals + optional user_id)
    - `user_id`: the resolved user UUID (either the caller's or a freshly minted one)
    - `rows`: the validated, persisted rows produced by the parse node
    """

    request: MealParseRequest
    user_id: str
    rows: list[MealParseRow]
