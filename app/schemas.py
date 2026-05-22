"""API-facing request/response Pydantic models for the FastAPI layer.

Graph-internal shapes (MealInput, MealParseRequest, MealParseRow,
MealParseRowLLM, MealParseBatchLLM, enums) live in
`nutrigraph_agent.utils.tools` — we re-export a couple of them here so the
rest of the app can keep doing `from app.schemas import MealInput`.
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from nutrigraph_agent.utils.tools import (  # re-exports for backwards compatibility
    CATEGORY_TO_SCORE_FIELD,
    DominantCategory,
    MealInput,
    MealParseBatchLLM,
    MealParseRequest,
    MealParseRow,
    MealParseRowLLM,
    MealTime,
)


# ---------------------------------------------------------------------------
# Meal-parsing response wrapper (request shape lives in nutrigraph_agent)
# ---------------------------------------------------------------------------


class MealParseResponse(BaseModel):
    user_id: str
    date: str
    rows: List[MealParseRow]
    csv_path: str
    rows_appended: int


class MealRowEditRequest(BaseModel):
    """Body for `PUT /meals/row/{index}`.

    Only `raw_input` is editable — `user_id`, `date`, and `time` are locked to
    whatever's already at that row index. The server re-invokes the food agent
    on the new text, so scores / foods_detected / dominant_category all get
    re-derived from scratch.
    """

    raw_input: str = Field(..., min_length=1)


__all__ = [
    # meal (API response)
    "MealParseResponse",
    "MealRowEditRequest",
    # re-exports from nutrigraph_agent.utils.tools
    "CATEGORY_TO_SCORE_FIELD",
    "DominantCategory",
    "MealInput",
    "MealParseBatchLLM",
    "MealParseRequest",
    "MealParseRow",
    "MealParseRowLLM",
    "MealTime",
]
