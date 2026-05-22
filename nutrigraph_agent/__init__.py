"""NutriGraph's LangGraph agent.

Public surface:
- `get_food_agent` — compiled graph factory
- Schemas from `nutrigraph_agent.utils.tools` — re-exported for convenience
"""

from nutrigraph_agent.agent import get_food_agent
from nutrigraph_agent.utils.tools import (
    CATEGORY_TO_SCORE_FIELD,
    DominantCategory,
    MealInput,
    MealParseBatchLLM,
    MealParseRequest,
    MealParseRow,
    MealParseRowLLM,
    MealTime,
)

__all__ = [
    "get_food_agent",
    "CATEGORY_TO_SCORE_FIELD",
    "DominantCategory",
    "MealInput",
    "MealParseBatchLLM",
    "MealParseRequest",
    "MealParseRow",
    "MealParseRowLLM",
    "MealTime",
]
