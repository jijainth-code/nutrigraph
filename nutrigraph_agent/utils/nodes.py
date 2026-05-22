"""Node functions for the NutriGraph graphs."""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from config import default_meals_per_day
from nutrigraph_agent.utils.state import FoodAgentState
from nutrigraph_agent.utils.tools import (
    FOOD_SYSTEM_PROMPT,
    MealParseBatchLLM,
    MealParseRow,
    build_food_structured_model,
)


def food_parse_node(state: FoodAgentState) -> dict:
    """Food graph node: turn meal descriptions into validated, scored rows."""
    req = state["request"]
    user_id = state["user_id"]
    # Plan tag to stamp on every row we emit. The request validator already
    # ensured `req.meals_per_day` is either None or in time_distributions, so
    # a simple default-fallback is safe.
    meals_per_day = req.meals_per_day or default_meals_per_day

    user_payload = {
        "date": req.date,
        "meals": [m.model_dump() for m in req.meals],
    }
    messages = [
        SystemMessage(content=FOOD_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Parse the following meals and return the `rows` JSON exactly "
                "as specified. Input:\n\n" + json.dumps(user_payload, indent=2)
            )
        ),
    ]

    batch: MealParseBatchLLM = build_food_structured_model().invoke(messages)

    # Attach server-owned fields (user_id, date, meals_per_day) and re-run the
    # stricter Pydantic validators (dominant_category must match highest score,
    # meals_per_day must be supported, etc.).
    rows: list[MealParseRow] = [
        MealParseRow(
            user_id=user_id,
            date=req.date,
            meals_per_day=meals_per_day,
            **row.model_dump(),
        )
        for row in batch.rows
    ]
    return {"rows": rows}
