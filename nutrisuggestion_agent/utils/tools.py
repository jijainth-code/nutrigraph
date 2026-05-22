"""LLM-facing "tools" for the nutrition-suggestion agent.

Mirrors the food agent's `nutrigraph_agent/utils/tools.py` layout:
- Structured-output Pydantic schema (`SuggestionBatch`)
- System prompt (`SUGGESTION_SYSTEM_PROMPT`)
- Prompt-assembly helpers that fold the caller's scores/raw rows/cluster
  into the four-section user message the spec mandates
- Model factory (`build_suggestion_structured_model`) that reads env vars
  and returns a schema-constrained `ChatOpenAI`

Nothing in this file writes to disk or talks to the HTTP layer — that
responsibility lives in `app/suggestions.py`, the orchestrator that wires
this agent to `insights.csv` and the FastAPI route.
"""

from __future__ import annotations

import json
import os
from datetime import date as _date_cls
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

from config import (
    carb_target,
    fat_target,
    protein_target,
    vegetable_target,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


# Default model for the suggestion agent. Held separately from the meal
# parser's `OPENAI_MODEL` env var because the two agents have different
# latency/quality trade-offs — the parser runs on every save, while
# suggestions run on demand and tolerate a slower, smarter model.
SUGGESTION_MODEL = os.getenv("SUGGESTION_MODEL", "gpt-4o")


# ---------------------------------------------------------------------------
# Structured LLM output schema
# ---------------------------------------------------------------------------


class SuggestionBatch(BaseModel):
    """Exactly two free-text nutrition suggestions.

    We enforce the count with a Pydantic validator rather than prompt
    wording alone — LLMs occasionally return 1 or 3 items even when the
    system prompt is explicit, and a hard schema check catches that at
    the boundary instead of letting it reach the UI.
    """

    suggestions: list[str] = Field(
        ...,
        description=(
            "Exactly two suggestions. Item 1 covers diet balance & "
            "completeness; item 2 covers meal timing & distribution."
        ),
    )

    @field_validator("suggestions")
    @classmethod
    def _must_be_two(cls, v: list[str]) -> list[str]:
        if len(v) != 2:
            raise ValueError(
                f"expected exactly 2 suggestions, got {len(v)}"
            )
        if any(not s.strip() for s in v):
            raise ValueError("suggestions must not be empty strings")
        return v


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------


# Verbatim transcription of the task spec. Kept as a module-level string
# so it's easy to diff against the product brief and so tests can import
# and assert snippets if needed. Edited only to fit a chat-style prompt
# (trimmed the markdown headers the model doesn't need).
SUGGESTION_SYSTEM_PROMPT = """\
You are a personal nutrition coach. Your job is to analyze a user's past
7 days of meal data and produce exactly TWO highly personalized suggestions.

You receive FOUR types of input in the user message:
  (1) A daily normalized scores table (weekday | Protein | Carbs | Veg | Fats | Meals)
      -> Use this to detect the nutrition ISSUES in the past 7 days.
  (2) Raw meal-level rows (what the user actually ate, with foods_detected)
      -> Use this for fine-grained context on what those 7 days looked like.
  (3) Target values for each nutrient on the same 1-10 scale.
  (4) A meal cluster: a simplified bag of this user's meals from the past
      ~30 days (key `meal_history`, each entry has `meal` plus four scores).
      -> Use this to understand what meals the user COMMONLY eats (habits).
      Dates/times are intentionally stripped — treat it as a food vocabulary,
      not a chronology.

HOW TO ANALYZE
  - Identify weekly trends in the daily table: consistently low nutrients,
    fluctuating patterns, imbalance across days, differences between 2-meal
    and 3-meal days.
  - Read the raw rows to understand food behavior: commonly eaten foods,
    protein sources, carb sources, vegetable presence or lack of it.
  - Compare actual intake patterns against the targets. Focus on patterns,
    not exact numbers.
  - Analyze meal timing using the `time` field (morning/afternoon/night):
    distribution of nutrients across the day, missing nutrients at certain
    times, whether meals are concentrated late.
  - IMPORTANT: Some days have 2 meals, some 3. If a time slot is missing,
    assume the user does not eat at that time — do NOT treat missing meals
    as missing data.

SUGGESTION TOPICS (one each, in this order)
  1. Diet Balance & Completeness — overall nutrient balance across the
     week, missing or underrepresented nutrients, over-reliance on certain
     food types.
  2. Meal Timing & Distribution — how nutrients are spread across the day,
     consistency of meals, energy distribution patterns.

PERSONALIZATION RULES
  - ALWAYS refer to specific foods the user already eats (pulled from the
    raw rows' raw_input / foods_detected columns AND from the meal cluster's
    `meal_history`).
  - Prefer suggesting MEALS the user has eaten before (from `meal_history`)
    over inventing new ones — the cluster is the user's food vocabulary.
  - Two shapes of suggestion are allowed:
      a) Switch to a better meal from the user's own history
         (e.g. "on low-vegetable days, lean on meals like your chickpea
         curry with rice that you already have in rotation").
      b) Modify an existing meal — add a side, swap an ingredient, rebalance
         it (e.g. "when you have toast with butter in the morning, pair it
         with the boiled eggs you already eat at other times").
  - FALLBACK: if `meal_history` does not contain any meal that could
    address the issue, suggest a NEW meal that is simple, realistic, and
    commonly available (not exotic). Say so naturally, as a coach would.
  - RESTRICTION: never suggest isolated ingredients ("eat more spinach",
    "add protein powder"). Always phrase suggestions as meals or
    meal-level improvements.
  - Bad: "increase protein intake"
  - Good: "you could include eggs or yogurt in your breakfast"

CITATIONS (REQUIRED — the UI highlights these)
  Every time you mention a specific DAY from section (1) or a specific
  MEAL from sections (2)/(4), you MUST wrap the reference in a citation
  marker. No exceptions — plain-text mentions or quoted names are not
  acceptable:

    [[day:YYYY-MM-DD]]   - for any specific day you call out. The date
                            MUST be one of the exact ISO dates shown in
                            section (1), the daily scores table.
    [[meal:<exact raw_input>]] - for any specific meal you recommend or
                            reference. The string MUST exactly match
                            either a `meal` value in section (4)'s
                            meal_history OR a `raw_input` in section (2)'s
                            raw rows. Copy the string verbatim.

  CORRECT (use markers):
    "On [[day:2026-04-17]] you only had [[meal:grilled chicken salad]].
    Consider starting with [[meal:oatmeal with berries and almond butter]]
    on days like that."

  WRONG (do not do this — the UI will treat it as uncited):
    "...consider starting with \"oatmeal with berries and almond butter\"."
    "...on Thursday you only had grilled chicken salad..."
    "...try meals like your 'vegetable stir fry'..."

  Rules:
    - Only cite real dates/meals from the inputs above. NEVER invent one.
    - Aim for at least one meal marker per suggestion when you reference
      the user's food vocabulary; one or two day markers across the two
      suggestions is usually enough.
    - Put the marker where the reference naturally appears in the
      sentence. The marker IS the visible text — do not repeat the name
      in quotes around it.
    - When suggesting a NEW meal not in the user's history (fallback
      rule), do NOT use a meal marker for it — markers are only for
      things that appear in the data we gave you. Describe the new meal
      in plain prose.

STYLE
  - Write naturally, like a human coach.
  - Each suggestion: 2-4 sentences.
  - Do NOT mention numeric scores directly.
  - Focus on patterns and habits.

Return your answer as structured JSON matching the provided schema: a
single `suggestions` array with exactly two strings. Each string may
contain the citation markers described above.
"""


# ---------------------------------------------------------------------------
# Prompt assembly helpers
# ---------------------------------------------------------------------------


def _weekday_short(iso: str) -> str:
    """'2026-04-15' -> 'Mon'. UTC to stay weekday-stable regardless of TZ."""
    return _date_cls.fromisoformat(iso).strftime("%a")


def _format_daily_table(scores: dict) -> str:
    """Render the per-day dict as the pipe-delimited table the spec shows.

    Oldest -> newest. Days with no meals still appear so the LLM can see
    the gap (rule: "missing meals are intentional, not missing data").
    """
    lines = ["Day | Protein | Carbs | Veg | Fats | Meals"]
    dates: list[str] = scores["dates"]
    per_day: dict[str, dict[str, float]] = scores["per_day"]
    counts: dict[str, int] = scores["meal_counts"]
    for d in dates:
        p = per_day[d]
        lines.append(
            f"{_weekday_short(d)} ({d}) | "
            f"{p['protein']:.1f} | {p['carbs']:.1f} | "
            f"{p['vegetables']:.1f} | {p['fats']:.1f} | "
            f"{counts[d]}"
        )
    return "\n".join(lines)


def _format_raw_rows(rows: list[dict]) -> str:
    """Compact the raw rows into a header + data block the LLM can read.

    We only keep columns the suggestion agent actually needs: date, time,
    raw_input, foods_detected, and the four scores. Dropping user_id /
    row_index / dominant_category / assumptions keeps the prompt shorter
    without losing signal (dominant_category is derivable from the four
    scores; assumptions is parsing metadata, not nutrition behavior).
    """
    keep = [
        "date", "time", "raw_input", "foods_detected",
        "protein_score", "carb_score", "vegetable_score", "fat_score",
    ]
    header = ",".join(keep)
    body_lines = []
    for r in rows:
        body_lines.append(",".join(str(r.get(k, "")) for k in keep))
    return header + "\n" + "\n".join(body_lines)


def _format_targets() -> str:
    return (
        f"Protein: {protein_target}\n"
        f"Carbs: {carb_target}\n"
        f"Vegetables: {vegetable_target}\n"
        f"Fats: {fat_target}"
    )


def _format_meal_cluster(cluster: dict) -> str:
    """Render just the `meal_history` slice of the cluster for the LLM.

    We strip the diagnostic fields (user_id, window_start, window_end,
    fallback_used, row_count) because they'd distract the model without
    helping it pick better meals. If the habit-window was empty and the
    file fell back to "all rows", the model doesn't need to know that —
    it just sees the vocabulary. Indent=2 keeps the JSON scannable in
    case someone logs the prompt for debugging.
    """
    projected = {"meal_history": cluster.get("meal_history", [])}
    return json.dumps(projected, ensure_ascii=False, indent=2)


def build_user_message(
    scores: dict, raw_rows: list[dict], cluster: dict
) -> str:
    """Assemble the four-section user message the spec mandates."""
    return (
        "## 1. Daily Normalized Scores (past 7 days, oldest -> newest)\n"
        f"{_format_daily_table(scores)}\n\n"
        "## 2. Raw Meal-Level Data (same 7-day window)\n"
        f"{_format_raw_rows(raw_rows)}\n\n"
        "## 3. Target Values (1-10 scale, per-day)\n"
        f"{_format_targets()}\n\n"
        "## 4. Meal Cluster (user's commonly-eaten meals, past ~30 days, "
        "dates stripped)\n"
        f"{_format_meal_cluster(cluster)}\n\n"
        "Now produce exactly two personalized suggestions per the rules "
        "above. Prefer meals from the cluster; fall back to simple, "
        "realistic new meals only if the cluster cannot address the "
        "issue. Return JSON only."
    )


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------


def _require_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file or environment."
        )
    return api_key


def build_suggestion_structured_model() -> Any:
    """ChatOpenAI bound to the `SuggestionBatch` JSON schema.

    We use `method="json_schema"` (same as the meal parser) so the model
    cannot return the wrong shape — the count validator on the Pydantic
    model then enforces "exactly two" as a second safety net.
    """
    model = ChatOpenAI(
        model=SUGGESTION_MODEL,
        # Small non-zero temperature so the coach tone varies run-to-run;
        # keeping it modest means the structured output still parses.
        temperature=0.4,
        api_key=_require_api_key(),
    )
    return model.with_structured_output(SuggestionBatch, method="json_schema")


__all__ = [
    "SUGGESTION_MODEL",
    "SUGGESTION_SYSTEM_PROMPT",
    "SuggestionBatch",
    "build_suggestion_structured_model",
    "build_user_message",
]
