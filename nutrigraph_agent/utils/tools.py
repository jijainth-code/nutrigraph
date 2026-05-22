"""LLM-facing "tools" the graph nodes wire together.

Following the canonical LangGraph project layout, this module collects:
- Structured-output Pydantic schemas (the JSON shapes we force on the model)
- System prompts
- Model-factory functions that read env vars and return configured `ChatOpenAI`
  instances (plain chat model, or a structured-output-bound model)
"""

from __future__ import annotations

import os
import re
from typing import List, Literal, Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator, model_validator

from config import default_meals_per_day, time_distributions


# ---------------------------------------------------------------------------
# Types shared across the meal pipeline
# ---------------------------------------------------------------------------

# Which `meals_per_day` values we accept on writes. Kept as a constant so
# API error messages stay consistent with config.py (currently {2, 3}).
SUPPORTED_MEALS_PER_DAY: tuple[int, ...] = tuple(sorted(time_distributions.keys()))


DominantCategory = Literal["protein", "carbs", "vegetables", "fats"]

# Exactly three meal slots. Snacks must be attributed to whichever of these
# three they were eaten nearest to — there is no separate "snack" slot.
MealTime = Literal["morning", "afternoon", "night"]

# Map the four categories to their score field names. The spec uses singular
# score names (protein_score, carb_score, vegetable_score, fat_score) but
# plural-ish category names (protein, carbs, vegetables, fats), so we keep an
# explicit mapping rather than munging strings.
CATEGORY_TO_SCORE_FIELD: dict[DominantCategory, str] = {
    "protein": "protein_score",
    "carbs": "carb_score",
    "vegetables": "vegetable_score",
    "fats": "fat_score",
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# API-shaped meal schemas (consumed by the graph and the FastAPI layer)
# ---------------------------------------------------------------------------


class MealInput(BaseModel):
    """One row from the user's meal log."""

    time: MealTime = Field(..., description="morning, afternoon, or night")
    food: str = Field(..., min_length=1, description="Free-text food description.")


class MealParseRequest(BaseModel):
    """Input payload for the food-parsing graph.

    `user_id` identifies the eater. Every parsed meal from this request is
    stored under that UUID, so subsequent submissions by the same user append
    to their history.

    `meals_per_day` captures the eating plan the user is on *while logging
    these meals* — it's persisted per row in the CSV and the daily progress
    chart reads it back directly (no separate UI toggle). Omitting it falls
    back to `config.default_meals_per_day`.
    """

    date: str = Field(..., description="YYYY-MM-DD")
    meals: List[MealInput] = Field(..., min_length=1)
    user_id: Optional[str] = Field(
        default=None,
        description="Optional UUID identifying the user. The server mints one when omitted.",
    )
    meals_per_day: Optional[int] = Field(
        default=None,
        description=(
            "Meal plan to tag these rows with. Must be one of the values "
            "registered in config.time_distributions (currently 2 or 3). "
            "Defaults to config.default_meals_per_day when omitted."
        ),
    )

    @field_validator("date")
    @classmethod
    def _validate_date(cls, v: str) -> str:
        if not _DATE_RE.match(v):
            raise ValueError("date must be formatted as YYYY-MM-DD")
        return v

    @field_validator("meals_per_day")
    @classmethod
    def _validate_meals_per_day(cls, v: Optional[int]) -> Optional[int]:
        # `None` is legal here — we lazily default to `default_meals_per_day`
        # downstream so both "omitted" and "explicit default" behave the same.
        if v is None:
            return v
        if v not in time_distributions:
            raise ValueError(
                f"meals_per_day must be one of {SUPPORTED_MEALS_PER_DAY}, got {v!r}"
            )
        return v


# ---------------------------------------------------------------------------
# LLM-facing structured output
# ---------------------------------------------------------------------------


class MealParseRowLLM(BaseModel):
    """Shape the LLM fills in per meal via structured output.

    Deliberately omits `user_id` and `date` — those are server-owned and
    attached after the model returns, so the LLM can't invent UUIDs.

    Score range is 0..10 (not 1..10) so the prompt can instruct the model
    to emit all-zero rows when the user's input signals a fast / skipped
    meal ("didn't eat", "fasting", "nothing", etc.).
    """

    time: MealTime
    raw_input: str
    foods_detected: List[str] = Field(..., min_length=1)
    protein_score: int = Field(..., ge=0, le=10)
    carb_score: int = Field(..., ge=0, le=10)
    vegetable_score: int = Field(..., ge=0, le=10)
    fat_score: int = Field(..., ge=0, le=10)
    dominant_category: DominantCategory
    assumptions: str = Field(default="")


class MealParseBatchLLM(BaseModel):
    """Top-level container the LLM returns for a whole parse request."""

    rows: List[MealParseRowLLM] = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Final validated row (what we persist to CSV and return via the API)
# ---------------------------------------------------------------------------


class MealParseRow(BaseModel):
    user_id: str
    date: str
    time: MealTime
    raw_input: str
    foods_detected: List[str] = Field(..., min_length=1)
    protein_score: int = Field(..., ge=0, le=10)
    carb_score: int = Field(..., ge=0, le=10)
    vegetable_score: int = Field(..., ge=0, le=10)
    fat_score: int = Field(..., ge=0, le=10)
    dominant_category: DominantCategory
    assumptions: str = ""
    meals_per_day: int = Field(
        default=default_meals_per_day,
        description=(
            "Eating plan tagged on this row at write time — read back by the "
            "daily progress chart to choose the right time-distribution."
        ),
    )

    @field_validator("date")
    @classmethod
    def _validate_date(cls, v: str) -> str:
        if not _DATE_RE.match(v):
            raise ValueError("date must be formatted as YYYY-MM-DD")
        return v

    @field_validator("meals_per_day")
    @classmethod
    def _validate_meals_per_day(cls, v: int) -> int:
        if v not in time_distributions:
            raise ValueError(
                f"meals_per_day must be one of {SUPPORTED_MEALS_PER_DAY}, got {v!r}"
            )
        return v

    @model_validator(mode="after")
    def _dominant_must_match_highest(self) -> "MealParseRow":
        scores = {
            "protein": self.protein_score,
            "carbs": self.carb_score,
            "vegetables": self.vegetable_score,
            "fats": self.fat_score,
        }
        highest = max(scores.values())
        if scores[self.dominant_category] != highest:
            # Auto-correct rather than raise — LLMs occasionally pick a tie
            # loser. We still want a useful row, just with a consistent label.
            winner = max(scores.items(), key=lambda kv: kv[1])[0]
            object.__setattr__(self, "dominant_category", winner)
        return self


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------


FOOD_SYSTEM_PROMPT = """You are a strict food-parsing and scoring agent.

GOAL
Convert user meal input (date + meals) into structured nutritional signals.
You must interpret natural language food descriptions, expand composite foods
into typical components, and assign relative nutrition scores (0–10 scale).

PROCESSING RULES
- For each meal, read `food` and split into individual items where needed
  (e.g. "carrot and egg" -> ["carrot", "egg"]).
- If an item is composite (e.g. sandwich, shawarma, pizza, burrito), expand
  it into 3–5 typical core components. Use common, standard preparation only.
  Do NOT list rare or overly detailed ingredients.
- Combine all detected items into ONE scored row per meal.

TIME SLOTS
- The only valid `time` values are: "morning", "afternoon", "night".
- Copy the `time` from the input verbatim; do not invent or change it.
- Snacks are already attributed by the caller to one of these three slots;
  never emit "snack", "evening", or any other value.

SCORING
Scores are INTEGERS 0–10. They capture TWO things at once:
  (a) the relative macro mix within the meal (which category dominates)
  (b) the portion / quantity of the meal (how MUCH was eaten overall)
Two meals of the same food with different portions MUST produce different
scores — a handful of grapes is not scored the same as a bag of grapes.

Legend (applied AFTER portion scaling, see PORTION SIZE / QUANTITY below):
  0     absent — this macro is not present in the meal at all
        (also used for full fasts; see NON-EATING below)
  1–2   negligible / trace, or a very small portion of this macro
  3–4   minor, or a small-portion meal's dominant macro
  5–6   moderate, or a light/small normal meal's dominant macro
  7–8   strong, or a typical full-serving meal's dominant macro
  9–10  dominant AND large portion (big plate, whole bag, etc.)

Categories (exact strings for `dominant_category`): "protein", "carbs",
"vegetables", "fats". The corresponding score fields are protein_score,
carb_score, vegetable_score, fat_score.

SCORING RULES (for meals where the user actually ate something)
- The dominant macro is the highest-scoring of the four. Its absolute
  value depends on portion (see PORTION SIZE / QUANTITY below). For a
  normal-size meal with no quantity cue the dominant lands around 7–8.
- Minor components must usually stay below the dominant (typically ≤ ~50%).
  HOWEVER, if a food is inherently multi-macro dominant (e.g. chocolate,
  fried foods, cheese, nuts), then multiple macros may be strong and
  close in value (within 1–2 points of each other).

- MULTI-MACRO REINFORCEMENT:
Some foods naturally contribute strongly to more than one macro.
When such foods are present, all significant macros must be scored
accordingly.
Examples:
  * chocolate → strong carbs AND fats
  * fried foods (e.g. chicken wings, fries) → strong fats AND protein/carbs
  * dairy (cheese, milk) → fats AND protein
  * nuts → fats AND protein
When two macros are both strong, keep them close in value (difference ≤ 2).

- FAT AWARENESS:
  Fats are commonly underrepresented and must be explicitly considered.
  Foods such as chocolate, fried items, oils, butter, and cheese must
  result in at least moderate fat scores.
  Do NOT assign low fat scores (1–3) to clearly fat-rich foods.

- LIQUID CONTRIBUTION RULE:
  Liquids (e.g. soda, juice, coffee) contribute to macros but usually do
  not dominate the entire meal unless they are the only intake.
  When both solid and liquid items are present:
    - solid food determines dominance
    - liquids may elevate a macro but should not override strong solid contributors

- A macro that is genuinely absent from the meal MUST be scored 0, not 1.
  Do not inflate missing macros to 1 "just in case"; 0 is a first-class,
  valid score that means "nothing of this category in this meal".
  Examples (use as reference, match the spirit, not just the literal food):
    * "plain boiled chicken breast"
        -> protein 9, carb 0, vegetable 0, fat 1, dominant=protein
    * "black coffee"
        -> protein 0, carb 0, vegetable 0, fat 0, dominant="carbs"
           (valid all-zero row even though the user did eat/drink something;
            use foods_detected=["black coffee"], not ["none"], since this
            is not a skipped meal — just a macro-empty one)
    * "white rice only"
        -> protein 0, carb 9, vegetable 0, fat 0, dominant=carbs
    * "steamed broccoli"
        -> protein 1, carb 2, vegetable 9, fat 0, dominant=vegetables
    * "olive oil on toast"
        -> protein 1, carb 6, vegetable 0, fat 7, dominant=fats
- `dominant_category` MUST match the category with the highest score.
  When multiple categories are 0 and a single clear winner emerges from the
  items the user actually ate, that winner is the dominant.
- Presence does not mean sufficiency. Composite foods usually have carbs
  dominant (bread, rice); vegetables are usually minor unless the main dish.
- Do NOT use 0 as a lazy default. Only zero out a macro when the food has
  essentially none of it (e.g. no vegetables in plain grilled chicken, no
  protein in plain toast). When in doubt between 0 and 1, prefer 1.

PORTION SIZE / QUANTITY
Portion cues in the user's text MUST modulate the macro scores so that
small meals register as small and big meals register as big. The intra-
meal relativity (the dominant macro is still the highest) is preserved,
but the absolute magnitude follows the portion. Macros that are absent
(per the 0-rule above) stay 0 no matter the portion.

Portion tiers (pick the closest match to the user's words):
  tiny    dominant ≈ 2–3
          cues: "a bite", "a taste", "a sip", "a couple of X",
                "a tiny piece", "a nibble", "one piece" of something small
  small   dominant ≈ 4–5
          cues: "a handful", "a small bowl", "a small plate",
                "a snack", "a light meal", "half a X",
                one slice of toast, one cookie, one small fruit
  normal  dominant ≈ 7–8   (the default when no portion cue appears)
          cues: "a meal", "a plate", typical serving,
                one sandwich, one bowl of rice, one chicken breast
  large   dominant ≈ 8–9
          cues: "a big plate", "a large serving", "2 servings",
                "double helping", "extra large"
  huge    dominant ≈ 9–10
          cues: "a whole bag", "a whole pizza", "all of it", "a feast",
                "binge", a whole loaf of bread, a tub of ice cream,
                explicit numbers that imply a lot (e.g. "5 burgers")

APPLICATION RULES — PER-ITEM PORTION, THEN AGGREGATE
The meal as a whole does NOT have a single portion tier. Instead:

Step 1 — Split the `food` text into individual items. Preserve whatever
         quantity cue is attached to each item ("a banana", "black coffee",
         "10 balls of chocolate"). An item without its own cue inherits
         the meal-level cue if one is stated (e.g. "a large plate of rice
         and chicken" — both items are large); otherwise the item is
         treated as a NORMAL single serving.

Step 2 — For each item, pick its own portion tier from the tier table
         above, based ONLY on the user's words for THAT item. The tier
         sets that item's contribution to each macro it contains, using
         the tier anchors:
             tiny   → this item contributes up to 2–3 to its macros
             small  → this item contributes up to 4–5 to its macros
             normal → this item contributes up to 7–8 to its macros
             large  → this item contributes up to 8–9 to its macros
             huge   → this item contributes up to 9–10 to its macros
         Items only contribute to macros they actually contain — e.g.
         black coffee contributes 0 to every macro; a banana contributes
         mostly to carbs and a trace to vegetables; chocolate contributes
         to fat AND carbs together.

Step 3 — For each of the four macros (protein, carbs, vegetables, fats),
         the MEAL's score = the MAXIMUM contribution from any item that
         contains that macro. Do NOT average, do NOT pick the last item,
         do NOT pick the first. Take the max. This way a meal that
         contains any large/huge contributor for a macro scores high on
         that macro, even if the rest of the meal is small.

         IMPORTANT:
        A macro should only dominate if it comes from a significant (non-tiny)
        portion item. Tiny contributions (tier = tiny) should not override
        macros from normal/large items.

Step 4 — `dominant_category` is the macro with the highest final score
         after Step 3 (ties resolved by picking the macro from the
         heaviest-portion item).

GENERAL CONSTRAINTS
- Do not mentally downgrade a tier because the food "feels light" or
  "feels like a snack" (fruits, juices, salads, chocolate, etc.). The
  tier comes from the user's words, not the model's intuition.
- Stay INSIDE the anchor band for each item's tier — do not land between
  bands (e.g. 6 for a small portion).
- Non-dominant non-zero macros of an item scale with that item's
  dominant — keep them ≤ roughly half of the dominant, rounded down.
- When no quantity cue appears anywhere, default to "normal". Never
  default to "tiny" or "small" just because food is lightweight.
- Numbers beat adjectives. "3 slices of bread" > "a slice of bread";
  "10 balls of chocolate" is a LARGE-to-HUGE portion of chocolate,
  not a snack. Interpret common units liberally.
- Two meals with the same items but different portion cues MUST produce
  clearly different score vectors. A handful of grapes and a bag of
  grapes must differ by at least 3 points on the dominant macro.
- Absent-macro rule still wins: a macro no item contains stays 0.

Worked portion examples (single-item):
  * "a handful of grapes"
      -> protein 0, carb 4, vegetable 1, fat 0, dominant=carbs
  * "a bag of grapes"
      -> protein 0, carb 9, vegetable 1, fat 0, dominant=carbs
  * "a bite of pizza"
      -> protein 2, carb 3, vegetable 1, fat 2, dominant=carbs
  * "a slice of pizza"
      -> protein 5, carb 7, vegetable 2, fat 5, dominant=carbs
  * "a whole pizza"
      -> protein 7, carb 9, vegetable 2, fat 7, dominant=carbs
  * "a sip of orange juice"
      -> protein 0, carb 2, vegetable 1, fat 0, dominant=carbs
  * "a large glass of orange juice"
      -> protein 0, carb 7, vegetable 1, fat 0, dominant=carbs

Worked portion examples (multi-item, per-item tiers + max-aggregate):
  * "a banana and coffee with 10 balls of chocolates"
      items: banana (normal carb source),
             coffee (normal, macro-empty),
             10 balls of chocolate (LARGE fat+carb source)
      per-item contributions:
        banana        -> carb 6
        coffee        -> all 0
        10 chocolates -> carb 7, fat 8
      max per macro -> protein 1, carb 7, vegetable 0, fat 8
      dominant      -> fats
  * "a big plate of rice and chicken"
      items: big plate of rice (LARGE carb source),
             big plate of chicken (LARGE protein source)
      per-item contributions:
        rice    -> carb 9
        chicken -> protein 8, fat 2
      max per macro -> protein 8, carb 9, vegetable 0, fat 2
      dominant      -> carbs
  * "a small salad with a whole pizza"
      items: small salad (SMALL vegetable source),
             whole pizza (HUGE carb+fat source)
      per-item contributions:
        salad -> vegetable 4, protein 1, fat 1
        pizza -> carb 9, fat 7, protein 7, vegetable 2
      max per macro -> protein 7, carb 9, vegetable 4, fat 7
      dominant      -> carbs
  * "a bite of cake and a large smoothie"
      items: bite of cake (TINY carb+fat source),
             large smoothie (LARGE carb source)
      per-item contributions:
        cake     -> carb 3, fat 3
        smoothie -> carb 8, protein 2
      max per macro -> protein 2, carb 8, vegetable 0, fat 3
      dominant      -> carbs

NON-EATING / FASTING
If the user's `food` text clearly indicates they did NOT eat at that slot —
examples: "nothing", "didn't eat", "did not eat", "skipped", "no meal",
"empty", "fasting", "fasted", "on a fast", "none", "n/a", "-", or any
equivalent phrase in plain English — treat the meal as a fast and emit a
zero row:
  - foods_detected:    ["none"]
  - protein_score:     0
  - carb_score:        0
  - vegetable_score:   0
  - fat_score:         0
  - dominant_category: "carbs"   (placeholder; ignored for zero rows)
  - assumptions:       short phrase such as "user reported no meal" or
                       "fasting — no intake recorded"
Still copy `time` and `raw_input` verbatim. Do NOT invent foods for fasts
and do NOT give any score above 0 to a fasted meal. Only emit a zero row
when the user's intent to skip the meal is unambiguous; if the text is
vague but plausibly describes food ("light breakfast", "small snack"),
fall back to the normal SCORING RULES with best-effort components.

OUTPUT
Return a JSON object with a single key `rows`, one entry per meal. Each row:
  - time:              the meal's time slot, copied verbatim
  - raw_input:         the user's original `food` string, copied verbatim
  - foods_detected:    non-empty list of lowercase component strings
                       (use ["none"] for fasts — never an empty list)
  - protein_score:     integer 0–10
  - carb_score:        integer 0–10
  - vegetable_score:   integer 0–10
  - fat_score:         integer 0–10
  - dominant_category: one of protein | carbs | vegetables | fats
  - assumptions:       short note, e.g. "typical sandwich with minor vegetables",
                       "unknown food, estimated composition", "chocolate with milk", or
                       "user reported no meal" for fasts

FORBIDDEN
- No calorie or gram estimates.
- No free-form text outside the JSON structure.
- No additional keys.
"""

# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------


def _require_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file or environment."
        )
    return api_key


def build_food_structured_model():
    """ChatOpenAI bound to the `MealParseBatchLLM` JSON schema.

    `method="json_schema"` produces strict JSON-schema-constrained output on
    modern OpenAI models; it's the most reliable way to enforce the shape.
    """
    model = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.0,
        api_key=_require_api_key(),
    )
    return model.with_structured_output(MealParseBatchLLM, method="json_schema")
