"""App-layer glue for the nutrition-suggestion agent.

This module is deliberately thin. It:
  1. Reads the 7-day scores + raw meal rows + 30-day cluster.
  2. Invokes the compiled `nutrisuggestion_agent` graph, which does all
     the LLM + citation work.
  3. Persists one row per run to `data/insights.csv` (the audit trail).
  4. Wraps everything in the `SuggestionResult` the FastAPI layer returns.

Everything that is "agent business" — the prompt, the structured-output
schema, the model factory, the citation resolver — lives in the
`nutrisuggestion_agent` package, mirroring the `nutrigraph_agent` split.

Public surface (unchanged from before the refactor):
  - `generate_suggestions(user_id, end_date=None)` -> `SuggestionResult`
  - `NoMealsInWindowError` — raised when the 7-day window is empty
  - `SuggestionResult` — HTTP response envelope
  - `INSIGHTS_CSV_PATH`, `INSIGHTS_COLUMNS` — CSV location + header
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import config
from app.meal_cluster import build_meal_cluster
from app.meal_store import read_all_rows
from app.progress import weekly_per_day_scores
from nutrisuggestion_agent import (
    Citation,
    SUGGESTION_MODEL,
    get_suggestion_agent,
)


# How long a freshly-generated suggestion is considered "current" and
# satisfies the rate-limit. Kept as a module-level constant so the
# cooldown window is tweakable in one place if the product decides to
# move off a strict 7-day cadence.
SUGGESTION_COOLDOWN_DAYS = 7


logger = logging.getLogger("nutrigraph.suggestions")


# ---------------------------------------------------------------------------
# Persistence config
# ---------------------------------------------------------------------------


# Where the persisted suggestions land. Kept next to meals.csv so both
# artifacts travel together when someone snapshots the data directory.
INSIGHTS_CSV_PATH = (
    Path(os.getenv("INSIGHTS_CSV_PATH"))
    if os.getenv("INSIGHTS_CSV_PATH")
    else Path(__file__).resolve().parent.parent / "data" / "insights.csv"
)

# CSV header. Kept as a module-level constant so (a) there's one source of
# truth for reader/writer alignment, and (b) an accidental schema drift in
# `_append_insight_row` shows up as a diff in this list.
INSIGHTS_COLUMNS: list[str] = [
    "user_id",
    "generated_at",
    "end_date",
    "suggestion",        # JSON-encoded list[str]
    "model",
    "meal_count",
    "days_with_meals",
]


# ---------------------------------------------------------------------------
# HTTP response envelope
# ---------------------------------------------------------------------------


class SuggestionResult(BaseModel):
    """Return envelope for `generate_suggestions`. Also the HTTP response."""

    user_id: str
    generated_at: str    # ISO-8601 with Z
    end_date: str
    window_start: str
    suggestions: list[str]             # may contain inline [[day:...]] / [[meal:...]] markers
    citations: list[list[Citation]]    # parallel to `suggestions` — one list per item
    model: str
    meal_count: int
    days_with_meals: int
    # Rate-limit metadata. When `cached` is True the `suggestions` list
    # was pulled from `data/insights.csv` rather than freshly generated,
    # because a previous insight for this user is still within the
    # 7-day cooldown window (see `config.AGENT_DEVMODE`). `message`
    # carries a human-readable "wait N days" string the UI can render,
    # and `next_available_in_days` is the integer countdown (>=1) so
    # the UI can build its own copy if it prefers.
    cached: bool = False
    next_available_in_days: int = 0
    message: str | None = None


# ---------------------------------------------------------------------------
# Public errors
# ---------------------------------------------------------------------------


class NoMealsInWindowError(Exception):
    """Raised when the 7-day window has zero logged meals.

    The spec's personalization rule ("refer to foods the user already
    eats") is impossible to honor without any meals — refusing here gives
    the caller a 400 with a clear message instead of letting the LLM
    hallucinate generic advice.
    """


# ---------------------------------------------------------------------------
# CSV persistence
# ---------------------------------------------------------------------------


def _parse_generated_at(value: str) -> datetime | None:
    """Parse an `insights.csv` `generated_at` cell into a tz-aware datetime.

    Accepts the canonical `...Z` form we write, and also any ISO-8601
    string Python understands (belt + braces in case the file was
    hand-edited). Returns `None` on anything unparseable so the caller
    can treat that row as "no usable timestamp" rather than crashing
    the whole endpoint over one bad cell.
    """
    if not value:
        return None
    try:
        # `datetime.fromisoformat` in 3.11+ accepts the `Z` suffix, but
        # being explicit keeps us compatible with older interpreters.
        iso = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _latest_insight_for_user(user_id: str) -> dict[str, str] | None:
    """Return the most recently generated insight row for `user_id`, or None.

    Scans `data/insights.csv` top-to-bottom, picks the row with the
    largest parseable `generated_at` for the user. Linear scan is fine:
    this CSV grows at most one row per user per week by design, so even
    a long-running deployment stays in the low-thousands of rows.
    """
    path = INSIGHTS_CSV_PATH
    if not path.exists() or path.stat().st_size == 0:
        return None

    latest_row: dict[str, str] | None = None
    latest_ts: datetime | None = None
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("user_id") != user_id:
                continue
            ts = _parse_generated_at(row.get("generated_at", ""))
            if ts is None:
                continue
            if latest_ts is None or ts > latest_ts:
                latest_ts = ts
                latest_row = row
    return latest_row


def _cached_result_from_row(row: dict[str, str]) -> SuggestionResult:
    """Rehydrate a `SuggestionResult` from an `insights.csv` row.

    The CSV intentionally doesn't persist the resolved `citations`
    list (it's derivable from the inline `[[day:...]] / [[meal:...]]`
    markers the UI already parses), so cached responses come back with
    `citations == [[] for _ in suggestions]`. The UI renders the inline
    pills from the markers regardless, and the small "citations: N"
    tally below the cards simply reads zero — accurate for a cached
    response since we didn't re-resolve them.

    `window_start` is derived from `end_date - 6 days`, matching what
    `weekly_per_day_scores` would have produced when this row was
    first written.
    """
    try:
        suggestions = json.loads(row.get("suggestion", "[]"))
        if not isinstance(suggestions, list):
            suggestions = []
    except (TypeError, ValueError):
        suggestions = []

    end_date = row.get("end_date", "") or ""
    window_start = end_date
    try:
        if end_date:
            window_start = (
                datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=6)
            ).strftime("%Y-%m-%d")
    except ValueError:
        window_start = end_date

    def _as_int(key: str) -> int:
        raw = row.get(key, "") or "0"
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0

    ts = _parse_generated_at(row.get("generated_at", ""))
    now = datetime.now(timezone.utc)
    if ts is not None:
        elapsed = now - ts
        remaining = timedelta(days=SUGGESTION_COOLDOWN_DAYS) - elapsed
        remaining_days = max(1, math.ceil(remaining.total_seconds() / 86400))
    else:
        remaining_days = SUGGESTION_COOLDOWN_DAYS

    plural = "day" if remaining_days == 1 else "days"
    message = (
        f"A suggestion was generated within the last "
        f"{SUGGESTION_COOLDOWN_DAYS} days. Please wait "
        f"{remaining_days} more {plural} before generating a new one."
    )

    return SuggestionResult(
        user_id=row.get("user_id", ""),
        generated_at=row.get("generated_at", "") or "",
        end_date=end_date,
        window_start=window_start,
        suggestions=suggestions,
        citations=[[] for _ in suggestions],
        model=row.get("model", "") or "",
        meal_count=_as_int("meal_count"),
        days_with_meals=_as_int("days_with_meals"),
        cached=True,
        next_available_in_days=remaining_days,
        message=message,
    )


def _append_insight_row(record: dict[str, Any]) -> Path:
    """Append one row to `data/insights.csv`, creating header on first write.

    Opens the file in append mode and writes the header only when the file
    didn't exist (or was zero-length) before this call — same pattern the
    meal store uses, so behavior is predictable across both CSVs.
    """
    path = INSIGHTS_CSV_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(INSIGHTS_COLUMNS)
        writer.writerow([record.get(col, "") for col in INSIGHTS_COLUMNS])
    return path


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _rows_in_window(user_id: str, dates: list[str]) -> list[dict]:
    """Filter the CSV to this user's rows that fall inside `dates`.

    Single pass over the CSV — `dates` is tiny (7 entries), and `in` on a
    7-item list is faster than any set roundtrip at this scale.
    """
    date_set = set(dates)
    return [
        r for r in read_all_rows()
        if r.get("user_id") == user_id and r.get("date") in date_set
    ]


def generate_suggestions(
    user_id: str, end_date: str | None = None
) -> SuggestionResult:
    """Run the agent, persist to `insights.csv`, and return the envelope.

    Raises `NoMealsInWindowError` if the 7-day window has no logged meals
    for this user — the spec's "refer to foods the user already eats" rule
    can't be honored without any input, so we refuse up front.

    Raises `ValueError` for a malformed `end_date` (delegated from the
    progress helper), and `RuntimeError` when the OpenAI key is missing
    (surfaced from the agent's model factory).

    Rate-limit: when `config.AGENT_DEVMODE` is False (the default) and
    `data/insights.csv` already has a row for this user whose
    `generated_at` is within the last `SUGGESTION_COOLDOWN_DAYS` days,
    the cached row is rehydrated and returned with `cached=True` +
    `message` + `next_available_in_days` set. No LLM call is made and
    no new row is appended. Set `AGENT_DEVMODE = True` in `config.py`
    to bypass this check when iterating locally.
    """
    # Run the cheap request-validation checks FIRST (end_date parsing,
    # empty-window guard) before we consider returning a cached row.
    # Rationale: if the caller sent a malformed or empty-window
    # request, they should get an honest 400 rather than a stale
    # cached insight for a different window. Both checks below are
    # just CSV scans — negligible cost compared to the LLM round-trip
    # the cooldown is actually protecting.
    scores = weekly_per_day_scores(user_id, end_date)
    if scores["meal_count"] == 0:
        raise NoMealsInWindowError(
            f"no meals for user {user_id} in the 7 days ending "
            f"{scores['end_date']}"
        )

    # Cooldown gate. We deliberately don't key the cache on end_date —
    # the rate limit is per-user against the `insights.csv` audit log,
    # not a per-window response cache. Asking for a different (valid)
    # end_date mid-cooldown still returns the last row we stored.
    if not getattr(config, "AGENT_DEVMODE", False):
        latest = _latest_insight_for_user(user_id)
        if latest is not None:
            ts = _parse_generated_at(latest.get("generated_at", ""))
            if ts is not None:
                age = datetime.now(timezone.utc) - ts
                if age < timedelta(days=SUGGESTION_COOLDOWN_DAYS):
                    logger.info(
                        "suggestions cooldown hit user_id=%s age_hours=%.1f",
                        user_id,
                        age.total_seconds() / 3600.0,
                    )
                    return _cached_result_from_row(latest)

    raw_rows = _rows_in_window(user_id, scores["dates"])

    # Build (and snapshot to disk) the user's 30-day meal cluster. This is
    # habit context — decoupled from the analyzed 7-day window — so the
    # LLM can prefer meals the user has eaten before over inventing new
    # ones. Done AFTER the no-meals guard so we never write a cluster
    # file for a user we're about to refuse anyway.
    cluster = build_meal_cluster(user_id)

    # Hand off to the suggestion graph. The graph's two nodes own the LLM
    # call and the citation resolver — we just consume the final state.
    agent = get_suggestion_agent()
    final_state = agent.invoke(
        {"scores": scores, "raw_rows": raw_rows, "cluster": cluster}
    )
    cleaned_texts: list[str] = final_state["cleaned_texts"]
    citations: list[list[Citation]] = final_state["citations"]

    # Z-suffixed UTC timestamp is unambiguous across client TZs and sorts
    # lexicographically, which is handy when the UI eventually queries the
    # insights CSV for "latest per user".
    generated_at = (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    ).replace("+00:00", "Z")

    record = {
        "user_id": user_id,
        "generated_at": generated_at,
        "end_date": scores["end_date"],
        "suggestion": json.dumps(cleaned_texts, ensure_ascii=False),
        "model": SUGGESTION_MODEL,
        "meal_count": scores["meal_count"],
        "days_with_meals": scores["days_with_meals"],
    }
    path = _append_insight_row(record)
    cite_total = sum(len(c) for c in citations)
    cite_invalid = sum(1 for lst in citations for c in lst if not c.valid)
    logger.info(
        "suggestions written user_id=%s end_date=%s meals=%d citations=%d (invalid=%d) path=%s",
        user_id,
        scores["end_date"],
        scores["meal_count"],
        cite_total,
        cite_invalid,
        path,
    )

    return SuggestionResult(
        user_id=user_id,
        generated_at=generated_at,
        end_date=scores["end_date"],
        window_start=scores["dates"][0],
        suggestions=cleaned_texts,
        citations=citations,
        model=SUGGESTION_MODEL,
        meal_count=scores["meal_count"],
        days_with_meals=scores["days_with_meals"],
    )


__all__ = [
    "INSIGHTS_CSV_PATH",
    "INSIGHTS_COLUMNS",
    "Citation",
    "NoMealsInWindowError",
    "SuggestionResult",
    "generate_suggestions",
]
