"""FastAPI entrypoint exposing the LangGraph food-parsing agent."""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

load_dotenv()

from nutrigraph_agent.agent import get_food_agent  # noqa: E402
from nutrigraph_agent.utils.tools import MealInput  # noqa: E402
from app.meal_store import (  # noqa: E402
    append_rows,
    delete_row_at_index,
    ensure_schema_current,
    get_csv_path,
    list_users,
    read_all_rows,
    update_row_at_index,
)
from app.progress import (  # noqa: E402
    NoMealsError,
    render_progress_png,
    render_weekly_png,
    weekly_per_day_scores,
)
from app.suggestions import (  # noqa: E402
    NoMealsInWindowError,
    SuggestionResult,
    generate_suggestions,
)
from app.schemas import (  # noqa: E402
    MealParseRequest,
    MealParseResponse,
    MealRowEditRequest,
)


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("nutrigraph")


app = FastAPI(
    title="NutriGraph API",
    description="A minimal FastAPI + LangGraph food-parsing agent.",
    version="0.1.0",
)


def _langsmith_status() -> dict[str, Any]:
    """Return a small summary of the LangSmith tracing configuration."""
    tracing_flag = os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes"}
    has_key = bool(os.getenv("LANGSMITH_API_KEY"))
    return {
        "enabled": tracing_flag and has_key,
        "project": os.getenv("LANGSMITH_PROJECT", "default"),
        "endpoint": os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
        "has_api_key": has_key,
        "tracing_flag": tracing_flag,
    }


@app.on_event("startup")
def _log_startup() -> None:
    ls = _langsmith_status()
    if ls["enabled"]:
        logger.info(
            "LangSmith tracing ENABLED project=%s endpoint=%s",
            ls["project"],
            ls["endpoint"],
        )
    else:
        logger.info(
            "LangSmith tracing DISABLED (tracing_flag=%s has_api_key=%s)",
            ls["tracing_flag"],
            ls["has_api_key"],
        )
    # Bring the on-disk CSV schema up to date (one-shot; no-op after the
    # first successful run). This is where old CSVs get the `meals_per_day`
    # column backfilled with config.default_meals_per_day, so the daily chart
    # can read the plan straight off each row.
    try:
        migrated = ensure_schema_current()
        if migrated:
            logger.info("meals.csv schema migrated to add missing column(s)")
    except Exception:
        # A failure here shouldn't stop the server from booting — we log it
        # and let the app continue. read_all_rows() still works on the old
        # header; rows just won't carry `meals_per_day` until the next write.
        logger.exception("meals.csv schema migration failed")

    # Warm the food agent so the graph gets compiled up-front instead of on
    # the first request.
    get_food_agent()
    logger.info("food agent compiled and ready")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/debug/langsmith")
def debug_langsmith() -> dict[str, Any]:
    """Report whether LangSmith tracing is active and which project runs land in."""
    return _langsmith_status()


# ---------------------------------------------------------------------------
# Food-parsing agent
# ---------------------------------------------------------------------------


@app.post("/meals/parse", response_model=MealParseResponse)
def parse_meals(request: MealParseRequest) -> MealParseResponse:
    """Parse a day's meals into scored rows and append them to meals.csv.

    `user_id` identifies the eater; reusing it across requests accumulates all
    that user's meals in the same CSV under the same id.
    """
    if request.user_id:
        try:
            uuid.UUID(str(request.user_id))
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="user_id must be a valid UUID",
            ) from exc
        user_id = request.user_id
    else:
        user_id = str(uuid.uuid4())

    logger.info(
        "parse_meals user_id=%s date=%s meals=%d",
        user_id,
        request.date,
        len(request.meals),
    )

    # Reject duplicate (user_id, date, time) slots BEFORE paying for an LLM
    # call. Two conflict sources to catch:
    #   1. the slot already exists in the CSV for this user
    #   2. the same slot appears twice within this one request body
    # We collect every conflict (don't bail on the first) so the error
    # message can list all of them at once.
    existing_slots: dict[tuple[str, str], int] = {
        (r.get("date") or "", r.get("time") or ""): i
        for i, r in enumerate(read_all_rows())
        if r.get("user_id") == user_id
    }
    conflicts: list[str] = []
    seen_in_request: set[tuple[str, str]] = set()
    for meal in request.meals:
        key = (request.date, meal.time)
        if key in existing_slots:
            conflicts.append(
                f"{request.date} {meal.time} (row_index={existing_slots[key]})"
            )
        elif key in seen_in_request:
            conflicts.append(f"{request.date} {meal.time} (duplicated in request)")
        else:
            seen_in_request.add(key)

    if conflicts:
        detail = (
            f"meals already exist for: {', '.join(conflicts)} — "
            f"edit or delete the existing row(s) instead of re-adding"
        )
        logger.info(
            "parse_meals rejected user_id=%s date=%s conflicts=%s",
            user_id,
            request.date,
            conflicts,
        )
        raise HTTPException(status_code=409, detail=detail)

    agent = get_food_agent()
    try:
        result = agent.invoke(
            {"request": request, "user_id": user_id, "rows": []},
            config={
                "run_name": "nutrigraph_parse_meals",
                "tags": ["nutrigraph", "meals", "parse"],
                "metadata": {
                    "user_id": user_id,
                    "date": request.date,
                    "meal_count": len(request.meals),
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                },
            },
        )
    except Exception as exc:
        logger.exception("food agent error for user_id=%s", user_id)
        raise HTTPException(status_code=500, detail=f"food agent error: {exc}") from exc

    rows = result["rows"]
    csv_path = get_csv_path()
    written = append_rows(rows, csv_path)
    logger.info(
        "parse_meals user_id=%s wrote %d row(s) to %s",
        user_id,
        written,
        csv_path,
    )
    return MealParseResponse(
        user_id=user_id,
        date=request.date,
        rows=rows,
        csv_path=str(csv_path),
        rows_appended=written,
    )


@app.get("/meals")
def list_meals() -> dict[str, Any]:
    """Return every CSV row as a dict, plus the column order.

    Each row is decorated with its 0-based `row_index`, which is the stable
    key `PUT /meals/row/{index}` uses for in-place edits.
    """
    from app.meal_store import CSV_COLUMNS  # local import to keep top tidy

    rows = [{**r, "row_index": i} for i, r in enumerate(read_all_rows())]
    return {
        "csv_path": str(get_csv_path()),
        "columns": CSV_COLUMNS,
        "count": len(rows),
        "rows": rows,
    }


@app.get("/meals/users")
def list_meal_users() -> dict[str, Any]:
    """Every distinct user_id in meals.csv with row-count and date range."""
    users = list_users()
    return {"count": len(users), "users": users}


@app.get("/meals/user/{user_id}")
def list_meals_for_user(user_id: str) -> dict[str, Any]:
    """Return every CSV row belonging to one user.

    Each row carries its global `row_index` (its position in the full CSV),
    which is the key the edit endpoint uses.
    """
    try:
        uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="user_id must be a valid UUID") from exc

    rows = [
        {**r, "row_index": i}
        for i, r in enumerate(read_all_rows())
        if r.get("user_id") == user_id
    ]
    return {"user_id": user_id, "count": len(rows), "rows": rows}


@app.put("/meals/row/{index}")
def edit_meal_row(index: int, request: MealRowEditRequest) -> dict[str, Any]:
    """Edit a row's `raw_input` and re-score it through the food agent.

    Only `raw_input` is editable — `user_id`, `date`, and `time` are taken
    verbatim from the row already at that index, so the caller can never
    reattribute a meal to a different user or time slot. The new text is fed
    back through the same food-parsing agent that produced the original row,
    so `foods_detected` + all four scores + `dominant_category` are recomputed.
    """
    if index < 0:
        raise HTTPException(status_code=422, detail="index must be >= 0")

    all_rows = read_all_rows()
    if index >= len(all_rows):
        raise HTTPException(
            status_code=404,
            detail=f"row {index} not found (have {len(all_rows)} rows)",
        )

    existing = all_rows[index]
    user_id = existing.get("user_id") or ""
    date = existing.get("date") or ""
    time_slot = existing.get("time") or ""
    if not user_id or not date or not time_slot:
        raise HTTPException(
            status_code=500,
            detail=f"row {index} is malformed (missing user_id/date/time)",
        )

    logger.info(
        "edit_meal_row index=%d user_id=%s date=%s time=%s new_raw_input_chars=%d",
        index,
        user_id,
        date,
        time_slot,
        len(request.raw_input),
    )

    # Re-invoke the food agent on just this one meal. We pass a
    # MealParseRequest containing a single MealInput so the existing node
    # logic (LLM + Pydantic post-validation) runs unchanged. The `meals_per_day`
    # plan tag is preserved from the existing row so editing raw_input never
    # silently flips a row onto a different plan; a missing/bogus value falls
    # back to None which in turn resolves to config.default_meals_per_day.
    preserved_plan: int | None = None
    try:
        preserved_plan = int(existing.get("meals_per_day") or 0) or None
    except ValueError:
        preserved_plan = None

    parse_req = MealParseRequest(
        date=date,
        user_id=user_id,
        meals=[MealInput(time=time_slot, food=request.raw_input)],
        meals_per_day=preserved_plan,
    )
    agent = get_food_agent()
    try:
        result = agent.invoke(
            {"request": parse_req, "user_id": user_id, "rows": []},
            config={
                "run_name": "nutrigraph_edit_meal_row",
                "tags": ["nutrigraph", "meals", "edit"],
                "metadata": {
                    "user_id": user_id,
                    "date": date,
                    "time": time_slot,
                    "row_index": index,
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                },
            },
        )
    except Exception as exc:
        logger.exception("edit_meal_row agent error for index=%d", index)
        raise HTTPException(status_code=500, detail=f"food agent error: {exc}") from exc

    rows = result["rows"]
    if not rows:
        raise HTTPException(status_code=500, detail="food agent returned no rows")

    new_row = rows[0]
    # Defense in depth: the agent re-uses the original time_slot/date/user_id
    # because we passed them in, but double-check before writing to disk.
    assert new_row.user_id == user_id
    assert new_row.date == date
    assert new_row.time == time_slot

    new_dict = update_row_at_index(index, new_row)
    logger.info("edit_meal_row index=%d rewritten", index)
    return {"row_index": index, "row": {**new_dict, "row_index": index}}


@app.delete("/meals/row/{index}")
def delete_meal_row(index: int) -> dict[str, Any]:
    """Hard-delete the row at `index`, rewriting the CSV atomically.

    NOTE: row indices are positional — deleting row N shifts every
    subsequent row's index down by one. Clients caching `row_index` values
    past the deleted row must re-fetch after a delete. The test-server UI
    handles this by reloading the user's rows after every successful DELETE.
    """
    if index < 0:
        raise HTTPException(status_code=422, detail="index must be >= 0")

    try:
        removed = delete_row_at_index(index)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    logger.info(
        "delete_meal_row index=%d user_id=%s date=%s time=%s",
        index,
        removed.get("user_id"),
        removed.get("date"),
        removed.get("time"),
    )
    return {"deleted_row_index": index, "row": removed}


@app.get("/meals/user/{user_id}/progress")
def user_daily_progress(user_id: str, date: str) -> Response:
    """Render the Actual vs Expected vs Target chart for one user on one date.

    Returns a PNG (`image/png`). `date` is a required query-string parameter
    in ISO format (YYYY-MM-DD). The eating plan (`meals_per_day`) is read
    straight from the stored CSV rows for that (user, date) — clients don't
    need to pass it.

    Returns 404 when the user has no meals logged on that date so the UI can
    render a clear "no data" state. Returns 400 for an invalid `user_id`.
    """
    try:
        uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="user_id must be a valid UUID") from exc

    try:
        png_bytes, summary = render_progress_png(user_id, date)
    except NoMealsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("progress render failed for user_id=%s date=%s", user_id, date)
        raise HTTPException(status_code=500, detail=f"chart render error: {exc}") from exc

    logger.info(
        "progress user_id=%s date=%s plan=%d meals=%d stage=%s bytes=%d",
        user_id,
        date,
        summary["meals_per_day"],
        summary["meal_count"],
        summary["stage"],
        len(png_bytes),
    )
    # `no-store` keeps the browser from showing a stale chart after an edit.
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/meals/user/{user_id}/weekly")
def user_weekly_progress(
    user_id: str, end_date: str | None = None
) -> Response:
    """Render the 7-day nutrition pattern line chart.

    `end_date` is an optional ISO date (YYYY-MM-DD); it defaults to today's
    wall-clock date, which is what the "Insights" tab sends when the user
    clicks "7-day pattern". Returns 404 when the whole 7-day window is
    empty so the UI can show a clean "no data" state instead of an error.
    """
    try:
        uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="user_id must be a valid UUID"
        ) from exc

    try:
        png_bytes, summary = render_weekly_png(user_id, end_date)
    except NoMealsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        # Raised for malformed end_date — treat as client error, not 500.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "weekly render failed for user_id=%s end_date=%s", user_id, end_date
        )
        raise HTTPException(
            status_code=500, detail=f"chart render error: {exc}"
        ) from exc

    logger.info(
        "weekly user_id=%s end_date=%s meals=%d days_with_meals=%d bytes=%d",
        user_id,
        summary["end_date"],
        summary["meal_count"],
        summary["days_with_meals"],
        len(png_bytes),
    )
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/meals/user/{user_id}/weekly/scores")
def user_weekly_scores(
    user_id: str, end_date: str | None = None
) -> dict[str, Any]:
    """Return the per-day mean nutrient scores for the 7 days ending `end_date`.

    JSON-only sibling of `/meals/user/{user_id}/weekly` — same window, same
    `_mean_scores` calculation used by the daily progress chart, but returns
    structured data instead of a PNG so the UI can render its own table.
    Empty days are 0 for every nutrient (matching the weekly aggregator's
    semantics). Unlike the PNG endpoint, this never 404s on an empty week;
    callers always get seven day entries back.
    """
    try:
        uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="user_id must be a valid UUID"
        ) from exc

    try:
        data = weekly_per_day_scores(user_id, end_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "weekly scores failed for user_id=%s end_date=%s", user_id, end_date
        )
        raise HTTPException(
            status_code=500, detail=f"weekly scores error: {exc}"
        ) from exc

    logger.info(
        "weekly/scores user_id=%s end_date=%s meals=%d days_with_meals=%d",
        user_id,
        data["end_date"],
        data["meal_count"],
        data["days_with_meals"],
    )
    return data


@app.post("/meals/user/{user_id}/suggestions")
def user_suggestions(
    user_id: str, end_date: str | None = None
) -> SuggestionResult:
    """Generate two personalized nutrition suggestions for the past-7-day window.

    POST because the call has real side effects: it costs an LLM request
    and appends a row to `data/insights.csv` (the on-disk audit trail of
    every AI-generated coaching message). The request body is empty —
    `end_date` is a query parameter so the UI can pin the window to
    whatever the Suggestion table is already showing.

    Error model:
      400 - malformed user_id, malformed end_date, no meals in the window,
            or OPENAI_API_KEY unset (config error surfaces as a client-
            fixable problem rather than a 500 the user can't act on).
      500 - anything else (LLM timeouts, schema violations from the model).
    """
    try:
        uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="user_id must be a valid UUID"
        ) from exc

    try:
        result = generate_suggestions(user_id, end_date)
    except NoMealsInWindowError as exc:
        # 400, not 404: the window itself is valid, it just has no data
        # the agent can personalize against. The UI surfaces this as a
        # "log some meals first" message.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        # e.g. missing API key — treat as a configuration error, 400 so
        # the message reaches the dev running the server instead of being
        # swallowed by a generic 500.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "suggestions failed for user_id=%s end_date=%s", user_id, end_date
        )
        raise HTTPException(
            status_code=500, detail=f"suggestions error: {exc}"
        ) from exc

    logger.info(
        "suggestions user_id=%s end_date=%s meals=%d model=%s",
        user_id,
        result.end_date,
        result.meal_count,
        result.model,
    )
    return result


@app.get("/meals/csv")
def download_meals_csv() -> FileResponse:
    """Stream the raw CSV for download."""
    path = get_csv_path()
    if not path.exists():
        raise HTTPException(status_code=404, detail="no meals.csv yet")
    return FileResponse(path, media_type="text/csv", filename="meals.csv")
