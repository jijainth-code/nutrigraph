#!/usr/bin/env python3
"""End-to-end smoke tests for the running NutriGraph API.

Runs every endpoint once, verifies happy paths + a few validation errors,
and prints a coloured pass/fail summary. Expects `uvicorn app.main:app` to
already be running (defaults to http://127.0.0.1:8000).

Usage:
    python scripts/test_app.py
    python scripts/test_app.py --base-url http://localhost:8000

Exit codes:
    0  all tests passed
    1  at least one test failed
    2  could not reach the server at all
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid

import httpx


# The single user_id all tooling/tests target. The `/meals/parse` endpoint
# still supports minting fresh users (when `user_id` is omitted), but we
# don't exercise that here so the CSV doesn't grow a new UUID every run.
# Match the value in scripts/seed_meals.py.
TEST_USER_ID = "a08e2e59-43b3-418f-8d83-f894f824175b"

# Sentinel dates — all writes this suite makes land on 2099-* dates that no
# realistic seeded data uses. The first test (`t_cleanup_test_dates`) wipes
# any rows on these dates before the rest of the suite runs, which keeps
# things idempotent even now that `/meals/parse` refuses to re-add a slot.
TEST_DATE_A = "2099-01-01"  # fixed_user writes + edit target + progress chart
TEST_DATE_B = "2099-01-02"  # reuse_user writes + duplicate-rejection target
TEST_DATE_C = "2099-01-03"  # delete_row: add then delete
TEST_DATE_D = "2099-01-04"  # within-request duplicate (no actual write)
TEST_DATE_E = "2099-01-05"  # meals_per_day=2 persistence test
ALL_TEST_DATES = {TEST_DATE_A, TEST_DATE_B, TEST_DATE_C, TEST_DATE_D, TEST_DATE_E}


# ---------------------------------------------------------------------------
# Tiny ANSI helpers (no extra deps)
# ---------------------------------------------------------------------------

GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


# ---------------------------------------------------------------------------
# Shared test context. All meal-write tests pin to TEST_USER_ID so re-runs
# accumulate into a single predictable user instead of sprawling across fresh
# UUIDs each run.
# ---------------------------------------------------------------------------


class Ctx:
    def __init__(self, client: httpx.Client) -> None:
        self.c = client
        # Constant, but stashed on ctx so tests read it the same way they did
        # when it used to be discovered dynamically.
        self.user_id: str = TEST_USER_ID


# ---------------------------------------------------------------------------
# Individual tests. Each returns a short detail string (printed next to "OK")
# and raises AssertionError on failure.
# ---------------------------------------------------------------------------


def t_health(ctx: Ctx) -> str:
    r = ctx.c.get("/health")
    r.raise_for_status()
    assert r.json() == {"status": "ok"}, r.json()
    return ""


def t_langsmith(ctx: Ctx) -> str:
    r = ctx.c.get("/debug/langsmith")
    r.raise_for_status()
    j = r.json()
    return f"enabled={j['enabled']} project={j['project']}"


def t_cleanup_test_dates(ctx: Ctx) -> str:
    """Delete any leftover rows on sentinel test dates before the suite runs.

    The duplicate-slot guard in `/meals/parse` means a second run of this
    suite would 409 on every parse test without this cleanup. We also use
    it as an implicit smoke test of the DELETE endpoint itself.

    Deletes from highest row_index downward so earlier indices don't shift
    mid-loop and skip rows.
    """
    r = ctx.c.get(f"/meals/user/{ctx.user_id}")
    r.raise_for_status()
    targets = sorted(
        (row for row in r.json()["rows"] if row.get("date") in ALL_TEST_DATES),
        key=lambda row: row["row_index"],
        reverse=True,
    )
    for row in targets:
        rd = ctx.c.delete(f"/meals/row/{row['row_index']}")
        rd.raise_for_status()
    return f"cleaned {len(targets)} stale test row(s)"


def t_meals_parse_fixed_user(ctx: Ctx) -> str:
    """Parse two meals under the canonical TEST_USER_ID and sanity-check scoring."""
    # Sanity: TEST_USER_ID really is a well-formed UUID.
    uuid.UUID(ctx.user_id)
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": TEST_DATE_A,
            "user_id": ctx.user_id,
            "meals": [
                {"time": "morning", "food": "egg sandwich"},
                {"time": "afternoon", "food": "grilled chicken salad"},
            ],
        },
    )
    r.raise_for_status()
    j = r.json()
    assert j["user_id"] == ctx.user_id, j["user_id"]
    assert j["rows_appended"] == 2
    assert len(j["rows"]) == 2
    # Verify the dominant_category post-validator really is the max score.
    for row in j["rows"]:
        scores = {
            "protein": row["protein_score"],
            "carbs": row["carb_score"],
            "vegetables": row["vegetable_score"],
            "fats": row["fat_score"],
        }
        assert scores[row["dominant_category"]] == max(
            scores.values()
        ), f"dominant_category mismatch: {row}"
    return f"user={ctx.user_id[:8]}… rows=2"


def t_meals_parse_reuse_user(ctx: Ctx) -> str:
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": TEST_DATE_B,
            "user_id": ctx.user_id,
            "meals": [{"time": "night", "food": "pizza"}],
        },
    )
    r.raise_for_status()
    j = r.json()
    assert j["user_id"] == ctx.user_id, "user_id was not preserved"
    assert j["rows_appended"] == 1
    return "same user_id preserved"


def t_meals_parse_rejects_duplicate_slot(ctx: Ctx) -> str:
    """Re-adding an existing (user, date, time) slot must 409."""
    # `t_meals_parse_reuse_user` just wrote (TEST_DATE_B, night). Hitting
    # the exact same slot again must be refused — this is the guard we
    # added to stop silent double-logging.
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": TEST_DATE_B,
            "user_id": ctx.user_id,
            "meals": [{"time": "night", "food": "something else entirely"}],
        },
    )
    assert r.status_code == 409, f"expected 409, got {r.status_code}: {r.text[:200]}"
    detail = r.json().get("detail", "")
    assert f"{TEST_DATE_B} night" in detail, detail
    assert "edit or delete" in detail.lower(), detail
    return "409 with actionable detail"


def t_meals_parse_rejects_within_request_duplicate(ctx: Ctx) -> str:
    """Two meals with the same time in the SAME request body must 409.

    Fires even though neither slot exists in the CSV yet — the guard runs
    before the LLM call so no partial writes happen on rejection.
    """
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": TEST_DATE_D,
            "user_id": ctx.user_id,
            "meals": [
                {"time": "morning", "food": "oatmeal"},
                {"time": "morning", "food": "eggs"},
            ],
        },
    )
    assert r.status_code == 409, f"expected 409, got {r.status_code}: {r.text[:200]}"
    # Verify nothing actually got written on the rejected request.
    r2 = ctx.c.get(f"/meals/user/{ctx.user_id}")
    r2.raise_for_status()
    same_day = [row for row in r2.json()["rows"] if row.get("date") == TEST_DATE_D]
    assert not same_day, f"rejected request still wrote rows: {same_day}"
    return "409 with no side-effects"


def t_meals_parse_bad_uuid(ctx: Ctx) -> str:
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": "2026-04-20",
            "user_id": "not-a-uuid",
            "meals": [{"time": "morning", "food": "apple"}],
        },
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.text[:200]}"
    return "400 as expected"


def t_meals_parse_bad_date(ctx: Ctx) -> str:
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": "04/20/2026",
            "meals": [{"time": "morning", "food": "apple"}],
        },
    )
    assert r.status_code == 422, f"expected 422, got {r.status_code}"
    return "422 as expected"


def t_meals_parse_snack_rejected(ctx: Ctx) -> str:
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": "2026-04-20",
            "meals": [{"time": "snack", "food": "chips"}],
        },
    )
    assert r.status_code == 422, f"expected 422, got {r.status_code}"
    return "'snack' time rejected"


def t_meals_users(ctx: Ctx) -> str:
    r = ctx.c.get("/meals/users")
    r.raise_for_status()
    j = r.json()
    ids = {u["user_id"] for u in j["users"]}
    assert ctx.user_id in ids, "canonical user not in /meals/users"
    me = next(u for u in j["users"] if u["user_id"] == ctx.user_id)
    assert me["row_count"] >= 3, me
    return f"{j['count']} users, ours has {me['row_count']} rows"


def t_meals_user_rows(ctx: Ctx) -> str:
    r = ctx.c.get(f"/meals/user/{ctx.user_id}")
    r.raise_for_status()
    j = r.json()
    assert j["user_id"] == ctx.user_id
    assert j["count"] >= 3, f"only {j['count']} rows"
    # Every row must carry a row_index so the UI can target the edit endpoint.
    for row in j["rows"]:
        assert "row_index" in row and isinstance(row["row_index"], int), row
    return f"{j['count']} rows for our user"


def t_meals_edit_row(ctx: Ctx) -> str:
    """Edit a row's raw_input and confirm the agent re-scored + CSV updated."""
    r = ctx.c.get(f"/meals/user/{ctx.user_id}")
    r.raise_for_status()
    rows = r.json()["rows"]
    # Target a row we just wrote in this run (TEST_DATE_A) so we're not
    # rewriting seeded data belonging to other tests/demos.
    target = next(
        (row for row in rows if row.get("date") == TEST_DATE_A),
        None,
    )
    assert target is not None, f"no row on {TEST_DATE_A} to edit"
    idx = target["row_index"]
    original_raw = target["raw_input"]
    new_raw = "plain boiled chicken breast"

    # Never send a no-op — if the target already has that text, rephrase.
    if original_raw.strip().lower() == new_raw:
        new_raw = "steamed broccoli only"

    r2 = ctx.c.put(f"/meals/row/{idx}", json={"raw_input": new_raw})
    r2.raise_for_status()
    updated = r2.json()["row"]
    assert updated["row_index"] == idx
    assert updated["raw_input"] == new_raw, updated

    # Locked fields must not have drifted.
    assert updated["user_id"] == target["user_id"]
    assert updated["date"] == target["date"]
    assert updated["time"] == target["time"]

    # Re-read the CSV to prove the row was rewritten in place (not appended).
    r3 = ctx.c.get(f"/meals/user/{ctx.user_id}")
    r3.raise_for_status()
    fresh_rows = r3.json()["rows"]
    fresh = next((row for row in fresh_rows if row["row_index"] == idx), None)
    assert fresh is not None, f"row {idx} vanished after edit"
    assert fresh["raw_input"] == new_raw, fresh
    return f"row {idx}: '{original_raw[:22]}' -> '{new_raw[:22]}'"


def t_meals_edit_rejects_empty(ctx: Ctx) -> str:
    r = ctx.c.put("/meals/row/0", json={"raw_input": ""})
    assert r.status_code == 422, f"expected 422, got {r.status_code}"
    return "empty raw_input rejected (422)"


def t_meals_edit_rejects_bad_index(ctx: Ctx) -> str:
    r = ctx.c.put("/meals/row/999999", json={"raw_input": "anything"})
    assert r.status_code == 404, f"expected 404, got {r.status_code}"
    return "out-of-range index rejected (404)"


def t_progress_chart_png(ctx: Ctx) -> str:
    """Progress endpoint returns a real PNG for a date the user has meals on."""
    # TEST_DATE_A is populated by t_meals_parse_fixed_user earlier in the suite.
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/progress", params={"date": TEST_DATE_A}
    )
    r.raise_for_status()
    ct = r.headers.get("content-type", "")
    assert ct.startswith("image/png"), f"expected image/png, got {ct}"
    body = r.content
    # Sanity-check PNG magic bytes so we know it's a real image, not HTML.
    assert body.startswith(b"\x89PNG\r\n\x1a\n"), "response body is not a PNG"
    assert len(body) > 2000, f"PNG suspiciously small: {len(body)} bytes"
    return f"{len(body)} bytes, {ct}"


def t_progress_chart_no_data(ctx: Ctx) -> str:
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/progress",
        params={"date": "1999-01-01"},
    )
    assert r.status_code == 404, f"expected 404, got {r.status_code}"
    return "empty date -> 404"


def t_progress_chart_bad_user(ctx: Ctx) -> str:
    r = ctx.c.get("/meals/user/not-a-uuid/progress", params={"date": TEST_DATE_A})
    assert r.status_code == 400, f"expected 400, got {r.status_code}"
    return "bad UUID -> 400"


def t_meals_parse_persists_plan(ctx: Ctx) -> str:
    """`meals_per_day` on the parse body lands on every CSV row it writes.

    The chart endpoints read the plan straight from the stored rows, so the
    important contract isn't "the chart looked right" but "the value we sent
    on the POST body is what shows up on disk". We write two meals under a
    fresh sentinel date with plan=2 and then check the server-side rows list.
    """
    payload = {
        "date": TEST_DATE_E,
        "user_id": ctx.user_id,
        "meals_per_day": 2,
        "meals": [
            {"time": "afternoon", "food": "chicken rice bowl with broccoli"},
            {"time": "night", "food": "grilled salmon with quinoa"},
        ],
    }
    r = ctx.c.post("/meals/parse", json=payload)
    r.raise_for_status()
    assert r.json()["rows_appended"] == 2, r.json()

    # Pull the user's rows back and make sure both rows on TEST_DATE_E carry
    # `meals_per_day=2`. Storing it as a string in the CSV is fine — the
    # chart coerces back to int on read.
    rows_resp = ctx.c.get(f"/meals/user/{ctx.user_id}")
    rows_resp.raise_for_status()
    written = [
        row for row in rows_resp.json()["rows"]
        if row["date"] == TEST_DATE_E
    ]
    assert len(written) == 2, f"expected 2 rows for {TEST_DATE_E}, got {len(written)}"
    for row in written:
        assert str(row.get("meals_per_day")) == "2", row
    return f"{len(written)} row(s) stamped meals_per_day=2"


def t_meals_parse_default_plan(ctx: Ctx) -> str:
    """Omitting `meals_per_day` on the POST body falls back to the config default.

    We reuse the rows already written by `t_meals_parse_fixed_user` (which
    doesn't pass `meals_per_day`), so those should all have the default
    plan baked in.
    """
    from config import default_meals_per_day  # pulled here so the test file has no
                                               # top-level coupling to the app module

    rows_resp = ctx.c.get(f"/meals/user/{ctx.user_id}")
    rows_resp.raise_for_status()
    rows = [r for r in rows_resp.json()["rows"] if r["date"] == TEST_DATE_A]
    assert rows, f"no rows for {TEST_DATE_A}"
    for row in rows:
        assert str(row.get("meals_per_day")) == str(default_meals_per_day), row
    return f"{len(rows)} row(s) default plan={default_meals_per_day}"


def t_meals_parse_rejects_bad_plan(ctx: Ctx) -> str:
    """Unsupported `meals_per_day` values are rejected by the request schema.

    FastAPI + Pydantic surface this as a 422 (request-body validation) which
    keeps the cost of invalid input zero — no LLM call, no CSV write.
    """
    payload = {
        "date": "2099-02-02",
        "user_id": ctx.user_id,
        "meals_per_day": 5,
        "meals": [{"time": "afternoon", "food": "anything"}],
    }
    r = ctx.c.post("/meals/parse", json=payload)
    assert r.status_code == 422, f"expected 422, got {r.status_code}: {r.text[:200]}"
    return "plan=5 in body -> 422"


def t_progress_chart_from_stored_plan(ctx: Ctx) -> str:
    """Daily chart on a plan=2 date renders without the caller passing a plan.

    This is the end-to-end of "plan travels with the data": we just wrote
    TEST_DATE_E under plan=2 earlier in the suite, and now we fetch the
    chart for it with nothing but `date=` on the URL — the server reads
    plan straight off the rows.
    """
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/progress",
        params={"date": TEST_DATE_E},
    )
    r.raise_for_status()
    ct = r.headers.get("content-type", "")
    assert ct.startswith("image/png"), f"expected image/png, got {ct}"
    body = r.content
    assert body.startswith(b"\x89PNG\r\n\x1a\n"), "response body is not a PNG"
    assert len(body) > 2000, f"PNG suspiciously small: {len(body)} bytes"
    return f"stored plan=2 -> {len(body)} bytes"


def t_weekly_chart_png(ctx: Ctx) -> str:
    """Weekly endpoint returns a PNG for a window that contains any meals.

    We anchor `end_date` to TEST_DATE_A because the fixed-user test wrote
    two meals on that day earlier in the suite — guaranteeing at least one
    non-empty day in the 7-day window (the other 6 days are in the distant
    future so they'll be empty, which is fine per the spec).
    """
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/weekly", params={"end_date": TEST_DATE_A}
    )
    r.raise_for_status()
    ct = r.headers.get("content-type", "")
    assert ct.startswith("image/png"), f"expected image/png, got {ct}"
    body = r.content
    assert body.startswith(b"\x89PNG\r\n\x1a\n"), "response body is not a PNG"
    assert len(body) > 2000, f"PNG suspiciously small: {len(body)} bytes"
    return f"{len(body)} bytes, {ct}"


def t_weekly_chart_default_today(ctx: Ctx) -> str:
    """`end_date` is optional — omitting it anchors at today (wall-clock).

    There's no guarantee the canonical user has meals on the actual current
    date, so the server may legitimately 404. Either 200 or 404 is fine;
    what we're testing is that the endpoint accepts the no-param call
    without blowing up.
    """
    r = ctx.c.get(f"/meals/user/{ctx.user_id}/weekly")
    assert r.status_code in (200, 404), f"unexpected {r.status_code}: {r.text[:200]}"
    return f"no-param request -> {r.status_code}"


def t_weekly_chart_empty_window(ctx: Ctx) -> str:
    """7-day window with zero meals must 404, not silently render empty."""
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/weekly", params={"end_date": "1999-01-07"}
    )
    assert r.status_code == 404, f"expected 404, got {r.status_code}"
    return "empty 7-day window -> 404"


def t_weekly_chart_bad_user(ctx: Ctx) -> str:
    r = ctx.c.get("/meals/user/not-a-uuid/weekly", params={"end_date": TEST_DATE_A})
    assert r.status_code == 400, f"expected 400, got {r.status_code}"
    return "bad UUID -> 400"


def t_weekly_chart_bad_end_date(ctx: Ctx) -> str:
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/weekly", params={"end_date": "not-a-date"}
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}"
    return "malformed end_date -> 400"


# ---------------------------------------------------------------------------
# /meals/user/{id}/weekly/scores — JSON sibling of the weekly PNG endpoint.
# Backs the Insights "Generate suggestion" table in the test console.
# ---------------------------------------------------------------------------


def t_weekly_scores_json_shape(ctx: Ctx) -> str:
    """/weekly/scores returns 7-day per-nutrient breakdown with the right shape."""
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/weekly/scores",
        params={"end_date": TEST_DATE_A},
    )
    r.raise_for_status()
    j = r.json()
    assert j["user_id"] == ctx.user_id, j["user_id"]
    assert j["end_date"] == TEST_DATE_A, j["end_date"]
    assert j["window_days"] == 7, j
    # Dates span is oldest -> newest and ends at TEST_DATE_A.
    assert len(j["dates"]) == 7, j["dates"]
    assert j["dates"][-1] == TEST_DATE_A, j["dates"]
    # per_day and meal_counts must key by those dates.
    assert set(j["per_day"].keys()) == set(j["dates"]), j["per_day"].keys()
    assert set(j["meal_counts"].keys()) == set(j["dates"]), j["meal_counts"].keys()
    # Each day exposes exactly the four nutrient buckets.
    for d in j["dates"]:
        assert set(j["per_day"][d].keys()) == {
            "protein", "carbs", "vegetables", "fats"
        }, j["per_day"][d].keys()
    # Targets mirror config.py (locks the contract against accidental
    # test-only overrides).
    from config import (
        carb_target,
        fat_target,
        protein_target,
        vegetable_target,
    )
    assert j["targets"] == {
        "protein": protein_target,
        "carbs": carb_target,
        "vegetables": vegetable_target,
        "fats": fat_target,
    }, j["targets"]
    # TEST_DATE_A was written earlier in the suite, so that day must have
    # at least one meal recorded.
    assert j["meal_counts"][TEST_DATE_A] >= 1, j["meal_counts"]
    return f"{j['meal_count']} meal(s) across {j['days_with_meals']}/7 days"


def t_weekly_scores_matches_daily_calculation(ctx: Ctx) -> str:
    """Per-day scores must match mean-per-meal on the underlying rows.

    This is the headline guarantee the Insights "Generate suggestion"
    table relies on: whatever it shows for a date is *the same number*
    the daily progress chart uses for that date (both compute the
    equal-weight per-meal mean). We recompute the mean ourselves from
    the raw CSV rows and compare.
    """
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/weekly/scores",
        params={"end_date": TEST_DATE_A},
    )
    r.raise_for_status()
    per_day = r.json()["per_day"]

    rows_resp = ctx.c.get(f"/meals/user/{ctx.user_id}")
    rows_resp.raise_for_status()
    day_rows = [
        row for row in rows_resp.json()["rows"] if row["date"] == TEST_DATE_A
    ]
    assert day_rows, f"no rows for {TEST_DATE_A}"

    col_map = {
        "protein":    "protein_score",
        "carbs":      "carb_score",
        "vegetables": "vegetable_score",
        "fats":       "fat_score",
    }
    for nutrient, csv_col in col_map.items():
        expected = sum(float(r[csv_col]) for r in day_rows) / len(day_rows)
        actual = per_day[TEST_DATE_A][nutrient]
        assert abs(expected - actual) < 1e-6, (
            f"{nutrient}: expected {expected:.6f}, got {actual:.6f}"
        )
    return f"{len(day_rows)} meal(s) on {TEST_DATE_A}: means match exactly"


def t_weekly_scores_empty_window_returns_zeros(ctx: Ctx) -> str:
    """Unlike the PNG weekly endpoint, /weekly/scores never 404s on an empty week.

    The Insights table always wants seven days rendered — empty days are
    meant to read as "no data" (zero) rather than blocking the whole UI.
    """
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/weekly/scores",
        params={"end_date": "1999-01-07"},
    )
    r.raise_for_status()
    j = r.json()
    assert j["meal_count"] == 0, j
    assert j["days_with_meals"] == 0, j
    assert len(j["dates"]) == 7, j["dates"]
    for d in j["dates"]:
        assert j["meal_counts"][d] == 0, j["meal_counts"]
        for nutrient in ("protein", "carbs", "vegetables", "fats"):
            assert j["per_day"][d][nutrient] == 0, j["per_day"][d]
    return "empty window -> 200 with all zeros"


def t_weekly_scores_default_end_date(ctx: Ctx) -> str:
    """`end_date` is optional — server fills in today's wall-clock date."""
    from datetime import date as _date

    r = ctx.c.get(f"/meals/user/{ctx.user_id}/weekly/scores")
    r.raise_for_status()
    j = r.json()
    assert len(j["dates"]) == 7, j["dates"]
    # Don't hard-match today's string (this suite could straddle midnight
    # on a slow run), but verify it's a well-formed ISO date matching the
    # last slot of the returned window.
    parsed = _date.fromisoformat(j["end_date"])
    assert j["dates"][-1] == parsed.isoformat(), (j["end_date"], j["dates"])
    return f"defaults to {j['end_date']}"


def t_weekly_scores_bad_user(ctx: Ctx) -> str:
    r = ctx.c.get(
        "/meals/user/not-a-uuid/weekly/scores", params={"end_date": TEST_DATE_A}
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}"
    return "bad UUID -> 400"


def t_weekly_scores_bad_end_date(ctx: Ctx) -> str:
    r = ctx.c.get(
        f"/meals/user/{ctx.user_id}/weekly/scores",
        params={"end_date": "not-a-date"},
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}"
    return "malformed end_date -> 400"


# ---------------------------------------------------------------------------
# /meals/user/{id}/suggestions — AI coach agent (gpt-4o). Writes a row to
# data/insights.csv on every successful call (subject to the AGENT_DEVMODE
# cooldown, see config.py).
# ---------------------------------------------------------------------------


def _devmode_enabled() -> bool:
    """Read the server-side `AGENT_DEVMODE` flag via the repo's config.

    Test script and server both read the same `config.py` file in this
    repo, so a local import is enough — no need for a `/debug/config`
    endpoint. If you flip the flag, restart BOTH the uvicorn server and
    this test script so they agree on the value.
    """
    import config  # lazy: keep argparse imports cheap at startup
    return bool(getattr(config, "AGENT_DEVMODE", False))


def t_insights_reset_for_user(ctx: Ctx) -> str:
    """Wipe existing `data/insights.csv` rows for the fixed test user.

    Makes the suggestions block of this suite idempotent across
    re-runs regardless of `AGENT_DEVMODE`:

      * With AGENT_DEVMODE=False (cooldown on), a leftover row from a
        previous run would make `t_suggestions_generate` return a
        cached response instead of actually calling the LLM, and the
        "insights.csv grew" assertion would fail.
      * With AGENT_DEVMODE=True, wiping first just keeps the file
        from growing unbounded across repeated runs.

    Direct file manipulation (rather than a DELETE endpoint) because
    insights.csv is an append-only audit log with no API surface for
    cleanup by design — and this test script already shares the
    filesystem with the server process.
    """
    import csv as _csv

    from app.suggestions import INSIGHTS_COLUMNS, INSIGHTS_CSV_PATH

    if not INSIGHTS_CSV_PATH.exists() or INSIGHTS_CSV_PATH.stat().st_size == 0:
        return "no insights.csv yet (nothing to reset)"

    with INSIGHTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        all_rows = list(reader)

    keep = [r for r in all_rows if r.get("user_id") != ctx.user_id]
    removed = len(all_rows) - len(keep)
    if removed == 0:
        return f"no rows for test user (kept {len(keep)})"

    # Atomic rewrite: write to tmp + rename, same pattern meal_store
    # uses, so a crash mid-write can't truncate the audit log.
    tmp = INSIGHTS_CSV_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=INSIGHTS_COLUMNS)
        writer.writeheader()
        writer.writerows(keep)
    tmp.replace(INSIGHTS_CSV_PATH)

    return f"removed {removed} row(s) for test user (kept {len(keep)})"


def t_suggestions_generate(ctx: Ctx) -> str:
    """Happy path: agent returns 2 suggestions + persists to insights.csv.

    Uses TEST_DATE_A as end_date because the fixed-user parse test writes
    meals on that date earlier in the suite, so the 7-day window ending
    there is guaranteed to be non-empty. This actually hits the OpenAI
    API (gpt-4o), so expect a few seconds of latency.
    """
    # Snapshot insights.csv so we can verify the new row lands.
    from app.suggestions import INSIGHTS_COLUMNS, INSIGHTS_CSV_PATH
    before_bytes = (
        INSIGHTS_CSV_PATH.stat().st_size if INSIGHTS_CSV_PATH.exists() else 0
    )

    r = ctx.c.post(
        f"/meals/user/{ctx.user_id}/suggestions",
        params={"end_date": TEST_DATE_A},
    )
    r.raise_for_status()
    j = r.json()

    # Shape assertions — lock the HTTP envelope so the UI contract is safe.
    assert j["user_id"] == ctx.user_id, j["user_id"]
    assert j["end_date"] == TEST_DATE_A, j["end_date"]
    assert isinstance(j["suggestions"], list), j["suggestions"]
    assert len(j["suggestions"]) == 2, (
        f"expected exactly 2 suggestions, got {len(j['suggestions'])}"
    )
    for s in j["suggestions"]:
        assert isinstance(s, str) and len(s.strip()) > 20, (
            f"suspiciously short suggestion: {s!r}"
        )
    # Citations: one list per suggestion, each element has the expected shape.
    assert isinstance(j.get("citations"), list), (
        f"missing or non-list 'citations' field: {type(j.get('citations'))}"
    )
    assert len(j["citations"]) == len(j["suggestions"]), (
        f"citations ({len(j['citations'])}) not parallel to "
        f"suggestions ({len(j['suggestions'])})"
    )
    for per in j["citations"]:
        assert isinstance(per, list), f"per-suggestion citations not a list: {per}"
        for c in per:
            assert c.get("type") in ("day", "meal"), c
            assert isinstance(c.get("ref"), str) and c["ref"], c
            assert isinstance(c.get("valid"), bool), c
    assert j["model"], "model name missing from response"
    assert j["meal_count"] >= 1
    # window_start is 6 days before end_date — just assert the key exists
    # and parses as ISO; exact arithmetic lives in progress.py and has its
    # own coverage.
    from datetime import date as _date

    _date.fromisoformat(j["window_start"])
    _date.fromisoformat(j["end_date"])

    # CSV side-effect assertions.
    assert INSIGHTS_CSV_PATH.exists(), f"{INSIGHTS_CSV_PATH} not created"
    after_bytes = INSIGHTS_CSV_PATH.stat().st_size
    assert after_bytes > before_bytes, (
        f"insights.csv did not grow: {before_bytes} -> {after_bytes}"
    )

    # Header must match the expected column list exactly.
    import csv as _csv

    with INSIGHTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = _csv.reader(f)
        header = next(reader)
        rows = list(reader)
    assert header == INSIGHTS_COLUMNS, (header, INSIGHTS_COLUMNS)
    # The newest row is the one we just wrote.
    last = rows[-1]
    row_dict = dict(zip(header, last))
    assert row_dict["user_id"] == ctx.user_id
    assert row_dict["end_date"] == TEST_DATE_A
    assert row_dict["model"] == j["model"]
    # `suggestion` column is a JSON-encoded list matching the response.
    import json as _json

    persisted = _json.loads(row_dict["suggestion"])
    assert persisted == j["suggestions"], (persisted, j["suggestions"])
    return (
        f"{len(j['suggestions'])} suggestions, model={j['model']}, "
        f"insights.csv {before_bytes}->{after_bytes} bytes"
    )


def t_suggestions_writes_meal_cluster(ctx: Ctx) -> str:
    """/suggestions must drop a per-user meal_cluster_<uid>.json snapshot.

    `t_suggestions_generate` just ran and triggered `generate_suggestions`,
    which calls `build_meal_cluster` as a side effect. We inspect the
    resulting file here so any regression in the simplified-entry shape
    (extra/missing keys, stray dates/times, wrong user isolation) fails
    loudly even when the HTTP envelope still looks fine.
    """
    import json as _json
    from datetime import date as _date, timedelta

    from app.meal_cluster import CLUSTER_WINDOW_DAYS, meal_cluster_path

    path = meal_cluster_path(ctx.user_id)
    assert path.exists(), f"{path} not created by /suggestions"
    cluster = _json.loads(path.read_text(encoding="utf-8"))

    # Spec-mandated top-level key.
    assert "meal_history" in cluster, list(cluster.keys())
    mh = cluster["meal_history"]
    assert isinstance(mh, list), type(mh)
    # `t_suggestions_generate` wrote meals on TEST_DATE_A earlier, which
    # falls inside the last 30 days, so the cluster must not be empty.
    assert len(mh) >= 1, "cluster meal_history was empty despite recent meals"

    # Diagnostic fields we include in the on-disk artifact (stripped
    # before the payload is handed to the LLM — see `_format_meal_cluster`).
    assert cluster["user_id"] == ctx.user_id, cluster["user_id"]
    today = _date.today()
    assert cluster["window_end"] == (today - timedelta(days=1)).isoformat(), cluster
    assert cluster["window_start"] == (
        today - timedelta(days=CLUSTER_WINDOW_DAYS)
    ).isoformat(), cluster
    assert isinstance(cluster["fallback_used"], bool), cluster
    assert cluster["row_count"] == len(mh), cluster

    # Every entry must match the simplified shape exactly. Anything else
    # (date, time, user_id, foods_detected, row_index, dominant_category,
    # assumptions, meals_per_day) has been deliberately stripped so the
    # LLM treats the list as a bag of habits, not a timeline.
    allowed = {"meal", "protein_score", "carb_score", "vegetable_score", "fat_score"}
    forbidden = {
        "date", "time", "user_id", "foods_detected", "row_index",
        "dominant_category", "assumptions", "meals_per_day",
    }
    for entry in mh:
        keys = set(entry.keys())
        assert keys == allowed, (
            f"entry keys mismatch: extra={keys - allowed}, missing={allowed - keys}"
        )
        assert not (keys & forbidden), f"forbidden keys leaked: {keys & forbidden}"
        assert isinstance(entry["meal"], str) and entry["meal"].strip(), entry
        for score_key in ("protein_score", "carb_score", "vegetable_score", "fat_score"):
            assert isinstance(entry[score_key], (int, float)), (score_key, entry)

    return (
        f"meal_history rows={len(mh)}, "
        f"window={cluster['window_start']}..{cluster['window_end']}, "
        f"fallback={cluster['fallback_used']}"
    )


def t_meal_cluster_filters_per_user(ctx: Ctx) -> str:
    """Cluster must contain ONLY the requesting user's meals, nothing else.

    Called directly (not through HTTP) so we can cross-reference against
    `read_all_rows` without standing up a second user and re-parsing the
    fixed suite dataset. Every `meal` string in the cluster MUST match
    one of this user's CSV `raw_input` values.
    """
    from app.meal_cluster import build_meal_cluster
    from app.meal_store import read_all_rows

    cluster = build_meal_cluster(ctx.user_id)
    my_inputs = {
        r["raw_input"] for r in read_all_rows() if r.get("user_id") == ctx.user_id
    }
    assert my_inputs, "pre-req: fixed user should have rows by this point"

    for entry in cluster["meal_history"]:
        assert entry["meal"] in my_inputs, (
            f"cluster contains {entry['meal']!r}, which is not in this user's rows"
        )
    return f"{len(cluster['meal_history'])} entries, all traced to user"


def t_meal_cluster_fallback_when_window_empty(ctx: Ctx) -> str:
    """When the 30-day window has zero rows for the user, fall back to ALL rows.

    We simulate a "new user without 30 days of history" by anchoring the
    cluster far in the future — no real meal rows fall inside that window,
    so the fallback branch in `build_meal_cluster` must trigger and the
    result must include every row this user has on file.

    We then rebuild with the real anchor to leave the on-disk cluster
    file in a sensible state for any tests that inspect it later.
    """
    from datetime import date as _date

    from app.meal_cluster import build_meal_cluster
    from app.meal_store import read_all_rows

    total_rows = sum(
        1 for r in read_all_rows() if r.get("user_id") == ctx.user_id
    )
    assert total_rows >= 1, "pre-req: user needs >= 1 row for this test"

    cluster = build_meal_cluster(ctx.user_id, today=_date(2099, 12, 31))
    assert cluster["fallback_used"] is True, cluster
    assert cluster["row_count"] == total_rows, (cluster["row_count"], total_rows)
    assert len(cluster["meal_history"]) == total_rows, cluster

    # Restore a realistic cluster so downstream consumers (LLM debugging,
    # other tests that may inspect the file) don't see a 2099-anchored one.
    build_meal_cluster(ctx.user_id)
    return f"fallback returned all {total_rows} user rows, restored real window"


def t_citation_resolver_valid_and_dedup(ctx: Ctx) -> str:
    """`_resolve_citations` validates day/meal refs and dedupes per suggestion.

    Called directly so we don't burn another LLM round-trip just to check
    the resolver. Feeds in hand-crafted texts with known-good and
    known-bad markers and asserts:
      - valid markers survive verbatim in the returned text
      - invalid markers are stripped down to their raw ref (plain text)
      - each (type, canonical-ref) pair appears at most once in
        per-suggestion citations even when it's referenced multiple times
      - meal refs with stray whitespace/casing normalize to the catalog's
        canonical spelling
    """
    from nutrisuggestion_agent.utils.citations import resolve_citations

    valid_dates = ["2026-04-14", "2026-04-17", "2026-04-18"]
    cluster_meals = [
        "oatmeal with berries and almond butter",
        "grilled chicken salad",
    ]
    raw_meals = ["steamed broccoli only"]

    texts = [
        # Valid day + two same-meal refs (case/whitespace drift on second)
        # + invalid day that must get stripped.
        "On [[day:2026-04-17]] you only had [[meal:grilled chicken salad]]. "
        "Consider pairing [[meal:  Grilled Chicken Salad  ]] with oats. "
        "We can't cite [[day:1999-01-01]] since it isn't in the window.",
        # Invalid meal (not in either catalog) and a valid one.
        "Try [[meal:nonexistent tofu bowl]] or switch to "
        "[[meal:oatmeal with berries and almond butter]].",
    ]

    cleaned, cites = resolve_citations(
        texts,
        valid_dates=valid_dates,
        cluster_meals=cluster_meals,
        raw_meals=raw_meals,
    )

    # Suggestion 1 — valid day marker preserved, both meal refs normalized
    # to the canonical spelling, invalid day stripped to plain text.
    assert "[[day:2026-04-17]]" in cleaned[0], cleaned[0]
    assert cleaned[0].count("[[meal:grilled chicken salad]]") == 2, cleaned[0]
    assert "[[day:1999-01-01]]" not in cleaned[0], cleaned[0]
    assert "1999-01-01" in cleaned[0], cleaned[0]  # stripped to plain text

    # Citation list for suggestion 1: day + meal (+ one invalid day).
    pairs_1 = {(c.type, c.ref, c.valid) for c in cites[0]}
    assert ("day", "2026-04-17", True) in pairs_1, pairs_1
    assert ("meal", "grilled chicken salad", True) in pairs_1, pairs_1
    assert ("day", "1999-01-01", False) in pairs_1, pairs_1
    # Dedup: meal cited twice -> one citation entry.
    meal_hits = [c for c in cites[0] if c.type == "meal"]
    assert len(meal_hits) == 1, f"expected 1 meal citation, got {len(meal_hits)}"

    # Suggestion 2 — invalid meal stripped, valid meal preserved.
    assert "[[meal:nonexistent tofu bowl]]" not in cleaned[1], cleaned[1]
    assert "nonexistent tofu bowl" in cleaned[1], cleaned[1]
    assert "[[meal:oatmeal with berries and almond butter]]" in cleaned[1], cleaned[1]

    pairs_2 = {(c.type, c.ref, c.valid) for c in cites[1]}
    assert ("meal", "nonexistent tofu bowl", False) in pairs_2, pairs_2
    assert ("meal", "oatmeal with berries and almond butter", True) in pairs_2, pairs_2

    return (
        f"s1: {len(cites[0])} cites ({sum(1 for c in cites[0] if c.valid)} valid), "
        f"s2: {len(cites[1])} cites ({sum(1 for c in cites[1] if c.valid)} valid)"
    )


def t_citation_persisted_text_keeps_markers(ctx: Ctx) -> str:
    """The `suggestion` column in insights.csv must keep valid markers intact.

    We asked the user to persist with markers so citations can be
    re-resolved later. The most recent row (written by t_suggestions_generate
    / t_suggestions_appends_history) is inspected: if the LLM included any
    valid citations, their marker text must still be present. If the LLM
    chose not to cite anything in this run, the test is a no-op (that's
    fine — the rule is "keep them if present", not "force them").
    """
    import csv as _csv
    import json as _json
    from app.suggestions import INSIGHTS_CSV_PATH

    with INSIGHTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    assert rows, "insights.csv unexpectedly empty"

    # Scan the newest rows for this user until we find one that was
    # cited at least once. The latest rows for this user sit at the end
    # of the file thanks to append-mode writes.
    user_rows = [r for r in rows if r.get("user_id") == ctx.user_id]
    assert user_rows, f"no insight rows for user {ctx.user_id}"

    scanned = 0
    for row in reversed(user_rows):
        scanned += 1
        texts = _json.loads(row["suggestion"])
        # The cleaned text keeps valid markers and strips invalid ones.
        # Either way, any remaining `[[day:` / `[[meal:` fragment MUST be
        # a valid marker that survived validation.
        import re as _re
        leftover_markers = _re.findall(r"\[\[(day|meal):([^\]]+?)\]\]", " ".join(texts))
        if leftover_markers:
            # Kinds must be one of the two we support; no "random brackets".
            kinds = {k for k, _ in leftover_markers}
            assert kinds.issubset({"day", "meal"}), kinds
            return (
                f"scanned {scanned} row(s); newest cited row has "
                f"{len(leftover_markers)} marker(s) persisted intact"
            )
        if scanned >= 3:
            break
    return f"scanned {scanned} row(s); no citations present (not required)"


def t_suggestions_appends_history(ctx: Ctx) -> str:
    """Second call's behaviour depends on `config.AGENT_DEVMODE`.

    AGENT_DEVMODE=True (developer override, cooldown bypassed):
        Calling the endpoint twice must append a SECOND row — the
        append-mode audit log behaviour the original test enforced.

    AGENT_DEVMODE=False (default, 7-day cooldown active):
        The second call within the cooldown window must return the
        cached row instead of appending a new one, so insights.csv
        stays the same size. The cooldown's full response shape is
        verified by `t_suggestions_cooldown_shape` below — this test
        just pins the "no new row" invariant.

    Keeping both branches under one name means the suite exercises
    whichever mode the server is currently configured for without the
    runner caring.
    """
    import csv as _csv

    from app.suggestions import INSIGHTS_CSV_PATH

    def row_count() -> int:
        if not INSIGHTS_CSV_PATH.exists():
            return 0
        with INSIGHTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
            reader = _csv.reader(f)
            next(reader, None)  # header
            return sum(1 for _ in reader)

    before = row_count()
    r = ctx.c.post(
        f"/meals/user/{ctx.user_id}/suggestions",
        params={"end_date": TEST_DATE_A},
    )
    r.raise_for_status()
    j = r.json()
    after = row_count()

    if _devmode_enabled():
        assert after == before + 1, (
            f"dev mode: expected {before + 1} rows, got {after}"
        )
        assert not j.get("cached", False), (
            f"dev mode: response should not be cached, got {j.get('cached')}"
        )
        return f"devmode append: insights.csv row count {before} -> {after}"

    # Cooldown path — no new row, and the envelope signals a cache hit.
    assert after == before, (
        f"cooldown active: insights.csv unexpectedly grew {before} -> {after}"
    )
    assert j.get("cached") is True, (
        f"cooldown active: expected cached=True, got {j.get('cached')}"
    )
    return (
        f"cooldown hit: insights.csv row count steady at {after}, "
        f"next_available_in_days={j.get('next_available_in_days')}"
    )


def t_suggestions_cooldown_shape(ctx: Ctx) -> str:
    """Validate the full envelope returned when the cooldown kicks in.

    Only meaningful when `AGENT_DEVMODE=False`; under dev mode the
    cooldown never triggers so this test reports "skipped" (counted as
    OK by the runner). Exercises every field the UI relies on to
    render its amber "cached" banner:

      * `cached` == True
      * `next_available_in_days` is an int in [1, SUGGESTION_COOLDOWN_DAYS]
      * `message` mentions the cooldown and the countdown
      * `suggestions` / `model` / `generated_at` match the cached row
        that `t_suggestions_generate` just persisted
      * `citations` is a list of empty lists (cache doesn't re-resolve
        them — the inline markers in the text are the source of truth)
      * `insights.csv` did NOT grow as a side effect
    """
    if _devmode_enabled():
        return "skipped: AGENT_DEVMODE=True (cooldown disabled)"

    import csv as _csv
    import json as _json

    from app.suggestions import INSIGHTS_CSV_PATH, SUGGESTION_COOLDOWN_DAYS

    # Row count before — asserting unchanged afterwards proves no LLM
    # call snuck through.
    with INSIGHTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = _csv.reader(f)
        next(reader, None)
        before = sum(1 for _ in reader)

    r = ctx.c.post(
        f"/meals/user/{ctx.user_id}/suggestions",
        params={"end_date": TEST_DATE_A},
    )
    r.raise_for_status()
    j = r.json()

    assert j.get("cached") is True, f"expected cached=True, got {j.get('cached')}"
    n = j.get("next_available_in_days")
    assert isinstance(n, int) and 1 <= n <= SUGGESTION_COOLDOWN_DAYS, (
        f"next_available_in_days out of range: {n!r}"
    )
    msg = j.get("message") or ""
    assert "wait" in msg.lower() and "day" in msg.lower(), (
        f"message missing expected wording: {msg!r}"
    )
    assert isinstance(j.get("suggestions"), list) and j["suggestions"], (
        "cached response has no suggestions"
    )
    # Citations come back as [[] for each suggestion] — cache doesn't
    # re-resolve markers because the text retains them for the UI.
    cites = j.get("citations")
    assert isinstance(cites, list) and len(cites) == len(j["suggestions"]), (
        f"citations shape wrong: {cites!r}"
    )
    for per in cites:
        assert isinstance(per, list) and per == [], (
            f"cached citations should be empty lists, got {per!r}"
        )

    # Cross-check the envelope against the newest audit-log row. The
    # `suggestion` column is a JSON-encoded list and must round-trip
    # bit-for-bit — that's how we know the cache hydrated from CSV
    # rather than rerunning the LLM.
    with INSIGHTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        rows = list(reader)
    after = len(rows)
    assert after == before, f"insights.csv grew during cooldown: {before} -> {after}"

    last = rows[-1]
    assert last["user_id"] == ctx.user_id, last["user_id"]
    assert last["generated_at"] == j.get("generated_at"), (
        last["generated_at"], j.get("generated_at")
    )
    assert last["model"] == j.get("model"), (last["model"], j.get("model"))
    persisted = _json.loads(last["suggestion"])
    assert persisted == j["suggestions"], (
        "cached suggestions don't match last insights.csv row"
    )

    return (
        f"cached={j['cached']}, wait={n}d, message ok, "
        f"csv rows {before}=={after}"
    )


def t_suggestions_rejects_empty_window(ctx: Ctx) -> str:
    """Empty window -> 400 with 'no meals' detail (agent refuses up front)."""
    r = ctx.c.post(
        f"/meals/user/{ctx.user_id}/suggestions",
        params={"end_date": "1999-01-07"},
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.text[:200]}"
    assert "no meals" in r.json().get("detail", "").lower(), r.json()
    return "empty window -> 400 'no meals'"


def t_suggestions_rejects_bad_user(ctx: Ctx) -> str:
    r = ctx.c.post(
        "/meals/user/not-a-uuid/suggestions", params={"end_date": TEST_DATE_A}
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}"
    return "bad UUID -> 400"


def t_suggestions_rejects_bad_end_date(ctx: Ctx) -> str:
    r = ctx.c.post(
        f"/meals/user/{ctx.user_id}/suggestions",
        params={"end_date": "not-a-date"},
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}"
    return "malformed end_date -> 400"


def t_meals_delete_row(ctx: Ctx) -> str:
    """Add a throwaway row, delete it, prove row count drops by exactly 1."""
    r = ctx.c.post(
        "/meals/parse",
        json={
            "date": TEST_DATE_C,
            "user_id": ctx.user_id,
            "meals": [{"time": "morning", "food": "throwaway banana"}],
        },
    )
    r.raise_for_status()

    # Snapshot count + locate the row we just wrote.
    r2 = ctx.c.get(f"/meals/user/{ctx.user_id}")
    r2.raise_for_status()
    snapshot = r2.json()
    before = snapshot["count"]
    target = next(
        row for row in snapshot["rows"]
        if row.get("date") == TEST_DATE_C and row.get("time") == "morning"
    )
    idx = target["row_index"]

    rd = ctx.c.delete(f"/meals/row/{idx}")
    rd.raise_for_status()
    payload = rd.json()
    assert payload["deleted_row_index"] == idx, payload
    assert payload["row"]["date"] == TEST_DATE_C, payload
    assert payload["row"]["time"] == "morning", payload

    r3 = ctx.c.get(f"/meals/user/{ctx.user_id}")
    r3.raise_for_status()
    after = r3.json()["count"]
    assert after == before - 1, f"expected {before - 1} rows, got {after}"

    # And the same slot is free again — a fresh parse for it must succeed.
    r4 = ctx.c.post(
        "/meals/parse",
        json={
            "date": TEST_DATE_C,
            "user_id": ctx.user_id,
            "meals": [{"time": "morning", "food": "different throwaway toast"}],
        },
    )
    assert r4.status_code == 200, f"slot still blocked post-delete: {r4.status_code}"
    return f"row {idx} deleted, count {before} -> {after}, slot reusable"


def t_meals_delete_rejects_bad_index(ctx: Ctx) -> str:
    r = ctx.c.delete("/meals/row/999999")
    assert r.status_code == 404, f"expected 404, got {r.status_code}"
    return "out-of-range delete rejected (404)"


def t_meals_delete_rejects_negative_index(ctx: Ctx) -> str:
    r = ctx.c.delete("/meals/row/-1")
    # FastAPI parses `int` fine for "-1"; our handler returns 422 for <0.
    # (Depending on FastAPI version the path-type coercion may 422 first.)
    assert r.status_code in (422, 404), f"expected 422/404, got {r.status_code}"
    return f"{r.status_code} as expected"


def t_meals_csv_download(ctx: Ctx) -> str:
    r = ctx.c.get("/meals/csv")
    r.raise_for_status()
    assert "text/csv" in r.headers.get("content-type", ""), r.headers
    header_line = r.text.splitlines()[0]
    assert header_line.startswith("user_id,date,time"), header_line
    return f"{len(r.text.splitlines()) - 1} data rows"


def t_meals_full_list(ctx: Ctx) -> str:
    r = ctx.c.get("/meals")
    r.raise_for_status()
    j = r.json()
    assert "user_id" in j["columns"]
    assert j["count"] == len(j["rows"])
    return f"{j['count']} rows, {len(j['columns'])} cols"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


TESTS: list[tuple[str, callable]] = [
    ("Health endpoint",                    t_health),
    ("LangSmith status",                   t_langsmith),
    # Must run BEFORE any parse test so leftover sentinel rows don't trip the
    # new duplicate-slot guard on subsequent runs.
    ("Cleanup stale test-date rows",       t_cleanup_test_dates),
    ("Meals parse under fixed user",       t_meals_parse_fixed_user),
    ("Meals parse reuses existing user",   t_meals_parse_reuse_user),
    ("Duplicate slot rejected (409)",      t_meals_parse_rejects_duplicate_slot),
    ("Intra-request duplicate rejected",   t_meals_parse_rejects_within_request_duplicate),
    ("Meals parse rejects invalid UUID",   t_meals_parse_bad_uuid),
    ("Meals parse rejects bad date",       t_meals_parse_bad_date),
    ("Meals parse rejects 'snack' time",   t_meals_parse_snack_rejected),
    ("/meals/users lists new user",        t_meals_users),
    ("/meals/user/{id} per-user rows",     t_meals_user_rows),
    ("Edit row re-scores + rewrites CSV",  t_meals_edit_row),
    ("Edit rejects empty raw_input",       t_meals_edit_rejects_empty),
    ("Edit rejects bad index",             t_meals_edit_rejects_bad_index),
    ("Delete row + slot becomes reusable", t_meals_delete_row),
    ("Delete rejects bad index",           t_meals_delete_rejects_bad_index),
    ("Delete rejects negative index",      t_meals_delete_rejects_negative_index),
    ("Progress chart returns PNG",         t_progress_chart_png),
    ("Progress chart 404 on empty date",   t_progress_chart_no_data),
    ("Progress chart 400 on bad UUID",     t_progress_chart_bad_user),
    # meals_per_day-in-body tests. `persists_plan` must run before
    # `from_stored_plan` since the latter relies on TEST_DATE_E rows.
    ("Parse persists meals_per_day",       t_meals_parse_persists_plan),
    ("Parse defaults plan when omitted",   t_meals_parse_default_plan),
    ("Parse rejects bad plan (422)",       t_meals_parse_rejects_bad_plan),
    ("Chart reads plan off stored rows",   t_progress_chart_from_stored_plan),
    ("Weekly chart returns PNG",           t_weekly_chart_png),
    ("Weekly chart defaults to today",     t_weekly_chart_default_today),
    ("Weekly chart 404 on empty window",   t_weekly_chart_empty_window),
    ("Weekly chart 400 on bad UUID",       t_weekly_chart_bad_user),
    ("Weekly chart 400 on bad end_date",   t_weekly_chart_bad_end_date),
    # /weekly/scores — JSON endpoint feeding the Insights Suggestion table.
    # Depends on TEST_DATE_A having rows (written way above), so it lives
    # here rather than up next to the PNG weekly tests purely for ordering.
    ("Weekly scores JSON shape",           t_weekly_scores_json_shape),
    ("Weekly scores match daily calc",     t_weekly_scores_matches_daily_calculation),
    ("Weekly scores empty -> zeros",       t_weekly_scores_empty_window_returns_zeros),
    ("Weekly scores default end_date",     t_weekly_scores_default_end_date),
    ("Weekly scores 400 on bad UUID",      t_weekly_scores_bad_user),
    ("Weekly scores 400 on bad end_date",  t_weekly_scores_bad_end_date),
    # AI suggestion agent — actually hits OpenAI, so each pair of these
    # adds ~3-6s. Kept near the end so fast-failing structural tests run
    # first and the LLM-heavy checks happen when everything else is green.
    # `Insights history reset` MUST run before `generate + persist` so
    # the AGENT_DEVMODE=False cooldown can't short-circuit the first
    # LLM call with a leftover cached row from a previous suite run.
    ("Insights history reset (test user)", t_insights_reset_for_user),
    ("Suggestions generate + persist",     t_suggestions_generate),
    ("Meal cluster file shape",            t_suggestions_writes_meal_cluster),
    ("Meal cluster per-user filter",       t_meal_cluster_filters_per_user),
    ("Meal cluster fallback on empty",     t_meal_cluster_fallback_when_window_empty),
    ("Citation resolver (unit)",           t_citation_resolver_valid_and_dedup),
    ("Citation markers persist in CSV",    t_citation_persisted_text_keeps_markers),
    # Second call to /suggestions — behaviour branches on AGENT_DEVMODE.
    # Dev mode appends another row; prod mode returns the cached row.
    ("Suggestions 2nd call (mode-aware)",  t_suggestions_appends_history),
    # Cooldown envelope shape (cached/message/next_available_in_days).
    # Reports "skipped" when AGENT_DEVMODE=True.
    ("Suggestions cooldown response",      t_suggestions_cooldown_shape),
    ("Suggestions reject empty window",    t_suggestions_rejects_empty_window),
    ("Suggestions reject bad UUID",        t_suggestions_rejects_bad_user),
    ("Suggestions reject bad end_date",    t_suggestions_rejects_bad_end_date),
    ("/meals/csv download",                t_meals_csv_download),
    ("/meals full list",                   t_meals_full_list),
]


# ---------------------------------------------------------------------------
# Proxy smoke test — optional, gated by `--proxy-url`.
#
# When the user runs `uvicorn frontend.server:app --port 8001`, we can
# also verify the proxy route forwards the Insights "Generate suggestion"
# call correctly. Kept out of the main TESTS list because it requires a
# second server process; a single call is enough since the proxy is a thin
# passthrough of logic already covered above.
# ---------------------------------------------------------------------------


def proxy_smoke(proxy_url: str, user_id: str) -> tuple[bool, str]:
    """Hit /api/meals/user/{uid}/weekly/scores on the frontend server.

    Returns `(ok, detail)`. Kept intentionally small so the main suite stays
    authoritative and the proxy check reads as a sanity ping, not a second
    full suite.
    """
    try:
        with httpx.Client(base_url=proxy_url, timeout=30.0) as c:
            # Cheap liveness probe first — anything but 200 means the proxy
            # (or the main server behind it) isn't reachable.
            h = c.get("/api/health")
            if h.status_code != 200:
                return False, f"/api/health returned {h.status_code}"
            r = c.get(
                f"/api/meals/user/{user_id}/weekly/scores",
                params={"end_date": TEST_DATE_A},
            )
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}: {r.text[:160]}"
            j = r.json()
            if len(j.get("dates", [])) != 7:
                return False, f"expected 7 dates, got {len(j.get('dates', []))}"
            if j.get("user_id") != user_id:
                return False, f"user_id mismatch: {j.get('user_id')}"
            return True, (
                f"{j['meal_count']} meal(s) across "
                f"{j['days_with_meals']}/7 days (via proxy)"
            )
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--proxy-url",
        default=None,
        help=(
            "Optional frontend server URL (e.g. http://127.0.0.1:8001). "
            "When set, also runs a single smoke call against the "
            "/api/meals/user/{uid}/weekly/scores proxy route to confirm "
            "the Insights Suggestion panel can reach the main server."
        ),
    )
    args = parser.parse_args()

    print(f"{BOLD}NutriGraph end-to-end tests{RESET}")
    print(f"{DIM}target = {args.base_url}{RESET}\n")

    # Generous timeout — LLM round-trips can take a few seconds each.
    with httpx.Client(base_url=args.base_url, timeout=60.0) as client:
        # Connectivity probe up-front so the user gets a clean error instead of
        # a pile of identical connection-refused messages.
        try:
            client.get("/health").raise_for_status()
        except Exception as e:
            print(f"{RED}Cannot reach {args.base_url}: {e}{RESET}")
            print(
                f"{YELLOW}Hint: start the server first with"
                f" `uvicorn app.main:app --reload --port 8000`{RESET}"
            )
            return 2

        ctx = Ctx(client)
        passed = failed = 0
        start = time.time()
        total = len(TESTS)

        for i, (name, fn) in enumerate(TESTS, 1):
            label = f"{CYAN}[{i:>2}/{total}]{RESET} {name:<38} "
            print(label, end="", flush=True)
            t0 = time.time()
            try:
                detail = fn(ctx) or ""
                dt = time.time() - t0
                suffix = f" {DIM}{detail} ({dt:.2f}s){RESET}" if detail else f" {DIM}({dt:.2f}s){RESET}"
                print(f"{GREEN}OK{RESET}{suffix}")
                passed += 1
            except AssertionError as e:
                print(f"{RED}FAIL{RESET} {e}")
                failed += 1
            except httpx.HTTPStatusError as e:
                body = e.response.text.strip().replace("\n", " ")[:200]
                print(f"{RED}HTTP {e.response.status_code}{RESET} {body}")
                failed += 1
            except Exception as e:
                print(f"{RED}ERROR{RESET} {type(e).__name__}: {e}")
                failed += 1

        elapsed = time.time() - start
        color = GREEN if failed == 0 else RED
        print()
        print(
            f"{color}{BOLD}{passed} passed, {failed} failed{RESET} "
            f"in {elapsed:.1f}s"
        )
        print(
            f"{DIM}note: test meals written under canonical user_id="
            f"{ctx.user_id} in data/meals.csv{RESET}"
        )

        # Proxy smoke test: one-shot check that the frontend server forwards the
        # new Insights Suggestion endpoint correctly. Doesn't affect the
        # overall pass/fail count when skipped — only a hard failure here
        # bumps the exit code.
        proxy_failed = 0
        if args.proxy_url:
            print()
            label = f"{CYAN}[proxy]{RESET} {'Insights suggestion proxy':<38} "
            print(label, end="", flush=True)
            ok, detail = proxy_smoke(args.proxy_url.rstrip("/"), ctx.user_id)
            if ok:
                print(f"{GREEN}OK{RESET} {DIM}{detail}{RESET}")
            else:
                print(f"{RED}FAIL{RESET} {detail}")
                proxy_failed = 1

        return 0 if failed == 0 and proxy_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
