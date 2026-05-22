"""Daily and weekly nutrition progress chart rendering.

Two public entry points:
  - `render_progress_png(user_id, date)` -> daily chart: one color-coded
    Actual bar per nutrient plus a matching-color dashed Target line.
  - `render_weekly_png(user_id, end_date=None)` -> 7-day line chart of daily
    mean-per-meal nutrient scores.

Algorithm (see the task spec):
  - Actual   = mean of per-meal scores for that day, per nutrient.
               Equal-weight normalization → stays on the 1–10 scale.
  - Expected = target × progress_factor(current_stage, meals_per_day), where
               `current_stage` is the latest meal's `time` slot and
               `meals_per_day` is read from the CSV row itself (every row
               carries the plan it was logged under). Latest-indexed row
               wins on the rare case where a day's rows disagree.
               NOTE: Expected is computed but no longer drawn as a bar. Its
               value drives the Behind/On Track/Ahead label above the Actual
               bar and lives on in the summary dict for the JSON contract.
  - Status   = "Behind"    if actual  < expected
               "On Track"  if |actual - expected| ≤ 10% of TARGET
               "Ahead"     otherwise

Rendering uses matplotlib's "Agg" backend so this is safe to call from
FastAPI handlers without ever popping a GUI window.
"""

from __future__ import annotations

import io
from datetime import date as _date_cls, timedelta

# IMPORTANT: `matplotlib.use(...)` MUST be called before `pyplot` is imported,
# otherwise matplotlib will pick whatever backend it chooses first. Agg is a
# pure-bytes backend — perfect for server use, can't accidentally open a GUI.
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from app.meal_store import read_all_rows  # noqa: E402
from config import (  # noqa: E402
    carb_target,
    default_meals_per_day,
    fat_target,
    protein_target,
    time_distributions,
    vegetable_target,
)


# Stage ordering earliest -> latest. Used to pick the "latest" stage a user
# has a meal for, which in turn drives the distribution lookup.
STAGE_ORDER = ["morning", "afternoon", "night"]

# (display label, csv score column, daily target from config.py)
NUTRIENTS: list[tuple[str, str, float]] = [
    ("Protein",    "protein_score",    protein_target),
    ("Carbs",      "carb_score",       carb_target),
    ("Vegetables", "vegetable_score",  vegetable_target),
    ("Fats",       "fat_score",        fat_target),
]

# Per-nutrient bar/line colors shared by BOTH the daily and weekly charts so
# the two visualizations speak the same visual language. Colors are picked
# to be distinguishable on a dark-on-white plot and to loosely match the
# semantic "feel" of each nutrient (protein=red meat, carbs=amber bread,
# vegetables=green, fat=purple).
_NUTRIENT_COLORS: dict[str, str] = {
    "protein_score":   "#dc2626",
    "carb_score":      "#d97706",
    "vegetable_score": "#059669",
    "fat_score":       "#7c3aed",
}

# Target plotting tolerance — per the spec, "within 10% of target" is the
# On Track band. Stored here as a constant so it's easy to tune centrally.
ON_TRACK_TARGET_TOLERANCE = 0.10

STATUS_COLORS = {
    "Ahead":    "#15803d",
    "On Track": "#1e40af",
    "Behind":   "#b91c1c",
    "—":        "#6b7280",
}


class NoMealsError(Exception):
    """Raised when no meals are logged for the requested user+date."""


# ---------------------------------------------------------------------------
# Pure (non-plotting) helpers — kept module-private, tested implicitly
# through the public render function.
# ---------------------------------------------------------------------------


def _rows_for(user_id: str, date: str) -> list[dict]:
    return [
        r for r in read_all_rows()
        if r.get("user_id") == user_id and r.get("date") == date
    ]


def _mean_scores(rows: list[dict]) -> dict[str, float]:
    """Mean per-meal score per nutrient across `rows` (empty -> 0.0).

    This implements the task spec's equal-weight normalization:
        daily = (SUM(score/10) / meal_count) * 10
    which algebraically simplifies to a plain mean of the per-meal scores.
    Keeping the values on a 1–10 scale means actuals and targets share one
    y-axis, and the chart no longer needs to auto-stretch past 10.
    """
    totals = {col: 0.0 for _, col, _ in NUTRIENTS}
    if not rows:
        return totals
    for r in rows:
        for _, col, _ in NUTRIENTS:
            try:
                totals[col] += float(r.get(col) or 0)
            except ValueError:
                # Malformed score shouldn't nuke the whole chart.
                continue
    n = len(rows)
    return {k: v / n for k, v in totals.items()}


def _latest_stage(rows: list[dict]) -> str | None:
    """Latest stage (rightmost in STAGE_ORDER) that has at least one meal."""
    stages = {r.get("time") for r in rows}
    for stage in reversed(STAGE_ORDER):
        if stage in stages:
            return stage
    return None


def _progress_factor(stage: str | None, meals_per_day: int) -> float:
    """Cumulative fraction of a full day's target expected by `stage`.

    If `stage` isn't a key of the plan's distribution — e.g. a user on a
    2-meal plan logged a "morning" meal — we fall back to the plan's
    earliest defined fraction. That keeps the Behind/On Track/Ahead
    comparison defensible instead of treating out-of-plan data as 0.
    """
    dist = time_distributions.get(meals_per_day)
    if not dist:
        return 0.0
    if stage is None:
        return 0.0
    if stage in dist:
        return dist[stage]
    return min(dist.values())


def _status_label(actual: float, expected: float, target: float) -> str:
    """Behind / On Track / Ahead per the task spec.

    Tolerance is 10% of TARGET (not of expected). That keeps the band stable
    across the day — early-morning "On Track" uses the same width as
    late-night "On Track", which feels fairer than a % of expected.
    """
    if expected <= 0:
        return "—"
    if actual < expected:
        return "Behind"
    tolerance = ON_TRACK_TARGET_TOLERANCE * target
    if abs(actual - expected) <= tolerance:
        return "On Track"
    return "Ahead"


def _plan_for(rows: list[dict]) -> int:
    """Infer `meals_per_day` from per-date CSV rows.

    Strategy: walk `rows` in reverse (highest row_index first, i.e. most
    recently written) and return the first value that parses as a plan we
    actually support. That way:
      - A typical same-POST day where every row agrees → that's the plan.
      - A user who re-adds a deleted meal on a different plan later → the
        newer row's plan wins, matching "last write wins" intuition.
      - An old row missing the column (pre-migration) or a garbage value
        is silently skipped; we only fall back to the config default if
        every row is unusable.
    """
    for r in reversed(rows):
        raw = r.get("meals_per_day")
        if not raw:
            continue
        try:
            plan = int(raw)
        except (TypeError, ValueError):
            continue
        if plan in time_distributions:
            return plan
    return default_meals_per_day


# ---------------------------------------------------------------------------
# Public API — daily chart
# ---------------------------------------------------------------------------


def render_progress_png(user_id: str, date: str) -> tuple[bytes, dict]:
    """Render the daily progress chart for (user_id, date) to PNG bytes.

    The `meals_per_day` plan is read straight from the stored CSV rows for
    that (user, date) — it's a property of the logged meals, not a query
    parameter. That keeps the API small and means the chart always matches
    what the user said they were eating when they logged the meal.

    Returns `(png_bytes, summary_dict)`. `summary_dict` has the shape the
    task spec requires:

        {
          "actual":   {"protein": ..., "carbs": ..., "vegetables": ..., "fats": ...},
          "expected": { ... },
          "status":   { ... "Behind" | "On Track" | "Ahead" ... },
          ... plus a few diagnostic fields (meal_count, stage, plan, etc.)
        }

    Raises `NoMealsError` if no rows are found for that user+date.
    """
    rows = _rows_for(user_id, date)
    if not rows:
        raise NoMealsError(f"no meals for user {user_id} on {date}")

    plan = _plan_for(rows)
    stage = _latest_stage(rows)
    fraction = _progress_factor(stage, plan)
    means = _mean_scores(rows)

    labels    = [n[0] for n in NUTRIENTS]
    actuals   = [means[col]         for _, col, _ in NUTRIENTS]
    targets   = [tgt                for _, _, tgt in NUTRIENTS]
    expecteds = [tgt * fraction     for _, _, tgt in NUTRIENTS]
    statuses  = [
        _status_label(a, e, t)
        for a, e, t in zip(actuals, expecteds, targets)
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = list(range(len(labels)))
    # Single centered bar per nutrient — wider than before (0.36 → 0.64)
    # since we no longer share each slot with an "Expected" bar.
    width = 0.64

    bar_colors = [_NUTRIENT_COLORS[col] for _, col, _ in NUTRIENTS]

    # One color-coded Actual bar per nutrient. Matplotlib accepts a list of
    # colors for a single `bar()` call, so this is still a single draw.
    ax.bar(
        x, actuals, width,
        color=bar_colors,
        edgecolor="#111827", linewidth=0.8,
        zorder=2,
    )

    # Per-nutrient Target: dashed hline in the SAME color as the bar, so
    # each target is visually tied to its bar. Only the first segment gets
    # a legend label ("Target") — the colors themselves are labelled by the
    # x-axis ticks below.
    for i, (tgt, color) in enumerate(zip(targets, bar_colors)):
        ax.hlines(
            tgt,
            xmin=i - width / 2 - 0.05,
            xmax=i + width / 2 + 0.05,
            colors=color,
            linewidth=2.2,
            linestyles="dashed",
            zorder=3,
            label="Target" if i == 0 else None,
        )

    # Status label above each bar. Expected isn't drawn anymore, but its
    # value still drives this label via `_status_label`, so the user can
    # still see "Behind / On Track / Ahead" at a glance.
    #
    # Place the label above whichever is higher — the bar top or the
    # target line — plus a small padding, so the text never sits on top
    # of the dashed target (common when actual < target, i.e. "Behind").
    for xi, actual, tgt, status in zip(x, actuals, targets, statuses):
        y_label = max(actual, tgt) + 0.3
        ax.text(
            xi, y_label, status,
            ha="center", va="bottom",
            fontsize=9, fontweight="bold",
            color=STATUS_COLORS.get(status, "#374151"),
        )

    # Everything now lives on the 1–10 scale, so the y-axis can cap at ~11
    # (small headroom for the status labels above the tallest bar). The
    # spec says outputs stay in 1–10; we cap slightly above so labels don't
    # get clipped when a nutrient bar hits 10.
    ax.set_ylim(0, 11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (0–10)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    subtitle = (
        f"user {user_id[:8]}…   ·   {len(rows)} meal(s)   ·   "
        f"{plan}-meal plan   ·   stage: {stage or 'no meals yet'}   ·   "
        f"progress: {int(round(fraction * 100))}%"
    )
    ax.set_title(
        f"Daily nutrition progress — {date}\n{subtitle}",
        fontsize=11,
    )
    ax.legend(loc="upper right", framealpha=0.95)

    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    # Crucial: without close(), every request leaks a Figure and matplotlib
    # will start warning about "more than 20 figures have been opened".
    plt.close(fig)

    # Friendly output keys match the task spec's "actual/expected/status"
    # nested shape, keyed by lower-case nutrient name (not the display
    # label used on the chart).
    name_key = {
        "Protein": "protein",
        "Carbs": "carbs",
        "Vegetables": "vegetables",
        "Fats": "fats",
    }
    summary = {
        "actual":   {name_key[lbl]: a for lbl, a in zip(labels, actuals)},
        "expected": {name_key[lbl]: e for lbl, e in zip(labels, expecteds)},
        "status":   {name_key[lbl]: s for lbl, s in zip(labels, statuses)},
        # Extras — not part of the spec, but convenient for logging/UI.
        "user_id": user_id,
        "date": date,
        "meal_count": len(rows),
        "meals_per_day": plan,
        "stage": stage,
        "progress_factor": fraction,
        "targets": {name_key[lbl]: t for lbl, t in zip(labels, targets)},
    }
    return buf.getvalue(), summary


# ---------------------------------------------------------------------------
# Weekly (7-day) pattern chart
# ---------------------------------------------------------------------------


def _bucket_week(user_id: str, end_date: str) -> tuple[list[str], dict[str, list[dict]]]:
    """Group this user's rows into the 7 daily buckets ending at `end_date`.

    Returns `(dates, rows_by_date)` where `dates` is oldest -> newest and
    `rows_by_date` has exactly one entry per date (possibly empty). We do a
    single pass over the CSV so this is O(n) in total rows, not O(7*n).
    """
    try:
        end = _date_cls.fromisoformat(end_date)
    except ValueError as exc:
        raise ValueError(
            f"end_date must be YYYY-MM-DD, got {end_date!r}"
        ) from exc
    dates = [(end - timedelta(days=i)).isoformat() for i in range(6, -1, -1)]
    rows_by_date: dict[str, list[dict]] = {d: [] for d in dates}
    for r in read_all_rows():
        if r.get("user_id") != user_id:
            continue
        d = r.get("date")
        if d in rows_by_date:
            rows_by_date[d].append(r)
    return dates, rows_by_date


def render_weekly_png(
    user_id: str, end_date: str | None = None
) -> tuple[bytes, dict]:
    """Render a 7-day per-nutrient **average** as a PNG bar chart.

    For each nutrient, we compute the normalized daily mean score for each
    of the 7 days (same mean-per-meal algorithm as the daily chart), sum
    those seven per-day values, and divide by 7. Days with no meals
    contribute 0, so the denominator is always exactly 7 — that keeps the
    metric stable regardless of how many days were logged.

    Output is four color-coded bars (protein / carbs / vegetables / fats),
    each with a matching-color dashed reference line at that nutrient's
    daily target. Colors match the daily chart's palette so the two views
    feel like the same story told at two zoom levels.

    `end_date` defaults to today (wall-clock). Raises `NoMealsError` when
    every one of the 7 days is empty — a week with even one logged meal
    still renders cleanly (the averages for the empty days pull the bars
    down toward 0, which is the intended "light week" signal).
    """
    if end_date is None:
        end_date = _date_cls.today().isoformat()

    dates, rows_by_date = _bucket_week(user_id, end_date)
    total_meals = sum(len(v) for v in rows_by_date.values())
    if total_meals == 0:
        raise NoMealsError(
            f"no meals for user {user_id} in the 7 days ending {end_date}"
        )

    # Per-day means, indexed by date. An empty day's mean is 0 for every
    # nutrient, which is exactly what `_mean_scores([])` returns — and
    # exactly what the "divide by 7" rule below needs those days to be.
    per_day: dict[str, dict[str, float]] = {
        d: _mean_scores(rows) for d, rows in rows_by_date.items()
    }

    # Sum the 7 per-day means and divide by 7 per nutrient. We hard-code 7
    # (vs. using `len(dates)`) to make the intent obvious and to surface a
    # bug loudly if `_bucket_week` ever returns a different window size.
    WINDOW = 7
    averages: dict[str, float] = {
        col: sum(per_day[d][col] for d in dates) / WINDOW
        for _, col, _ in NUTRIENTS
    }

    labels = [lbl for lbl, _, _ in NUTRIENTS]
    bar_values = [averages[col] for _, col, _ in NUTRIENTS]
    bar_colors = [_NUTRIENT_COLORS[col] for _, col, _ in NUTRIENTS]
    targets = [tgt for _, _, tgt in NUTRIENTS]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = list(range(len(labels)))
    width = 0.64  # matches the daily chart so the two charts feel consistent

    ax.bar(
        x, bar_values, width,
        color=bar_colors,
        edgecolor="#111827", linewidth=0.8,
        zorder=2,
    )

    # Matching-color dashed target per nutrient — same visual treatment as
    # the daily chart. Only the first gets a legend entry ("Target") since
    # the bar colors are already explained by the x-axis labels.
    for i, (tgt, color) in enumerate(zip(targets, bar_colors)):
        ax.hlines(
            tgt,
            xmin=i - width / 2 - 0.05,
            xmax=i + width / 2 + 0.05,
            colors=color,
            linewidth=2.2,
            linestyles="dashed",
            zorder=3,
            label="Target" if i == 0 else None,
        )

    # Numeric label above each bar — "5.3 / 7" reads as "this nutrient
    # averaged 5.3 out of a 7 target across the last 7 days". Keeps the
    # chart readable at a glance without having to eyeball the grid.
    for xi, value, tgt in zip(x, bar_values, targets):
        ax.text(
            xi, max(value, tgt) + 0.3,
            f"{value:.1f} / {tgt:g}",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold",
            color="#374151",
        )

    ax.set_ylim(0, 11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("7-day average score (0–10)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    days_with_meals = sum(1 for d in dates if rows_by_date[d])
    subtitle = (
        f"user {user_id[:8]}…   ·   {total_meals} meal(s) across "
        f"{days_with_meals}/7 days   ·   avg = Σ daily-mean ÷ 7"
    )
    ax.set_title(
        f"7-day nutrition average — ending {end_date}\n{subtitle}",
        fontsize=11,
    )
    ax.legend(loc="upper right", framealpha=0.95)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)

    # Keep the per-day breakdown in the summary as a diagnostic (so callers
    # can still reconstruct "what got averaged" without re-reading the CSV),
    # but promote `averages` to the top-level metric since that's what the
    # chart actually shows now.
    name_key = {
        "Protein": "protein",
        "Carbs": "carbs",
        "Vegetables": "vegetables",
        "Fats": "fats",
    }
    summary = {
        "user_id": user_id,
        "end_date": end_date,
        "dates": dates,
        "meal_count": total_meals,
        "days_with_meals": days_with_meals,
        "window_days": WINDOW,
        "averages": {
            name_key[lbl]: averages[col] for lbl, col, _ in NUTRIENTS
        },
        "per_day": {
            d: {name_key[lbl]: per_day[d][col] for lbl, col, _ in NUTRIENTS}
            for d in dates
        },
        "targets": {name_key[lbl]: tgt for lbl, _, tgt in NUTRIENTS},
    }
    return buf.getvalue(), summary


# ---------------------------------------------------------------------------
# Pure-data helper — 7-day per-day breakdown without rendering a PNG
# ---------------------------------------------------------------------------


def weekly_per_day_scores(
    user_id: str, end_date: str | None = None
) -> dict:
    """Return per-day mean nutrient scores for the 7 days ending `end_date`.

    Uses the exact same `_mean_scores` calculation as the daily progress
    chart, so the numbers here are identical to what `render_progress_png`
    plots for each of those days. Days with no meals get 0 for every
    nutrient (matches `_mean_scores([])`).

    Unlike `render_weekly_png`, this helper never raises `NoMealsError` —
    callers always get a 7-entry `per_day` dict, even if every day in the
    window is empty. That's the contract the "Generate suggestion" UI
    relies on: render the table regardless and let zeros speak for
    themselves.

    Returned shape:
        {
          "user_id": ...,
          "end_date": "YYYY-MM-DD",
          "dates": [oldest, ..., newest],  # 7 ISO dates
          "per_day": {
            "YYYY-MM-DD": {"protein": 0.0-10.0, "carbs": ..., "vegetables": ..., "fats": ...},
            ...
          },
          "meal_counts": {"YYYY-MM-DD": int, ...},
          "targets": {"protein": ..., "carbs": ..., "vegetables": ..., "fats": ...},
          "meal_count": int,          # total meals across the window
          "days_with_meals": int,
          "window_days": 7,
        }
    """
    if end_date is None:
        end_date = _date_cls.today().isoformat()

    dates, rows_by_date = _bucket_week(user_id, end_date)

    name_key = {
        "Protein": "protein",
        "Carbs": "carbs",
        "Vegetables": "vegetables",
        "Fats": "fats",
    }

    per_day: dict[str, dict[str, float]] = {}
    for d in dates:
        means = _mean_scores(rows_by_date[d])
        per_day[d] = {
            name_key[lbl]: means[col] for lbl, col, _ in NUTRIENTS
        }

    total_meals = sum(len(v) for v in rows_by_date.values())
    days_with_meals = sum(1 for d in dates if rows_by_date[d])

    return {
        "user_id": user_id,
        "end_date": end_date,
        "dates": dates,
        "per_day": per_day,
        "meal_counts": {d: len(rows_by_date[d]) for d in dates},
        "targets": {name_key[lbl]: tgt for lbl, _, tgt in NUTRIENTS},
        "meal_count": total_meals,
        "days_with_meals": days_with_meals,
        "window_days": 7,
    }


__all__ = [
    "NoMealsError",
    "render_progress_png",
    "render_weekly_png",
    "weekly_per_day_scores",
]
