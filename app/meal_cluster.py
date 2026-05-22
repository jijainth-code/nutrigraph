"""Per-user meal cluster snapshot — habit context for the suggestion agent.

A meal cluster is a simplified list of a user's recent meals. It's meant as
*background context* for the suggestion LLM: "here are the meals this user
actually eats, so your advice should reference them." It is explicitly
NOT an aggregate or a summary — just raw meal rows with the dates/times
stripped off so the model treats them as a bag of habits rather than a
chronology.

Public surface:
    - `meal_cluster_path(user_id)` -> path to `data/meal_cluster_<uuid>.json`
    - `build_meal_cluster(user_id, today=None)` -> dict, also written to disk

Window policy (confirmed with product):
    - Anchor at the server's real wall-clock `today` (NOT the caller's
      end_date — the cluster is a habit view, not tied to the analyzed
      7-day window).
    - Today is EXCLUDED: cluster covers `today - 30 days` through
      `today - 1 day` inclusive (30 full completed days).
    - If the user has ZERO rows in that 30-day window, fall back to every
      row this user has on file. That covers the "new user without 30
      days of history" case called out in the task spec.

Storage:
    - One file per user_id at `data/meal_cluster_<uuid>.json` so parallel
      requests for different users never clobber each other.
    - Overwritten (not appended) on every call so the file always reflects
      what was just sent to the LLM. Useful as a debug artifact.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date as _date_cls, timedelta
from pathlib import Path
from typing import Any

from app.meal_store import read_all_rows


logger = logging.getLogger("nutrigraph.meal_cluster")


# Where per-user cluster files live. Defaults to `data/` alongside
# meals.csv + insights.csv so every data artifact stays co-located.
MEAL_CLUSTER_DIR = (
    Path(os.getenv("MEAL_CLUSTER_DIR"))
    if os.getenv("MEAL_CLUSTER_DIR")
    else Path(__file__).resolve().parent.parent / "data"
)

# Window length, in days. Kept at module scope so a test / future env
# override can bump it without editing the core logic.
CLUSTER_WINDOW_DAYS = 30

# Columns preserved in each simplified entry. Every other CSV column
# (user_id, date, time, foods_detected, dominant_category, assumptions,
# meals_per_day) is dropped on purpose — the LLM gets a flat bag of
# meal-level scores, not a chronology or metadata.
_ENTRY_COLS: list[tuple[str, str]] = [
    # (output key, csv column)
    ("meal",            "raw_input"),
    ("protein_score",   "protein_score"),
    ("carb_score",      "carb_score"),
    ("vegetable_score", "vegetable_score"),
    ("fat_score",       "fat_score"),
]


def meal_cluster_path(user_id: str) -> Path:
    """Absolute path to this user's cluster file.

    We don't sanitize `user_id` further because the FastAPI handler has
    already validated it as a real UUID (uuid.UUID(...)). Anything that
    got past that layer is safe to embed in a filename on any OS.
    """
    return MEAL_CLUSTER_DIR / f"meal_cluster_{user_id}.json"


def _as_float(v: Any) -> float:
    """CSV scores are strings on disk; coerce to float, default to 0.0."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _simplify(row: dict) -> dict:
    """Drop every column except the simplified entry shape in the spec."""
    out: dict[str, Any] = {}
    for out_key, csv_col in _ENTRY_COLS:
        raw = row.get(csv_col, "")
        out[out_key] = raw if out_key == "meal" else _as_float(raw)
    return out


def build_meal_cluster(
    user_id: str, today: _date_cls | None = None
) -> dict:
    """Assemble this user's meal cluster and write `meal_cluster_<uid>.json`.

    Returns the dict that was written (useful for callers that want to
    hand it straight to the LLM without re-reading the file). The return
    shape matches the task spec:

        {
          "meal_history": [
            {"meal": "...", "protein_score": .., "carb_score": ..,
             "vegetable_score": .., "fat_score": ..},
            ...
          ]
        }

    Extra diagnostic fields (`user_id`, `window_start`, `window_end`,
    `fallback_used`) are also written to the file so a human reader can
    see *why* a given cluster looks the way it does. The LLM only sees
    `meal_history` — see `_build_user_message` in `app.suggestions` for
    the exact projection.
    """
    # Real wall-clock today per the product decision (cluster is about
    # habits, decoupled from whatever end_date the caller is analyzing).
    anchor = today or _date_cls.today()
    window_end = anchor - timedelta(days=1)          # yesterday, inclusive
    window_start = anchor - timedelta(days=CLUSTER_WINDOW_DAYS)  # ~30 days back
    start_iso = window_start.isoformat()
    end_iso = window_end.isoformat()

    user_rows: list[dict] = []
    in_window: list[dict] = []
    for r in read_all_rows():
        if r.get("user_id") != user_id:
            continue
        user_rows.append(r)
        d = r.get("date", "")
        # String compare is correct because ISO dates sort lexicographically.
        if start_iso <= d <= end_iso:
            in_window.append(r)

    # Fallback: new user without 30 days of history -> use everything we
    # have so the LLM still gets some habit context. If even that list
    # is empty, we still write the file (with meal_history: []) so the
    # caller has a deterministic artifact to inspect.
    fallback_used = False
    if in_window:
        selected = in_window
    else:
        fallback_used = True
        selected = user_rows

    cluster = {
        # Spec-required top-level key.
        "meal_history": [_simplify(r) for r in selected],
        # Diagnostics — handy when looking at the raw file but excluded
        # from the LLM payload by `app.suggestions`.
        "user_id": user_id,
        "window_start": start_iso,
        "window_end": end_iso,
        "fallback_used": fallback_used,
        "row_count": len(selected),
    }

    MEAL_CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    path = meal_cluster_path(user_id)
    # Write via a tmp file + rename so a mid-write crash can never leave
    # behind a half-populated JSON file for the next request to read.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cluster, f, ensure_ascii=False, indent=2)
    tmp.replace(path)

    logger.info(
        "meal_cluster built user_id=%s rows=%d window=%s..%s fallback=%s path=%s",
        user_id,
        len(selected),
        start_iso,
        end_iso,
        fallback_used,
        path,
    )
    return cluster


__all__ = [
    "MEAL_CLUSTER_DIR",
    "CLUSTER_WINDOW_DAYS",
    "build_meal_cluster",
    "meal_cluster_path",
]
