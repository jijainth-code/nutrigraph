"""CSV storage for parsed meal rows.

Rules from the spec:
- UTF-8, comma-separated.
- Columns (in order): user_id, date, time, raw_input, foods_detected,
  protein_score, carb_score, vegetable_score, fat_score, dominant_category,
  assumptions.
- `foods_detected` is joined with `|` — no nested JSON in the CSV.
- Each meal = one row; all rows from a single parse share the caller's user_id.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Iterable

from nutrigraph_agent.utils.tools import MealParseRow


CSV_COLUMNS: list[str] = [
    "user_id",
    "date",
    "time",
    "raw_input",
    "foods_detected",
    "protein_score",
    "carb_score",
    "vegetable_score",
    "fat_score",
    "dominant_category",
    "assumptions",
    # `meals_per_day` is the eating-plan tag captured at write time. Added
    # after the original schema, so `ensure_schema_current()` runs a one-shot
    # migration on old CSVs to backfill it with config.default_meals_per_day.
    "meals_per_day",
]

DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "meals.csv"


def get_csv_path() -> Path:
    return Path(os.getenv("MEALS_CSV_PATH", str(DEFAULT_CSV_PATH)))


def ensure_schema_current(csv_path: Path | None = None) -> bool:
    """One-shot in-place migration: add any CSV_COLUMNS missing from the header.

    Returns True when the file was rewritten. No-op (False) if the header
    already contains every column, the file is empty, or the file doesn't
    exist yet.

    Currently this only needs to handle the `meals_per_day` addition — old
    rows get backfilled with `config.default_meals_per_day` so the daily
    chart can still infer a plan. New columns added in the future can be
    handled here the same way (append to CSV_COLUMNS, pick a sensible
    default in the `defaults` dict below).
    """
    # Local import to avoid a cycle: config.py is pure data, but keeping the
    # import inside the function makes `app.meal_store` safely importable
    # even from contexts where config hasn't loaded yet.
    from config import default_meals_per_day

    path = csv_path or get_csv_path()
    if not path.exists() or path.stat().st_size == 0:
        return False

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return False
        existing_rows = list(reader)

    missing = [c for c in CSV_COLUMNS if c not in header]
    if not missing:
        return False

    defaults: dict[str, str] = {
        "meals_per_day": str(default_meals_per_day),
    }
    # Map old-header positions by name so we can preserve existing values
    # regardless of column order (in practice we only append, but this keeps
    # the migration robust if someone hand-reorders the CSV).
    index_by_name = {name: i for i, name in enumerate(header)}

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for row in existing_rows:
            new_row: list[str] = []
            for col in CSV_COLUMNS:
                if col in index_by_name:
                    new_row.append(row[index_by_name[col]] if index_by_name[col] < len(row) else "")
                else:
                    new_row.append(defaults.get(col, ""))
            writer.writerow(new_row)
    tmp.replace(path)
    return True


def _row_to_values(row: MealParseRow) -> list[str | int]:
    return [
        row.user_id,
        row.date,
        row.time,
        row.raw_input,
        "|".join(row.foods_detected),
        row.protein_score,
        row.carb_score,
        row.vegetable_score,
        row.fat_score,
        row.dominant_category,
        row.assumptions,
        row.meals_per_day,
    ]


def append_rows(rows: Iterable[MealParseRow], csv_path: Path | None = None) -> int:
    """Append `rows` to the CSV, creating header+file if missing. Returns count."""
    path = csv_path or get_csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    count = 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_COLUMNS)
        for row in rows:
            writer.writerow(_row_to_values(row))
            count += 1
    return count


def read_all_rows(csv_path: Path | None = None) -> list[dict[str, str]]:
    """Return every row as a dict (values still strings)."""
    path = csv_path or get_csv_path()
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_all_rows(
    rows: list[dict[str, str]], csv_path: Path | None = None
) -> None:
    """Atomically rewrite the CSV with `rows` (dicts keyed by CSV_COLUMNS).

    Uses a temp-file + rename so a crash mid-write can't leave a half-written
    CSV. Any dict keys not in `CSV_COLUMNS` are silently dropped (e.g. the
    `row_index` we attach in the API layer is not a real CSV column).
    """
    path = csv_path or get_csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for r in rows:
            writer.writerow([str(r.get(col, "")) for col in CSV_COLUMNS])
    tmp.replace(path)


def update_row_at_index(
    index: int,
    new_row: MealParseRow,
    csv_path: Path | None = None,
) -> dict[str, str]:
    """Replace the row at `index` with `new_row` and rewrite the CSV.

    Raises `IndexError` if the index is out of range. Returns the new row in
    its CSV-dict form (strings, foods_detected joined with `|`) so callers
    can hand it straight back to the client.
    """
    rows = read_all_rows(csv_path)
    if index < 0 or index >= len(rows):
        raise IndexError(
            f"row index {index} out of range (have {len(rows)} rows)"
        )
    values = _row_to_values(new_row)
    new_dict = {col: str(v) for col, v in zip(CSV_COLUMNS, values)}
    rows[index] = new_dict
    write_all_rows(rows, csv_path)
    return new_dict


def delete_row_at_index(
    index: int,
    csv_path: Path | None = None,
) -> dict[str, str]:
    """Remove the row at `index` and rewrite the CSV.

    Returns the removed row as a dict so callers can log / echo what was
    deleted. Raises `IndexError` if the index is out of range.

    NOTE: CSV rows are positional — deleting row N shifts every subsequent
    row's `row_index` down by one. Callers that cache `row_index` values
    must re-fetch after a delete rather than reusing stale indices.
    """
    rows = read_all_rows(csv_path)
    if index < 0 or index >= len(rows):
        raise IndexError(
            f"row index {index} out of range (have {len(rows)} rows)"
        )
    removed = rows.pop(index)
    write_all_rows(rows, csv_path)
    return removed


def list_users(csv_path: Path | None = None) -> list[dict[str, object]]:
    """Aggregate rows by user_id for the UI's dropdown.

    Returns a list of `{user_id, row_count, last_date, first_date}` sorted by
    most-recent `last_date` first.
    """
    rows = read_all_rows(csv_path)
    buckets: dict[str, dict[str, object]] = {}
    for r in rows:
        uid = r.get("user_id") or ""
        if not uid:
            continue
        bucket = buckets.setdefault(
            uid,
            {
                "user_id": uid,
                "row_count": 0,
                "first_date": r.get("date", ""),
                "last_date": r.get("date", ""),
            },
        )
        bucket["row_count"] = int(bucket["row_count"]) + 1  # type: ignore[arg-type]
        date = r.get("date", "")
        if date and (not bucket["first_date"] or date < bucket["first_date"]):  # type: ignore[operator]
            bucket["first_date"] = date
        if date and (not bucket["last_date"] or date > bucket["last_date"]):  # type: ignore[operator]
            bucket["last_date"] = date

    return sorted(
        buckets.values(),
        key=lambda b: (b.get("last_date") or "", b.get("user_id") or ""),
        reverse=True,
    )
