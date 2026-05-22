#!/usr/bin/env python3
"""Seed past-day synthetic meals for the canonical test user.

The canonical `TEST_USER_ID` is the ONLY user we create/edit data under from
scripts and ad-hoc testing (the `/meals/parse` endpoint still supports auto-
generating fresh users for real callers — we just don't exercise that path
in tooling so the CSV doesn't balloon with one-off UUIDs).

By default the script is idempotent: any date that already has at least one
row for this user is skipped, so re-running after partial failures is safe.
Pass `--force` to append again regardless.

Usage:
    python scripts/seed_meals.py
    python scripts/seed_meals.py --base-url http://127.0.0.1:8000
    python scripts/seed_meals.py --force
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta

import httpx


# The single user_id all tooling/tests should target. Match the value in
# scripts/test_app.py.
TEST_USER_ID = "a08e2e59-43b3-418f-8d83-f894f824175b"


# 10 past days of synthetic meals. Index 0 = yesterday, index 9 = 10 days ago.
# Variety is picked so the LLM ends up assigning different
# dominant_category values across rows (protein / carbs / vegetables / fats).
DAILY_MEALS: list[tuple[str, str, str]] = [
    # 1 day ago
    (
        "oatmeal with berries and almond butter",
        "grilled chicken caesar salad",
        "grilled steak with mashed potatoes and green beans",
    ),
    # 2 days ago
    (
        "scrambled eggs with whole wheat toast and avocado",
        "turkey and avocado wrap with a handful of chips",
        "salmon teriyaki over white rice with steamed broccoli",
    ),
    # 3 days ago
    (
        "greek yogurt parfait with granola and banana",
        "beef burrito bowl with brown rice and black beans",
        "shrimp pasta with alfredo sauce",
    ),
    # 4 days ago
    (
        "protein smoothie with spinach, banana, peanut butter, and whey powder",
        "tuna sandwich on whole wheat with pickles",
        "vegetable curry with basmati rice and naan",
    ),
    # 5 days ago
    (
        "egg white omelet with mushrooms and spinach",
        "quinoa buddha bowl with chickpeas, avocado, and tahini",
        "cheeseburger with fries",
    ),
    # 6 days ago
    (
        "whole grain pancakes with maple syrup and a side of bacon",
        "chicken stir-fry with broccoli and brown rice",
        "sushi platter with miso soup",
    ),
    # 7 days ago
    (
        "breakfast burrito with eggs, black beans, and salsa",
        "BLT sandwich with a side of fries",
        "lentil soup with crusty bread",
    ),
    # 8 days ago
    (
        "bowl of cereal with whole milk and a sliced banana",
        "pork bahn mi sandwich with pickled carrots",
        "pork chops with applesauce and mashed potatoes",
    ),
    # 9 days ago
    (
        "two egg sandwiches with cheese on english muffins",
        "vegetable pasta primavera with parmesan",
        "chicken fajitas with flour tortillas and guacamole",
    ),
    # 10 days ago
    (
        "steel-cut oats with walnuts, honey, and blueberries",
        "thai peanut chicken salad with rice noodles",
        "baked cod with couscous and roasted vegetables",
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--force",
        action="store_true",
        help="append rows even for dates that already exist for this user",
    )
    args = parser.parse_args()

    today = date.today()
    # Index 0 -> yesterday, index 9 -> 10 days ago. Keeps chronological order
    # in the log output reading top-to-bottom as "most recent first".
    dates = [(today - timedelta(days=i + 1)).isoformat() for i in range(len(DAILY_MEALS))]

    with httpx.Client(base_url=args.base_url, timeout=120.0) as client:
        try:
            client.get("/health").raise_for_status()
        except Exception as e:
            print(f"ERR  cannot reach {args.base_url}: {e}", file=sys.stderr)
            print(
                f"hint: start the server first with "
                f"`uvicorn app.main:app --reload --port 8000`",
                file=sys.stderr,
            )
            return 2

        # Pre-fetch dates that already have rows for this user so we can skip
        # them (unless --force). Safe to ignore a 4xx — empty set just means
        # "nothing to skip".
        existing_dates: set[str] = set()
        if not args.force:
            r = client.get(f"/meals/user/{TEST_USER_ID}")
            if r.status_code == 200:
                existing_dates = {row["date"] for row in r.json().get("rows", [])}

        print(f"seeding {len(dates)} day(s) for user_id={TEST_USER_ID}")
        if existing_dates:
            print(f"  already has data for: {sorted(existing_dates)}")

        added = skipped = failed = 0
        start = time.time()

        for d, (morning, afternoon, night) in zip(dates, DAILY_MEALS):
            if d in existing_dates and not args.force:
                print(f"  skip {d} (already has rows)")
                skipped += 1
                continue

            payload = {
                "date": d,
                "user_id": TEST_USER_ID,
                # Seeded data represents a user on a full 3-meal plan. The
                # server stamps this on every row so the daily chart can
                # pick the right pacing distribution without any extra
                # hints from the client.
                "meals_per_day": 3,
                "meals": [
                    {"time": "morning", "food": morning},
                    {"time": "afternoon", "food": afternoon},
                    {"time": "night", "food": night},
                ],
            }
            t0 = time.time()
            r = client.post("/meals/parse", json=payload)
            dt = time.time() - t0

            if r.status_code != 200:
                print(f"  FAIL {d} HTTP {r.status_code}: {r.text[:160]}")
                failed += 1
                continue

            rows = r.json()["rows"]
            dominants = ", ".join(row["dominant_category"] for row in rows)
            print(f"  ok   {d} {len(rows)} row(s) dominants=[{dominants}] ({dt:.1f}s)")
            added += 1

        elapsed = time.time() - start
        print(
            f"done: +{added} day(s) added, {skipped} skipped, {failed} failed "
            f"in {elapsed:.1f}s"
        )
        return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
