"""User-facing nutrition configuration.

Edit this file to tune what the progress charts consider a "full day" of each
nutrient, how intake is expected to pace across the day, and which pacing
applies by default.
"""

# ---------------------------------------------------------------------------
# Daily targets (score units, 1–10 scale).
#
# These represent the full-day goal for one user. Per the current algorithm
# (see app/progress.py), a day's ACTUAL score is the mean of per-meal scores
# for that nutrient — so targets live on the same 1–10 scale as actuals.
# ---------------------------------------------------------------------------

protein_target = 7
carb_target = 6.5
vegetable_target = 8
fat_target = 5


# ---------------------------------------------------------------------------
# Expected-intake pacing, by meal plan.
#
# Values are the cumulative fraction of the daily target expected to be
# reached by the *end* of each time slot. A 3-meal plan covers all three
# slots; a 2-meal plan skips morning, so "afternoon" is the earliest defined
# stage and carries the first 50%.
#
# If a user on a 2-meal plan logs a morning meal, progress.py falls back to
# the plan's earliest defined fraction (0.5) rather than crashing.
# ---------------------------------------------------------------------------

time_distributions: dict[int, dict[str, float]] = {
    3: {
        "morning": 0.3,
        "afternoon": 0.7,
        "night": 1.0,
    },
    2: {
        "afternoon": 0.5,
        "night": 1.0,
    },
}

# Default meal plan used when the API caller doesn't pass `meals_per_day`.
default_meals_per_day = 3

# Legacy alias — some older code imported `time_distribution` directly. New
# code should pull from `time_distributions[meals_per_day]` instead.
time_distribution = time_distributions[default_meals_per_day]


# ---------------------------------------------------------------------------
# AI suggestion rate limiting.
#
# Controls how the `/meals/user/{id}/suggestions` endpoint (and the
# "Generate suggestion" button in the test UI) behave when a previous
# insight for the same user already exists in `data/insights.csv`.
#
#   AGENT_DEVMODE = False  (default, production behaviour)
#     Generation is rate-limited to once per 7 days per user. If the
#     user already has an insight row whose `generated_at` timestamp is
#     within the last 7 days, that cached row is returned together with
#     a countdown message ("wait N days until the next generation")
#     instead of spending another LLM call.
#
#   AGENT_DEVMODE = True   (developer override)
#     The 7-day cooldown is bypassed. Every click generates a fresh
#     suggestion. Useful when iterating on the prompt / agent graph.
# ---------------------------------------------------------------------------

AGENT_DEVMODE = False 


# ---------------------------------------------------------------------------
# Default user auto-selected on page load in the test console.
#
# When the test-server renders `index.html`, this UUID is templated into the
# page so the dashboard + Quick add tab land on a known seeded account
# instead of the "+ new user" empty state.
#
# Fallback chain (in order):
#   1. DEFAULT_USER_ID  — if it's a valid UUID and present in meals.csv.
#   2. A hard-coded canonical UUID already baked into the UI
#      (a08e2e59-43b3-418f-8d83-f894f824175b) — used if #1 is missing,
#      malformed, or not in the meals data.
#   3. "+ new user" — if neither candidate exists on the server.
#
# Leave this as an empty string to always go straight to the hard-coded
# fallback. Any non-empty value must be a valid UUID.
# ---------------------------------------------------------------------------

DEFAULT_USER_ID = "087ed1e3-1bc7-4853-9e6f-c9e54b650db6"
