# NutriGraph

A minimal **FastAPI + LangGraph** food-parsing and scoring agent.

Given meals in free-form text, the agent expands composite foods into typical
components and assigns relative 1–10 scores for protein / carbs / vegetables /
fats. Results are persisted per-user to a CSV so the same user can keep adding
meals day over day, and any row can be re-edited and re-scored in place.

## Project layout

Follows the canonical LangGraph template — all graph code lives in a dedicated
`nutrigraph_agent/` package, and `app/` is a thin FastAPI layer on top.

```
nutrigraph/
├── nutrigraph_agent/         # all graph code
│   ├── __init__.py
│   ├── agent.py              # get_food_agent graph builder
│   └── utils/
│       ├── __init__.py
│       ├── state.py          # state TypedDicts
│       ├── nodes.py          # node functions
│       └── tools.py          # LLM builder, prompt, Pydantic schemas
├── app/                      # FastAPI layer
│   ├── main.py               # HTTP endpoints
│   ├── meal_store.py         # CSV persistence
│   └── schemas.py            # API-only request/response models
├── frontend/                 # optional dev UI (see below)
├── scripts/test_app.py       # one-shot end-to-end test script
├── langgraph.json            # registers the graph for LangGraph CLI / Studio
├── .env                      # OPENAI_API_KEY=...
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Make sure your `.env` contains:

```
OPENAI_API_KEY="sk-..."
# optional, defaults to gpt-4o-mini
OPENAI_MODEL="gpt-4o-mini"
# optional, defaults to ./data/meals.csv at the project root
MEALS_CSV_PATH="./data/meals.csv"

# optional — set these four to stream every graph run to LangSmith
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=nutrigraph
```

## Run

```bash
uvicorn app.main:app --reload --port 8000
```

Open the interactive docs at <http://localhost:8000/docs>.

### Run in Docker (optional)

A multi-stage `Dockerfile` + `docker-compose.yml` ship the whole app as a
single image used by two services:

- `backend`  — FastAPI + LangGraph on port **8000**
- `frontend` — web UI proxy on port **8001**

Both containers share `./data/` on the host via a bind mount, so
`meals.csv`, `insights.csv`, and any `meal_cluster_*.json` files survive
`docker compose down` and can be edited directly from the host.

```bash
# First run (builds the image once, then starts both services).
docker compose up -d --build

# Then open the same URLs as the native setup:
#   http://localhost:8000/docs   (backend API)
#   http://localhost:8001        (frontend UI)

# Subsequent runs — no rebuild needed.
docker compose up -d

# Tail logs for one service.
docker compose logs -f backend

# Stop everything.
docker compose down
```

Secrets are passed via `env_file: .env` at compose time — `OPENAI_API_KEY`
is the only required variable, `LANGSMITH_*` are optional. Nothing from
`.env` is baked into the image.

**Image size optimizations:** `python:3.12-slim` base, multi-stage build
that drops pip / setuptools / wheel from the runtime layer, `pip
--no-cache-dir`, `.dockerignore` that excludes `.venv`, `data/`,
`scripts/`, `.git`, `.env`, and bytecode caches from the build context,
and a non-root runtime user (UID 1000) so bind-mounted `./data` is
writable without chowns.

#### Rebuilding after code changes

The image copies your source at build time — only `./data/` is a live
bind mount — so any edit outside `data/` needs a rebuild before the
container picks it up.

The one command you'll use 99% of the time:

```bash
docker compose up -d --build
```

That rebuilds `nutrigraph:latest`, recreates both containers from the
new image, and restarts them in the background. Because `frontend` is
declared as `image: nutrigraph:latest` (no separate `build:` block) it
automatically picks up whatever the `backend` service just built.

Other useful variations:

```bash
# Build only, don't touch running containers.
docker compose build

# Force a clean rebuild ignoring Docker's layer cache.
# Use this if you changed requirements.txt and behavior looks stale.
docker compose build --no-cache

# Rebuild + follow logs in the foreground instead of detaching.
docker compose up --build
```

The Dockerfile is ordered so the slow step (`pip install`) only re-runs
when `requirements.txt` changes. Day-to-day edits only re-run the fast
`COPY` layers at the bottom:

| You edited | What rebuilds | Typical time |
|---|---|---|
| Any `.py` under `app/`, `frontend/`, `nutrigraph_agent/`, `nutrisuggestion_agent/`, or `config.py`, `langgraph.json` | Only the last few `COPY` layers | ~5–10 s |
| `requirements.txt` | Builder stage re-runs `pip install`, then everything above | ~30–60 s |
| `Dockerfile` itself | Depends on which line changed; anything below it invalidates | Varies |

Things you do **not** need to rebuild for:

- **Edits under `./data/`** — the directory is bind-mounted from the
  host, so changes are live in both containers immediately, no restart
  needed.
- **Changes to `.env`** — `.env` is loaded at compose time via
  `env_file:`, not baked into the image. After editing `.env`, run
  `docker compose up -d` (no `--build`) to recreate the containers with
  the new values.

Sanity-check that the new code actually shipped:

```bash
docker compose ps                    # both services should say "(healthy)"
docker compose logs -f backend       # watch startup logs in real time
```

If something looks stuck on an old version (e.g. you edited the system
prompt but behavior didn't change), nuke the containers and rebuild:

```bash
docker compose down
docker compose up -d --build
```

#### Tip: iterating heavily on backend code

Rebuilding every time gets tedious during tight prompt-tuning or
endpoint-refactor loops. Two options:

1. **Keep iterating natively** with `uvicorn app.main:app --reload
   --port 8000` (and the same for the frontend on 8001), and only
   `docker compose up -d --build` when you want to confirm the
   containerized version matches.

2. **Add a dev-only bind mount** for hot-reload without rebuilds. Drop
   a `docker-compose.override.yml` next to the main compose file:

   ```yaml
   services:
     backend:
       volumes:
         - ./app:/app/app
         - ./nutrigraph_agent:/app/nutrigraph_agent
         - ./nutrisuggestion_agent:/app/nutrisuggestion_agent
         - ./config.py:/app/config.py
       command:
         ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
     frontend:
       volumes:
         - ./frontend:/app/frontend
       command:
         ["uvicorn", "frontend.server:app", "--host", "0.0.0.0", "--port", "8001", "--reload"]
   ```

   Compose auto-merges `docker-compose.override.yml` on top of
   `docker-compose.yml`, so `docker compose up -d` with this file
   present gives you hot-reload from inside the container and you no
   longer need to rebuild when editing code. For a clean "production"
   run, delete the override file (or run
   `docker compose -f docker-compose.yml up -d` to ignore it).

### End-to-end test script

With `uvicorn app.main:app` already running, one script hits every endpoint
(health, LangSmith status, meal parsing happy paths + validation errors, users
dropdown, per-user rows, edit-in-place with re-scoring, CSV download) and
prints a coloured pass/fail summary:

```bash
python scripts/test_app.py            # defaults to http://127.0.0.1:8000
```

Exit codes: `0` all passed, `1` some failed, `2` server unreachable. Test
meals are left behind in `data/meals.csv` under a clearly-labelled `user_id`
so you can grep them out later if you want.

### Frontend / test console (optional)

A separate lightweight FastAPI app under `frontend/` serves a web UI that
talks to the main server. It's purely a dev tool — run it in a second terminal:

```bash
uvicorn frontend.server:app --reload --port 8001
```

Then open <http://localhost:8001>. You get a meal-parser form (date, user
dropdown, multiple meal rows), a results table with inline **Edit** buttons
that re-score existing rows in place, a CSV download button, and a raw
request/response log. Point it at a different backend with
`MAIN_SERVER_URL=http://host:port`.

## Talk to the agent

Parse a day's meals:

```bash
curl -X POST http://localhost:8000/meals/parse \
  -H 'Content-Type: application/json' \
  -d '{
    "date": "2026-04-20",
    "meals": [
      {"time": "morning", "food": "egg sandwich and orange juice"},
      {"time": "afternoon", "food": "grilled chicken salad"}
    ]
  }'
```

Response carries the freshly minted `user_id` + one scored row per meal + the
CSV path the rows were appended to. Reuse that `user_id` on the next request
to accumulate meals under the same user.

Edit a previously-parsed row's `raw_input` and the agent re-scores it:

```bash
curl -X PUT http://localhost:8000/meals/row/11 \
  -H 'Content-Type: application/json' \
  -d '{"raw_input": "plain boiled chicken breast"}'
```

`user_id`, `date`, and `time` are locked to whatever's at that row index —
only `raw_input` can be changed.

## How it works

- `nutrigraph_agent/agent.py` builds a single-node `StateGraph`: the `parse`
  node forces the LLM into a strict JSON schema (`MealParseBatchLLM`) via
  `ChatOpenAI.with_structured_output`, then every row is re-validated with
  Pydantic (score ranges 1–10, `dominant_category` must match the highest
  score, `time` must be one of `morning | afternoon | night`, etc.).
- `nutrigraph_agent/utils/{state,nodes,tools}.py` hold the pieces the graph
  wires together (state TypedDicts, node function, and LLM builder + prompt +
  schemas, respectively).
- `app/main.py` exposes the HTTP endpoints: `POST /meals/parse`, `PUT
  /meals/row/{index}` (edit + re-score), `GET /meals`, `GET /meals/users`,
  `GET /meals/user/{id}`, `GET /meals/csv`, plus `/health` and
  `/debug/langsmith`.
- `app/meal_store.py` handles CSV persistence with an atomic rewrite on
  edits (tmp-file + rename) so a crash mid-write can't leave a half-written
  CSV.

### Running the graph through LangGraph CLI / Studio (optional)

`langgraph.json` at the project root registers the graph:

```bash
pip install "langgraph-cli[inmem]"
langgraph dev
```

Opens a local Studio UI where you can invoke `food` directly without going
through FastAPI.

## Tracing with LangSmith

Set the four `LANGSMITH_*` env vars above and every graph run is streamed to
LangSmith automatically (no extra code — the LangChain/LangGraph libraries
instrument themselves when they detect those variables).

Each call is tagged so you can filter in the UI:

- `run_name`: `nutrigraph_parse_meals` or `nutrigraph_edit_meal_row`
- `tags`: `["nutrigraph", "meals", "parse"]` / `[..., "edit"]`
- `metadata.user_id` / `metadata.row_index`: trace back to the originating row
- `metadata.model`: the OpenAI model in use

Quick sanity check from the command line:

```bash
curl -s http://localhost:8000/debug/langsmith | jq
```

A response of `{"enabled": true, ...}` means traces are shipping to your
`LANGSMITH_PROJECT`. Browse them at <https://smith.langchain.com>.
