"""Frontend / test-console server.

A separate FastAPI app (port 8001 by default) that serves a single-page web UI
for exercising the main NutriGraph server (port 8000 by default). Every call
from the browser goes through this app's `/api/*` proxy routes, so the browser
only talks to one origin and we never need CORS.

Run the main server first, then:

    uvicorn frontend.server:app --reload --port 8001

Then open http://localhost:8001 in a browser.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

import config


MAIN_URL = os.getenv("MAIN_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = httpx.Timeout(60.0)

INDEX_HTML = Path(__file__).parent / "index.html"


app = FastAPI(
    title="NutriGraph Test Console",
    description="Web UI for exercising the NutriGraph main server.",
    version="0.1.0",
)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = INDEX_HTML.read_text()
    # Expose the target server URL to the UI just for display purposes.
    html = html.replace("__MAIN_URL__", MAIN_URL)
    # Pipe the configured default user through so the page can land on a
    # known seeded account on first paint. Empty string is a valid value
    # (means: "no configured default; use the hard-coded fallback").
    html = html.replace("__DEFAULT_USER_ID__", str(getattr(config, "DEFAULT_USER_ID", "") or ""))
    return HTMLResponse(html)


async def _proxy(method: str, path: str, **kwargs: Any) -> JSONResponse:
    url = f"{MAIN_URL}{path}"
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            response = await client.request(method, url, **kwargs)
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"main server unreachable at {MAIN_URL}: {exc}",
            ) from exc
    try:
        body: Any = response.json()
    except ValueError:
        body = {"raw": response.text}
    return JSONResponse(status_code=response.status_code, content=body)


@app.get("/api/health")
async def api_health() -> JSONResponse:
    return await _proxy("GET", "/health")


# ---------------------------------------------------------------------------
# Meal parser proxies
# ---------------------------------------------------------------------------


@app.post("/api/meals/parse")
async def api_meals_parse(request: Request) -> JSONResponse:
    payload = await request.json()
    return await _proxy("POST", "/meals/parse", json=payload)


@app.get("/api/meals")
async def api_meals() -> JSONResponse:
    return await _proxy("GET", "/meals")


@app.get("/api/meals/users")
async def api_meals_users() -> JSONResponse:
    return await _proxy("GET", "/meals/users")


@app.get("/api/meals/user/{user_id}")
async def api_meals_for_user(user_id: str) -> JSONResponse:
    return await _proxy("GET", f"/meals/user/{user_id}")


async def _proxy_png(upstream_path: str, params: dict[str, str] | None = None) -> Response:
    """Shared image-passthrough for the progress + weekly chart endpoints.

    Success: forward the PNG bytes with `image/png`.
    Error:   bubble the main server's JSON `{"detail": ...}` envelope with
             the original status code so the browser sees a usable message.
    """
    url = f"{MAIN_URL}{upstream_path}"
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            r = await client.get(url, params=params)
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"main server unreachable at {MAIN_URL}: {exc}",
            ) from exc

    if r.status_code != 200:
        try:
            return JSONResponse(status_code=r.status_code, content=r.json())
        except ValueError:
            return JSONResponse(
                status_code=r.status_code,
                content={"detail": r.text or f"HTTP {r.status_code}"},
            )
    return Response(
        content=r.content,
        media_type=r.headers.get("content-type", "image/png"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/meals/user/{user_id}/progress")
async def api_user_progress(user_id: str, date: str) -> Response:
    """Stream the daily-progress PNG through to the browser.

    The eating plan is no longer a query parameter — the API reads it off
    each stored CSV row instead, so the UI just forwards `date` and trusts
    the server to pick the right distribution.
    """
    return await _proxy_png(
        f"/meals/user/{user_id}/progress", params={"date": date}
    )


@app.get("/api/meals/user/{user_id}/weekly")
async def api_user_weekly(user_id: str, end_date: str | None = None) -> Response:
    """Stream the 7-day pattern PNG. `end_date` is optional (server default: today)."""
    params = {"end_date": end_date} if end_date else None
    return await _proxy_png(f"/meals/user/{user_id}/weekly", params=params)


@app.get("/api/meals/user/{user_id}/weekly/scores")
async def api_user_weekly_scores(
    user_id: str, end_date: str | None = None
) -> JSONResponse:
    """JSON per-day nutrient scores for the 7 days ending `end_date`.

    Backs the Insights "Generate suggestion" panel: same mean-per-meal
    calculation the daily chart uses, but returned as structured data so
    the browser can render a compact table without re-requesting a PNG.
    """
    params = {"end_date": end_date} if end_date else None
    return await _proxy(
        "GET", f"/meals/user/{user_id}/weekly/scores", params=params
    )


@app.post("/api/meals/user/{user_id}/suggestions")
async def api_user_suggestions(
    user_id: str, end_date: str | None = None
) -> JSONResponse:
    """Forward the AI-suggestion request to the main server.

    Called by the Insights panel alongside the scores table so both land
    in the UI at roughly the same time. The main server does the LLM
    call and the `data/insights.csv` append; this route is pure
    passthrough so the browser still only talks to one origin.
    """
    params = {"end_date": end_date} if end_date else None
    return await _proxy(
        "POST", f"/meals/user/{user_id}/suggestions", params=params
    )


@app.put("/api/meals/row/{index}")
async def api_meals_edit_row(index: int, request: Request) -> JSONResponse:
    payload = await request.json()
    return await _proxy("PUT", f"/meals/row/{index}", json=payload)


@app.delete("/api/meals/row/{index}")
async def api_meals_delete_row(index: int) -> JSONResponse:
    return await _proxy("DELETE", f"/meals/row/{index}")


@app.get("/api/meals/csv")
async def api_meals_csv() -> Any:
    """Stream the raw CSV through for the browser's download button."""
    url = f"{MAIN_URL}/meals/csv"
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            r = await client.get(url)
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"main server unreachable at {MAIN_URL}: {exc}",
            ) from exc
    if r.status_code != 200:
        return JSONResponse(status_code=r.status_code, content={"detail": r.text})
    return Response(
        content=r.content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="meals.csv"'},
    )
