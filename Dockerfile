# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# NutriGraph container image.
#
# One image, two usages:
#   - Backend:  uvicorn app.main:app --host 0.0.0.0 --port 8000
#   - Frontend: uvicorn frontend.server:app --host 0.0.0.0 --port 8001
#
# The runtime server is chosen via docker-compose command overrides so we
# don't build and ship two near-identical images. The default CMD starts
# the backend so `docker run nutrigraph` on its own gives a working API.
#
# Size is kept down by:
#   - python:3.12-slim as the base (~45 MB)
#   - A builder stage that installs deps into a throwaway prefix and then
#     copies only the built site-packages into the runtime stage, so pip,
#     setuptools, wheel and the pip download cache never reach the final
#     image.
#   - --no-cache-dir on pip.
#   - .dockerignore filters out .venv, data, scripts, git, caches, .env
#     from the build context.
# ---------------------------------------------------------------------------

ARG PYTHON_VERSION=3.12-slim

# ---- builder stage --------------------------------------------------------
FROM python:${PYTHON_VERSION} AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# Install deps into an isolated prefix so we can cherry-pick just the
# installed packages into the runtime image without dragging pip,
# setuptools, or wheel along.
COPY requirements.txt ./
RUN pip install --prefix=/install --no-compile -r requirements.txt


# ---- runtime stage --------------------------------------------------------
FROM python:${PYTHON_VERSION} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Non-root runtime user. UID/GID 1000 is the common host default on macOS
# and most Linux distros, which keeps bind-mounted ./data writable without
# extra setup. Override with --build-arg APP_UID=... if your host differs.
ARG APP_UID=1000
ARG APP_GID=1000
RUN groupadd --system --gid ${APP_GID} app \
 && useradd --system --uid ${APP_UID} --gid ${APP_GID} \
            --home-dir /app --shell /usr/sbin/nologin app

# Copy the pre-built site-packages + any console scripts from the builder.
COPY --from=builder /install /usr/local

WORKDIR /app

# Only ship the files the two servers actually import at runtime.
# Anything else (scripts/, data/, .venv, .env, README, etc.) is excluded
# via .dockerignore.
COPY --chown=app:app app            ./app
COPY --chown=app:app frontend       ./frontend
COPY --chown=app:app nutrigraph_agent      ./nutrigraph_agent
COPY --chown=app:app nutrisuggestion_agent ./nutrisuggestion_agent
COPY --chown=app:app config.py      ./config.py
COPY --chown=app:app langgraph.json ./langgraph.json

# The `data/` directory is where both CSVs and per-user cluster JSON files
# land. We pre-create it inside the image so the non-root user owns the
# mount point even when the host directory is bind-mounted over it on
# first run (macOS Docker Desktop handles UID mapping transparently).
RUN mkdir -p /app/data && chown -R app:app /app/data

USER app

EXPOSE 8000 8001

# Backend is the default entrypoint. docker-compose overrides `command`
# to run the frontend for the second service using the same image.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
