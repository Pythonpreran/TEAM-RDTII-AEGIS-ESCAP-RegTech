# syntax=docker/dockerfile:1
#
# RDTII-AEGIS application image (aegis-app and aegis-init share this image).
#
# - aegis-app: serves the FastAPI + LangGraph backend on :8000 (uvicorn).
# - aegis-init: reuses the same image but overrides the entrypoint to run the
#   one-shot bootstrap script (ollama pull, Neo4j constraints, Postgres
#   migrations). See deploy/init/entrypoint.sh and docker-compose.yml.
#
# The build installs only the project's runtime dependencies (declared in
# pyproject.toml). Heavy ML/runtime extras (Playwright browsers, spaCy models,
# OCR weights) are pulled lazily by the relevant components and are not required
# for one-command bring-up of the service topology.

FROM python:3.11-slim AS base

# Keep Python lean and predictable inside the container.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runtime OS deps:
# - curl: health checks and the init container's wait-for / ollama pull calls
# - postgresql-client: psql, used by the init container to apply migrations
# - netcat-openbsd: lightweight TCP wait-for in the init bootstrap script
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        postgresql-client \
        netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first for better layer caching: copy only the metadata
# needed to resolve dependencies, then the source.
COPY pyproject.toml README.md ./
COPY src ./src

# Install the project (runtime deps from pyproject.toml). A minimal README is
# required because pyproject declares `readme = "README.md"`.
RUN pip install --upgrade pip \
    && pip install .

# Bootstrap assets for the init container.
COPY deploy ./deploy
RUN chmod +x deploy/init/entrypoint.sh

# Non-root runtime user.
RUN useradd --create-home --uid 10001 aegis \
    && chown -R aegis:aegis /app
USER aegis

EXPOSE 8000

# Default command: run the API. The init container overrides this in compose.
CMD ["uvicorn", "aegis.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
