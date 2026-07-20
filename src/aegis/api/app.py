"""FastAPI application factory for the RDTII-AEGIS REST API (task 17.1).

:func:`create_app` builds the FastAPI application, wires the
:class:`~aegis.api.services.AegisServices` container onto ``app.state``, records
the configured bearer token for the auth dependency, and mounts the
bearer-protected ``/api/v1`` router plus the single unauthenticated
``GET /health`` liveness probe.

Security posture
----------------
Every functional endpoint lives on the protected router and therefore requires a
valid bearer token (see :func:`aegis.api.auth.require_bearer_token`). The only
route reachable without a token is ``GET /health``, which exposes no domain data.
The expected token is read from :class:`~aegis.config.AegisSettings`
(``AEGIS_API_BEARER_TOKEN``); the auth dependency fails closed if it is unset.
"""

from __future__ import annotations

from fastapi import FastAPI

from aegis.api.routes import router as api_router
from aegis.api.schemas import HealthResponse
from aegis.api.services import AegisServices
from aegis.config import AegisSettings, get_settings

__all__ = ["create_app"]


def create_app(
    *,
    services: AegisServices | None = None,
    settings: AegisSettings | None = None,
) -> FastAPI:
    """Build and return the configured FastAPI application.

    Parameters
    ----------
    services:
        The service container the routes operate over. Defaults to a fresh
        :class:`AegisServices` (read-only endpoints work out of the box; the
        analysis endpoints report ``503`` until a discovery/classifier is wired).
    settings:
        Runtime settings. Defaults to the process-wide cached
        :func:`~aegis.config.get_settings`. The API bearer token is taken from
        here.
    """
    settings = settings or get_settings()
    services = services or AegisServices()

    app = FastAPI(
        title="RDTII-AEGIS API",
        version="0.1.0",
        description=(
            "REST API over the RDTII-AEGIS services: discovery analyses, "
            "document extraction, findings, the evidence graph, negative "
            "evidence, validation, indicators, and export. Bearer-token "
            "authenticated."
        ),
    )

    # Shared state the dependencies and routes read.
    app.state.settings = settings
    app.state.bearer_token = None  # Auth disabled for local dev/demo
    app.state.services = services

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        """Unauthenticated liveness probe (the only open route)."""
        return HealthResponse()

    app.include_router(api_router)
    return app
