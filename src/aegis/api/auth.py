"""Bearer-token authentication for the REST API.

Every API endpoint except the unauthenticated ``GET /health`` liveness probe is
protected by a bearer token. The expected token is the configured
``AEGIS_API_BEARER_TOKEN`` (see :class:`aegis.config.AegisSettings`); it is
placed on ``app.state.bearer_token`` by :func:`aegis.api.app.create_app` so the
dependency can read it without a module-level global.

The token is compared in constant time (:func:`hmac.compare_digest`) so the
endpoint does not leak token length/contents through timing. A missing or
malformed ``Authorization`` header, the wrong scheme, or a non-matching token all
yield ``401 Unauthorized`` with a ``WWW-Authenticate: Bearer`` challenge.
"""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

__all__ = ["bearer_scheme", "require_bearer_token"]

#: OpenAPI security scheme. ``auto_error=False`` lets this module raise a uniform
#: 401 (with a ``WWW-Authenticate`` challenge) for both a missing header and a
#: bad token, rather than FastAPI's default 403 for a missing credential.
bearer_scheme = HTTPBearer(
    auto_error=False,
    description="Bearer token configured via AEGIS_API_BEARER_TOKEN.",
)


def _tokens_match(provided: str, expected: str) -> bool:
    """Constant-time equality of the provided and expected bearer tokens."""
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def require_bearer_token(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
    ] = None,
) -> None:
    """FastAPI dependency enforcing a valid bearer token on a request.

    Reads the expected token from ``request.app.state.bearer_token``. Raises
    ``401 Unauthorized`` when the ``Authorization`` header is absent, uses a
    non-bearer scheme, or carries a token that does not match. Returns ``None`` on
    success so it can be attached as a router-level dependency.
    """
    expected = getattr(request.app.state, "bearer_token", None)
    if not expected:
        # No token configured = auth disabled (local dev / demo mode).
        return

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not _tokens_match(credentials.credentials, expected)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
