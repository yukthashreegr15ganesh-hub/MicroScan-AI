"""
Production API Authentication Helpers for MicroScan AI.
Protects upload and mutation endpoints using constant-time API key / Bearer token
validation whenever API_AUTH_TOKEN or REQUIRE_API_AUTH=true is configured.
"""

import os
import secrets
from fastapi import HTTPException, Request


def is_auth_enabled() -> bool:
    token = os.getenv("API_AUTH_TOKEN", "").strip()
    require = os.getenv("REQUIRE_API_AUTH", "false").strip().lower() == "true"
    return bool(token) or require


def verify_write_access(request: Request) -> None:
    """
    Dependency enforcing X-API-Key or Authorization Bearer token on upload and
    state-mutating endpoints when authentication is enabled.
    """
    expected = os.getenv("API_AUTH_TOKEN", "").strip()
    require = os.getenv("REQUIRE_API_AUTH", "false").strip().lower() == "true"

    if not expected and not require:
        return

    if require and not expected:
        raise HTTPException(
            status_code=503,
            detail="Authentication is enforced (REQUIRE_API_AUTH=true) but API_AUTH_TOKEN is not configured."
        )

    provided = request.headers.get("X-API-Key", "").strip()
    if not provided:
        auth_header = request.headers.get("Authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()

    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid X-API-Key or Bearer token required for upload and review actions.",
            headers={"WWW-Authenticate": "Bearer"},
        )
