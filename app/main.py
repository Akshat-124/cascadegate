"""CascadeGate API entrypoint.

Issue #1 scope: a runnable service spine with health reporting.
The OpenAI-compatible chat endpoint lands in issue #2; routing,
verification, and cascade orchestration follow in later issues.
"""

from __future__ import annotations

from fastapi import FastAPI

from app import __version__
from app.config import Settings

settings = Settings.from_env()

app = FastAPI(
    title="CascadeGate",
    description=(
        "SLO-aware LLM routing gateway: cheap-first cascade, deterministic "
        "verification, and eval-proven cost/quality trade-offs."
    ),
    version=__version__,
)


@app.get("/healthz", tags=["ops"])
def healthz() -> dict[str, str]:
    """Liveness probe used by Docker, Compose, and Kubernetes."""
    return {"status": "ok", "service": settings.app_name, "version": __version__}


@app.get("/", tags=["ops"])
def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": __version__,
        "environment": settings.environment,
        "docs": "/docs",
        "health": "/healthz",
    }
