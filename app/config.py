"""Runtime settings, read from environment variables only.

Secrets never live in code or config files committed to the repo.
See `.env.example` for the supported variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "cascadegate"
    environment: str = "development"
    redis_url: str = "redis://localhost:6379/0"
    policy_path: str | None = None
    provider_mode: str = "mock"
    cache_backend: str = "memory"
    router_mode: str = "rules"
    learned_router_path: str | None = None

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            app_name=os.environ.get("APP_NAME", cls.app_name),
            environment=os.environ.get("APP_ENV", cls.environment),
            redis_url=os.environ.get("REDIS_URL", cls.redis_url),
            policy_path=os.environ.get("POLICY_PATH") or None,
            provider_mode=os.environ.get("PROVIDER_MODE", cls.provider_mode).lower(),
            cache_backend=os.environ.get("CACHE_BACKEND", cls.cache_backend).lower(),
            router_mode=os.environ.get("ROUTER_MODE", cls.router_mode).lower(),
            learned_router_path=os.environ.get("LEARNED_ROUTER_PATH") or None,
        )
