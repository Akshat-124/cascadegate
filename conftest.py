# Presence of this file puts the repo root on sys.path under pytest,
# so tests can import the evals package alongside app.

import pytest


@pytest.fixture(autouse=True)
def fresh_cache():
    """Each test gets an empty semantic cache and fresh resilience state.

    The gateway cache, circuit breakers, and rate limiter are
    process-global; without this, one test's stored answer or open
    breaker could serve (and break) a later test's scripted scenario.
    """
    import app.main as main
    from app.cache import SemanticCache
    from app.resilience import RateLimiter

    main.cache = SemanticCache(main.policy.cache)
    for breaker in main.breakers.values():
        breaker.reset()
    main.rate_limiter = RateLimiter()
    yield
