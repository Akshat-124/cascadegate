# Presence of this file puts the repo root on sys.path under pytest,
# so tests can import the evals package alongside app.

import pytest


@pytest.fixture(autouse=True)
def fresh_cache():
    """Each test gets an empty semantic cache.

    The gateway cache is process-global; without this, one test's
    stored answer could serve (and break) a later test's scripted
    provider scenario.
    """
    import app.main as main
    from app.cache import SemanticCache

    main.cache = SemanticCache(main.policy.cache)
    yield
