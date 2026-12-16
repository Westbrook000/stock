import pytest

from caisen.storage import InMemoryStorageRepository, set_repository, use_repository


@pytest.fixture(autouse=True)
def isolate_caisen_test_state(request):
    """Isolate every test with a fresh InMemoryStorageRepository and clean API job caches.

    Tests that request the ``pg_repo`` fixture explicitly target PostgreSQL ``caisen_test``
    instead of the in-memory default.
    """
    try:
        from caisen import api
    except ImportError:
        api = None
    if api is not None:
        api._jobs.clear()
        api._fixed_backtest_jobs.clear()
        api._daily_backtest_jobs.clear()
    if "pg_repo" in request.fixturenames:
        set_repository(None)
        try:
            yield
        finally:
            set_repository(None)
            if api is not None:
                api._jobs.clear()
                api._fixed_backtest_jobs.clear()
                api._daily_backtest_jobs.clear()
    else:
        with use_repository(InMemoryStorageRepository()):
            try:
                yield
            finally:
                if api is not None:
                    api._jobs.clear()
                    api._fixed_backtest_jobs.clear()
                    api._daily_backtest_jobs.clear()
