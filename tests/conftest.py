import pytest

from caisen.storage import InMemoryStorageRepository, set_repository, use_repository


def _reset_api_runtime() -> None:
    try:
        from caisen import api
    except ImportError:
        return
    api.set_runtime(None)
    runtime = api.get_runtime()
    runtime.jobs.clear()
    runtime.fixed_backtest_jobs.clear()
    runtime.daily_backtest_jobs.clear()


@pytest.fixture(autouse=True)
def isolate_caisen_test_state(request):
    """Isolate every test with a fresh InMemoryStorageRepository and clean API runtime state.

    Tests that request the ``pg_repo`` fixture explicitly target PostgreSQL ``caisen_test``
    instead of the in-memory default.
    """
    _reset_api_runtime()
    if "pg_repo" in request.fixturenames:
        set_repository(None)
        try:
            yield
        finally:
            set_repository(None)
            _reset_api_runtime()
    else:
        with use_repository(InMemoryStorageRepository()):
            try:
                yield
            finally:
                _reset_api_runtime()


@pytest.fixture(autouse=True)
def block_live_symbol_name_fetches(monkeypatch):
    """Fail fast if a test accidentally triggers live AkShare symbol-name fetches."""
    from caisen.market_data import names as symbol_names

    def _blocked_fetch():
        raise RuntimeError(
            "Live network fetch_symbol_names() is blocked in unit tests; "
            "pass provider= or stub update_symbol_names"
        )

    monkeypatch.setattr(symbol_names, "fetch_symbol_names", _blocked_fetch)
