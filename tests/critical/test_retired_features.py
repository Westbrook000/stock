import inspect
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.requests import Request
from caisen import api, store
from caisen.market_data import load_daily_bars, aggregate_weekly
from caisen.pattern_engine.patterns import detect_patterns


def test_retired_routes_and_cutoff_interfaces_are_absent():
    routes=api.app.openapi()['paths']
    assert '/api/v1/patterns/{pattern_id}/review' not in routes
    assert '/api/v1/jobs/{job_id}/resume' not in routes
    assert '/api/v1/data/refresh/jobs' not in routes
    for function in (api.analysis,load_daily_bars,aggregate_weekly,detect_patterns):
        assert not ({'asof','as_of'} & set(inspect.signature(function).parameters))
    with pytest.raises(HTTPException) as error:
        api.analysis('000001',request=Request({'type':'http','query_string':b'asof=2020-01-01'}))
    assert error.value.status_code==422


def test_product_only_exposes_scan_and_detail_and_no_calibration_modules():
    root=Path(__file__).parents[2]
    app_tsx=(root/'frontend/src/App.tsx').read_text(encoding="utf-8")
    layout_tsx=(root/'frontend/src/components/WorkbenchLayout.tsx').read_text(encoding="utf-8")
    for fragment in ('/review','/replay','asof=','calibration'):
        assert fragment not in app_tsx
        assert fragment not in layout_tsx
    assert not (root/'caisen/calibration.py').exists()
    assert not (root/'caisen/calibration_pack.py').exists()
    assert not (root/'calibration').exists()


def test_refresh_progress_is_visible_only_for_the_live_process():
    from caisen.market_data import InstrumentFile
    runtime = api.ApiRuntimeContext(
        discover_instruments=lambda root: [InstrumentFile('000001', 'stock', 'one.csv')],
        refresh_one=lambda *args: {'code': '000001', 'kind': 'stock', 'rows': 2},
        update_symbol_names=lambda root: {'updated_kinds': []},
    )
    with api.use_runtime(runtime):
        api._refresh_worker('transient-refresh', {'scope': 'all'})
        assert api.get_job('transient-refresh')['success_count'] == 1
        assert store.list_jobs()[1] == 0
        runtime.jobs.pop('transient-refresh')
        with pytest.raises(HTTPException) as error:
            api.get_job('transient-refresh')
        assert error.value.status_code == 404
