"""Contract tests for parallel pytest execution and slow-test separation."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_declares_xdist_and_slow_marker() -> None:
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert "pytest-xdist" in pyproject_text
    assert "[tool.pytest.ini_options]" in pyproject_text
    assert "slow:" in pyproject_text
    assert not (REPO_ROOT / "pytest.ini").exists()


def test_five_year_ten_stock_parity_test_is_marked_slow() -> None:
    source_path = REPO_ROOT / "tests" / "critical" / "test_scan_backtest_strategy_parity.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))

    target_fn = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "test_local_multi_signal_stocks_match_backtest_and_scan_over_five_years"
        ),
        None,
    )
    assert target_fn is not None

    decorator_dumps = [ast.dump(dec) for dec in target_fn.decorator_list]
    assert any("attr='slow'" in dump for dump in decorator_dumps)


def test_check_tests_runs_parallel_and_skips_slow_by_default() -> None:
    script_text = (REPO_ROOT / "scripts" / "check_tests.sh").read_text(encoding="utf-8")

    assert "-n auto" in script_text
    assert "--dist loadgroup" in script_text
    assert "not slow" in script_text
    assert "CAISEN_INCLUDE_SLOW" in script_text


def test_pre_push_runs_critical_tests_in_parallel_including_slow() -> None:
    hook_text = (REPO_ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")

    assert "pytest tests/critical" in hook_text
    assert "-n auto" in hook_text
    assert "--dist loadgroup" in hook_text
    assert "not slow" not in hook_text
