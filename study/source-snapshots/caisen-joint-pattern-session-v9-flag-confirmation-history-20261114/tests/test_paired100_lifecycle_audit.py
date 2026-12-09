from research.experiments.structure_boundary_losses_20261112.audit_paired100_e1_lifecycle_attempt02 import (
    _declared_run_counts,
)


def test_declared_run_counts_use_manifest_and_cross_check_summaries():
    manifest = {"universe": {"selected_account_count": 2}, "total": 2, "completed": 2,
                "summary": {"account_count": 2, "signal_count": 3}}
    run_summary = {"account_count": 2, "summary": {"account_count": 2, "signal_count": 3}}
    daily = {"summary": {"account_count": 2, "signal_count": 3}}

    assert _declared_run_counts(manifest, run_summary, daily) == (2, 3, True)


def test_declared_run_counts_detect_summary_count_disagreement():
    manifest = {"universe": {"selected_account_count": 2}, "total": 2, "completed": 2,
                "summary": {"account_count": 2, "signal_count": 3}}
    run_summary = {"account_count": 2, "summary": {"account_count": 2, "signal_count": 3}}
    daily = {"summary": {"account_count": 2, "signal_count": 4}}

    assert _declared_run_counts(manifest, run_summary, daily) == (2, 3, False)
