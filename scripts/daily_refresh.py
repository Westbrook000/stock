"""Refresh every locally stored stock and ETF history file."""

from __future__ import annotations

import signal
import sys
import time
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SYSTEM_ROOT
sys.path.insert(0, str(SYSTEM_ROOT))

from caisen.api.services.scan import sync_scan_result_names  # noqa: E402
from caisen.market_data.names import update_symbol_names  # noqa: E402
from caisen.market_data.refresh import refresh_one  # noqa: E402
from caisen.market_data import discover_instruments  # noqa: E402

INSTRUMENT_TIMEOUT_SECONDS = 10


def refresh_symbol_names() -> bool:
    """Update the local symbol-name map without blocking the market refresh."""
    try:
        summary = update_symbol_names(REPO_ROOT)
        print(
            f"名称表已更新：股票 {summary.get('stock_count', 0)}，"
            f"ETF {summary.get('etf_count', 0)}",
            flush=True,
        )
    except Exception as error:
        print(f"名称表更新失败（保留旧名称，继续刷新行情）：{error}", flush=True)
        return False
    try:
        sync_scan_result_names(REPO_ROOT)
    except Exception as error:
        print(f"名称同步到扫描结果失败（不影响行情刷新）：{error}", flush=True)
    return True


def refresh_with_timeout(code: str, kind: str) -> dict:
    """Prevent a stalled upstream request from blocking the full batch forever."""
    previous_handler = signal.getsignal(signal.SIGALRM)

    def timeout_handler(_signum, _frame):
        raise TimeoutError(f"单标刷新超过 {INSTRUMENT_TIMEOUT_SECONDS} 秒")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(INSTRUMENT_TIMEOUT_SECONDS)
    try:
        return refresh_one(REPO_ROOT, code, kind)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def main() -> int:
    refresh_symbol_names()
    instruments = discover_instruments(REPO_ROOT)
    total = len(instruments)
    successes = 0
    failures = []
    print(f"开始更新本地全部行情：{total} 个标的", flush=True)
    for index, instrument in enumerate(instruments, start=1):
        try:
            result = refresh_with_timeout(instrument.code, instrument.kind)
            successes += 1
            print(
                f"[{index}/{total}] 成功 {instrument.kind} {instrument.code} "
                f"{result['first_date']} 至 {result['last_date']}",
                flush=True,
            )
        except Exception as error:
            failures.append((instrument, str(error)))
            print(
                f"[{index}/{total}] 失败 {instrument.kind} {instrument.code}: {error}",
                flush=True,
            )
        if index < total:
            time.sleep(0.25)

    print(f"更新结束：成功 {successes}，失败 {len(failures)}，总计 {total}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
