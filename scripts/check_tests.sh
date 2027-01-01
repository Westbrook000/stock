#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x .venv/bin/python ]; then
        PYTHON_BIN=.venv/bin/python
    else
        PYTHON_BIN=python3
    fi
fi

resolve_tool() {
    tool_name="$1"
    if [ -x ".venv/bin/$tool_name" ]; then
        printf '%s\n' ".venv/bin/$tool_name"
        return 0
    fi
    if command -v "$tool_name" >/dev/null 2>&1; then
        command -v "$tool_name"
        return 0
    fi
    return 1
}

if command -v uv >/dev/null 2>&1; then
    uv lock --check
elif [ "${CAISEN_REQUIRE_TOOLCHAIN:-0}" = "1" ]; then
    echo "ERROR: uv is required but not installed." >&2
    exit 1
else
    echo "WARN: uv not found; skipping uv.lock check." >&2
fi

if RUFF_BIN="$(resolve_tool ruff)"; then
    "$RUFF_BIN" check caisen tests
elif [ "${CAISEN_REQUIRE_TOOLCHAIN:-0}" = "1" ]; then
    echo "ERROR: ruff is required but not installed (run 'uv sync')." >&2
    exit 1
else
    echo "WARN: ruff not found; skipping lint check (run 'uv sync' to enable)." >&2
fi

if PYRIGHT_BIN="$(resolve_tool pyright)"; then
    "$PYRIGHT_BIN" --pythonpath "$PYTHON_BIN"
elif [ "${CAISEN_REQUIRE_TOOLCHAIN:-0}" = "1" ]; then
    echo "ERROR: pyright is required but not installed (run 'uv sync')." >&2
    exit 1
else
    echo "WARN: pyright not found; skipping type check (run 'uv sync' to enable)." >&2
fi

if [ -f caisen/_accel.c ] && command -v cc >/dev/null 2>&1; then
    if [ -L caisen/_accel_native.so ] || [ ! -f caisen/_accel_native.so ] || [ caisen/_accel.c -nt caisen/_accel_native.so ]; then
        rm -f caisen/_accel_native.so
        cc -O3 -shared -fPIC -o caisen/_accel_native.so caisen/_accel.c -lm
    fi
fi

# pytest uses a nonzero exit code for test, collection, and infrastructure failures.
if [ "${CAISEN_INCLUDE_SLOW:-0}" = "1" ]; then
    "$PYTHON_BIN" -m pytest -n auto --dist loadgroup "$@"
else
    "$PYTHON_BIN" -m pytest -n auto --dist loadgroup -m "not slow" "$@"
fi

if [ -d frontend/node_modules ]; then
    npm --prefix frontend run lint
    npm --prefix frontend run typecheck
    npm --prefix frontend test
    npm --prefix frontend run build
elif [ "${CAISEN_REQUIRE_TOOLCHAIN:-0}" = "1" ]; then
    echo "ERROR: frontend/node_modules is required but not installed (run 'npm --prefix frontend install')." >&2
    exit 1
else
    echo "WARN: frontend/node_modules not found; skipping frontend typecheck, vitest, and vite build." >&2
fi
