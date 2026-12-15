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

# pytest uses a nonzero exit code for test, collection, and infrastructure failures.
"$PYTHON_BIN" -m pytest "$@"
for js_file in caisen/static/*.js; do
    node --check "$js_file"
done
node --test tests/js/*.test.cjs
