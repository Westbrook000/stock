#!/usr/bin/env sh
set -eu

target="${1:-$(pwd)}"
source_repo="${CAISEN_SOURCE_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"

link_if_missing() {
    rel="$1"
    src="$source_repo/$rel"
    dst="$target/$rel"
    if [ -e "$src" ] && [ ! -e "$dst" ] && [ ! -L "$dst" ]; then
        mkdir -p "$(dirname "$dst")"
        ln -s "$src" "$dst"
    fi
}

link_if_missing ".venv"
link_if_missing "frontend/node_modules"
link_if_missing "caisen/_accel_native.so"
