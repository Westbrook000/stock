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

ensure_accel_native() {
    src_c="$target/caisen/_accel.c"
    dst_so="$target/caisen/_accel_native.so"
    src_so="$source_repo/caisen/_accel_native.so"
    if [ -L "$dst_so" ]; then
        rm -f "$dst_so"
    fi
    if [ -f "$src_c" ] && command -v cc >/dev/null 2>&1; then
        if [ ! -f "$dst_so" ] || [ "$src_c" -nt "$dst_so" ]; then
            cc -O3 -shared -fPIC -o "$dst_so" "$src_c" -lm
        fi
    elif [ ! -f "$dst_so" ] && [ -f "$src_so" ]; then
        cp "$src_so" "$dst_so"
    fi
}

link_if_missing ".venv"
link_if_missing "frontend/node_modules"
ensure_accel_native
