#!/bin/sh
# Build and test with a Zig that is already installed. This script never downloads anything.
#
#   ./build.sh            product build (--profile exact|fast, fast by default) -> out/openmx
#   ./build.sh bench      bench build (reads the OPENMX_* knobs)   -> out/openmx-bench
#   ./build.sh test       unit tests (no model; no kernel runs, but some tests open the Metal device)
#   ./build.sh kernels    kernel tests (GPU, synthetic weights, no model)
#   ./build.sh clean      remove out/ and .zig-cache/
#
# Set ZIG=/path/to/zig to choose a Zig that is not first on PATH. See docs/BUILD.md.
set -eu
cd "$(dirname "$0")"

ZIG_VERSION=0.17.1
NAME=openmx
OUT=out
FW="-lc -lobjc -framework Metal -framework IOKit -framework Foundation -framework CoreGraphics -framework ImageIO"

usage() {
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
}

TARGET="${1:-build}"
case "$TARGET" in
build | bench | test | kernels | clean) ;;
-h | --help | help)
    usage
    exit 0
    ;;
*)
    echo "unknown target: $TARGET" >&2
    usage >&2
    exit 2
    ;;
esac

if [ "$TARGET" = clean ]; then
    rm -rf "$OUT" .zig-cache
    echo "removed $OUT/ and .zig-cache/"
    exit 0
fi

if [ "$(uname -sm)" != "Darwin arm64" ]; then
    echo "this engine builds only on an Apple Silicon Mac (Metal); found: $(uname -sm)" >&2
    exit 1
fi

ZIG="${ZIG:-zig}"
if ! command -v "$ZIG" >/dev/null 2>&1; then
    echo "Zig $ZIG_VERSION not found (looked for '$ZIG')." >&2
    echo "Install Zig $ZIG_VERSION, or set ZIG=/path/to/zig." >&2
    exit 1
fi
FOUND="$("$ZIG" version)"
if [ "$FOUND" != "$ZIG_VERSION" ]; then
    echo "Zig $ZIG_VERSION is required; '$ZIG' is $FOUND." >&2
    echo "Install Zig $ZIG_VERSION, or set ZIG=/path/to/zig." >&2
    exit 1
fi

# Keep every Zig cache inside the repository, so that `clean` removes all of it.
ZIG_LOCAL_CACHE_DIR="$PWD/.zig-cache"
ZIG_GLOBAL_CACHE_DIR="$PWD/.zig-cache/global"
export ZIG_LOCAL_CACHE_DIR ZIG_GLOBAL_CACHE_DIR

# The binary loads its Metal kernels from a `kernels` folder beside it.
link_kernels() {
    mkdir -p "$OUT"
    if [ ! -e "$OUT/kernels" ]; then
        ln -s ../kernels "$OUT/kernels"
    fi
}

case "$TARGET" in
build)
    link_kernels
    # shellcheck disable=SC2086
    "$ZIG" build-exe src/main.zig -O ReleaseFast $FW --name "$NAME" -femit-bin="$OUT/$NAME"
    echo "built $OUT/$NAME"
    ;;
bench)
    link_kernels
    # shellcheck disable=SC2086
    "$ZIG" build-exe src/bench.zig -O ReleaseFast $FW --name "$NAME-bench" -femit-bin="$OUT/$NAME-bench"
    echo "built $OUT/$NAME-bench"
    ;;
test)
    # A test binary runs the tests of the files its root uses: api.zig also runs sample.zig's and vision.zig's.
    for f in src/api.zig src/state.zig src/repack.zig; do
        echo "== $f"
        # shellcheck disable=SC2086
        "$ZIG" test "$f" $FW -O ReleaseSafe
    done
    # The same tests built as the product build: its runner is the binary's root, so `model.bench` is false.
    echo "== src/product_tests.zig (product build)"
    # shellcheck disable=SC2086
    "$ZIG" test src/product_tests.zig --test-runner tests/product_runner.zig $FW -O ReleaseSafe
    ;;
kernels)
    # shellcheck disable=SC2086
    OPENMX_KERNELS="$PWD/kernels" "$ZIG" test --dep openmx -Mroot=tests/quants.zig -Mopenmx=src/main.zig -O ReleaseFast $FW
    ;;
esac
