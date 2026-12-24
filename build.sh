#!/bin/sh
# Build and test with a Zig that is already installed. This script never downloads anything.
#
#   ./build.sh            product build (--profile exact|fast, fast by default) -> out/openmx
#   ./build.sh bench      bench build (reads the OPENMX_* knobs)   -> out/openmx-bench
#   ./build.sh test       unit tests (no model; no kernel runs, but some tests open the Metal device)
#   ./build.sh kernels    kernel tests (GPU, synthetic weights, no model)
#   ./build.sh check      all of build, bench, test and kernels, then the Python tests; one summary line
#   ./build.sh clean      remove out/ and .zig-cache/
#
# Set ZIG=/path/to/zig to choose a Zig that is not first on PATH, and ZIG_MODE=ReleaseSafe for a product or bench build
# that checks its bounds and integers as it runs. See docs/BUILD.md.
set -eu
cd "$(dirname "$0")"

ZIG_VERSION=0.17.1
NAME=openmx
OUT=out
FW="-lc -lobjc -framework Metal -framework IOKit -framework Foundation -framework CoreGraphics -framework ImageIO"

usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
}

TARGET="${1:-build}"
ZIG_MODE="${ZIG_MODE:-ReleaseFast}"
case "$ZIG_MODE" in
ReleaseFast | ReleaseSafe) ;;
*)
    echo "ZIG_MODE is ReleaseFast or ReleaseSafe, not $ZIG_MODE" >&2
    exit 2
    ;;
esac
case "$TARGET" in
build | bench | test | kernels | check | clean) ;;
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

# Every step runs, also after one fails; the last line names the failed steps, and the exit status is 1 if any.
# The Python tests need only python3 (-I: no site packages or environment; -B: no __pycache__ in the tree).
if [ "$TARGET" = check ]; then
    failed=""
    steps=0
    for step in build bench test kernels; do
        steps=$((steps + 1))
        echo "== ./build.sh $step"
        # The script runs from its own folder (the cd above), so $0 may no longer resolve: call it by name here.
        "./$(basename "$0")" "$step" || failed="$failed $step"
    done
    for py in bench/test_*.py tests/test_*.py; do
        [ -e "$py" ] || continue
        steps=$((steps + 1))
        echo "== python3 -I -B $py"
        python3 -I -B "$py" || failed="$failed $py"
    done
    if [ -n "$failed" ]; then
        echo "check: FAILED:$failed ($steps steps)"
        exit 1
    fi
    echo "check: all $steps steps passed"
    exit 0
fi

if [ "$TARGET" = clean ]; then
    rm -rf "$OUT" .zig-cache src/kernel_sums.txt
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

# The sum of every kernel source, for the program to know the kernels it was built with (src/kernels.zig `built_with`).
(cd kernels && find . -type f \( -name '*.metal' -o -name '*.h' \) | sed 's|^\./||' | LC_ALL=C sort | xargs shasum -a 256) >src/kernel_sums.txt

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
    "$ZIG" build-exe src/main.zig -O "$ZIG_MODE" $FW --name "$NAME" -femit-bin="$OUT/$NAME"
    echo "built $OUT/$NAME ($ZIG_MODE)"
    ;;
bench)
    link_kernels
    # shellcheck disable=SC2086
    "$ZIG" build-exe src/bench.zig -O "$ZIG_MODE" $FW --name "$NAME-bench" -femit-bin="$OUT/$NAME-bench"
    echo "built $OUT/$NAME-bench ($ZIG_MODE)"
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
    OPENMX_KERNELS="$PWD/kernels" "$ZIG" test --dep openmx -Mroot=tests/quants.zig -Mopenmx=src/main.zig -O "$ZIG_MODE" $FW
    ;;
esac
