#!/bin/sh
# Build and test with a Zig that is already installed. This script never downloads anything.
#
#   ./build.sh            product build (--profile exact|fast, fast by default) -> out/permalloy
#   ./build.sh bench      bench build (reads the PERMALLOY_* knobs)   -> out/permalloy-bench
#   ./build.sh test       unit tests (no model, no GPU); with words after it, only the tests whose names hold one
#   ./build.sh kernels    kernel tests (GPU, synthetic weights, no model)
#   ./build.sh check      all of build, bench, test and kernels, then the Python tests; one summary line
#   ./build.sh check-cpu  check without the kernel tests: nothing of it needs the GPU
#   ./build.sh clean      remove out/ and .zig-cache/
#
# Set ZIG=/path/to/zig to choose a Zig that is not first on PATH, and ZIG_MODE=ReleaseSafe for a product or bench build
# that checks its bounds and integers as it runs. See docs/BUILD.md.
set -eu
cd "$(dirname "$0")"

ZIG_VERSION=0.17.1
NAME=permalloy
OUT=out
FW="-lc -lobjc -framework Metal -framework IOKit -framework Foundation -framework CoreGraphics -framework ImageIO"

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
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
build | bench | test | kernels | check | check-cpu | clean) ;;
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
if [ "$TARGET" = check ] || [ "$TARGET" = check-cpu ]; then
    failed=""
    steps=0
    builds="build bench test"
    [ "$TARGET" = check-cpu ] || builds="$builds kernels"
    for step in $builds; do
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
        echo "$TARGET: FAILED:$failed ($steps steps)"
        exit 1
    fi
    echo "$TARGET: all $steps steps passed"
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
    # A source file whose tests no binary runs would pass whatever it says.
    for f in src/*.zig; do
        [ "$f" != src/tests.zig ] && grep -q '^test ' "$f" || continue
        if ! grep -q "@import(\"${f#src/}\")" src/tests.zig; then
            echo "$f has tests, and src/tests.zig does not import it" >&2
            exit 1
        fi
    done
    shift
    # All tests: optimised, for the statistical ones. A few by name: a build of seconds, not of a minute.
    MODE="-O ReleaseSafe"
    [ $# = 0 ] || MODE="-O Debug"
    mkdir -p "$OUT"
    # The bench build's tests read the PERMALLOY_* knobs: one set in the shell would change what they see.
    for knob in $(env | sed -n 's/^\(PERMALLOY_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$knob"; done
    failed=""
    # The bench build's tests, then the product build's: `model.bench` is true in one and false in the other.
    for build in bench product; do
        echo "== src/tests.zig ($build build)"
        # shellcheck disable=SC2086
        "$ZIG" test src/tests.zig --test-runner "tests/${build}_runner.zig" $FW $MODE --test-no-exec -femit-bin="$OUT/tests-$build"
        "$OUT/tests-$build" "$@" || failed="$failed $build"
    done
    # The one test of tests/quants.zig that runs on the CPU: src/quants.zig against ggml's own output.
    if [ $# = 0 ]; then
        echo "== tests/quants.zig (its CPU reference)"
        # shellcheck disable=SC2086
        "$ZIG" test --dep permalloy -Mroot=tests/quants.zig -Mpermalloy=src/main.zig --test-runner tests/bench_runner.zig --test-filter "CPU reference matches ggml" $FW $MODE --test-no-exec -femit-bin="$OUT/tests-quants"
        "$OUT/tests-quants" "CPU reference matches ggml" || failed="$failed quants"
    fi
    if [ -n "$failed" ]; then
        echo "test: FAILED:$failed" >&2
        exit 1
    fi
    ;;
kernels)
    # shellcheck disable=SC2086
    PERMALLOY_KERNELS="$PWD/kernels" "$ZIG" test --dep permalloy -Mroot=tests/quants.zig -Mpermalloy=src/main.zig -O "$ZIG_MODE" $FW
    ;;
esac
