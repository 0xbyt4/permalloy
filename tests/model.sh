#!/bin/sh
# permalloy against mlx-serve on the same GGUF (tests/model.py has the cases and the bars), then the
# vision tower beside the pack, if there is one, against transformers' own (tests/vision.py).
#
#   tests/model.sh <model.gguf> [mlx-serve binary]
#
# Starts mlx-serve as the oracle with f32 residual streams, runs the cases, stops it. The tower's reference runs
# in the Python of mlx-serve's own venv/ (torch, transformers, pillow).
set -eu
cd "$(dirname "$0")/.."
model=$1
oracle=${2:-$HOME/code/mlx-serve/zig-out/bin/mlx-serve}
port=8793

./build.sh
# The logs go into a new folder of this user's own: a fixed name in /tmp could be another account's link.
logs=$(mktemp -d "${TMPDIR:-/tmp}/permalloy-model.XXXXXX")
echo "logs: $logs"
MLX_SERVE_DIAG=qwen4-stream-f32 "$oracle" --model "$model" --mlx-gguf --no-mtp --port $port >"$logs/oracle.log" 2>&1 &
trap 'kill $!' EXIT
curl -s --retry 300 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$port/health"
python3 -I tests/model.py ./out/permalloy "$model" $port src/model.zig
mmproj=$(ls "$(dirname "$model")"/mmproj*.gguf "$(dirname "$model")"/../mmproj*.gguf 2>/dev/null | head -1)
[ -z "$mmproj" ] || "$(dirname "$oracle")/../../venv/bin/python" -I tests/vision.py ./out/permalloy "$mmproj"
