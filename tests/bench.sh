#!/bin/sh
# llmprobe's benchmark against permalloy and mlx-serve serving the same GGUF, one after the other: one rung, one run.
#
#   tests/bench.sh <model.gguf> [engine...] [-- llmprobe options]
#
# Engines: permalloy, permalloy-plain (no MTP), mlx-serve (no MTP), mlx-serve-mtp, and mlx-serve on the MLX pack MLX_PACK
# names: mlx-pack (no MTP), mlx-pack-mtp. Default: permalloy mlx-serve. Nothing is saved or uploaded.
# LLMPROBE and MLX_SERVE name the two tools when they are not in their usual places.
set -eu
cd "$(dirname "$0")/.."
model=$1
shift
engines=
while [ $# -gt 0 ] && [ "$1" != -- ]; do
    engines="$engines $1"
    shift
done
[ $# -gt 0 ] && shift
llmprobe=${LLMPROBE:-$HOME/code/llmprobe/bin/dist/llmprobe.mjs}
oracle=${MLX_SERVE:-$HOME/code/mlx-serve/zig-out/bin/mlx-serve}
port=8795

./build.sh
# The logs go into a new folder of this user's own: a fixed name in /tmp could be another account's link.
logs=$(mktemp -d "${TMPDIR:-/tmp}/permalloy-bench.XXXXXX")
echo "logs: $logs"
for engine in ${engines:- permalloy mlx-serve}; do
    case $engine in
    permalloy) ./out/permalloy "$model" --profile exact --port $port >"$logs/$engine.log" 2>&1 & ;;
    permalloy-plain) ./out/permalloy "$model" --profile exact --no-mtp --port $port >"$logs/$engine.log" 2>&1 & ;;
    mlx-serve) "$oracle" --model "$model" --mlx-gguf --no-mtp --port $port >"$logs/$engine.log" 2>&1 & ;;
    mlx-serve-mtp) "$oracle" --model "$model" --mlx-gguf --port $port >"$logs/$engine.log" 2>&1 & ;;
    mlx-pack) "$oracle" --model "$MLX_PACK" --no-mtp --port $port >"$logs/$engine.log" 2>&1 & ;;
    mlx-pack-mtp) "$oracle" --model "$MLX_PACK" --port $port >"$logs/$engine.log" 2>&1 & ;;
    *) echo "unknown engine: $engine" && exit 1 ;;
    esac
    server=$!
    # mlx-serve answers /health while it loads: wait for a model to be listed.
    until curl -s "http://127.0.0.1:$port/v1/models" | grep -q '"id"'; do
        kill -0 $server
        perl -e 'select(undef, undef, undef, 0.5)'
    done
    echo "== $engine"
    node "$llmprobe" "localhost:$port" --bench-only --runs 1 --rungs 0.5k --no-save --no-color "$@" || true
    kill $server
    wait $server 2>/dev/null || true
done
