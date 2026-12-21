#!/bin/sh
# Mega test 3: the tokenizer corpus and chat-template conformance cases, the endpoint end to end, then the agent
# (tests/api.py has the cases).
#
#   tests/api.sh <model.gguf>
set -eu
cd "$(dirname "$0")/.."
model=$1
port=8794
ctx=16384

./build.sh
./out/mote selftest "$model" tests/fixtures/oracle.json
./out/mote "$model" --profile exact --no-agent --port $port --ctx $ctx >/tmp/mote-api-test.log 2>&1 &
main=$!
# A second server without the MTP head, on the next port: what its drafts must not change.
./out/mote "$model" --profile exact --no-agent --port $((port + 1)) --ctx $ctx --no-mtp >/tmp/mote-api-test-plain.log 2>&1 &
trap "kill $main $!" EXIT
curl -s --retry 120 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$port/health"
curl -s --retry 120 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$((port + 1))/health"
python3 -I tests/api.py $port $ctx /tmp/mote-api-test.log

# The agent: a task that takes each of its tools.
dir=$(mktemp -d)
echo "Write $dir/cubes.py that prints the squares of 1 to 5, one a line, and run it. Then make it print their cubes with the edit tool, run it again, and read the file back." |
    ./out/mote "$model" --profile exact --agent --ctx $ctx >"$dir/out" 2>"$dir/err"
got=$(python3 -I "$dir/cubes.py" | tr '\n' ' ')
# A call the turn opens with follows the prompt mark on its line.
for tool in write bash edit read; do grep -Eq "^(> )?$tool " "$dir/out" || got="no $tool call"; done
[ "$got" = "1 8 27 64 125 " ] && echo "ok   the agent writes, runs, edits and reads a file" || { echo "FAIL the agent: $got ($dir)"; exit 1; }
