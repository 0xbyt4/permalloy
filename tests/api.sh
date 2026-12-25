#!/bin/sh
# The tokenizer corpus and chat-template conformance cases, then the endpoint end to end
# (tests/api.py has the cases).
#
#   tests/api.sh <model.gguf>
set -eu
cd "$(dirname "$0")/.."
model=$1
port=8794
ctx=16384

./build.sh
./out/permalloy selftest "$model" tests/fixtures/oracle.json
# The logs go into a new folder of this user's own: a fixed name in /tmp could be another account's link.
logs=$(mktemp -d "${TMPDIR:-/tmp}/permalloy-api.XXXXXX")
echo "logs: $logs"
log=$logs/server.log
# serve <log> <option ...>: the server, ready. One at a time: two models need twice the memory.
serve() {
    out=$1; shift
    ./out/permalloy "$model" --profile exact --port $port --ctx $ctx "$@" >"$out" 2>&1 &
    trap "kill $!" EXIT
    curl -s --retry 120 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$port/health"
}
serve "$log"
failed=0
python3 -I tests/api.py $port $ctx "$log" || failed=1
kill $!; wait $! || true
# Without the MTP head: what its drafts must not change.
serve "$logs/server-no-mtp.log" --no-mtp
python3 -I tests/api.py $port --undrafted "$log" || failed=1
exit $failed

