#!/bin/sh
# Mega test 3: the tokenizer corpus and chat-template conformance cases, then the endpoint end to end
# (tests/api.py has the cases).
#
#   tests/api.sh <model.gguf>
set -eu
cd "$(dirname "$0")/.."
model=$1
port=8794
ctx=16384

./build.sh
./out/openmx selftest "$model" tests/fixtures/oracle.json
./out/openmx "$model" --profile exact --no-agent --port $port --ctx $ctx >/tmp/openmx-api-test.log 2>&1 &
main=$!
# A second server without the MTP head, on the next port: what its drafts must not change.
./out/openmx "$model" --profile exact --no-agent --port $((port + 1)) --ctx $ctx --no-mtp >/tmp/openmx-api-test-plain.log 2>&1 &
trap "kill $main $!" EXIT
curl -s --retry 120 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$port/health"
curl -s --retry 120 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$((port + 1))/health"
python3 -I tests/api.py $port $ctx /tmp/openmx-api-test.log

