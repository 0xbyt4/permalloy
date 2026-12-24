# Testing

There are two groups of tests:

- Tests that need no model. Run them before every commit. They take minutes.
- Tests that need the model files, and some of them other programs. Run them when you change the model code,
  the kernels, the server or the sampler.

Build commands and the Zig version are in [BUILD.md](BUILD.md).

## Tests without a model

```sh
./build.sh test      # unit tests: no kernel runs
./build.sh kernels   # kernel tests on the GPU
./build.sh check     # both, the two builds, and the Python tests below
```

`./build.sh check` runs `build`, `bench`, `test` and `kernels`, then `python3 -I -B` on every `bench/test_*.py`
and `tests/test_*.py`. Every step runs, also after one fails. The last line names the failed steps, and the
exit status is 1 if a step failed. It needs only `python3` beyond Zig. It takes a few minutes, most of them in
the bench tests. It uses the GPU, so do not run it while you measure speed.

### `./build.sh test`

Unit tests in the source files. No model. No kernel runs on the GPU, but some tests in `state.zig` open
the Metal device to make small buffers (see below).

A Zig test binary runs the tests of every file that its root file uses.
The script builds four test binaries:

| Root | Tests that run |
|---|---|
| `src/api.zig` | `api.zig`: pictures in requests, the kept images, `/health`, request numbers, the 4xx refusals of every endpoint, the nesting limit, and the shapes of the chat replies (stream and body), the error bodies and `/v1/models` against API.md. `chat.zig`: the chat template with a small test vocabulary: turns, reasoning, tools, tool calls and results, pictures, refused messages, and control-token text in every data field, and arguments that nest too deep. `gguf.zig`: the model file reader refuses malformed tensor tables, and reads seeded mutated and cut files without a crash. `http.zig`: the Host, Origin and Content-Type checks, seeded cut and mutated requests, and how a client that hangs up, resets, half-closes or stops reading is seen. `model.zig`: the run profile names and defaults. `sample.zig`: the sampler and the draft acceptance rule. `tokenizer.zig`: the pre-tokenizer split, merges, control tokens, long pieces, text that is not UTF-8, and a vocabulary of the wrong value type. `vision.zig`: picture size limits. |
| `src/state.zig` | `state.zig`: slots, speculative and copied drafts, wide copy rounds. `model.zig` and `sample.zig` again. |
| `src/repack.zig` | `repack.zig`: the requantization of weights at load. |
| `src/product_tests.zig` | The tests of `api.zig`, `state.zig`, `sample.zig`, `model.zig`, `vision.zig`, `units.zig` and `repack.zig` (and the files they reach), built as the product build: its runner, `tests/product_runner.zig`, is the binary's root and sets `bench_build = false`. In every other test binary the root is Zig's own runner, so `model.bench` is true there. |

A root also runs the tests of the files that its files use. So the `src/api.zig` binary runs the tests of every source
file but `units.zig`, and the `src/state.zig` binary those of all but `api.zig`, `chat.zig`, `http.zig`, `tokenizer.zig`,
`vision.zig` and `units.zig`. The output has a line for each test (`23/155 model.test.<name>...OK`).

Do not look for one test with `--test-filter`: with Zig 0.17.1 a filter drops the tests of the files that the root uses.
The binary then prints `All 0 tests passed` and exits with status 0. Run the whole binary, or make the test's own file the
root.

The tests in `state.zig` run the real slot loop over a fake model, so they run no kernel. The tests of
`forget` (`forgetModel` in `state.zig`) open the Metal device and make small buffers for the recurrent state.
`state.zig`'s test "the product and the bench build decode the same tokens in the same forwards" runs a fake
model's decode under both profiles, greedy and drawn, and checks a digest of the tokens and the forward and
draft counts against a constant. It runs in the bench build's binary and in the product build's, so the two
builds decode alike for the same profile.

So the unit tests need a Mac with Metal. They do not load the GPU, but do not run them while you measure speed.

### `tests/test_sandbox.py`

`python3 -I -B tests/test_sandbox.py` runs small system programs under `sandbox/server.sb` and checks that they can
read the model and kernels folders only, write nothing, start no other program and connect nowhere. No model, no GPU.

### `./build.sh kernels`

`tests/quants.zig` runs every quantization type through every kernel shape on the GPU.
It compares each result with a CPU reference.
The weights come from `tests/fixtures/*.bin`.
No model file is read.

One case reads rows from a real model file.
It is skipped unless `OPENMX_TEST_GGUF` names the first file of a model:

```sh
OPENMX_TEST_GGUF=/path/to/model-00001-of-00002.gguf ./build.sh kernels
```

### Settings that change the unit tests

The test binaries read the `OPENMX_*` environment variables, as the bench build does.
For example, `OPENMX_LENIENT` changes the draft acceptance rule.
Run the tests with no `OPENMX_*` variable set.

### `tests/test_docs.py`

`python3 -I -B tests/test_docs.py` holds the documents to the code: every option and every `OPENMX_*` variable is described
and exists, the `fast` profile's values are the ones in the code, links and file names lead somewhere, tables have the
columns of their head. No model, no GPU, under a second.

## Tests that need the model

These scripts take the path of the model's first file.
Each one builds the product build first (`./build.sh`) and uses `out/openmx`.
They start it with `--profile exact`, so that no lossy setting changes the results.

| Script | What it checks | What it needs besides the model |
|---|---|---|
| `tests/api.sh <model.gguf>` | The tokenizer and chat template against `tests/fixtures/oracle.json`, and the chat API end to end (`tests/api.py`) | `curl` and `python3`. Ports 8794 and 8795 must be free. |
| `tests/model.sh <model.gguf> [mlx-serve]` | The model's log-probabilities against mlx-serve on the same file (`tests/model.py`), then the vision tower against the reference in `transformers` (`tests/vision.py`) | A built mlx-serve, and a Python with `numpy`, `torch`, `transformers` and `pillow` for the vision part |
| `tests/bench.sh <model.gguf> [engine...]` | Speed against mlx-serve on the same file | llmprobe and mlx-serve (`LLMPROBE`, `MLX_SERVE` name them) |

`tests/faults.py` checks what a client gets when the GPU fails. It uses the bench build, whose `OPENMX_FAIL`
setting makes named forwards count as failed and overwrites the state of the conversation. It covers a failure
at the first token, in the middle and at the end of a reply, a forward that never ends, and 5 failures in a
row, which end the server. It runs at temperature 0 and 1. Run it once for each profile:

```sh
./build.sh bench
OPENMX_FAIL=$(python3 -I tests/faults.py --faults) ./out/openmx-bench <model.gguf> --slots 2 --port 8794 --profile fast 2>/tmp/openmx-faults.log &
python3 -I tests/faults.py 8794 /tmp/openmx-faults.log
```

Start the script when the server has loaded. The server is gone after it.

`tests/gen_oracle.py` makes `tests/fixtures/oracle.json` again from the model release's tokenizer.
It needs `tiktoken`. You need it only when the tokenizer or the chat template changes.

The servers that these scripts start listen on 127.0.0.1 only.
They write their logs to `/tmp/openmx-*.log`.

## Quality cost of the fast profile

`tests/quality.py` measures what the lossy parts of `--profile fast` and the lenient rule of `--accept 0.5` change, against the exact model.
It uses the bench build (`./build.sh bench`, `out/openmx-bench`).
`python3 -I tests/test_quality.py` tests its arithmetic without a model, and `python3 -I tests/test_draft_head.py` the
files that `tools/draft_head.py` reads and writes.

| Command | What it measures |
|---|---|
| `tests/quality.py logits out/openmx-bench <model.gguf> <ids file> [rows]` | The output head in q4_1 and the dense tiles, alone and together, against the exact model on the same tokens: how often the top token changes, how far its log-probability moves, and a lower bound of the KL divergence over the top 5. It loads the model four times, one after the other. |
| `tests/quality.py pq <server log>` | Lenient acceptance: for each verified draft, the total variation distance between the distribution the rule draws from and the model's own. The log comes from the bench build run with `OPENMX_PQLOG=1` and `--profile fast --accept 0.5` sampling at a temperature above 0. |
| `tests/quality.py rules <server log>` | On the same log: the exact rule, lenient 0.5, lenient with a cap on the distance (`OPENMX_LENIENT_TV`) and lenient only for drafts that the row gives a chance of 0.1 to 0.3 or more. For each: the chance that a draft stands, the distance from the model's draw, and the tokens a forward would bring against lenient 0.5. |
| `tests/quality.py widetwin <server log>` | Wide copy rounds against the row family: top-token changes and KL divergence per row. The log comes from the bench build run with `OPENMX_WIDE_TWIN=1`. |

The ids file holds token ids separated by spaces, for example from the server's `POST /tokenize`.
