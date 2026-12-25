# Testing

There are two groups of tests:

- Tests that need no model. Run them before every commit. They take minutes.
- Tests that need the model files, and some of them other programs. Run them when you change the model code,
  the kernels, the server or the sampler.

Build commands and the Zig version are in [BUILD.md](BUILD.md).

## Tests without a model

```sh
./build.sh test        # unit tests: no GPU
./build.sh kernels     # kernel tests on the GPU
./build.sh check       # both, the two builds, and the Python tests below
./build.sh check-cpu   # the same without the kernel tests: for a Mac whose GPU is busy
```

`./build.sh check` runs `build`, `bench`, `test` and `kernels`, then `python3 -I -B` on every `bench/test_*.py`
and `tests/test_*.py`. Every step runs, also after one fails. The last line names the failed steps, and the
exit status is 1 if a step failed. It needs only `python3` beyond Zig, and takes a few minutes.
Its kernel tests use the GPU, so do not run it while you measure speed; `./build.sh check-cpu` leaves them out.

### `./build.sh test`

Unit tests in the source files. No model and no GPU: buffers are plain memory in them (`src/host.zig`), and a test that
comes to run a kernel fails.

`src/tests.zig` imports every source file that has tests; the script refuses to run while one is missing there.
It is built twice, and all tests run in both:

| Root | Build |
|---|---|
| `tests/bench_runner.zig` | The bench build: `model.bench` is true, and the `PERMALLOY_*` knobs are read. |
| `tests/product_runner.zig` | The product build, as with `src/main.zig` as the root: `model.bench` is false. |

What the files test:

| File | Tests |
|---|---|
| `api.zig` | Pictures in requests, the kept images, `/health`, request numbers, the 4xx refusals of every endpoint, the nesting limit, conversations saved (also with a GPU that fails), erased and left alone on disk, and the shapes of the chat replies (stream and body), the error bodies and `/v1/models` against API.md. |
| `behind.zig` | Command buffers that fail or never end. |
| `chat.zig` | The chat template with a small test vocabulary: turns, reasoning, tools, tool calls and results, pictures, refused messages, arguments that nest too deep, and control-token text in every data field. |
| `copy.zig` | A copy followed through its changes. |
| `disk.zig` | Conversations on disk: a file comes back byte for byte; one of another server, cut, damaged or with false counts is refused; a save that fails leaves the file before it; the folder's rights, access control list and lock, and a folder that goes away. |
| `gguf.zig` | The model file reader refuses malformed tensor tables, and reads seeded mutated and cut files without a crash. |
| `http.zig` | The Host, Origin and Content-Type checks, the limits on a request, the order in which requests get the engine, seeded cut and mutated requests, and how a client that hangs up, resets, half-closes or stops reading is seen, also while the server ends. |
| `kernels.zig` | Which form of a kernel is taken, the order of a tile's rows, and the check of the kernel sources. |
| `metal.zig` | The times of a command buffer, and a copy after one that failed. |
| `model.zig` | Profiles and knobs, the check that refuses a model file the engine cannot run, a trained head's file, weight files, the order of the steps of a forward, and what counts for the identity of a server. |
| `os.zig` | Files read by rows and by spans, the pages read ahead of them, work started and waited for, and signals that tell the program to end. |
| `quants.zig` | Any bytes decode as any type, within their bounds. |
| `repack.zig` | The requantization of weights at load. |
| `sample.zig` | The sampler and the draft acceptance rule. |
| `shapes.zig` | Metadata ranges and tensor shapes of a model file. |
| `state.zig` | Slots, marks, speculative and copied drafts, wide copy rounds. A slot written to disk and read back, and files that lie about what they hold. |
| `tokenizer.zig` | The pre-tokenizer split, merges, control tokens, long pieces, text that is not UTF-8, and a vocabulary of the wrong value type. |
| `units.zig` | The comparison in the trial of the matrix units. |
| `vision.zig` | Pictures: formats, size limits, turned ones, damaged ones, the resize, and the rows they make. Which vision towers are taken. |

Last comes the one test of `tests/quants.zig` that needs no GPU: every quantization type of `quants.zig` against ggml's
own output, from `tests/fixtures/*.bin`.

To run some of the tests, give words of their names. This takes a Debug build, so it starts after seconds:

```sh
./build.sh test "copied draft" forget
```

A word that no test's name holds is an error. Do not use `zig test --test-filter`: it does not match the tests of the
imported files, and says that all tests passed. The script takes the `PERMALLOY_*` variables of the shell away, because
the bench build's tests would read them.

The tests in `state.zig` run the real slot loop over a fake model.
`state.zig`'s test "the product and the bench build decode the same tokens in the same forwards" runs a fake
model's decode under both profiles, greedy and drawn, and checks a digest of the tokens and the forward and
draft counts against a constant. It runs in the bench build's binary and in the product build's, so the two
builds decode alike for the same profile.

### `tests/test_sandbox.py`

`python3 -I -B tests/test_sandbox.py` runs small system programs under `sandbox/server.sb` and checks that they can
read the model and kernels folders only, write nothing, start no other program and connect nowhere. No model, no GPU.

### `./build.sh kernels`

`tests/quants.zig` runs every quantization type through every kernel shape on the GPU.
It compares each result with a CPU reference.
The weights come from `tests/fixtures/*.bin`.
No model file is read.
One test gives the blocks of every type a scale that is a subnormal half, as nearly all Q6_K and IQ4_XS blocks of the
measured pack have: a GPU that reads such a number as zero fails there.

On an M5, `PERMALLOY_GPU_GEN=13` (or 15) runs the tests on the kernel paths of an M1 (or M3) instead. The tests of the
matrix units are then skipped. That checks the paths, not the older GPU:

```sh
PERMALLOY_GPU_GEN=13 ./build.sh kernels
```

One case reads rows from a real model file.
It is skipped unless `PERMALLOY_TEST_GGUF` names the first file of a model:

```sh
PERMALLOY_TEST_GGUF=/path/to/model-00001-of-00002.gguf ./build.sh kernels
```

### `tests/test_start.py`

What the product build (`out/permalloy`) says and how it exits on a wrong command line, a missing file or a port in use. No
model and no GPU. Build first: `./build.sh && python3 -I -B tests/test_start.py`.

### `tests/test_docs.py`

`python3 -I -B tests/test_docs.py` holds the documents to the code: every option and every `PERMALLOY_*` variable is described
and exists, the `fast` profile's values are the ones in the code, links and file names lead somewhere, tables have the
columns of their head. No model, no GPU, under a second.

## Tests that need the model

These scripts take the path of the model's first file.
Each one builds the product build first (`./build.sh`) and uses `out/permalloy`.
They start it with `--profile exact`, so that no lossy setting changes the results.

| Script | What it checks | What it needs besides the model |
|---|---|---|
| `tests/api.sh <model.gguf>` | The tokenizer and chat template against `tests/fixtures/oracle.json`, and the chat API end to end (`tests/api.py`) | `curl` and `python3`. Port 8794 must be free. |
| `tests/model.sh <model.gguf> [mlx-serve]` | The model's log-probabilities against mlx-serve on the same file (`tests/model.py`), then the vision tower against the reference in `transformers` (`tests/vision.py`) | A built mlx-serve: `~/code/mlx-serve/zig-out/bin/mlx-serve`, or the second argument. For the vision part, `numpy`, `torch`, `transformers` and `pillow` 13 or later in the `venv/` folder of that mlx-serve checkout. Port 8793 must be free. |
| `tests/bench.sh <model.gguf> [engine...]` | Speed against mlx-serve on the same file | `node`, llmprobe and mlx-serve. `LLMPROBE` and `MLX_SERVE` give their paths; without them the script looks in `~/code/llmprobe` and `~/code/mlx-serve`. Port 8795 must be free. |

`tests/faults.py` checks what a client gets when the GPU fails. It uses the bench build, whose `PERMALLOY_FAIL`
setting makes named forwards count as failed and overwrites the state of the conversation. It covers a failure
at the first token, in the middle and at the end of a reply, a forward that never ends, and 5 failures in a
row, which end the server. It runs at temperature 0 and 1. Run it once for each profile:

```sh
./build.sh bench
log=$(mktemp)
PERMALLOY_FAIL=$(python3 -I tests/faults.py --faults) ./out/permalloy-bench <model.gguf> --slots 2 --port 8794 --profile fast 2>"$log" &
python3 -I tests/faults.py 8794 "$log"
```

Start the script when the server has loaded. The server is gone after it.

`tests/ending.py` checks what `--conversations` keeps when the server ends at a bad moment: after a request that the GPU
failed, whose conversation is not saved while the others are, and while a client no longer reads its reply. It starts the
bench build itself, five times:

```sh
./build.sh bench
python3 -I tests/ending.py <model.gguf>
```

`tests/gen_oracle.py` makes `tests/fixtures/oracle.json` again from the model release's tokenizer.
It needs `tiktoken`. You need it only when the tokenizer or the chat template changes.

The servers that these scripts start listen on 127.0.0.1 only.
Each run of a script writes its logs to a new temporary folder, which it names at the start and leaves there.

## Copied drafts

`tests/copy_sim.zig` runs the slot's own loop over texts that give a file back changed (`tests/copy_texts.py`), with no
model and no GPU, and counts rounds, rows and time by kind of edit; the comment at its top has the commands. The forwards
cost what they took on an M5 Pro. Use it to compare rules, not as a speed of the engine.
`tests/copy_speed.py` asks a running server for the same kind of replies and prints tokens a second and wrong lines.
`python3 -I -B tests/test_copy_texts.py` tests both scripts without a model.

## Quality cost of the fast profile

`tests/quality.py` measures what the lossy parts of `--profile fast` and the lenient rule of `--accept 0.5` change, against the exact model.
It uses the bench build (`./build.sh bench`, `out/permalloy-bench`).
`python3 -I tests/test_quality.py` tests its arithmetic without a model, and `python3 -I tests/test_draft_head.py` the
files that `tools/draft_head.py` reads and writes.

| Command | What it measures |
|---|---|
| `tests/quality.py logits out/permalloy-bench <model.gguf> <ids file> [rows]` | The output head in q4_1 and the dense tiles, alone and together, against the exact model on the same tokens: how often the top token changes, how far its log-probability moves, and a lower bound of the KL divergence over the top 5. It loads the model four times, one after the other. |
| `tests/quality.py pq <server log>` | Lenient acceptance: for each verified draft, the total variation distance between the distribution the rule draws from and the model's own. The log comes from the bench build run with `PERMALLOY_PQLOG=1` and `--profile fast --accept 0.5` sampling at a temperature above 0. |
| `tests/quality.py rules <server log>` | On the same log: the exact rule, lenient 0.5, lenient with a cap on the distance (`PERMALLOY_LENIENT_TV`) and lenient only for drafts that the row gives a chance of 0.1 to 0.3 or more. For each: the chance that a draft stands, the distance from the model's draw, and the tokens a forward would bring against lenient 0.5. |
| `tests/quality.py widetwin <server log>` | Wide copy rounds against the row family: top-token changes and KL divergence per row. The log comes from the bench build run with `PERMALLOY_WIDE_TWIN=1`. |

The ids file holds token ids separated by spaces, for example from the server's `POST /tokenize`.
