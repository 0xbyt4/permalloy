# openmx

openmx is an inference engine for one model, Qwen4-35B-A3B, on Apple Silicon Macs.
It serves an OpenAI-compatible chat completions API on your own machine.

openmx is built on [mote](https://github.com/ddalcu/mote), an open engine by David Dalcu (MIT License).
openmx adds speed work to it: a `fast` profile, wide copy rounds, and speculative sampling of
drafts above temperature 0. It also adds fixes in the API and in image handling.
[NOTICE](NOTICE) lists it and the other work that openmx uses.

- Zig and Metal on the system frameworks only. There is no Python, MLX or llama.cpp at run time.
- The engine reads GGUF files directly. The Metal kernels decode the quantized blocks.
- Speculative decoding (the model's MTP head and drafts copied from the text), images, a prefix cache,
  tool calls and reasoning.

## Requirements

- An Apple Silicon Mac. We measured openmx on one machine only: see [Measurements](#measurements).
  [docs/HARDWARE.md](docs/HARDWARE.md) tells what the engine assumes about M1 to M4 GPUs and how it
  divides the memory.
- macOS 27. This is the only version that we tested. We do not know the minimum version yet: the engine
  needs a Metal compiler that accepts Metal Shading Language 4.0.
- Zig 0.17.1, installed before you build. The build script does not download anything.
- The Xcode Command Line Tools, for the system frameworks and the linker.
  [docs/BUILD.md](docs/BUILD.md) tells how to install Zig.
- About 57.4 GB of free disk space for the model files.
- Enough memory for the model. On our test machine (48 GB), the server used 24.4 GB. This number will be
  measured again; see [Measurements](#measurements).

## Quick start

1. Build the engine:

   ```sh
   ./build.sh build
   ```

   The binary is `out/openmx`. [docs/BUILD.md](docs/BUILD.md) lists all build targets.

2. Get the three model files and put them in one folder. [docs/MODELS.md](docs/MODELS.md) tells you where
   to get them and how to check them.

   ```
   models/
     Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   the weights (15,537,914,144 bytes)
     mmproj-Qwen4-35B-A3B-BF16.gguf                      the vision tower (902,822,048 bytes)
     ngram/Qwen4-35B-A3B-ngram-BF16.gguf                 the n-gram table (40,960,917,696 bytes)
   ```

3. Start the server:

   ```sh
   ./out/openmx models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
       --mmproj models/mmproj-Qwen4-35B-A3B-BF16.gguf --port 8080
   ```

   The server listens on 127.0.0.1 only. Wait until the model is loaded. On our test machine, this took
   25 to 26 seconds. Until then, the API answers 503.

4. Send one request:

   ```sh
   curl -s http://127.0.0.1:8080/v1/chat/completions \
       -H 'Content-Type: application/json' \
       -d '{"messages":[{"role":"user","content":"Write a haiku about the sea."}],"max_tokens":512}'
   ```

[docs/API.md](docs/API.md) describes the endpoints and the request fields.

## The model files

The model needs three files:

| File | What it is | Where the engine keeps it |
|---|---|---|
| `...-00001-of-00002.gguf` | the weights, a community quant of about 3 bits a weight | GPU memory |
| `ngram/...-ngram-BF16.gguf` | the second part of the model: the n-gram table | on disk, mapped into memory; where the memory holds it beside the model, a background thread reads it once into the file cache after the load (`--no-warm` skips this) |
| `mmproj-...-BF16.gguf` | the vision tower, for images | GPU memory |

The n-gram table is required. Without it, the model does not load.
The engine looks for it beside the weights and one folder up, in an `ngram/` folder or without one.
The engine also accepts a Q8_0 table (`Qwen4-35B-A3B-ngram-Q8_0.gguf`) and prefers it when both are
present. We did not measure openmx with the Q8_0 table. [docs/MODELS.md](docs/MODELS.md) gives the full
lookup order.

The vision tower is optional. Without it, the engine serves text only. Use `--no-vision` to skip it and
give its memory to the context.

## Profiles

openmx has two profiles. Select one with `--profile`:

| Profile | Output | Use it when |
|---|---|---|
| `fast` (default) | lossy | you want the measured speed |
| `exact` | the model's own output | you need output that no speed shortcut changes |

"Lossy" means that the `fast` profile changes the output distribution of the model. Four parts of it do
this:

1. The output head runs in two stages on GPUs with matrix units and Metal 4.1 (macOS 27). A copy of the head at
   2 bits scores every token. Then the file's own head scores the best 2,048 again. Over 700 rows of logits the
   top-1 token was always that of the file's head, with a mean KL divergence of 2.4e-4. The copy takes 143 MB. On
   other systems the engine repacks the head to q4_1 when it loads the model. The top-1 token of the repacked head
   agrees with the top-1 token of the file's head 0.976 of the time. The draft head uses the 2-bit copy too, with
   the best 32 scored again. It uses the file's head for the ids of the conversation that
   are not in its shortlist, and the repacked head on other systems. This does not change the output distribution.
2. Wide copy rounds take the logits of their rows from the chunk path. They run only on GPUs with matrix units.
3. On GPUs with matrix units (M5, see [docs/HARDWARE.md](docs/HARDWARE.md)), the engine packs the large
   weights outside the expert banks a second time when it loads the model. Forwards of up to 8 rows run
   these weights on the matrix units. The sums are not bit-identical to those of the `exact` profile, but
   they are close: a mean KL divergence of 7e-8 over 592 rows of logits. The copy takes about 1.7 GB of
   memory. On a system before macOS 27 (Metal 4.1), forwards of 3 rows or more run three of these weights
   on the `dense_tile` kernel instead. That kernel rounds the activations to 16-bit halfs, with a mean KL
   divergence of 1.3e-3 over 643 rows.
4. On GPUs with matrix units, the load lays out the IQ2 and IQ3 expert banks for them, in place of the file's
   order. The GPU holds one copy, about 0.4 GB larger than the file's banks. In forwards of 4 to 8 rows the
   activations go into these products as 16-bit halfs, with a mean KL divergence of 1.2e-3 over 1,735 rows of
   logits. Smaller forwards and prompts keep their precision.

The other parts of the `fast` profile change only how many drafts run and where they come from. One of them is a
draft head trained for the pack, if its file is beside the weights ([docs/DRAFT_HEAD.md](docs/DRAFT_HEAD.md)). The engine
verifies every draft.

Both profiles accept a draft by the exact rule, so drafts do not change the output distribution. `--accept` with a value
below 1 selects a lenient rule for the `fast` profile: more drafts stand and replies are faster, but the output
distribution changes. It was not shown harmless ([docs/TUNING.md](docs/TUNING.md#lenient-acceptance)).

All numbers in [Measurements](#measurements) use the
`fast` profile. [docs/TUNING.md](docs/TUNING.md) lists every setting and the profile that sets it.
Settings in the environment are named `OPENMX_*`. The product build (`out/openmx`) reads only four of
them; the bench build reads them all ([docs/TUNING.md](docs/TUNING.md#which-build-reads-what)).

## Options

| Option | What it does |
|---|---|
| `--profile exact\|fast` | the profile; `fast` unless given |
| `--accept S` | the share of the draft head's probability that a draft is held to, above 0 and at most 1; 1 (the exact rule) unless given. Under `--profile exact` only 1 is allowed |
| `--bend K` | where the best token has a chance under 0.7, move the chances towards the draft's, to at most K times and at least 1/K of the model's own (4 is measured). More drafts stand; lossy, so off unless given. Not under `--profile exact` |
| `--weights FILE` | weights made for this model that replace its own ([docs/DENSE_WEIGHTS.md](docs/DENSE_WEIGHTS.md)): faster and lossy. None unless given. Not under `--profile exact` |
| `--port N` | the API port; 8080 unless given |
| `--ctx N` | the context in tokens, 1048576 at most; unless given, as many as the memory holds, up to 131072 |
| `--mmproj <file>` | the vision tower, when it is not beside the weights or one folder up |
| `--ple <file>` | the n-gram table, when the engine does not find it on its own |
| `--no-vision` | do not load the vision tower: text only |
| `--no-mtp` | no drafts from the model's MTP head |
| `--no-copy` | no drafts copied from the text |
| `--no-warm` | do not read the n-gram table into the file cache after the load, also where the memory holds it |
| `--draft-rows 1\|2` | the rows of a decode forward under `--profile exact`: 2 (one draft a step) unless given; drafts copied from the text may fill up to 6 rows; 1: no drafts. The `fast` profile sets its own rows (8), so there only 1 has an effect |
| `--slots N` | conversations that the server keeps, 1 to 4; 4 unless given |

If you give no model path, or give a pack name in its place, the engine looks for the model in known
folders and, after it asks you on the terminal, can download one. [docs/MODELS.md](docs/MODELS.md#if-you-give-no-model-path)
tells which folders and which files.

The server makes one reply at a time. Other requests wait.

[docs/SANDBOX.md](docs/SANDBOX.md) shows how to run the server under a macOS sandbox profile.

## Measurements

We measured openmx on one machine only:

- Machine: M5 Pro, 48 GB, macOS 27
- Date: 2026-12-20
- Model: Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS with the BF16 n-gram table and the vision tower
- Profile: `fast`, with the lenient acceptance rule at 0.5, which was the default at that time (now `--accept 0.5`). With
  the exact rule, today's default, replies are slower ([docs/TUNING.md](docs/TUNING.md#lenient-acceptance))

| What | Result |
|---|---|
| Thinking text | 119 to 123 tok/s |
| Answers | 111 to 114 tok/s |
| API chat requests with tool calls | 122 to 150 tok/s |
| An API tool call that writes a file again (copy drafting) | 492 to 520 tok/s |
| Prompt read | about 2,000 tok/s (prompt length not recorded; to be measured again, see below) |
| Model load | 25 to 26 s |
| Memory footprint | 24.4 GB (context size and slot count not recorded; to be measured again, see below) |
| An internal set of 30 hard single-answer tasks | 29 of 30, on two seeds |

We did not measure:

- any other Mac, or a Mac with less memory
- the Q8_0 n-gram table
- any other model or quant
- the `exact` profile

These numbers are true only under the conditions above. The record of these runs does not say whether the
engine's extra timing pass (`OPENMX_TIMING`) was on. We will measure again on the release build before the
first release.

Two rows of the table do not give all the conditions that change them. Before the first release, we will
measure them again on the release build and give these conditions with each number:

- Prompt read: the prompt length in tokens, the profile, and the quant of the weights. The read speed
  depends on the prompt length: a short prompt pays a fixed cost for each forward, a long one does not.
- Memory footprint: the context size (`--ctx`), the number of slots (`--slots`), the profile, the quant of
  the weights, whether the vision tower is loaded, and the counter that was read (footprint or resident
  size). The `fast` profile keeps a 2-bit copy of the output head (or a repacked one) and packed copies of the large weights, and the context and slots set the size of the
  caches.

To measure your own machine, use the tool in [bench/](bench/). It reports prompt read speed and generation
speed for five public workloads: prose, code, a tool call that copies a file, a long context, and a turn that
thinks, explains and calls a tool. The table
above was not made with this tool: it came from earlier runs with other prompts. Thus a result of
`bench/bench.py` and a row of the table are not directly comparable. To compare two machines or two builds,
run `bench/bench.py` on each with the same options.

## Tests

These tests do not need a model file. [docs/TESTING.md](docs/TESTING.md) has the details.

```sh
./build.sh test      # unit tests
./build.sh kernels   # every quant type on the GPU against the CPU reference
```

## Layout

```
src/       the engine and the API
kernels/   Metal sources; the engine compiles them when it starts (it reads them from beside the binary)
tests/     kernel tests and the scripts that need a model
docs/      build, models, API, tuning, sandbox and testing guides
bench/     a measurement tool for any OpenAI-compatible server
```

## License

MIT, see [LICENSE](LICENSE). openmx keeps mote's copyright. Third-party work keeps its own license:
[NOTICE](NOTICE) lists it.
