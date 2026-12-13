# Mote

A small inference engine for one model, [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), on Apple Silicon. It opens as a coding agent in your terminal, or serves an OpenAI-compatible API.

![Mote terminal coding agent](docs/mote-tui.jpg)

Overnight, experiment, not for production use. Use [MLX-Serve](https://mlxserve.com) for real things.

```sh
brew tap ddalcu/mote https://github.com/ddalcu/mote
brew trust ddalcu/mote
brew install mote
mote
```

Or from source: `./build.sh release && ./mote`.

- Zig and Metal on system frameworks only: no MLX, no llama.cpp, no Python.
- Reads every GGUF quant unsloth ships, IQ1 to BF16, straight from the file. Blocks are decoded inside the Metal kernels.
- MTP speculative decoding, images, a prefix cache, tool calls and reasoning.
- A ~1 MB standalone binary: under 7,000 lines of Zig (~6,850, plus ~3,600 of Metal and generated tables) — for reference, a full inference engine is usually over a million lines of code — and it even includes a built-in terminal coding agent and Hugging Face downloader. A debug build takes a second.

## Requirements

- An Apple Silicon Mac on macOS 26 or later
- To build from source, nothing more: `build.sh` downloads Zig 0.17.1 into `.zig-toolchain/` the first time

Developed on an M5 Ultra and tested end to end on an M4 Max, a 16 GB M4 Mac mini, and a 32 GB M1 Pro (with dedicated M1/M2 kernel paths).

## Models

Run `mote` with no arguments and it looks for a Qwen4-35B-A3B pack in:

- `~/.mote/models`, `~/.mlx-serve/models`
- the Hugging Face cache and LM Studio's folders

It takes the largest pack that fits in memory. If there is none, it lists unsloth's 23 packs and ISTA-DASLab's 4 GSQ-RCO ones, marks which fit this Mac, and downloads the one you pick into `~/.mote/models` together with the vision tower. A download that stops picks up where it left off on the next run.

To try another pack, name it, or its first file:

```sh
mote models                  # every pack: which this Mac has, which fit; pick one to download
mote UD-IQ2_XXS              # that pack, downloaded first if this Mac does not have it
mote ~/models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

## Agent

`mote` starts a coding agent in the current directory. It has four tools: `read`, `write`, `edit` and `bash`. Commands run without asking, so start it where that is fine.

| Key | Does |
|---|---|
| Enter | send the message |
| Ctrl-J, Alt-Enter | break the line (pasted line breaks are kept) |
| Ctrl-A, Ctrl-E, arrows | move in the message |
| Ctrl-W, Ctrl-U | delete a word, delete to the start |
| Ctrl-C | stop a reply or a running command; clear the box |
| Ctrl-D | quit |

The border of the input box shows the pack, the tokens used of the context, the prefill rate and the reply's tokens a second, live while it comes. With stdin piped in, each line is a message and there is no box.

`/compact` replaces the conversation with the model's summary of it. A conversation past three quarters of the context is summarized on its own before the next reply, so a long session keeps going.

## Server

```sh
./mote --no-agent --port 8080
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | streaming or not, tools, `reasoning_effort`, `logprobs`, `stop`, `seed`, images as base64 data URLs |
| `GET /v1/models` | the loaded model |
| `POST /completion` | llama-server's token-id form; images as base64 data URLs in `multimodal_data`, one for each `<\|image_pad\|>` id of `prompt`, in order |
| `GET /health` | `images`: true when a vision tower is loaded |

One reply is generated at a time; other requests wait their turn.

## Options

| Option | |
|---|---|
| `--ctx N` | context in tokens; by default as many as the memory holds, 131072 at most |
| `--no-mtp` | no speculative decoding |
| `--no-vision` | do not load the vision tower: text only, and its 0.9 GB goes to context |
| `--mmproj <file>` | the vision tower, when it is not beside the model or one directory up |
| `--ple <file>` | optional override for a separate n-gram table (auto-resolved from `ngram/Qwen4-35B-A3B-ngram-*.gguf`) |
| `--no-agent` | serve the API instead of the agent |
| `--port N` | the API's port, 8080 by default |

## Memory

The GPU holds the pack's first shard. The second shard, the n-gram table, is read from disk as it is needed. A conversation takes about 26 KB of GPU memory a token of context: 3.4 GB at 131072. Without `--ctx`, mote fits the context to what is left of 80% of the GPU's working set after the weights, the vision tower, a prefill chunk and the conversations it keeps (the agent one, the server four), 131072 tokens at most. On a Mac with less memory the prompt is prefilled in shorter chunks (down to 512 tokens, 8192 where memory allows), which trades some prefill speed for memory.

On a 16 GB M4 with UD-IQ1_S, the agent gets 51K tokens of context (86K with `--no-vision`; filled to 75K, it still decodes at 36 tok/s), and the server, with its four conversations, 5K each (13K with `--no-vision`).

## Performance

Measured with `llmprobe@0.6.18` (`--ctx 8192 --runs 2 --rungs 0.5k,4k` for `UD-IQ1_S` / `GSQ-RCO-IQ2_S`, median of 3 runs for `Q8_0`):

### Qwen4-35B-A3B `UD-IQ1_S` vs `llama.cpp`

| Mac | Engine | Decode | Predictable | ~517 Prefill | ~4.3K Prefill | Short TTFT |
|---|---|---:|---:|---:|---:|---:|
| **M5 Ultra** (80c, 256 GB) | **mote (MTP)** | **276.4 tok/s** (2.45×) | **308.4 tok/s** | **6,463 tok/s** | **11,032 tok/s** (3.74×) | **37 ms** |
| | mote (`--no-mtp`) | 217.7 tok/s (1.93×) | — | 6,463 tok/s | 11,032 tok/s | 36.5 ms |
| | llama.cpp | 112.9 tok/s | — | 2,559 tok/s | 2,947 tok/s | 105.5 ms |
| **M1 Pro** (16c, 32 GB) | **mote (MTP)** | **46.9 tok/s** (1.40×) | **49.9 tok/s** | **339 tok/s** | **444 tok/s** (1.41×) | 456 ms |
| | mote (`--no-mtp`) | 41.0 tok/s (1.23×) | 40.6 tok/s | 342 tok/s | 450 tok/s (1.43×) | 450 ms |
| | llama.cpp | 33.4 tok/s | — | 326 tok/s | 315 tok/s | 396 ms |
| **M4 Mac mini** (10c, 16 GB) | **mote (MTP)** | **45.4 tok/s** (1.31×) | **51.9 tok/s** | **340 tok/s** | **392 tok/s** (1.29×) | 375 ms |
| | mote (`--no-mtp`) | 39.4 tok/s (1.14×) | 39.5 tok/s | 341 tok/s | 393 tok/s (1.29×) | 370 ms |
| | llama.cpp | 34.6 tok/s | — | 314 tok/s | 305 tok/s | 365 ms |

### Other quants

- **`GSQ-RCO-IQ2_S` (2.75 bpw, M1 Pro 32 GB):** **40.9 tok/s** decode with MTP (**43.9** predictable, **37.1** without MTP), **329–332 tok/s** prefill at ~517 tokens, and **436–440 tok/s** at ~4.3K tokens — still faster than `llama.cpp` running the smaller `UD-IQ1_S`.
- **`UD-IQ2_XXS` (M4 Max):** **115 to 128 tok/s** decode (**92** without MTP) and about **1,800 tok/s** prefill.
- **`Q8_0` (M5 Ultra):**

| | |
|---|---|
| Decode | 186 tok/s (141 without MTP) |
| Prefill, 10.4K-token prompt | 9,900 to 10,200 tok/s |
| First token, short prompt | 72 ms |
| First token, the same 10.6K-token prompt again | 11 ms |
| First token, 640×480 image | 0.15 s |
| First token, 1536×1536 image | 0.79 s |

## Tests

```sh
./build.sh test                 # every quant type on the GPU against the CPU reference
tests/api.sh <model.gguf>       # tokenizer, chat template, the API end to end, an agent task
tests/model.sh <model.gguf>     # logits against mlx-serve on the same file; the vision tower against transformers
tests/bench.sh <model.gguf>     # llmprobe's benchmark
```

`MOTE_TEST_GGUF=<model.gguf>` adds rows sampled from a real pack to the first. The last two need [mlx-serve](https://github.com/ddalcu/mlx-serve) and llmprobe. `MOTE_PROFILE=1` prints GPU time per kernel.

## Layout

```
src/       the engine, the API, the agent and its terminal box
kernels/   Metal sources, compiled when mote starts (it reads them from beside the binary)
tests/     the four scripts above and their fixtures
```

## Releases

Pushing a tag `vX.Y.Z` builds mote on GitHub Actions, attaches `mote-macos-arm64.tar.gz` to a release, and points `Formula/mote.rb` at it (`.github/workflows/release.yml`).

## License

MIT, see [LICENSE](LICENSE). Third-party work keeps its own license: [NOTICE](NOTICE) lists it, and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) has the Apache text.
