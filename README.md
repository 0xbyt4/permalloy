# permalloy

permalloy runs one language model, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), on your own Apple Silicon Mac,
and runs it fast. It is a local server with an OpenAI-compatible chat completions API: programs that can talk to such an
API can use the model without a cloud service. The model reads text and pictures, reasons and calls tools.

- **Speed.** Speculative decoding, copied drafts for text that the model gives back, and kernels for the matrix units of
  the M5. On an M5 Pro, a story came at 146 tokens a second, code at 182 and the turns of a coding agent at 191, with what
  you build and download here. See [Measurements](#measurements) for the conditions.
- **Small.** Zig and Metal on the system frameworks only: no Python, MLX or llama.cpp at run time. The engine reads GGUF
  files directly.
- **Local.** The server listens on 127.0.0.1 only. It connects to no other computer; only the optional model download does.

<img src="docs/images/speed.png" width="640" alt="Bar chart, tokens per second for five kinds of work. permalloy fast: 148 to 441. permalloy exact: 135 to 349. mote: 80 to 160. llama.cpp: 70 to 233. mlx-vlm: 48 to 52, with another model file.">

The chart shows the table in [Against other engines](#against-other-engines-2026-12-25): what was the same for every engine and
what was not is written there.

What to know before you start:

- It runs this one model and no other. It has no chat window and no terminal chat: you use it from another program.
- The default profile, `fast`, is lossy: it changes the model's output a little. `--profile exact` does not
  ([Profiles](#profiles)).
- One Mac was measured: an M5 Pro with 48 GB, on macOS 27. permalloy was tested on no other.

permalloy is built on [mote](https://github.com/ddalcu/mote), an open engine by David Dalcu (MIT License), and adds speed work
and fixes in the API and in image handling. [NOTICE](NOTICE) lists it and the other work that permalloy uses.

## Will it run on your Mac?

| | What you need | What is known |
|---|---|---|
| Chip | Apple Silicon | Measured on an M5 Pro only. The kernels for the matrix units need an M5; M1 to M4 take other paths. These were run on the M5 Pro only, where they gave the right results; no M1 to M4 was tested. |
| macOS | 27 is tested | macOS 26 is the first whose Metal has the language version that the kernels need (4.0). permalloy was not run on it, and some of the speed work needs macOS 27. |
| Memory | 48 GB is tested | The server used 23 to 25 GB there. For the model file below, the engine's own rule asks for a GPU working set (the part of the memory that macOS lets the GPU use) of about 22 GB. A Mac with 16 GB does not have that; there are smaller files, not measured. |
| Disk | 57.4 GB for the measured files | 38.2 GB with the smaller n-gram table, which was not measured. |
| Tools | Zig 0.17.1 exactly, and the Xcode Command Line Tools | [docs/BUILD.md](docs/BUILD.md) tells how to install both. |

You can check your Mac before you download a model: step 2 below. [docs/HARDWARE.md](docs/HARDWARE.md) has the details.

## Quick start

Run all commands from the folder of this repository.

1. Build the engine. This took 17 seconds on the test machine and makes `out/permalloy`:

   ```sh
   ./build.sh
   ```

2. See what your Mac can hold. This downloads nothing:

   ```sh
   ./out/permalloy models </dev/null
   ```

   Look for `GSQ-RCO-IQ3_XXS`, the model file that was measured, and whether it `fits`. On another chip than an M5, or
   another macOS than 27, also run `./build.sh kernels`: it tries many of the engine's kernels on your GPU, though not
   those for pictures, and needs no model.

3. Get the model files. [docs/MODELS.md](docs/MODELS.md#download-the-files-by-hand) has the commands for the
   measured set and how to check it. Put the files in one folder; the rest of this page calls it `~/models/qwen4-gsq-rco`:

   ```
   ~/models/qwen4-gsq-rco/
     Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   the weights, about 3 bits each (15,537,914,144 bytes)
     mmproj-Qwen4-35B-A3B-BF16.gguf                      the vision tower, for pictures; optional (902,822,048 bytes)
     ngram/Qwen4-35B-A3B-ngram-BF16.gguf                 the n-gram table; required (40,960,917,696 bytes)
   ```

   The n-gram table is the second part of the model. There is no other file named `-00002-of-00002`. The engine finds
   the table and the vision tower on its own when they lie as above.

   Or let the engine download: `./out/permalloy GSQ-RCO-IQ3_XXS` asks first, fetches 38.2 GB into `~/.permalloy/models` and
   starts the server. It takes the smaller Q8_0 n-gram table, which was not measured.

4. Start the server:

   ```sh
   ./out/permalloy ~/models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
   ```

   Wait for the line `permalloy: ... on http://127.0.0.1:8080/v1 (...)`. On the test machine this took 14 to 25 seconds,
   and 3 to 4 when macOS still had the files in memory.
   Until then, the API answers 503. Ctrl-C stops the server. It then forgets the conversations it held, unless you
   [keep them](#keep-conversations-across-restarts).

5. Send a request from another terminal window:

   ```sh
   curl -s http://127.0.0.1:8080/v1/chat/completions \
       -H 'Content-Type: application/json' \
       -d '{"messages":[{"role":"user","content":"Write a haiku about the sea."}],"reasoning_effort":"off"}'
   ```

   The answer is in `choices[0].message.content`. Without `"reasoning_effort":"off"` the model thinks first: the thought
   comes in `reasoning_content` and counts against `max_tokens`, so a small `max_tokens` can end the reply before the
   answer.

### Use it from another program

Give an OpenAI client the base URL `http://127.0.0.1:8080/v1` and any API key; the server reads neither the key nor the
`model` field. A container or another computer cannot reach the server, because it listens on 127.0.0.1 only.
The server makes one reply at a time. Other requests wait. [docs/API.md](docs/API.md) describes the endpoints, the request
fields and what is not supported, such as JSON mode.

### Keep conversations across restarts

The server holds what the model has read of up to 4 conversations in memory, so the next turn reads only what is new. After
a restart it reads the whole prompt again: 15 seconds for 32,768 tokens on the M5 Pro. With a folder of its own, it does not:

```sh
./out/permalloy <model.gguf> --conversations ~/Library/Caches/permalloy/conversations
```

- When you stop the server (Ctrl-C, `kill`, a logout, closing its terminal window), it cuts off the reply that runs,
  writes each conversation to the folder and ends. Another Ctrl-C, more than a second later, ends it at once; the files of
  the save before stay. `POST /slots/N/save` saves one at any time ([docs/API.md](docs/API.md#conversations-on-disk)).
  After a crash you have what was saved last.
- The next start with the same build, macOS, model files, context and options takes the conversations up. Any other
  start says that it does not, and leaves the files where they are.
- There is one file for each of the 4 conversation slots, so files of old builds do not pile up. **A file that was not
  taken up stays until its slot has a new conversation to save, which then takes its place.** The log says so. To try other
  options and keep your conversations, start without `--conversations` or with another folder.
- **The files hold your conversations**: the text as token ids, which anyone with the model file can read back, and what
  the model saw of the pictures. They are not encrypted. Only your account can read them (and an administrator). Time
  Machine leaves out a folder in `~/Library/Caches`, and macOS may empty it when the disk is short of space; one
  elsewhere can end up in your backups. A folder that is emptied while the server runs is written again by the next save.
- The files are large: 0.15 GB each, 0.21 GB more for every 8,192 tokens, and 0.07 GB for each of up to 21 saved states. A save
  that would leave less than 5 GB free on the disk is not made.
- To delete a conversation, call `POST /slots/N/erase`, which deletes that slot's file whoever wrote it (for a slot that
  this server has, see `--slots`), or stop the server and delete the folder.

Without the option the server writes nothing to disk.

Measured on 2026-12-25 on the M5 Pro and its internal disk, `fast` profile, the time for one conversation:

| Tokens | Read again without the option | Taken up at the start | Saved | File |
|---|---|---|---|---|
| 4,100 | 1.7 s | 0.04 s | 0.16 s | 0.32 GB |
| 32,772 | 15.1 s | 0.15 s | 0.17 s | 1.3 GB |
| 65,540 | 33.2 s | 0.25 s | 0.26 s | 2.5 GB |

At temperature 0, the replies after a restart were token for token those of the server that had not stopped, in both profiles: a next turn, a
branch from the middle and a conversation with a picture.

### If it does not start

The last lines that the server prints say why. The likeliest:

| Message | What to do |
|---|---|
| `Zig 0.17.1 is required; ...` | Install that version, or name it: `ZIG=/path/to/zig ./build.sh` |
| `cannot open ...-00002-of-00002.gguf (FileNotFound), and no n-gram table ...` | Put the n-gram table in `ngram/` beside the weights, or name it with `--ple` |
| `cannot read ... (Truncated)` | The download did not finish: run its command again |
| `port 8080 is taken by another program ...` | Stop that program, or choose another port with `--port` |
| `--conversations: ... is in use by another permalloy ...` | Each server needs its own folder |
| `not enough memory for this model with these options ...` | Close other programs; try a smaller `--ctx`, `--slots 1` or `--no-vision`; or take a smaller model file |
| `KernelCompileFailed` | The Metal of this macOS does not take the kernels: see [docs/HARDWARE.md](docs/HARDWARE.md) |

## Profiles

Select a profile with `--profile`:

| Profile | Output | Use it when |
|---|---|---|
| `fast` (default) | lossy | you want the measured speed |
| `exact` | that of the model file: its weights at their own precision, no shortcut; only the order in which floats are added may differ | you compare outputs, or want no change to them |

"Lossy" means that `fast` changes the probabilities of the next token a little.
[What the fast profile changes](#what-the-fast-profile-changes) lists each change with its measured size. `exact` is
slower: see [Measurements](#measurements), and [What the exact profile promises](#what-the-exact-profile-promises).

Both profiles use drafts, and both accept a draft by the exact rule, so drafts do not change the output distribution.
Three options trade more of it for speed, and are off unless you give them: `--accept` below 1, `--bend` and `--weights`.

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
| `--draft-rows 1\|2` | the rows of a decode forward. 1: no drafts. Both profiles set their own rows (up to 8) on an M5 with macOS 27, so there 2 has no effect. On M1 to M4 and before macOS 27, `exact` takes 2 (one draft a step) unless given, and drafts copied from the text may fill up to 6 rows |
| `--slots N` | conversations that the server keeps, 1 to 4; 4 unless given |
| `--conversations DIR` | [keep the conversations across restarts](#keep-conversations-across-restarts) in this folder; nothing is written unless given |

If you give no model path, or give a pack name in its place, the engine looks for the model in known
folders and, after it asks you on the terminal, can download one. Without a name it suggests the measured pack where the
GPU can hold it, else the largest that fits. [docs/MODELS.md](docs/MODELS.md#if-you-give-no-model-path)
tells which folders and which files.

[docs/SANDBOX.md](docs/SANDBOX.md) shows how to run the server under a macOS sandbox profile.

## Measurements

All numbers come from one machine, an M5 Pro with 20 GPU cores and 48 GB, on macOS 27, with the model
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS and the BF16 n-gram table. They are true only under the conditions given.

### What you build here, 2026-12-25

The product build and the three files of the quick start, nothing else. Tokens a second, measured with
[bench/bench.py](bench/) at temperature 1, `top_p` 0.95 and `top_k` 20, with thinking on (the default): the median of the runs
of two starts, and the lowest and highest.

| What the model writes | `fast` (default), 10 runs | `exact`, 6 runs |
|---|---|---|
| A short story, the first 512 tokens of the reply | 146 (139 to 154) | 134 (121 to 144) |
| A Python class with tests, the first 768 tokens | 182 (161 to 205) | 180 (163 to 192) |
| A bug found, explained and the file written again | 274 (244 to 330) | 238 (226 to 246) |
| Three turns of a coding agent, at 11,000 tokens of context | 191 (167 to 222) | 203 (183 to 218) |
| A file of 50 lines written again with one name changed | 425 (378 to 460) | 327 (305 to 351) |
| Prompt read, 13,706 tokens | 2,198 (2,176 to 2,263) | 2,243 (2,228 to 2,260) |

The rate of one build moves by 10% and more between two starts, so the two profiles are not shown apart in the code and the agent
rows. Text that repeats what is in the conversation comes faster, because the engine drafts it by copying. The memory footprint was
23 GB with `fast` and 22 GB with `exact` after these runs, as macOS's `footprint` prints it, and up to 25 GB in others. The default context is
115,712 tokens with `fast` and 111,616 with `exact` on this Mac, for each of 4 conversations. A trained draft head beside the model takes
memory too: 114,688 with `fast` then. To repeat it, start the server and run:

```sh
python3 -I bench/bench.py --url http://127.0.0.1:8080 --runs 5 --temperature 1 --top-p 0.95 --top-k 20 --out result.json
```

### Against other engines, 2026-12-25

The same requests to four engines on the same Mac on one day, one after the other. Tokens a second: all tokens over all time of 4
replies (2 where the engine makes no drafts), and the slowest and the fastest reply.

| | Story | Code | Bug found, file written again | File copied with one change | Coding agent | Prompt read |
|---|---|---|---|---|---|---|
| mlx-vlm 0.8.6, MLX 4-bit file | 52 (52 to 53) | 52 (52 to 53) | 52 (52 to 53) | 52 (52 to 52) | not run | not run |
| the same, n-gram table on disk | 47 (46 to 48) | not run | not run | not run | 48 (46 to 50) | 1,303 |
| llama.cpp b13710, no drafts | 67 (67 to 67) | 67 (67 to 67) | 68 (67 to 68) | 68 (68 to 68) | 67 (66 to 69) | 1,202 |
| llama.cpp b13710, its fastest drafts | 70 (67 to 75) | 84 (80 to 88) | 128 (123 to 140) | 233 (186 to 280) | 91 (87 to 95) | 1,116 |
| mote e1a6e36 | 80 (79 to 81) | 89 (81 to 95) | 126 (120 to 131) | 160 (160 to 160) | 95 (90 to 100) | 2,289 |
| permalloy 14e4a5b, `--profile exact` | 135 (127 to 141) | 200 (180 to 209) | 260 (252 to 269) | 349 (347 to 351) | 209 (200 to 234) | 2,301 |
| permalloy 14e4a5b, `fast` (default, lossy) | 148 (141 to 156) | 202 (184 to 219) | 266 (261 to 273) | 441 (435 to 445) | 233 (217 to 243) | 2,320 |

**Compare `exact` with llama.cpp and mote.** All three read the same two GGUF files, and none of them takes a shortcut that changes the
output on purpose. `fast` does ([Profiles](#profiles)), so a part of its lead is bought with a small change of the output.

The two rows of permalloy ran about five hours after the others, in both orders too, when `exact` had become faster. The rate of
one build on the same text moves by 10% and more from minute to minute, so read small differences with care: `fast` and `exact`
are not shown apart in the code column.

How they were set: every request asked for thinking, temperature 1, `top_p` 0.95 and `top_k` 20, without `min_p`; one request at a
time; a context of 32,768 tokens. For llama.cpp, six draft settings and two batch sizes were tried first, with other requests,
and the fastest taken. mote and permalloy ran with their defaults, without pictures. Every engine ran twice, the
second time in the opposite order, after the same pause.

What is not the same:

- The MLX file is another quantization: 4 bits and more a weight, against about 3 in the GGUF file. More bytes a token make it slower, and it
  may answer better. It holds no draft head, so mlx-vlm made no drafts. The row says what you get with that file, not
  which engine is better written.
- permalloy was tuned on this GGUF file, on this chip and with these prompts in view. Other files, other chips and contexts
  over 14,000 tokens were not compared.
- llama.cpp keeps the text for copies across requests. Its first replies in the copied file came at 186 and 217, the second ones at 280.
- At temperature 1 every engine writes its own text. The requests are the same bytes, the replies are not.

To repeat it, start one server at a time and send it the same requests:

```sh
llama-server -m WEIGHTS.gguf --ple NGRAM.gguf -ngl 99 -np 1 -c 32768 -fa on --jinja --cache-ram 0 --min-p 0 \
    -b 2048 -ub 2048 --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --port 8080
mote WEIGHTS.gguf --no-agent --no-vision --ctx 32768 --port 8080
./out/permalloy WEIGHTS.gguf --profile exact --no-vision --ctx 32768 --port 8080
python3 -m mlx_vlm.server --model MLX_FOLDER --enable-thinking --port 8080

python3 -I bench/bench.py --url http://127.0.0.1:8080 --runs 4 --temperature 1 --top-p 0.95 --top-k 20 --thinking on \
    --tag compare --out ENGINE.json
```

With one `--tag`, every engine gets the same bytes. For mlx-vlm add `--model MLX_FOLDER` to the last command: without it the
program takes the first model that the server lists.

### With the files that make it faster, 2026-12-23

Bench build, `fast` profile, with a trained draft head and `screen.proj` ([Files that make it
faster](#files-that-make-it-faster)). These are 16 other prompts (two sets of chat questions, code,
prose), up to 450 tokens each, with the same sampling. The rate is all tokens over all decode time. Do not compare a row
of this table with a row of the first.

| What | Tokens a second |
|---|---|
| Replies | 159.6 (two runs: 158.9 and 160.3) |
| of these: prose, the two sets of chat questions, code | 143, 148 and 153, 205 |
| Replies with `--weights` | 167.1 (two runs: 164.6 and 169.5) |
| Replies with `--weights` and `--bend 4` | 177.3 (one run) |

We did not measure any other Mac or memory size, the Q8_0 n-gram table, or any other model or quant. To compare two
machines or two builds, run `bench/bench.py` on each with the same options.

## What the fast profile changes

Four parts of the `fast` profile change the numbers that the model puts out. The first two, and the third before macOS 27, take a
shortcut; the rest is the rounding of sums. The KL divergence says how far: 0 is no change.

1. The output head runs in two stages on GPUs with matrix units and Metal 4.1 (macOS 27). A copy of the head at
   2 bits scores every token. Then the file's own head scores the best 2,048 again. Over 700 rows of logits the
   top-1 token was always that of the file's head, with a mean KL divergence of 2.4e-4. The copy takes 143 MB. On
   an M5 before macOS 27 the file's own head scores every token, in forwards of 3 rows or more with half activations
   (part 3). On M1 to M4 it does so without a change. The draft head uses the 2-bit copy too, with
   the best 32 scored again. It uses the file's head for the ids of the conversation that are not in its shortlist, and
   on other systems for all. This does not change the output distribution.
2. Wide copy rounds (text that the model gives back, up to 256 rows at a time) take the logits of their rows from the chunk
   path. They run only on GPUs with matrix units.
3. On GPUs with matrix units (M5, see [docs/HARDWARE.md](docs/HARDWARE.md)), the engine packs the large
   weights outside the expert banks a second time when it loads the model. Forwards of up to 8 rows run
   these weights on the matrix units. The sums are not bit-identical to those of the plain kernels, but
   they are close: a mean KL divergence of 7e-8 over 592 rows of logits. The copy takes about 1.3 GB of
   memory. `exact` does this too (below). On a system before macOS 27 (Metal 4.1), forwards of 3 rows or more run three of these weights
   on the `dense_tile` kernel instead. That kernel rounds the activations to 16-bit halfs, with a mean KL
   divergence of 1.3e-3 over 643 rows.
4. On GPUs with matrix units and Metal 4.1, the load lays out the IQ2 and IQ3 expert banks for them, in place of the file's
   order, with the same values. The GPU holds one copy, about 0.4 GB larger than the file's banks. The sums are added in another
   order: a mean KL divergence of 1.2e-5 over 1,600 rows of logits in forwards of 8 rows. `exact` does this too (below).

All four need the matrix units, so on M1 to M4 no part of `fast` changes the output distribution.

The other parts of the `fast` profile change only how many drafts run and where they come from. The engine verifies every
draft.

`--accept` with a value below 1 selects a lenient rule for the `fast` profile: more drafts stand and replies are faster, but
the output distribution changes. It was not shown harmless ([docs/TUNING.md](docs/TUNING.md#lenient-acceptance)).

## What the exact profile promises

`exact` uses every weight at the file's own precision, holds every draft to the exact rule and takes no shortcut. Only the order in
which floats are added may differ from one path to another.

- **The file's weights.** Every weight is used with the values the file gives it. On an M5 with macOS 27 (matrix units and Metal 4.1) the
  load lays the large ones out in another order, without a change of a value.
- **Activations are not cut down to 16 bits in the forwards that write the reply.** The matrix units multiply 16-bit halfs, so an activation goes in as
  two: its rounded value and what the rounding left out. Together they keep about 22 bits of it, where a 32-bit float
  has 24. At most 1 part in 4 million of an activation is lost, less than the rounding of the sums.
- **Every draft is held to the exact rule**, so drafts do not change the output distribution. A row's sums do not depend on
  how many drafts run beside it: at temperature 0 the reply is the same with drafts and without. Above it, a seed
  gives other tokens with drafts than without, from the same distribution.
  When a reply is the same again: [docs/API.md](docs/API.md#the-same-reply-again).
- **What is left is the order in which floats are added.** It differs between GPU generations too. Against the plain kernels
  on an M5 Pro, each forward from the same state, no best token changed: a mean KL divergence of 1.7e-7 over 4,000 rows of logits in
  forwards of 5 rows, and of 1.4e-5 over 1,600 in forwards of 8. Nearly all of the second is one row in which a near tie fell the
  other way. That row falls the same way when every activation stays a float and only the order of the sums changes.
- **Prompts** are read in chunks whose activations are 16-bit halfs, in both profiles. `exact` does not take logits
  from that path for text that the model gives back, as the wide copy rounds of `fast` do.
- **The conversation's keys and values** of the attention layers are kept as 16-bit halfs, in both profiles.

[docs/TUNING.md](docs/TUNING.md) lists every setting and the profile that sets it.
Settings in the environment are named `PERMALLOY_*`. The product build (`out/permalloy`) reads only four of
them; the bench build reads them all ([docs/TUNING.md](docs/TUNING.md#which-build-reads-what)).

## Files that make it faster

The `fast` profile runs without these files, and the repository does not hold them. The first two, made for the pack of the
quick start, are on [Hugging Face](https://huggingface.co/0xbyt4/permalloy-Qwen4-35B-A3B-speed-files), with the commands to get and
check them. The tools in `tools/` make them too. For `screen.proj` there is no guide yet: its tool needs inputs of the output head
that you would have to record yourself.

| File | Where | What it gives | Output |
|---|---|---|---|
| the trained draft head, `<pack>.head` | beside the weights; found on its own | 2 to 4% more tokens a second, more in some languages ([docs/DRAFT_HEAD.md](docs/DRAFT_HEAD.md)) | not changed |
| the dense weights at 4.3 bits, `*.owt` | anywhere; named with `--weights` | about 5% more ([docs/DENSE_WEIGHTS.md](docs/DENSE_WEIGHTS.md)) | lossy |
| the coarse output head, `screen.proj` | in the `kernels` folder; found on its own | 0.3 ms less a forward, of about 12 ([docs/TUNING.md](docs/TUNING.md#profile-settings), `PERMALLOY_SCREEN_FILE`) | lossy: a mean total variation distance of 2.0e-4 a token |

## Tests

These tests do not need a model file. [docs/TESTING.md](docs/TESTING.md) has the details.

```sh
./build.sh test      # unit tests
./build.sh kernels   # every quant type on the GPU against the CPU reference
./build.sh check     # both, the two builds and the Python tests; one summary line
```

## Layout

```
src/       the engine and the API
kernels/   Metal sources; the engine compiles them when it starts (it reads them from beside the binary)
tests/     kernel tests, checks in Python and the scripts that need a model
tools/     Python tools that make the files under "Files that make it faster"
sandbox/   profiles for `sandbox-exec`
docs/      guides: build, models, API, tuning, hardware, sandbox and testing
bench/     a measurement tool for any OpenAI-compatible server
```

## Credits

permalloy stands on the work of others:

- **[mote](https://github.com/ddalcu/mote) and [mlx-serve](https://github.com/ddalcu/mlx-serve)**, by David Dalcu: the engine that
  permalloy grew from, and the origin of its GGUF reader and many of its kernels.
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**, by the Qwen team: the model, its chat format and its tokenizer.
- **[The GSQ-RCO model files](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)**, by the Deep Algorithms and Systems Lab at
  ISTA: the 3-bit weights that everything here was measured with.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, by the ggml authors: the GGUF format, the quant types and their tables.
- **[MLX](https://github.com/ml-explore/mlx)**, by Apple, and **[oMLX](https://github.com/jundot/omlx)**, by jundot: the attention kernel
  for the matrix units.
- **[Transformers](https://github.com/huggingface/transformers)**, by Hugging Face and the Qwen team: the reference for the model's math.
- **[ds4.c](https://github.com/antirez/ds4)**, by its authors, **[regex](https://github.com/mrabarnett/mrab-regex)**, by Matthew Barnett, and the Unicode
  Character Database: the character classes of the tokenizer. **[Pillow](https://github.com/python-pillow/Pillow)**: the way pictures are resized.

[NOTICE](NOTICE) says which file owes what to whom, and under which license. The authors named here have not reviewed or endorsed
permalloy.

## License

MIT, see [LICENSE](LICENSE). permalloy keeps mote's copyright. One kernel and the encoder of the chat format come from work
under the Apache License 2.0. Third-party work keeps its own license:
[NOTICE](NOTICE) lists it.
