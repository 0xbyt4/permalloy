# Model files

This guide lists the files the engine needs to run Qwen4-35B-A3B, where to put them, and how much memory they
take. This repository holds no model weights. You download them [by hand](#download-the-files-by-hand), or
[let the engine do it](#if-you-give-no-model-path).

A *pack* is one quantized version of the model: its weights, in one or more files. A *shard* is one of these files.
Sizes on this page are in GB of 10^9 bytes. The engine prints GiB (2^30 bytes) and calls them GB, so its numbers are
about 7% smaller.

## The files

The setup that all published numbers were measured with uses three files:

| File | Bytes | What it is | Required |
|---|---|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | The model weights at about 3 bits each, a quant by the Deep Algorithms and Systems Lab at ISTA. | Yes |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | The n-gram embedding table (PLE in the names of the options and tensors). The model's second part. | Yes |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | 902,822,048 | The vision tower. It turns images into rows the model reads. | No: only for image input |

The total download is about 57.4 GB.

### The n-gram table: BF16 or Q8_0

The weights file says it is part 1 of 2. Part 2 is the n-gram table. The engine cannot load the model without
it: the load stops with `FileNotFound` and names the part it could not open.

The engine accepts two versions of the table:

- `Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21,760,487,616 bytes. The engine prefers this one when both are present.
- `Qwen4-35B-A3B-ngram-BF16.gguf`, 40,960,917,696 bytes.

All published numbers were measured with the BF16 table. The Q8_0 table was not measured. It is smaller, but
its speed and output quality with this engine are not known. The model card gives no results with it either.

## Where to put the files

Keep the repository layout of the model files. The engine looks for the parts beside the weights file:

```
<model dir>/
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
  mmproj-Qwen4-35B-A3B-BF16.gguf
  ngram/
    Qwen4-35B-A3B-ngram-BF16.gguf
```

The rules the engine follows (`src/gguf.zig`, `src/main.zig`):

1. Part 2 of the weights. If `...-00002-of-00002.gguf` is not beside part 1, the engine searches for a shared
   n-gram table. It looks in the directory of part 1, then one directory up. In each directory it tries
   `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, the same two names without
   `ngram/`, and then the `.gguf` file under `ngram/` whose name contains `ngram`. If several files match this
   last rule, the engine does not choose. It lists them and stops.
2. To name the table yourself, use `--ple <path to the table>`.
3. The vision tower. The engine uses the `mmproj*.gguf` file in the directory of the weights, or else one
   directory up. If one directory holds more than one `mmproj*.gguf` file, the engine lists them and stops.
   To name the tower yourself, use `--mmproj <path>`.
4. The trained draft head, which is optional. In the `fast` profile, the engine uses the file with the pack's name and
   `.head` beside part 1: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.head`, 33 MB. It gives 2 to 4% more tokens a second. Without
   the file, the pack's own draft head runs. [DRAFT_HEAD.md](DRAFT_HEAD.md) tells how to make it.

Start the engine with the path of part 1:

```
out/openmx <model dir>/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --port 8080
```

### If you give no model path

Without a `.gguf` path the engine searches these directories under your home directory, down to four levels:
`.openmx/models`, `.mlx-serve/models`, `.cache/huggingface/hub`, `.lmstudio/models`, `.cache/lm-studio/models`.
It takes the largest Qwen4-35B-A3B pack that fits the GPU memory.

If it finds none, it lists packs it can download and asks you on the terminal before it downloads anything.
Without a terminal it does not download and exits.

**Do not just press Enter at that question.** It suggests the largest pack that fits the GPU. On a Mac with 48 GB that is
`UD-Q6_K`, 51.8 GB to download, which was never run with this engine and leaves little memory for the conversation. Type
the number of the pack you want, or name it when you start:

```sh
out/openmx GSQ-RCO-IQ3_XXS
```

This takes the pack from the folders above if it is there. Otherwise it asks, downloads the measured weights and vision
tower with the Q8_0 n-gram table (38.2 GB in all), and starts the server. For the GSQ-RCO packs the downloader always
takes the Q8_0 table, not the measured BF16 one.

A download goes to `~/.openmx/models/` with `/usr/bin/curl`. If it stops, run the same command again. The engine
compares the size of each file, not its SHA-256: see [How to check the files](#how-to-check-the-files).

`out/openmx models` lists all packs, which of them fit and which are on your Mac. On a terminal it then asks which to
download; Enter downloads none. "Fits" counts the weights, the vision tower and 1 GiB more, not the copies that the
`fast` profile makes on an M5 ([README](../README.md#what-the-fast-profile-changes)).

## Where to get the files

The built-in downloader (`src/models.zig`) offers packs from two Hugging Face repositories:

- `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at revision `38e9fe264223145a2c0b52e77d569da0a1161e9f`: four GSQ-RCO
  packs. They share one n-gram table under `ngram/`.
- `unsloth/Qwen4-35B-A3B-GGUF` at revision `85a51187d937d87d799be9a10fa30732ee31432c`: 23 packs from UD-IQ1_S to
  BF16. In these packs the n-gram table is the last part of the pack. No unsloth pack was measured with this
  engine.

The rest of this section is about the GSQ-RCO repository.

- Model card: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF. It has the quality scores of each pack.
- Revision: at this revision the weights file is the measured file (same SHA-256). An earlier revision,
  `97be0ad8caca2bdc547333da095d8551bc8019c2`, holds a different weights file of the same size. The vision tower
  and both n-gram tables are the same files in both revisions. If you have weights from before 7 December 2026, the
  model card tells how to bring them up to date with a patch of 0.49 GB.
- The downloader also offers the packs IQ2_S, Q2_K_XL and IQ3_S. They have the sizes in `src/models.zig` at this
  revision. The repository holds more packs, which the downloader does not offer. None of these was measured with this
  engine.
- Makers and licence: Qwen4-35B-A3B is by the Qwen team (Alibaba Cloud), the GSQ-RCO packs by the Deep Algorithms and
  Systems Lab at ISTA, the other packs by Unsloth. All three state the Apache License 2.0 (read on 2026-12-25). Read the
  licence on the model card before you use the files. The makers have no part in openmx.

### Download the files by hand

These steps fetch the three measured files with `curl`, which macOS includes. They use the same address
pattern as the built-in downloader: `https://huggingface.co/<repository>/resolve/<revision>/<path in the
repository>`. The download is about 57.4 GB. A download that stops goes on where it stopped when you run the
same command again (`--continue-at -`).

1. Make the model folder and its `ngram/` folder, and go into the model folder:

   ```sh
   mkdir -p ~/models/qwen4-gsq-rco/ngram
   cd ~/models/qwen4-gsq-rco
   ```

2. Set the repository and the revision:

   ```sh
   BASE=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/38e9fe264223145a2c0b52e77d569da0a1161e9f
   ```

3. Download the weights, the vision tower and the n-gram table:

   ```sh
   curl --fail --location --continue-at - --output Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
       "$BASE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
   curl --fail --location --continue-at - --output mmproj-Qwen4-35B-A3B-BF16.gguf \
       "$BASE/mmproj-Qwen4-35B-A3B-BF16.gguf"
   curl --fail --location --continue-at - --output ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
       "$BASE/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
   ```

4. Check the files as described in [How to check the files](#how-to-check-the-files). Use
   `~/models/qwen4-gsq-rco` as `<model dir>`.

5. Go back to the folder of this repository and start the engine with the path of part 1:

   ```sh
   cd <the folder of this repository>
   out/openmx ~/models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --port 8080
   ```

The folder name `~/models/qwen4-gsq-rco` is an example. Any folder works, if the three files keep this layout.
The engine does not search `~/models` on its own, so always give the path of part 1.

## How to check the files

1. Compare the size of each file with the table above:

   ```
   stat -f '%z %N' <model dir>/*.gguf <model dir>/ngram/*.gguf
   ```

2. Compare the SHA-256 of each file with the list below:

   ```
   shasum -a 256 <model dir>/*.gguf <model dir>/ngram/*.gguf
   ```

| File | SHA-256 |
|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (not measured) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a` |

At load the engine also checks the file itself, as [Which files the engine runs](#which-files-the-engine-runs)
describes.

## Which files the engine runs

The engine runs one model: Qwen4-35B-A3B. It checks the file before it does any GPU work (`check` in
`src/model.zig`). A file passes when all of these hold:

1. The architecture (`general.architecture`) is `qwen4exp`.
2. Every tensor has one of these types: f32, f16, bf16, q4_0, q4_1, q5_0, q5_1, q8_0, q2_K, q3_K, q4_K, q5_K,
   q6_K, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_nl, iq4_xs. Other types, for example MXFP4 or
   the ternary types, are refused.
3. The `qwen4exp.*` metadata the engine reads is present: the layer, attention, state, expert and n-gram sizes.
4. These sizes are in the range the kernels run. Qwen4-35B-A3B's own values pass. Among the limits: at most 8
   query heads a key head, a head dim that is a multiple of 128, one compress ratio for all attention layers, and
   a state size that is a power of two from 32 to 512.
5. The tokenizer is `gpt2` with pre-tokenizer `qwen4`.
6. The file set holds `token_embd.weight` and the n-gram table `per_layer_token_embd.weight`, and the table's rows
   are as wide as the metadata says.

A refused file stops the load with one line that says why, then the error name. Examples:

```
unsupported model: architecture 'qwen3moe'; this engine runs Qwen4-35B-A3B ('qwen4exp')
unsupported tensor type 39 in blk.0.ffn_down_exps.weight
missing model metadata: qwen4exp.expert_count
unsupported tokenizer 'llama' (pre 'default'); this engine reads 'gpt2' with pre 'qwen4'
cannot read <model dir>/<name>-00001-of-00002.gguf (Truncated): the file is damaged or did not arrive whole; download it again
cannot open <model dir>/<name>-00002-of-00002.gguf (FileNotFound), and no n-gram table (ngram/*.gguf) beside it or one directory up; name the table with --ple
```

The tensor type is the GGUF type number. 39 is MXFP4 in ggml's numbering.

Only one file set was measured with this engine: the GSQ-RCO IQ3_XXS pack in the table above. Other packs that
pass the check should load, but none was run with this engine: whether they run, how fast, and with what output
quality is not known.

## Memory

The engine splits the files between GPU memory and the file cache:

- The GPU holds the weights file (all tensors of part 1) and, when it is used, the vision tower.
- The n-gram table stays on disk, mapped into memory. The engine copies only the rows a step needs. If the
  table fits in the GPU working set beside the weights, the buffers and the conversations, a background thread
  reads the whole table once after the load. Later rows then come from the file cache. If the table does not
  fit, or with `--no-warm`, the rows are read from disk when they are needed. The log says which.
- The engine aims to keep its GPU memory under 80% of the GPU working set that macOS reports. Without
  `--ctx`, it fits the context to the memory left after the weights, the vision tower and the conversations,
  up to 131,072 tokens and not under 4,096.
- To use less memory, give a smaller `--ctx`, `--slots 1` or `--no-vision`.

Measured on one machine only (M5 Pro, 48 GB, macOS 27), with the three files above: memory footprint 24.4 GB,
model load 14 to 25 s. The footprint will be measured again with its context size, slot count and profile
(see the README). No other Mac, memory size or model file was measured.

## Without the vision tower

The vision tower is optional. Without it the engine serves text only, and its startup line says `text only`.
The server then refuses a request that holds an image with status 400, and
`GET /health` reports `"images":false`.

- If no `mmproj*.gguf` is found, the engine starts in text-only mode.
- If a tower found beside the model belongs to another model, the engine prints a warning and starts in
  text-only mode.
- If you name a tower with `--mmproj` and it does not load, the engine stops with an error.
- `--no-vision` skips the tower even when it is present. This keeps its memory (about 0.9 GB) free.
