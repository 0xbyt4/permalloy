# The trained draft head

The model has a small extra block, the MTP head. It drafts the next tokens, and the model then checks several of them in
one forward. The head in the pack was trained for the model at full precision. In a pack of 2 to 3 bits the model gives
somewhat other probabilities, so fewer drafts stand.

You can train the head's dense weights (52 million) to the pack's own model. The result is one file of 33 MB beside the pack.

## What the engine does with the file

- In the `fast` profile, openmx looks for a file with the pack's name and `.head` in the pack's folder:
  `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.head` beside `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`.
- The file holds a SHA-256 of the pack's own head: names, types, shapes and data (64 KB of each expert tensor). If it is not
  the hash of the pack that you load, the engine does not use the file.
- If the file is missing, damaged or made for another pack, the pack's own head runs. One line of the log tells which head runs
  and why.
- The model still checks every draft. By the exact acceptance rule, the default, the head does not change the
  output distribution.

## What it gives

Measured on an M5 Pro with Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS at temperature 1, `top_p` 0.95 and `top_k` 20. The texts are held
out: no text or prompt was trained on. Both heads drafted 7 tokens at the places of the same texts in the engine. The rate
follows from the drafts, the profile's stop rules and the measured times of a forward by rows. The error is the standard
error over the texts.

| Held-out text | Pack's head | Trained head | Change | Tokens a forward |
|---|---|---|---|---|
| 11 replies, prose and code | 160.1 tok/s | 166.7 tok/s | +4.1% ± 0.7 | 2.38 to 2.45 |
| 8 replies to other kinds of prompts | 172.1 tok/s | 179.8 tok/s | +4.4% ± 0.8 | 2.51 to 2.64 |
| 12 turns of tool conversations | 224.6 tok/s | 229.6 tok/s | +2.2% ± 0.9 | 3.70 to 3.80 |

A pass of the head takes the same time as before (0.39 ms of GPU). With the lenient acceptance
rule at 0.5 (`--accept 0.5`) the output stays as near to the model's distribution as with the pack's head: 4.7 to 4.9%
total variation a token with both.

The training texts are 185 replies of the pack itself, 233,000 tokens: prose, explanations and code in several languages.
Nothing else was used: no text by people except the prompts, and no other model's text. The replies came from the `fast`
profile, so they carry its small deviations. The targets do not: they are the model's own probabilities at every token.
Three times the text gave next to nothing more (2.623 to 2.626 tokens a forward by the exact rule).

## Make the file yourself

You need the bench build, Python 3 with `numpy` and `mlx`, and 32 GB of free disk space for each million tokens of text
(16 KB a token). `tools/draft_head.py` does each step. Its `--help` lists the options.

1. Write a list of prompts as a JSON file. Keep some prompts apart for the held-out set.
2. Start the engine and let the model reply:

   ```sh
   python3 tools/draft_head.py texts prompts.json train.jsonl
   ```

3. Start the bench build with a file for the dump, then send the texts. The engine writes the model's state at each token.

   ```sh
   OPENMX_STREAMDUMP=3 ./out/openmx-bench <model.gguf> --profile fast 3>train.str
   python3 tools/draft_head.py streams train.jsonl
   ```

4. Stop the engine. Compute the targets:

   ```sh
   python3 tools/draft_head.py targets <model.gguf> train.jsonl train.str train.npz
   ```

5. Do steps 2 to 4 for the held-out prompts (`held.jsonl`, `held.str`, `held.npz`).
6. Train, first freely, then through the rounding to 4 bits:

   ```sh
   python3 tools/draft_head.py train <model.gguf> free.safetensors --data train --held held --streams train.str held.str
   python3 tools/draft_head.py train <model.gguf> head.safetensors --data train --held held --streams train.str held.str \
     --start free.safetensors --steps 150 --rounding 150 --rate 2e-4
   ```

7. Write the file beside the pack:

   ```sh
   python3 tools/draft_head.py pack <model.gguf> head.safetensors
   ```

On an M5 Pro the texts take about 25 minutes, the dump 2, the targets 2 and the training 15. The training takes 11 GB of
memory. Do not run it beside the engine.

The measured head differs from these steps in one point: its training started from the same head at 8 bits, taken from
the `mtp.*` tensors of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (revision `b2ba2a33a33b9885ec2795ad418bcf54735499d1`,
Apache-2.0), not from the pack's 4-bit head. `--start` takes such weights: a safetensors file with the names of the head's
tensors in the pack, without the block and `.weight`. The tool does not convert them.
