# The trained draft head

The model has a small extra block, the MTP head. It drafts the next tokens, and the model then checks several of them in
one forward. The head in the pack was trained for the model at full precision. In a pack of 2 to 3 bits the model gives
somewhat other probabilities, so fewer drafts stand.

You can train the head's dense weights (52 million) to the pack's own model. The result is one file of 33 MB beside the pack.

## What the engine does with the file

- In the `fast` profile, permalloy looks for a file with the pack's name and `.head` in the pack's folder:
  `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.head` beside `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`.
- The file holds a SHA-256 of the pack's own head: names, types, shapes and data (64 KB of each expert tensor). If it is not
  the hash of the pack that you load, the engine does not use the file.
- The file can name the ids that the head drafts over. Without such a list these are the ids below 32,768, and an id only
  tells how early the tokenizer made a token, not how common it is.
- If the file is missing, damaged or made for another pack, the pack's own head runs. One line of the log tells which head runs
  and why.
- The model still checks every draft. By the exact acceptance rule, the default, the head does not change the
  output distribution.

## What it gives

Measured on an M5 Pro with Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS at temperature 1, `top_p` 0.95 and `top_k` 20. The texts are held
out: no text or prompt was trained on. Both heads drafted 7 tokens at the places of the same texts in the engine. The rate
follows from the drafts, the profile's stop rules and the measured times of a forward by rows. The error is the standard
error over the texts.

| Held-out text | Rule | Pack's head | Trained head | Change | Tokens a forward |
|---|---|---|---|---|---|
| 11 replies, prose and code | exact | 149.1 tok/s | 155.2 tok/s | +4.1% ± 0.8 | 2.21 to 2.28 |
| | lenient 0.5 | 160.1 tok/s | 166.7 tok/s | +4.1% ± 0.7 | 2.38 to 2.45 |
| 8 replies to other kinds of prompts | exact | 159.4 tok/s | 166.1 tok/s | +4.2% ± 0.6 | 2.33 to 2.43 |
| | lenient 0.5 | 172.1 tok/s | 179.8 tok/s | +4.4% ± 0.8 | 2.51 to 2.64 |
| 12 turns of 3 tool conversations | exact | 206.5 tok/s | 209.7 tok/s | +1.6% ± 1.2 | 3.40 to 3.47 |
| | lenient 0.5 | 224.6 tok/s | 229.6 tok/s | +2.2% ± 0.9 | 3.70 to 3.80 |

A pass of the head takes the same time as before (0.39 ms of GPU). With the lenient acceptance
rule at 0.5 (`--accept 0.5`) the output stays as near to the model's distribution as with the pack's head: 4.7 to 4.9%
total variation a token with both.

The training texts are 185 replies of the pack itself, 233,000 tokens: prose, explanations and code in several languages.
Nothing else was used: no text by people except the prompts, and no other model's text. The replies came from the `fast`
profile, so they carry its small deviations. The targets do not: they are the model's own probabilities at every token.
Three times the text gave next to nothing more (2.623 to 2.626 tokens a forward by the exact rule).

### The list of ids

The table above is from before the list. The share of the model's chance that lies on ids the head cannot draft, on texts
that did not choose the list (the ids that the conversation already has are not counted: the head drafts them too):

| Text | Ids below 32,768 | The 32,768 most common ids |
|---|---|---|
| Chat, not in English | 20.3% | 1.7% |
| English chat | 7.5% | 3.8% |
| English prose and code | 6.2% | 3.3% |
| Tool conversations | 1.9% | 1.0% |

Where many new ids fall outside, the engine reads the whole output head for each draft. Such a pass takes three times as long.

The speed of the server with the same head, without and with the list, by the exact rule. Each prompt was sampled three times
with each, in the order old, new, new, old, old, new. The error is the standard error over the prompts:

| Replies | Ids below 32,768 | The 32,768 most common ids | Change |
|---|---|---|---|
| Chat, not in English, 8 prompts | 121.8 tok/s | 147.0 tok/s | +20.7% ± 1.2 |
| English chat, 8 prompts | 150.3 tok/s | 155.1 tok/s | +3.2% ± 1.0 |
| English prose, 8 prompts | 143.2 tok/s | 145.8 tok/s | +1.8% ± 1.0 |
| Code, 8 prompts | 175.2 tok/s | 180.5 tok/s | +3.0% ± 1.4 |

Eight tool conversations, sampled twice with each, gave 195.8 and 200.7 tok/s (+2.5% ± 3.3): no loss shown, and no gain.

The list was chosen from the model's own texts: 175 replies to prompts of mixed kinds, mostly English, 59 chat replies that
are not in English and 27 tool conversations. Other languages than these are hardly in it. Eight replies in two of them
show no gain and no loss (-1.4% ± 2.6).
A list of 65,536 ids was 3.1% slower on the replies that are not in English: a pass reads twice as many rows.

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
   PERMALLOY_STREAMDUMP=3 ./out/permalloy-bench <model.gguf> --profile fast 3>train.str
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
   python3 tools/draft_head.py pack <model.gguf> head.safetensors --ids english other tools
   ```

   `--ids` puts the list of the 32,768 most common ids into the file. Give one name, or several joined by commas, for each
   kind of text (`english.npz` and so on, from step 4). Every kind weighs the same. Use each language that you write in.

On an M5 Pro the texts take about 25 minutes, the dump 2, the targets 2 and the training 15. The training takes 11 GB of
memory. Do not run it beside the engine.

The measured head differs from these steps in one point: its training started from the same head at 8 bits, taken from
the `mtp.*` tensors of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (revision `b2ba2a33a33b9885ec2795ad418bcf54735499d1`,
Apache-2.0), not from the pack's 4-bit head. `--start` takes such weights: a safetensors file with the names of the head's
tensors in the pack, without the block and `.weight`. The tool does not convert them.

The pack's own head is nearly as good a start. After the same 300 steps on 80,000 tokens, without rounding, the overlap of
the head's and the model's probabilities on the 11 held-out replies is:

| Start | Draft 1 | Draft 2 | Draft 3 | Draft 4 | Draft 5 |
|---|---|---|---|---|---|
| The pack's head, not trained | 0.732 | 0.633 | 0.573 | 0.533 | 0.499 |
| Trained from the pack's head | 0.753 | 0.649 | 0.590 | 0.550 | 0.520 |
| Trained from the head at 8 bits | 0.754 | 0.652 | 0.593 | 0.555 | 0.527 |

To share a head that you trained, read
[If you share a file made from the weights](DENSE_WEIGHTS.md#if-you-share-a-file-made-from-the-weights) first. The measured head
comes from two works: the pack, and the 8-bit quantization by `mlx-community`, made with oMLX.

Do not leave out the second `train` command of step 6. Rounded to 4 bits without it, the head trained from the pack's own
falls from 0.753 to 0.740 at draft 1, more than half of what the training gave.
