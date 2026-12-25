# Dense weights at 4.3 bits

A pack gives its dense weights 5 to 8 bits: they are a small part of the file. For the speed of a forward it is the other
way round, because every forward reads all of them. `tools/dense_weights.py` writes them again in the engine's own 4-bit
layout (`i4s`: 256 weights as a half scale, eight signed bytes and 128 bytes of integers), which the matrix units multiply
as it lies in memory. The result is **lossy**; the table below has its cost.

What is rewritten: the hyper-connections' two matrices (8 bits in the pack), `ssm_out`, `attn_q`,
`attn_output` and GatedDeltaNet's projections where the pack has them at 5 or 6 bits. Those that it has at 4 bits stay: as
many bytes, and nothing is lost. Small weights at 16 or 32 bits (the router, the keys and values, the n-gram layer) go to 8.
The shared expert stays too, unless `--shared-expert` is given: it saves a tenth of a millisecond a forward and costs as much
as the hyper-connections, which save three times that.

## What it gives

167.1 tok/s against 159.6 with the pack's own weights: 16 fixed prompts, two runs each, a step 13.1 ms and not 13.8 (M5 Pro,
48 GB, 2026-12-23; the conditions are those of the [README](../README.md#measurements)). `--weights` needs the `fast` profile.

## Steps

You need the bench build and Python 3 with `numpy`.


1. Texts, as a JSON list of lists of 1025 ids. 48 texts of several kinds did 15 to 25% better than 12, by the output's
   error on texts left out.
2. The inputs. The dump takes about 540 MB a text:

   ```sh
   PERMALLOY_INPUTDUMP=3 out/permalloy-bench <model.gguf> --profile fast --no-warm 3>inputs.dump
   python3 tools/dense_weights.py inputs texts.json --url http://127.0.0.1:8080
   ```

3. The file (about five minutes on a CPU):

   ```sh
   python3 tools/dense_weights.py round <model.gguf> inputs.dump dense.owt
   out/permalloy <model.gguf> --weights dense.owt
   ```

   The bench build takes the same option, or `PERMALLOY_WEIGHTS` with several files. The file names the model's weights and
   not the pack: use it only with the model it was made from.

## What it costs

On 2,304 rows of hard tasks with checkable answers 82.2% were right against 82.9% (standard error 0.6): no loss shown, and a
small one not ruled out. The table is the finer measure.

The change of the loss (-log p a token, standard error in brackets) on 16 texts of 768 scored tokens each, none of them
among the texts above: ten that people wrote (manuals, source code, prose in two languages) and six that the model wrote.
The model's own texts are a harsher test of any change, because this pack wrote them.

| Weights | written by people | written by the model | KL |
|---|---|---|---|
| the same values in another type (the noise of the measure) | -0.002 (0.002) | -0.003 (0.005) | 0.019 |
| hyper-connections alone | +0.010 (0.005) | +0.032 (0.006) | 0.043 |
| all with the shared expert, without GatedDeltaNet's projections | +0.020 (0.006) | +0.058 (0.011) | 0.068 |
| all with the shared expert (`--shared-expert`) | +0.020 (0.006) | +0.059 (0.016) | 0.079 |
| **all without the shared expert (the default)** | +0.016 (0.005) | +0.057 (0.016) | 0.068 |
| the default without the hyper-connections | +0.006 (0.003) | +0.058 (0.012) | 0.057 |

For scale: on the same ten texts by people a 4-bit build of the model loses 0.009 less a token than this pack does, with a
different winner from text to text.

## What made the difference

Rounding to the nearest value, with a scale for 128 weights, made the pack unusable (KL 0.74 on another text). Two things did more than the search for the best rounding:

- **Sorted channels.** A few of the 256 channels inside a hyper-connection are 25 to 125 times larger than the rest. Their
  order is free, as long as the rows of `down` and the columns of `up` agree. Sorted by weight, a scale of 32 weights spans
  channels of like size. With a scale a 128 weights and no sorting the hyper-connections alone cost +0.159.
- **A scale a 32 weights** and not a 128: 4.3 bits for 4.1, at the same speed.

`up` and `down` of a hyper-connection, and the three matrices of the shared expert, belong together: never take one from
the file and the other from the pack.

## If you share a file made from the weights

This holds for the three files that the tools make: the dense weights (`*.owt`), the
[trained draft head](DRAFT_HEAD.md) (`*.head`) and the output head's projection (`screen.proj`). permalloy's MIT licence covers
the tools, not these files: their numbers come from the model's weights. This is a reading of the licence, not legal advice.

Qwen4-35B-A3B, the GSQ-RCO pack and the 8-bit head that the measured draft head started from are all under the Apache License
2.0. The licence allows changed versions to be shared. Its section 4 asks for these things:

1. A copy of the licence. The formats of the three files have no field for one, so put it beside them as `LICENSE`.
2. A clear statement that you changed the work: what the file was made from, with the revision, and what was done to it.
3. The copyright, patent, trademark and attribution notices of the source that concern your file. The model's `LICENSE` has
   "Copyright 2026 Alibaba Cloud". Neither the model, the pack nor the 8-bit head has a `NOTICE` file (seen 2026-12-25). Look
   again at the revision that you used.

The simplest terms for such a file are the Apache License 2.0 again. For your own changes the licence lets you choose
other terms, if you keep to the conditions above for the rest.

Text for the page beside the file, to be filled in:

> Made from Qwen4-35B-A3B by the Qwen team (Copyright 2026 Alibaba Cloud), in the quantized pack
> `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at revision ..., by ISTA's Deep Algorithms and Systems Lab. Both are under the
> Apache License 2.0, and so is this file. Changed: ... Not made, reviewed or endorsed by the authors of the model or the pack.

- `*.owt`: the change is that the dense weights are rounded again to 4 bits. Say that this is lossy, and which kinds of
  texts the rounding was fitted to.
- `*.head`: the change is that the MTP head's dense weights were trained further on the model's own replies and rounded to
  4 bits. If the training started from another file than the pack, name that file, its makers and its revision too.
- `screen.proj`: it holds a projection fitted to the output head and the head's rows in fewer dimensions at 2 bits. Whether that is a changed
  version of the weights in the licence's sense is open. The same steps answer it either way.

The licence gives no right to the names of the model or its makers, except to say where the work comes from. Do not name a file so that it looks
like a release of theirs.
