# Tuning variables

This page lists every `PERMALLOY_*` environment variable that the engine reads in `src/`.
Most of them are for measurement work. A normal user needs none of them: use `--profile` and the command-line
options in the [README](../README.md) instead.

## Which build reads what

The repository makes two binaries (see [BUILD.md](BUILD.md)):

- The **product build** (`src/main.zig`). It reads only the four variables in [Read by every build](#read-by-every-build).
  It ignores all other `PERMALLOY_*` variables.
- The **bench build** (`src/bench.zig`). It reads all variables on this page.
  It starts with the `exact` profile. For the plain kernels, with no weight packed, set `PERMALLOY_MX=none PERMALLOY_BANK_ONE=0`.
  With `--profile fast`, it starts from the values of the `fast` profile. A variable that is set replaces the
  profile's value, so you can measure the profile with one setting changed. `PERMALLOY_ROWS` replaces the whole
  list of row counts. `PERMALLOY_COPY` can only turn copied drafts on, so it has no effect with `--profile fast`.

The kernel tests (`tests/quants.zig`) read the variables of the bench build too.

## Words in the tables

| Word | Meaning |
|---|---|
| exact | The variable does not change the output distribution of the model. Drafts are verified, so draft settings change speed only. |
| lossy | The variable changes the output distribution. |
| no output effect | The variable prints data or changes thread or wait behaviour only. |

The `fast` column gives the value that `--profile fast` sets (`model.speed_profile` in `src/model.zig`).
"-" means that the profile does not set the variable.

## Read by every build

| Variable | Default | What it does | Output | `fast` |
|---|---|---|---|---|
| `PERMALLOY_NO_WARM` | unset | When set, the engine does not read the n-gram table into the file cache after the load. Unset: it does, but only where the table fits in the GPU working set beside the weights, the buffers and the conversations. Same as `--no-warm`. | no output effect | - |
| `PERMALLOY_NO_COPY` | unset | When set, the engine makes no drafts copied from the text. Same as `--no-copy`. | exact | - |
| `PERMALLOY_TIMING` | unset | When set, the engine prints where the time of each request goes, by kind of forward and per reply token, and the wall time of each phase of the load (`timing load:` lines; the line of the forwards' build also gives the kernels compiled and the time spent compiling them, summed over threads). It also runs an extra reference pass of the output projection, so it adds work. Each request also prints its verified drafts and those that came by the phase of the reply: the thought, the text and tool calls (`timing drafts by phase`). | no output effect | - |
| `PERMALLOY_PROFILE` | unset | When set, the engine prints the GPU time of each kernel. It runs every dispatch as its own command buffer, so it makes the engine slower. | no output effect | - |

## Profile settings

These variables set the same values that the `fast` profile sets. In the bench build they let you try other values.

| Variable | Default | What it does | Output | `fast` |
|---|---|---|---|---|
| `PERMALLOY_REPACK` | unset | Quantizes weights again at load. The value is `class=type` pairs separated by commas, for example `out=q4_1`. The classes are `hcup`, `hcdown`, `shexp`, `router`, `kv`, `idx`, `out` (the output head), `qkv` and `ssm` (linear attention), `q` and `attnout` (full attention). The type `i4` is the engine's own: 128 weights share one scale, and the matrix units read its 4-bit integers as they are. `i4s` is the same with a scale for each 32 weights. | lossy | - |
| `PERMALLOY_LAYER_PICKS` | unset | The experts per token by layer, the first entry that fits: `17:4,*:6` is 4 in layer 17 and 6 in the others. Forwards of up to 8 rows; a prompt's chunks keep the model's. | lossy | - |
| `PERMALLOY_LENIENT` | 1 | The share of the draft head's probability that a draft is held to when it is accepted. 1 is exact; a lower value accepts more drafts. It wins over `--accept`, the option of both builds for the `fast` profile. See [Lenient acceptance](#lenient-acceptance). | lossy below 1 | 1, or the value of `--accept` |
| `PERMALLOY_LENIENT_REPEAT` | 0 | A draft that continues a repeat of this many tokens or more is held to the exact rule, whatever `PERMALLOY_LENIENT` says. 0: never. | exact (it limits `PERMALLOY_LENIENT`) | 16 |
| `PERMALLOY_BEND` | unset | As `--bend`, over which it wins. `k`: a row draws from the distribution nearest the draft's that gives no candidate more than `k` times, or less than 1/`k` of, its chance under the model. The draft is then held to it by the exact rule. | lossy | - |
| `PERMALLOY_BEND_BELOW` | 1; 0.7 with `--bend` | The bend acts only on rows whose best candidate has less than this chance. With 0.7, digits and copied text keep the model's own distribution. 1: on every row. | limits them | - |
| `PERMALLOY_KEEP_REPEATS` | 2 | Under a bend, a candidate that would go on as the text did after the same last tokens, this many, keeps the model's own chance: the draft head likes a repeat more than the model does. 0: none does. | limits them | - |
| `PERMALLOY_LENIENT_TV` | unset | The most that a lenient row's draw may differ from the model's own distribution (total variation distance, 0 to 1). The lenient rule moves exactly as much probability as it adds to the chance that a draft stands; this caps that added chance on every row. Unset: no cap. When set, every lenient row draws one random number, so a run is not draw for draw the same as one without it, even at a large cap. | lossy, by at most this much a row (it limits `PERMALLOY_LENIENT`) | - |
| `PERMALLOY_MX` | unset | Weights that run on `mx_matvec` and `mx_hc` in forwards of 1 to 8 rows, where the matrix units multiply the weight's own 4-bit to 8-bit integers. `auto`: the weights, by row count, that ran faster so on an M5 Pro. `all`: every weight outside the expert banks that has a packed layout. Else: parts of weight names, separated by commas, where the part `auto` is the `auto` list (`none`: no weight has this name, so none). The load packs a copy of each weight with the same values, beside the original: 1.3 GB in the `fast` profile, 1.7 GB under `exact`, which packs the output head too. Needs matrix units and Metal 4.1 (macOS 27); without them the engine uses `PERMALLOY_TILE` and the plain matvec, without a message. | not bit-identical to the plain matvec: the numbers add up in another order, and an activation keeps about 22 bits. Mean KL 7e-8 from the plain matvec with `all` (592 rows of logits, no best token changed). A row's result does not depend on the number of rows as long as the same weights are packed (tests/quants.zig) | `auto` |
| `PERMALLOY_BANK` | unset | A row count. Decode forwards of that many rows and more read each expert once for all the rows that picked it, off a packed copy of the IQ2 and IQ3 expert banks (`kernels/mx_bank.h`, `mx_bank.metal`), which the matrix units multiply. The copy lies beside the file's banks (about 12 GB). `0`: no forward. | not bit-identical to the file's banks: sums in another order, and an activation keeps about 22 bits | - |
| `PERMALLOY_BANK_IQ2` | as `PERMALLOY_BANK` | The row count for the IQ2 banks alone, if `PERMALLOY_BANK` is set. | as `PERMALLOY_BANK` | - |
| `PERMALLOY_BANK_SPLIT_PAIR`, `PERMALLOY_BANK_SPLIT` | `8` (`4` for `iq2_s` at 8 rows), `4` | The simdgroups that share a row of the packed gate and up banks, and of the packed down banks. | sums in another order | - |
| `PERMALLOY_TILE` | unset | Parts of weight names, separated by commas. The matvec of these weights runs on the `dense_tile` kernel, which rounds the activations to halfs. Only on GPUs with matrix units (M5). | lossy (half activations; mean KL 1.3e-3 from the plain matvec over 643 rows of logits, 2 best tokens changed) | `attn_qkv_gate,attn_q.,output.weight` |
| `PERMALLOY_TILE_MIN` | 1 | The smallest number of rows of a forward that uses `dense_tile` for the `PERMALLOY_TILE` weights. | lossy with `PERMALLOY_TILE` (it decides which forwards use `dense_tile`) | 3 |
| `PERMALLOY_ROWS` | unset | Row counts separated by commas. Decode forwards run these row counts in turn (the token and its drafts). | exact | 8 |
| `PERMALLOY_CHAIN` | 0 | A step makes no more drafts when the chance that all its drafts come falls under this value. 0: off. | exact | 0.65 |
| `PERMALLOY_LEAST` | 0 | A drawn draft gets no row in the forward when the chance that the drafts before it come, times the head's best chance for it, is under this value. The head's distribution decides, not the draft. 0: off. | exact | 0.3 |
| `PERMALLOY_GPU_CHAIN` | 0 | Any other value: draws a step's drafts on the GPU, one pass of the MTP head behind another, with no wait of the CPU between them. Needs the head's shortlist and a temperature above 0. Requests with a bias that is no ban, or with a penalty that `PERMALLOY_SCREEN` runs the whole head for, keep the CPU's draws. Bans and slight penalties are not in the drafts' distribution: a draft that they rule out falls when it is checked. Takes about 135 MB, and 8 MB a conversation. Equal logits go by token id. Without `PERMALLOY_HEAD_SCREEN`, two runs with one seed can differ in one case: more than 1,024 ids of the shortlist are within 0.5 of the best logit. The ids that are kept then depend on which GPU thread is first. | exact (the distribution; a seed gives other tokens) | on |
| `PERMALLOY_SCREEN` | 0 | The most ids of a row that get an exact score: the trunk's output head runs in two stages in forwards of 1 to 8 rows. The first stage scores every id off a copy of the head at 2 bits, made at load. The second scores the best of them again with the model file's own rows, whatever `PERMALLOY_REPACK` says. An id the first stage misses keeps its coarse score. Ids that a request bans (`logit_bias` of `false`, at most 64) are taken out before the list is made. A presence or frequency penalty that takes at most 2 off a score, over at most 1024 tokens, runs on the listed scores. Requests that read other logits (log-probabilities, any other bias or penalty, no top-k value or no top-k stage in `samplers`) run the whole head. The coarse scores also count in the mass that a top-p ahead of the top-k takes its share of. Against the whole head, over 5,395 rows of prose at top_p 0.95, top_k 20 and temperature 1: with top-p first, 33 rows (6 in 1,000) kept other candidates; with top-k first, 6 rows. The distribution drawn from was off by a mean total variation distance of 1.0e-4 in both orders. Under a presence penalty of 1.5 over 20 tokens it was 9.0e-5 (5,081 rows, 26 with other candidates, top-p first). With one id banned it was 0.8e-4 (2,102 rows). With 13 ids banned, 12 of them among the most common tokens of the text, it was 1.4e-4 (1,951 rows), and 1.2e-4 on the same text without the bans. Needs matrix units and Metal 4.1. The load prints the size of the copy. 0: off. | changes the distribution | 2048 |
| `PERMALLOY_SCREEN_FILE` | `screen.proj` | With `PERMALLOY_SCREEN` (bench): a file in the kernels' folder (`tools/screen_file.py` makes it) with a projection of the activations to fewer dims (768), the output head's rows in those dims at 2 bits, and a constant for each id. The first stage then reads 54 MB, not 143. Missing, or, with a line at the load, damaged or made for another pack: every dim. A file named here that cannot be used ends the load. On an M5 Pro 0.31 ms less a forward (1,350 rows of prose, 1 to 8 rows a forward); against the first stage over every dim the draws differ by a mean total variation distance of 2.0e-4 with top-p first and 1.4e-5 with top-k first. | changes the distribution | - |
| `PERMALLOY_SCREEN_FULL` | unset | Any value: every dim though there is a file, to compare the two in one load (`PERMALLOY_AB`). | as without the file | - |
| `PERMALLOY_HEAD_SCREEN` | 0 | The most places of the MTP head's shortlist that get an exact score, up to 256. The first stage scores the shortlist off the copy of the output head that `PERMALLOY_SCREEN` makes. The second scores the best places again with the model file's own rows, and a draft is drawn from those alone. Needs `PERMALLOY_SCREEN` and an `PERMALLOY_DRAFT_SHORT` that is a multiple of 32. 0: off. | exact | 32 |
| `PERMALLOY_WAKE` | 1 | Polls for the end of a decode forward and of a draft on a shared event; for a forward it sleeps until the last millisecond. | no output effect | 1 |
| `PERMALLOY_AWAKE` | 30000 | A count of rounds (30000 take some 0.4 ms): the GPU gets that much idle work of one thread behind each decode forward and each run of drafts, so the next command buffer starts 0.06 ms sooner. Unset: only on GPUs with matrix units and 20 cores, where it was timed. A value turns it on on any GPU. If that work fails, the engine prints so and stops it. | no output effect | 30000 |
| `PERMALLOY_COPY` | unset | When set, a forward with a set row count takes its drafts from the text where the text repeats. | exact | on |
| `PERMALLOY_COPY_WINDOW` | 8192 | How far back, in tokens, the source of a copied draft may lie, for every copied draft (the fixed policy's one-row copies too, not only `PERMALLOY_COPY` rows). | exact | 1048576 |
| `PERMALLOY_DRAFT_SHORT` | 98304 | The MTP head drafts only over token ids below this value (and the special tokens). 0: over every id. Unset: the ids that the trained head's file lists, if it has a list and `PERMALLOY_SCREEN` and `PERMALLOY_HEAD_SCREEN` are on ([DRAFT_HEAD.md](DRAFT_HEAD.md)). | exact | 32768 |
| `PERMALLOY_DRAFT_SEEN` | 0 | The draft shortlist also holds up to this many ids above `PERMALLOY_DRAFT_SHORT` that the conversation already has. | exact | 2048 |
| `PERMALLOY_SEEN_FAR` | 2 | With `PERMALLOY_DRAFT_SEEN`: the head drafts over every id when more than this many ids in the last 64 tokens were new to the conversation. | exact | 8 |
| `PERMALLOY_BANK_ONE` | 0 | `1`: the load lays out every IQ2 and IQ3 expert bank of the trunk for the matrix units (`kernels/mx_bank.h`) in place of the file's, and every forward reads that one copy: the row family by `kernels/mx_bank_rows.metal` in few rows (`PERMALLOY_BANK_LANES`) and by `kernels/mx_bank.metal` in more, the chunks and wide rounds by `kernels/moe_gather.metal`. The GPU does not hold the file's banks. Only with matrix units. `0`: the file's banks as they are. | sums in another order, an activation keeps about 22 bits; chunks as without it | 1 |
| `PERMALLOY_WIDE` | 0 | The most rows of a wide copy round. 0: no wide rounds. At most 512. A round is as wide as the distance between the copy's breaks so far makes worth it. Each row keeps 1 MB of logits. Wide rounds need a GPU with matrix units. | lossy (the rows take their logits from the chunk path) | 256 |

Three parts of the `fast` profile are known to change the output distribution: the output head in two
stages, half activations on dense tiles (only where weights cannot run packed), and wide copy rounds.
The packed weights and the packed expert banks change the logits by rounding only. The `exact` profile uses them too, in forwards of every
row count (`attn_qkv_gate,shexp,ssm_out,attn_q.,attn_output,output.weight,hc_,eh_proj`, and the banks on the matrix units from 1 row on),
so that a row's bits do not depend on its drafts. It also sets `PERMALLOY_ROWS`, `PERMALLOY_CHAIN`, `PERMALLOY_LEAST`,
`PERMALLOY_GPU_CHAIN`, `PERMALLOY_COPY`, `PERMALLOY_DRAFT_SEEN`, `PERMALLOY_SEEN_FAR` and `PERMALLOY_HEAD_SCREEN` as `fast` does. Where the banks do not run packed (M1 to M4, before macOS 27),
`exact` runs the plain matvecs of the file's own blocks and makes one draft a step, up to 5 where the text is copied (`PERMALLOY_COPY_MAX`).
The sums of the plain matvecs on an M5: `PERMALLOY_MX=none PERMALLOY_BANK_ONE=0` in the bench build.
The other parts change only how many drafts
run and where they come from; the engine verifies every draft.

The product build uses `screen.proj` too, where it lies in the kernels' folder. Only another name (`PERMALLOY_SCREEN_FILE`)
needs the bench build. The repository holds neither the file nor a tool that writes the output head's inputs, from which
`tools/screen_file.py` makes it.

### Lenient acceptance

By default the engine accepts drafts by the exact rule. `--accept 0.5` made replies faster (measured 2026-12-22): 192.3 tok/s against 172.0 tok/s
with the exact rule, on prose and code (24 replies a side, trained draft head, M5 Pro). On 121 tasks with checkable answers
it solved 85 and the exact rule 92; on the 39 extraction tasks among them it solved 22 and the exact rule 30. This does not
prove harm, but the lenient rule was not shown harmless, so you must ask for it.

### Bending towards the drafts

`--bend 4` made replies 5.5% faster (standard error 1.4) on 32 prompts of mixed kinds and 3.7% (2.2) on code, against the
exact rule (M5 Pro, 2026-12-23). On 243 tasks with checkable answers, written out in free text, it
solved 158 and the exact rule 159. That rules out a loss of more than about 7 points, not a smaller one. Long thoughts and
tool calls were not tested. Use it in place of `--accept`, not beside it: the two were not measured together.

## Bench-only variables

The product build does not read these variables. They are for experiments: a setting that is off by default was slower or
worse where it was measured, or was never measured; its row says so where that is known.

### Drafting and scheduling

| Variable | Default | What it does | Output |
|---|---|---|---|
| `PERMALLOY_MAX_ROWS` | 0 | The most rows of a decode forward. 0: the number of slots. | exact |
| `PERMALLOY_ROOM_STEP` | 8192 | The steps in tokens in which a slot's per-token memory grows and shrinks. 0: every slot has the whole context's from the load on. | exact |
| `PERMALLOY_ROOM_MOST` | unset | For tests: a slot cannot grow past this many tokens, as if the memory were missing. | - |
| `PERMALLOY_MARK_INTERVAL` | 8192, or the context / 16 when that is more | Tokens between the periodic copies of a conversation's recurrent state (marks). A request that changes the conversation before its end (an edited or trimmed message) reads again from the last mark before the change, up to this many tokens minus 1 more than the change needs. Each mark holds `gdnState` + `histBytes` bytes (src/model.zig): about 66 MB for Qwen4-35B-A3B. A conversation keeps at most 16 of them, and 5 more near its ends: past that, those that lie closest together go. Marks are not counted in the load's memory budget. A prompt forward also ends at each mark, so a value below the chunk rows splits the prompt's chunks. 512 at least; 0 keeps the default. | not checked (the prompt's forwards split at other places) |
| `PERMALLOY_COPY_MAX` | 6 under `exact` where the banks do not run packed, else 0 | With no set rows (the `exact` profile on such a GPU), the most rows of a decode forward whose drafts are copied from the text, at most the number of slots. The head's drafts keep `--draft-rows`. 0: `--draft-rows`, the behaviour before this setting. The `exact` profile uses 6 in the product build too. Measured on an M5 Pro: replies that copy text came faster and byte for byte the same at temperature 0. | exact |
| `PERMALLOY_COPY_RESUME` | 0 | How a copied draft goes on where the reply changes the text it gives back (`src/copy.zig`). 1: the copy is followed past tokens that were changed, put in or left out, up to 64 tokens on, and still counts as a long one; drafts ride on the forward that runs the tokens behind a break again; and a wide round waits until a narrow one has shown that a doubtful copy goes on. 2: a change made before is drafted too where the source has the same tokens again, as with a name changed everywhere. 0: neither. Copied drafts are verified like any other. Simulated only (`tests/copy_sim.zig`), not measured on a model yet. | exact, as the copied drafts are; the width of a round can change its logits in the last bits (`PERMALLOY_WIDE`) |
| `PERMALLOY_REPLIES` | unset | When set, `/v1/chat/completions` puts a past reply into the prompt by the tokens the model made, where the message a client sends back renders to others (`[1,2]` in a call's arguments, `True`, a word spelled by other tokens than the tokenizer's). The slot then holds the whole reply. Without it, the rest of that reply is read again. An edited message renders as before. Not measured on a model yet. | the prompt differs from the reference's in those replies |
| `PERMALLOY_ROWS_ADAPT` | unset | When set, the rows that `PERMALLOY_ROWS` or the `fast` profile set are the most a decode forward takes. The engine fills only as many rows with the head's drafts as the measured draft rates and forward times pay for, and tries one row more every 16th step. The rates of rows it does not run go back toward their prior, so the count climbs back when the drafts come again. Where the text repeats and copy rows are on, the set rows stay. `greedy`: only for requests whose drafts are not drawn (temperature 0); any other value: always. Measured on an M5 Pro with the bench build and `--profile fast`, before the `greedy` value and the climb back: at temperature 0 prose was faster with it and copy was not slower; at temperature 1.0 copy and mixed were slower. The `fast` profile does not set it. | exact |
| `PERMALLOY_POLICY` | `fixed` | How a decode step chooses its number of drafts: `fixed` or `stepwise`. The product build always uses `fixed`. | exact |
| `PERMALLOY_SPEC` | on | `0` turns off speculative sampling above temperature 0. Greedy drafts then stand only when the row's own draw gives them. | exact |
| `PERMALLOY_MOE_SMALL_TILE` | 0 | The rows of an expert's tile in a short chunk (a prompt part of at most 768 rows with matrix units, else 256) and in a wide round: 8, 16, 32 or 64. Any other value: 0, the default (64 with matrix units, else 8). Tiles of 32 rows or fewer use simdgroup matrices instead of the matrix units. Not measured on a model yet. | not shown to be exact: the sums of a row may add up in another order |
| `PERMALLOY_WIDE_TM` | 64 | The rows of one tile of the output head in a wide readout, 8 to 64 in steps of 8. | exact |
| `PERMALLOY_ATTN_SPLITS` | 0 | The threadgroups that share the keys of one (KV head, row) in the decode attention, 2 to 64. 0: the count chosen from the GPU's core count (the largest power of two at or below cores / KV heads). | not shown bit-identical: the partial softmaxes add up in another order |
| `PERMALLOY_GDN_LAZY` | 1 | A decode forward keeps each row's update of the GatedDeltaNet state in a log, instead of the whole state after each row. The next forward applies the updates that stand. Copies of the state (marks, slots, wide rounds, prefill) apply them first. 0: each row writes the whole state. | bit-identical (tests/quants.zig) |
| `PERMALLOY_GDN_RANK` | unset | With `PERMALLOY_GDN_LAZY`, in forwards of 2 to 8 rows: the GatedDeltaNet step reads the state as its base plus the updates in the log, and does not add the updates into the state first. Unset: on in the `fast` profile, off in `exact`. 0: off. 1: on in both. | not bit-identical: the numbers add up in another order. Mean KL 4e-8 to 3e-5 in three runs of about 700 rows of logits, one best token changed in all |
| `PERMALLOY_BANK_RUNS` | 1 | `1`: the packed expert banks' pairs of a chunk of up to 768 rows, or of a wide round, go through `kernels/mx_bank_runs.metal`, 16 rows of an expert at a time. `2`: those of longer chunks too. `0`: all through `kernels/moe_gather.metal`. | sums in another order |
| `PERMALLOY_BANK_TILE` | 16 | The rows of one expert that a tile of `kernels/mx_bank_runs.metal` takes: 16, 32 or 64. More rows decode an expert with many rows fewer times, and keep more sums in registers. Not measured on a model yet. | sums in another order |
| `PERMALLOY_WIDE_PACKED` | 0 | `1`: a wide round multiplies the dense weights that `PERMALLOY_MX` packed, and the pack's own bf16 weights, as they are (`kernels/mx_wide.metal`, `kernels/mx_wide_hc.metal`). Without it each forward decodes every dense weight to halfs in memory first. `2`: chunks of up to 768 rows too. No more memory. Not measured on a model yet. | lossy as wide rounds and chunks are: half activations, but the weights as in the pack, not rounded to halfs |
| `PERMALLOY_BANK_LANES` | 3; 0 under `exact` | The most rows of a forward in which the lanes multiply a packed bank by themselves, 0 to 8; in more rows the matrix units do. | sums in another order |
| `PERMALLOY_ROUTER_BF16` | 1 | The load stores the router weights as `bf16` where the pack has them as f32 and each value stays the same bits. Other routers, and those that `PERMALLOY_REPACK` names, do not change. 0: the pack's own. | bit-identical (src/repack.zig checks each value) |
| `PERMALLOY_SPIN` | unset | Waits for a trunk forward by polling as well. | no output effect |
| `PERMALLOY_QOS` | unset | `ui`: the thread that runs forwards asks for the user-interactive QoS class. | no output effect |
| `PERMALLOY_SET_ON_QUEUE` | unset | Attaches the set of resident buffers to the command queue. The next command buffer then waits 5 to 370 ms about once a reply longer than four seconds. | no output effect |
| `PERMALLOY_ASK_ONCE` | unset | Asks for the set of resident buffers once, at the start, not every second. | no output effect |
| `PERMALLOY_EARLY` | 32 | The steps of a forward that go to the GPU in a command buffer of their own, first, so the GPU runs them while the CPU encodes the rest. `0`: the whole forward in one command buffer. Drafts of the MTP head always use one. The default was chosen on an M5 Ultra. | no output effect |
| `PERMALLOY_MIDDLE` | 0 | The steps that go to the GPU in one more command buffer behind those of `PERMALLOY_EARLY`, in a decode forward whose end is polled (`PERMALLOY_WAKE`). `0`: none. The steps ahead of the n-gram rows' are short, and without it the GPU can run out of work while the CPU encodes the rest: `between` in the `timing decode gaps` line. Not measured on a model yet. | no output effect |
| `PERMALLOY_ASIDE` | 0 | `1`: in a decode forward the MTP head's steps, which only add the forward's tokens to its history, run beside the whole readout, in buffers of their own, in place of behind parts of it: 5 to 9 barriers fewer a forward. Not measured on a model yet. | bit-identical by design: the same kernels on the same inputs |
| `PERMALLOY_STAGE_SERIAL` | unset | Copies a forward's n-gram rows before the forward is encoded. Unset: other threads copy them while the forward is encoded and its first layer runs. | no output effect |
| `PERMALLOY_NGRAM_READERS` | 64, or 0 where the engine reads the table in at the start (`PERMALLOY_NO_WARM`) | Threads that read a prompt's n-gram rows from the table's file, those of pages read before from its mapping. `0`: the CPUs copy every row from the mapping. The threads that fault pages of one mapping in wait for each other: 65,536 rows that are not in the file cache take 520 to 760 ms so and 156 to 195 ms by 64 readers (M5 Pro). | no output effect |
| `PERMALLOY_NGRAM_AHEAD` | 1 | While the GPU reads one chunk of a prompt, the readers of `PERMALLOY_NGRAM_READERS` bring the pages of the next chunk's n-gram rows into the file cache. `0`: they are read once the chunk is done, and the GPU waits for them. | no output effect |
| `PERMALLOY_READ_ROWS` | 24 with matrix units, else the rows of a decode forward | The most tokens left of a prompt that decode forwards read, up to 8 rows each, in place of a chunk forward. On an M5 Pro 12 tokens take 39 ms and not 66, 16 take 47 and not 66, 24 take 68 and not 73. | as between the decode and the chunk forwards |
| `PERMALLOY_GEMM_LONG` | 4096 | The values a row of a dense weight has from which on a chunk forward's tiles take 128 rows of it, not 64. `0`: 64 of every weight. `2048`: 128 of the wide weights too; not measured yet. | exact |
| `PERMALLOY_GEMM_BLOCK` | 0 | In a chunk of more than 768 rows: the rows that go over a dense weight together, tile by tile, before the next rows start on it. `0`: the grid's own order, in which every 64 or 128 rows read the whole weight from memory again. Try 512, 1024 and 2048. Not measured yet. | exact |
| `PERMALLOY_CHUNK_OVERLAP` | unset | `1`: chunk and wide forwards decode their dense weights into two buffers by turns, and decode the next weight beside the step before it. The second buffer has the size of the largest dense weight as halfs. Not measured yet. | exact |
| `PERMALLOY_MOE_LONG_TILE` | 64 | `128`: in a chunk of more than 768 rows a tile takes 128 rows of an expert, so an expert with more than 64 rows is decoded half as often. Not measured yet. | not shown to be exact |
| `PERMALLOY_PER_ONCE` | 1 | The MTP head's input projection reads its weight once for up to eight rows. `0`: once for each of a token's four rows. | exact |
| `PERMALLOY_TURNS` | unset | Letters: the settings that replies run under by turns, to compare them within one load. `s`: `PERMALLOY_STAGE_SERIAL`, `a`: the default, `g`: `PERMALLOY_GPU_CHAIN` (which must be set), `w`: that and `PERMALLOY_SPIN`, `r`: `g` with `PERMALLOY_CHAIN=0.65` and `PERMALLOY_LEAST=0.3`, a digit: `g` with that many tenths of `PERMALLOY_CHAIN`. | as the settings it takes |
| `PERMALLOY_DENSE_HALF` | unset | Decodes the dense weights that chunk and wide forwards multiply to halfs once, at load, with the same kernel, and keeps them. Those forwards then skip their per-forward decode. The load prints the size (`dense halfs: N weights, X MB`). The load keeps room for them (every dense weight of a block as halfs) before it fits the context, so the default context can be shorter. If the copies still do not fit, the load prints so and the setting stays off. Not measured yet. | exact |
| `PERMALLOY_FIT_WHOLE` | unset | Any value: the default context and the chunk's rows are fitted to all that the scratch takes (682 KB a chunk row and its fixed part), not to 585 KB a row alone. Where memory is short, a chunk gets fewer rows. Not measured yet. | exact |
| `PERMALLOY_WARM_ROWS` | the chunk's | The tokens of the first forward at load, at most a whole chunk (8,192 where the memory allows; it takes about 3.5 s of the load on an M5 Pro). Fewer: a shorter load; whether the first long prompt is slower then is not measured. | exact |
| `PERMALLOY_NO_UNITS` | unset | Any value: the trial of the matrix units at load counts as failed, and the process runs without them. | as on a GPU without matrix units |
| `PERMALLOY_WHOLE_HEAD` | unset | Any value: runs the whole head though `PERMALLOY_SCREEN` is set, to compare the two in one load (`PERMALLOY_AB`). | as the head's weight |

### Model changes

| Variable | Default | What it does | Output |
|---|---|---|---|
| `PERMALLOY_HEAD_PICKS` | the model's | The number of experts per token in the MTP head, when lower than the model's. The head only proposes: fewer experts change how many drafts stand. | exact |
| `PERMALLOY_DROP` | unset | Blocks the trunk leaves out, by kind and layer: `a3,m17` is the attention block of layer 3 and the MoE block of layer 17. | lossy |
| `PERMALLOY_PICKS` | the model's | The number of experts per token, when lower than the model's. | lossy |
| `PERMALLOY_PICK_MIN` | 0 | An expert whose routing weight is under this many 1024ths is left out. | lossy |
| `PERMALLOY_PICK_NORM` | unset | With `PERMALLOY_PICK_MIN`: the remaining routing weights are scaled to sum to 1 again. | lossy |
| `PERMALLOY_HEAD_FILE` | the pack's name with `.head`, beside the pack (`fast` only) | The file of an MTP head trained for this pack (`TrainedHead.parse`), or `0` for the pack's own head. A file that is missing, damaged or made for another pack leaves the pack's own head, with a line in the log. | exact (drafts are verified; with `PERMALLOY_LENIENT` below 1 it changes what the rule lets through) |

### Kernel layout

| Variable | Default | What it does | Output |
|---|---|---|---|
| `PERMALLOY_KERNELS` | `kernels/` beside the binary | The folder of the Metal sources. The kernel tests need it. | no output effect |
| `PERMALLOY_X_KB` | 160 | The most KB of activations that one launch of a plain matvec reads. A forward with more rows of them runs the matvec in even parts: the hyper-connections' projections from 8192 values, at 6 rows and more. 0: never in parts. Without Dynamic Caching (M1, M2) it has no effect. | exact |
| `PERMALLOY_GPU_GEN` | the GPU's | An older GPU generation, 13 (M1) to 16 (M4): the engine and the kernel tests take the paths of that GPU ([HARDWARE.md](HARDWARE.md#how-the-engine-tells-gpus-apart)). It checks the results of those paths, not their speed. A newer generation than the GPU's has no effect. | other kernels add in another order; as `PERMALLOY_NO_UNITS` |
| `PERMALLOY_BANK_RPT` | 8 on GPUs with matrix units and 20 cores in forwards of 2 rows or more, else 4 | The weight rows that one simdgroup takes in an expert bank without a pair (the down bank): 1, 2, 4 or 8. A value holds for all row counts. On GPUs without Dynamic Caching it has no effect. | no output effect (tests/quants.zig) |
| `PERMALLOY_MX_AHEAD` | unset | `1`: a packed weight's lanes load one step at a time, for all weights. Unset: the types and shapes that gained from two or four steps load that many (`mxAhead` in src/kernels.zig). | bit-identical |
| `PERMALLOY_MX_SGS` | 256 | The simdgroups that a packed weight's matvec has at least, by a split of the K dimension (at most 16 parts). | not bit-identical |
| `PERMALLOY_TILE_TM` | 8 | The rows that one `dense_tile` multiply takes. | not checked |
| `PERMALLOY_TILE_LO` | unset | A tile's rows run twice: as halfs, and as what the halfs left out. | not checked |
| `PERMALLOY_TILE_SPLIT` | 8 | The most simdgroups that split the K dimension of a `dense_tile` weight with few rows. | not checked |
| `PERMALLOY_TILE_WIDE` | 1024 | The most simdgroups of one `dense_tile` weight when K is split. | not checked |
| `PERMALLOY_TILE_UPS` | 2 | The 32-weight units of one `dense_tile` step. | not checked |

"Not checked" means that this page does not claim the result is bit-identical. These variables change how a
kernel adds its numbers, and nobody measured the effect for this page.

### Logs and evidence (printed to stderr)

| Variable | Default | What it prints or does | Output |
|---|---|---|---|
| `PERMALLOY_DRAFTLOG` | unset | A line per run of drafts (`draftrun`: how many came, then each draft's chance and the head's best), a line per run copied from the text (`copyrun`: how many came, how many were made), and one per verified draft of the head: its place, its chance, the head's best chance, whether it came, the place of the token that came among the head's candidates by chance (0: its best; -1: not among them) and that token's chance under the head. Above temperature 0 only: a greedy draft has one candidate. | no output effect |
| `PERMALLOY_PQLOG` | unset | A line per verified draft: p(draft), q(draft), the sum of min(p, q) and whether it stood. | no output effect |
| `PERMALLOY_CANDLOG` | unset | A line per picked token with the candidates it was picked from. | no output effect |
| `PERMALLOY_STREAMDUMP` | unset | A file descriptor number the caller has opened for writing. The load leaves the MTP head off, and each prompt chunk writes its tokens and the trunk's streams after the last block there as f16 (`Model.dumpStreams`): the head's inputs, for training one offline, and the last row's best candidates, to check them by. | no output effect (no drafts) |
| `PERMALLOY_INPUTDUMP` | unset | A file descriptor number the caller has opened for writing. Each prompt chunk writes every fourth input of its dense weights there as f16 (`Model.dumpInput`), about 540 MB for 1,024 tokens: what [tools/dense_weights.py](DENSE_WEIGHTS.md) rounds those weights to. | no output effect (slower) |
| `PERMALLOY_TWIN` | unset | Before each 2-row decode forward, runs the same rows as two 1-row forwards and compares the logits bit for bit. | no output effect (slower) |
| `PERMALLOY_SHARE` | unset | When set, each decode forward of 2 to 8 rows also counts, in each MoE layer, how many distinct experts its rows pick (a one-thread kernel, `kernels/moe_share.metal`). With `PERMALLOY_TIMING`, each request ends with a `timing share rows <m>` line for each row count: the layer-forwards, the mean distinct experts of `m` x 8 picks, `f` (the share of picks that go to an expert an earlier row of the same forward picked), and the histogram. The kernel adds GPU time to each forward it runs in; see the kernel tests for its cost. | exact (the count reads the picks; it writes only its own buffer) |
| `PERMALLOY_STALLS` | 0 | With `PERMALLOY_TIMING`: a `stall` line for each forward that waits this many milliseconds or more past its GPU time. The line gives the kind of forward, its rows, the wait, the time before the GPU started it, and what the system paged in, swapped in and decompressed while it waited, with this process's major faults. 0: off. | no output effect |
| `PERMALLOY_WIDE_TWIN` | unset | Before each wide round, runs its read-out rows on the row family and compares the logits. | no output effect (slower) |
| `PERMALLOY_SHORTCHECK` | unset | Runs each shortlist draft pass again over the full head and compares the two. With `PERMALLOY_HEAD_SCREEN` and `PERMALLOY_GPU_CHAIN`: the first pass of each run of drafts. It prints `chaincheck`, the count of candidates, `1` if they are the full head's best, the widest gap of a chance's logarithm, and the largest chance of a candidate that is missing. | no output effect (slower) |
| `PERMALLOY_TWICE` | unset | Parts of weight names, separated by commas; a part that starts with a block (`blk.3.ffn_gate_exps`) names that layer's weight only. In decode and draft forwards, the matvec or `dense_tile` of these weights is dispatched a second time with the same inputs and output. The extra GPU time of a forward (`PERMALLOY_TIMING`) is what these weights cost inside the forward, unlike `PERMALLOY_PROFILE`, which runs each dispatch alone. | no output effect (a second store of the same values) |
| `PERMALLOY_AB` | unset | Variants separated by `;`, each a list of `NAME=value` settings separated by spaces. Each decode forward also runs under every variant from the same state, in an order that turns. At exit of a request it prints the GPU time difference by rows with its standard error, and how many logit rows are not the same bits, with their mean KL, and how many rows keep other candidates at top_p 0.95, top_k 20 and temperature 1, in two orders of the sampler's stages, both with the request's bans and its presence and frequency penalties applied. Only variables that are read while a program is built or run have an effect. A pair of forwards without GPU times from Metal is left out and counted, as in `PERMALLOY_HEAD_AB` and `PERMALLOY_TIMING`. | no output effect (slower) |
| `PERMALLOY_AB_ROWS` | unset | With `PERMALLOY_AB`: any value: a line for each row of logits whose KL divergence from the plain forward's is over 1e-6. The mean over many rows is mostly that of a few. | no output effect |
| `PERMALLOY_FAIL` | unset | `<request>:<forward>` pairs: that decode forward of that request (0 is the first of the reply, `end` the last) counts as failed. `hang`: the sixth never ends. The state of the conversation is overwritten too. For `tests/faults.py`. | the request ends in an error |
| `PERMALLOY_STEP_AB` | unset | Settings as `PERMALLOY_AB`'s, changed every 8 steps of a reply. At exit of a request it prints, for each variant, the difference of a whole step's time (from the end of a forward to the end of the next, the drafts and every wait included) with its standard error. Only for settings read while a forward runs, as `PERMALLOY_WAKE` and, if set at the start, `PERMALLOY_AWAKE`. | no output effect |
| `PERMALLOY_AB_CHUNK` | unset | Any value: `PERMALLOY_AB` also runs a prompt's chunk forwards under every variant. It compares the logits of their last rows and reports them by size, in ranges that end at a power of two. | no output effect (slower) |
| `PERMALLOY_HEAD_AB` | unset | As `PERMALLOY_AB`, for the first pass of each run of the MTP head's drafts. At exit of a request it prints, for each variant, the GPU time difference and the chance that the draft stands against the trunk's next row, at exact and at lenient (0.5) checking, with their standard errors. The chance is for top_p 0.95, top_k 20 and temperature 1. It does not price the later drafts of a run. | no output effect (slower) |
| `PERMALLOY_WEIGHTS` | unset | As `--weights`, over which it wins, with more than one file: files, separated by commas, whose tensors replace the pack's: weights quantized offline (`otherWeights` in src/model.zig has the format). [DENSE_WEIGHTS.md](DENSE_WEIGHTS.md) tells how to make one. | lossy, as the files are |
| `PERMALLOY_PACK_OWN` | unset | `1` for all, or parts of weight names, separated by commas. These weights are the pack's own, not those of `PERMALLOY_REPACK`. For `PERMALLOY_AB`: what a repack gives. | as without the repack |
| `PERMALLOY_DIAG_SKIP` | unset | Leaves out the trunk steps (under `PERMALLOY_HEAD_AB`: the MTP head's) whose names have one of these parts, separated by commas. `=name` is the whole name; `+` before the list keeps only those steps. For `PERMALLOY_AB`: what a step costs in the running forward. | breaks the output |
| `PERMALLOY_DIAG_NOWAIT` | unset | Leaves out the barriers of the trunk (under `PERMALLOY_HEAD_AB`: of the MTP head). For `PERMALLOY_AB`: an upper bound of what they cost. | breaks the output |

### Sampling

| Variable | Default | What it does | Output |
|---|---|---|---|
| `PERMALLOY_DRY` | unset | `multiplier,base,allowed,open,close`: DRY repeat-penalty settings for requests that do not set `dry_multiplier`. | changes sampling like the request fields |

## Other variables

- `PERMALLOY_TEST_GGUF` is read by the kernel tests (`tests/quants.zig`), not by the engine. Set it to the first file
  of a model to add tests on real tensors.
