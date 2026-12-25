# Hardware

## Will it run on your Mac?

- **M5, macOS 27, 48 GB:** the machine that everything was measured on is an M5 Pro with 20 GPU cores.
- **Other M5:** the same paths, but for two that run only on exactly 20 GPU cores. Not tested.
- **M1 to M4:** other paths, without the matrix units and most of the speed work on them. Not tested on such a Mac. These
  paths come from [mote](https://github.com/ddalcu/mote), whose README reports runs on an M1 Pro, an M4 and an M4 Max;
  permalloy has changed since it left mote.
- **macOS 26:** the first version whose Metal has the language version 4.0 that the kernels are compiled as. mote asks for
  macOS 26 or later. Not tested with permalloy. On an M5 the packed weights, the packed expert banks and the two-stage output
  head need macOS 27.
- **macOS 15 and older:** the kernels cannot compile, by the versions in Apple's headers.
- **Memory:** `out/permalloy models </dev/null` prints what the GPU of your Mac can hold and which packs fit. It needs no
  model. By that rule the measured pack needs a GPU working set of about 22 GB: its weights, the vision tower and 1 GiB,
  under 80% of the working set. macOS sets the working set, below the size of the memory. So a Mac with 16 GB
  cannot hold this pack, and one with 24 GB probably cannot; a smaller pack may fit.

If you try permalloy on another Mac, see [How to check a new Mac](#how-to-check-a-new-mac).

The rest of this page is for people who work on the engine. It lists what the code assumes about the Mac it runs on. Each
row names the file, and the function or constant in it, that holds the assumption.

**Verification status:** every row of every table is verified on an M5 Pro with 48 GB of memory only. No other Mac, GPU
generation or memory size has been tested. The columns "M1 to M4" and "16 to 32 GB" describe what the code does
there, read from the source. They are not measurements.

## How the engine tells GPUs apart

The engine reads the GPU family name from Metal (`MTLDevice.architecture.name`, for example `applegpu_g17s`) and
takes the number after `gpu_g` as the generation (`Device.gpuGen` in src/metal.zig). The code comment maps 13 to M1,
14 to M2, 15 to M3, 16 to M4 and 17 to M5. Two flags come from that number:

| Flag | Rule | Source |
|---|---|---|
| `dynamicCaching` | generation 15 or higher (M3 on) | src/metal.zig `dynamicCaching` |
| `matrixUnits` ("nax") | generation 17 or higher (M5 on), until their trial at load fails (see [Checks at load](#checks-at-load)) | src/metal.zig `matrixUnits` |

If the name has no `gpu_g` in it, the generation is 0. The engine then takes the M1/M2 paths (no Dynamic
Caching, no matrix units).

## Assumptions

### Operating system and Metal

| Assumption | Source | M1 to M4 |
|---|---|---|
| Kernels are compiled from source at load with Metal Shading Language 4.0 (`MTLLanguageVersion4_0`, for tensor ops). A macOS whose Metal compiler does not accept 4.0 fails at the first kernel with `KernelCompileFailed`. Apple's headers give 4.0 to macOS 26 and later; permalloy was not run there. The kernels whose names start with `mx_` need 4.1 (macOS 27) and are used only there. | src/metal.zig `library`, `metal41`; src/kernels.zig `compile` | Same rule on every GPU |
| Kernels compile with safe math (`MTLMathModeSafe`). | src/metal.zig `library` | Same |
| The kernels gemm, gdn_scan, hc_tile, moe_gather and vis_attn use `mpp::tensor_ops::matmul2d` (`MetalPerformancePrimitives`) and run on every GPU: the first four in chunk (prompt) forwards, vis_attn for every image. The code expects these tensor ops to run on GPUs without matrix units, with a run of 2 elements a lane (`RUN`). There moe_gather multiplies with simdgroup matrices, but still includes the header. attn_tile, dense_tile and the `mx_` kernels use tensor ops too, but run only with matrix units. | kernels/model.h `RUN`; src/kernels.zig `run`, `gemm`, `moeGather`; src/model.zig `gdn`, `hcRead`; src/vision.zig `encode` | Untested: if tensor ops do not compile or run on an older GPU, prompt reading and image input fail there |
| Buffers are kept resident with `MTLResidencySet` when the class exists; a thread renews the request every second. The set is not the command queue's: on a queue it held the next command buffer back for 5 to 370 ms about once a reply. Without the class the engine runs without it. | src/metal.zig `Device.init`, `stayResident` | Same |
| The GPU core count comes from the IOKit registry (`AGXAccelerator`, `gpu-core-count`). If the registry does not say, the count is 0. The decode attention then uses the minimum of 2 splits a KV head. | src/metal.zig `cores`; src/model.zig `attention` | Fewer cores give fewer splits (clamped to 2..64) |
| Weights are memory-mapped and wrapped as no-copy Metal buffers. Windows are cut to `maxBufferLength`, rounded down to the page size, which is read at run time. | src/gguf.zig `mapFile`; src/model.zig `wrapShards`; src/metal.zig `bufferNoCopy` | Same |
| The SIMD width is 32. | src/kernels.zig `SIMD_WIDTH` | Same on all Apple GPUs (assumption of the code) |
| CPU work that runs in parallel goes through GCD's `dispatch_apply`, which spreads it over the CPUs that macOS gives it. | src/os.zig `parallelFor` | Fewer cores give fewer parallel workers |

### Checks at load

- Each step of a forward must bind every buffer that its kernel declares. If one is missing, the load fails with
  `KernelBufferUnbound` and prints the kernel and the index.
- Each step's threadgroup must be within what this GPU allows for that kernel, in threads and in threadgroup memory. If
  it is not, the load fails with `KernelTooLarge`. Two kernels have a replacement and do not fail the load: `gdn_rank`
  (then `gdn_step`) and `draft_pick` (then the CPU draws the drafts).
- On a GPU with matrix units, the engine runs one small product of each form that uses them and compares it with the
  plain kernel (src/units.zig). If one differs, it prints one line and does not use the matrix units in that process.
  If only a packed expert bank differs, it leaves the packed banks alone and reads the file's.

### The older paths, run on an M5

The bench build takes the paths of an older GPU when `PERMALLOY_GPU_GEN` gives its generation. On 2026-12-25 an M5 Pro ran them, `exact` profile:

- The kernel tests pass for 17, 15 (M3) and 13 (M1). 11 and 12 of the 47 are left out there, nearly all of them for the matrix units.
- 5,060 tokens, each forward from the same state as on 17: the best token was the same in every row. The mean KL divergence was 9e-9 on
  15 and 8e-11 on 13.
- The same tokens in a run that carries its own state on: another best token in 1.2% of the rows on 15 and 1.5% on 13. The paths of 17 give
  1.0% and 1.1% against themselves when only the split of the attention changes. So it is rounding that grows along
  the text, and not a fault of the older paths.

This says that the kernels compute the right numbers. It does not say how an older GPU, its driver or its memory behaves, or how
fast it is.

### Kernel choice by GPU generation

| Assumption | Source | M1/M2 (gen < 15) | M3/M4 (gen 15-16) |
|---|---|---|---|
| Plain matvecs: without Dynamic Caching, K-quant weights use the coalesced 16-lanes-a-block kernel and wide batches split rows across the grid, because of L1 thrash and register spills (code comment). | src/kernels.zig `matvec` | Coalesced and split paths | Same paths as M5, except the matrix-unit rules below |
| Activation rows of the column-major matvec walk: 1 with matrix units, else 2. | src/kernels.zig `matvec` | 2 | 2 |
| Plain matvecs whose rows of activations come to more than 160 KB run in two launches: the hyper-connections' projections from 8192 values, at 6 rows and more. One launch read the rows from memory again for each weight row on the M5 Pro. Without Dynamic Caching each row is a threadgroup of its own already. | src/kernels.zig `rowsAtOnce`, `X_BYTES` | Off | On; the size is the M5 Pro's |
| Split of K across simdgroups for low-N, high-K matvecs and 1 weight row a simdgroup: matrix units only. | src/kernels.zig `matvec` | Off | Off |
| Down banks of `IQ3_S` and `IQ2_S` read an expert once for every two rows that picked it, from 3 rows on (`matvec_share`): matrix units and 20 cores, where it was timed. | src/kernels.zig `sharesBank` | Off | Off |
| Hyper-connection read packs wide K-quant units: Dynamic Caching only. | src/kernels.zig `hcMix` | Off (UNIT32 slices) | On |
| Dequantize threadgroup size: 1024 threads on M3/M4 for non-coalesced types, else 256. | src/kernels.zig `dequantHalf` | 256 | 1024 or 256 |
| The conv step runs inside the matvec for small forwards: Dynamic Caching only. | src/model.zig `gdn` | Off | On |
| Decode attention: `attn_tile` (tensor ops) with matrix units, else `attn_walk`. | src/model.zig `attention` | attn_walk | attn_walk |
| MoE chunk tile: 64 rows with matrix units. Without them, 32 rows (8x8 simdgroup matrices), and 8 rows in short chunks. | src/model.zig `program`; src/kernels.zig `MOE_TILE_ROWS`, `MOE_SIMD_TILE_ROWS`, `MOE_SMALL_TILE_ROWS` | 32, 8 in short chunks | 32, 8 in short chunks |
| Short-chunk limit: 768 rows with matrix units, else 256. | src/model.zig `nax_small_chunk_rows`, `small_chunk_rows` | 256 | 256 |
| Packed weights (`PERMALLOY_MX`, `mx_matvec`, `mx_hc`; in both profiles, under `exact` for every row count): matrix units and Metal 4.1 (macOS 27). Without them the engine keeps the plain matvec and the dense tiles, without a message. | src/kernels.zig `packs` | Off | Off |
| Packed expert banks (`PERMALLOY_BANK_ONE`, on in both profiles): matrix units and Metal 4.1. Without them the kernels read the file's banks. | src/kernels.zig `banks`; src/model.zig `packBanks` | Off | Off |
| The output head in two stages (`PERMALLOY_SCREEN`, on in the `fast` profile; `exact` uses the copy for drafts alone): matrix units and Metal 4.1. Without them the file's own head scores every token ([below](#the-output-head-without-the-two-stages)). | src/kernels.zig `coarsens`; src/model.zig `makeScreen` | Off | Off |
| The decode forwards of the `exact` profile: up to 8 rows where the expert banks run packed (matrix units and Metal 4.1). Elsewhere 2, and up to 6 of copied drafts. | src/model.zig `Tuning.resolve` | 2, copies 6 | 2, copies 6 |
| The last tokens of a prompt, 24 at most, go through decode forwards: matrix units. Without them, as many as one decode forward takes. | src/model.zig `short_read` | 8 (4 on a small machine) | 8 (4 on a small machine) |
| Idle work that keeps the GPU awake between forwards (`PERMALLOY_AWAKE`): matrix units and 20 cores, where it was timed. | src/model.zig `load` | Off | Off |
| Dense tiles (`PERMALLOY_TILE`, `dense_tile`): matrix units only. The `fast` profile asks for them; without matrix units the request is ignored without a message. | src/model.zig `speed_profile`, `tiles` | Off | Off |
| Wide copy rounds (`PERMALLOY_WIDE`, on in the `fast` profile): matrix units only. Without them the engine prints `wide rounds need matrix units: off` and turns them off. | src/model.zig `load` | Off | Off |

Every speed constant in the `fast` profile (`speed_profile` in src/model.zig) and the per-path tunings above were chosen by
measurement on an M5 Pro. On other GPUs they may not be the fastest choice.

### The output head without the two stages

M1 to M4, and an M5 before macOS 27, score every token with the head of the model file. On M1 to M4 nothing is rounded. On that
M5, forwards of 3 rows or more run it on `dense_tile`, which rounds the activations to halfs. Until 2026-12-25 `fast` quantized
the head again to q4_1 on all of them.

| Head of the measured pack (248,320 rows of 2,048) | Read in a forward | Best token as the file's |
|---|---|---|
| The file's Q6_K | 417 MB | always |
| q4_1, made at load | 318 MB | 0.976 of the rows |
| Two stages (M5 with macOS 27) | 143 MB, and 3.4 MB a row | 700 of 700 rows |

- **Known:** a forward of one row reads about 2.35 GB of weights in all (counted from the tensor sizes, 8 of 256 experts a
  layer, without the drafts). So q4_1 saves 4% of the bytes, and that is about the most it can save where the memory sets the
  pace. On an M5 Pro that ran the paths of an M3 (`PERMALLOY_GPU_GEN=15`, `fast`), prose came at 52 tokens a second with either
  head, and code was not slower with the file's. On M1 to M4 the q4_1 head was the only part of `fast` that changed the output.
- **Not known:** the speed of either head on an M1 to M4. The Q6_K kernel does more work a weight than the q4_1 kernel, so a
  GPU whose arithmetic sets the pace could lose more than the bytes say. Nobody has timed it there. The two stages have no
  kernel without matrix units.
- **To compare them** on such a Mac, run the bench build (`./build.sh bench`) with `--profile fast`, with and without
  `PERMALLOY_REPACK=out=q4_1`, and measure each with `bench/bench.py`.

### Memory

| Assumption | Source | 16 to 32 GB |
|---|---|---|
| The load aims to stay under 80% of Metal's `recommendedMaxWorkingSetSize`. | src/model.zig `working_set_share`, `Model.free` | The budget scales with the working set |
| The default context is the longest that fits the budget, from 4,096 to 131,072 tokens in steps of 1,024. When little is left, the context falls to 4,096 tokens. | src/model.zig `Model.fitCtx` | Shorter default context |
| Chunk (prompt) rows a forward are fitted to what is left of the budget at 585 KB a row. The scratch takes 682 KB a row, and 180 to 370 MB that do not grow with the rows: up to about 1.1 GB more than the fit counts. `PERMALLOY_FIT_WHOLE` (bench) counts all of it. | src/model.zig `Model.fitChunkRows`, `fit_row_bytes` | Fewer rows a chunk, slower prompt reading |
| State copies kept for draft checks: 8 when the working set is 20 GiB or more, else 4. | src/model.zig `slots_memory` | Depends on the working set Metal reports |
| The loader does not refuse a model that is larger than the budget. Where the weights, the buffers and the full conversations come to more than the whole working set, a line at the load says so. The `models` command marks a pack "does not fit" when its weights plus the vision tower plus 1 GiB exceed 80% of the working set. | src/model.zig `Model.load`, src/models.zig `show` | A pack marked "does not fit" still loads; how it runs then is not measured |

The measured memory footprint is 23 to 25 GB with the 15.5 GB weight file, the `fast` profile, a context of 115,712 tokens and 4
slots (M5 Pro, 48 GB, macOS 27, 2026-12-25; as macOS's `footprint` prints it). The working
set Metal reports on 16, 24 and 32 GB Macs has not been read on those machines.

## Known risks

1. If a pipeline on another GPU allows fewer threads a threadgroup than the engine asks for, the load fails with a
   message that names the kernel (see "Checks at load"). No smaller threadgroup is tried, but for the two kernels
   named there.
2. The comment on `dynamicCaching` says M1 and M2 have smaller static threadgroup limits (src/metal.zig).
   The load compares each kernel's threadgroup memory with the GPU's limit. It has not run on an M1 or M2.
3. The tensor-op kernels on GPUs without matrix units (see "Operating system and Metal") have not run on any
   such GPU.

## How to check a new Mac

1. Run the kernel tests: `./build.sh kernels`. They use synthetic weights and need no model file. They cover block scales
   that are subnormal halfs, which nearly all Q6_K and IQ4_XS blocks of the measured pack have. They do not cover the
   kernels of the vision tower.
2. Run the engine's `models` command with input from `/dev/null` (for example `out/permalloy models </dev/null`). It
   prints the GPU budget the engine computes for this Mac ("this Mac's GPU can hold N GB"). On a terminal the
   command goes on to offer a download of more than 15 GB; the redirect skips that question.
3. Add the result to this page with the Mac model, memory size and macOS version.
