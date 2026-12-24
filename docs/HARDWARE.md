# Hardware assumptions

This page lists what the engine's code assumes about the Mac it runs on. Each row names the file, and the function or
constant in it, that holds the assumption.

**Verification status:** every row is verified on an M5 Pro with 48 GB of memory only. No other Mac, GPU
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

| Assumption | Source | M1 to M4 | Status |
|---|---|---|---|
| Kernels are compiled from source at load with Metal Shading Language 4.0 (`MTLLanguageVersion4_0`, for tensor ops). A macOS whose Metal compiler does not accept 4.0 fails at the first kernel with `KernelCompileFailed`. The minimum macOS version is not known. The kernels whose names start with `mx_` need 4.1 (macOS 27) and are used only there. | src/metal.zig `library`, `metal41`; src/kernels.zig `compile` | Same rule on every GPU | verified on M5 Pro only |
| Kernels compile with safe math (`MTLMathModeSafe`). | src/metal.zig `library` | Same | verified on M5 Pro only |
| The kernels gemm, gdn_scan, hc_tile, moe_gather and vis_attn use `mpp::tensor_ops::matmul2d` (`MetalPerformancePrimitives`) and run on every GPU: the first four in chunk (prompt) forwards, vis_attn for every image. The code expects these tensor ops to run on GPUs without matrix units, with a run of 2 elements a lane (`RUN`). There moe_gather multiplies with simdgroup matrices, but still includes the header. attn_tile, dense_tile and the `mx_` kernels use tensor ops too, but run only with matrix units. | kernels/model.h `RUN`; src/kernels.zig `run`, `gemm`, `moeGather`; src/model.zig `gdn`, `hcRead`; src/vision.zig `encode` | Untested: if tensor ops do not compile or run on an older GPU, prompt reading and image input fail there | verified on M5 Pro only |
| Buffers are kept resident with `MTLResidencySet` when the class exists; a thread renews the request every second. The set is not the command queue's: on a queue it held the next command buffer back for 5 to 370 ms about once a reply. Without the class the engine runs without it. | src/metal.zig `Device.init`, `stayResident` | Same | verified on M5 Pro only |
| The GPU core count comes from the IOKit registry (`AGXAccelerator`, `gpu-core-count`). If the registry does not say, the count is 0. The decode attention then uses the minimum of 2 splits a KV head. | src/metal.zig `cores`; src/model.zig `attention` | Fewer cores give fewer splits (clamped to 2..64) | verified on M5 Pro only |
| Weights are memory-mapped and wrapped as no-copy Metal buffers. Windows are cut to `maxBufferLength`, rounded down to the page size, which is read at run time. | src/gguf.zig `mapFile`; src/model.zig `wrapShards`; src/metal.zig `bufferNoCopy` | Same | verified on M5 Pro only |
| The SIMD width is 32. | src/kernels.zig `SIMD_WIDTH` | Same on all Apple GPUs (assumption of the code) | verified on M5 Pro only |
| CPU work that runs in parallel goes through GCD's `dispatch_apply`, which spreads it over the CPUs that macOS gives it. | src/os.zig `parallelFor` | Fewer cores give fewer parallel workers | verified on M5 Pro only |

### Checks at load

- Each step of a forward must bind every buffer that its kernel declares. If one is missing, the load fails with
  `KernelBufferUnbound` and prints the kernel and the index.
- Each step's threadgroup must be within what this GPU allows for that kernel, in threads and in threadgroup memory. If
  it is not, the load fails with `KernelTooLarge`. Two kernels have a replacement and do not fail the load: `gdn_rank`
  (then `gdn_step`) and `draft_pick` (then the CPU draws the drafts).
- On a GPU with matrix units, the engine runs one small product of each form that uses them and compares it with the
  plain kernel (src/units.zig). If one differs, it prints one line and does not use the matrix units in that process.
  If only a packed expert bank differs, it leaves the packed banks alone and reads the file's.

### Kernel choice by GPU generation

| Assumption | Source | M1/M2 (gen < 15) | M3/M4 (gen 15-16) | Status |
|---|---|---|---|---|
| Plain matvecs: without Dynamic Caching, K-quant weights use the coalesced 16-lanes-a-block kernel and wide batches split rows across the grid, because of L1 thrash and register spills (code comment). | src/kernels.zig `matvec` | Coalesced and split paths | Same paths as M5, except the matrix-unit rules below | verified on M5 Pro only |
| Activation rows of the column-major matvec walk: 1 with matrix units, else 2. | src/kernels.zig `matvec` | 2 | 2 | verified on M5 Pro only |
| Split of K across simdgroups for low-N, high-K matvecs and 1 weight row a simdgroup: matrix units only. | src/kernels.zig `matvec` | Off | Off | verified on M5 Pro only |
| Down banks of `IQ3_S` and `IQ2_S` read an expert once for every two rows that picked it, from 3 rows on (`matvec_share`): matrix units and 20 cores, where it was timed. | src/kernels.zig `sharesBank` | Off | Off | verified on M5 Pro only |
| Hyper-connection read packs wide K-quant units: Dynamic Caching only. | src/kernels.zig `hcMix` | Off (UNIT32 slices) | On | verified on M5 Pro only |
| Dequantize threadgroup size: 1024 threads on M3/M4 for non-coalesced types, else 256. | src/kernels.zig `dequantHalf` | 256 | 1024 or 256 | verified on M5 Pro only |
| The conv step runs inside the matvec for small forwards: Dynamic Caching only. | src/model.zig `gdn` | Off | On | verified on M5 Pro only |
| Decode attention: `attn_tile` (tensor ops) with matrix units, else `attn_walk`. | src/model.zig `attention` | attn_walk | attn_walk | verified on M5 Pro only |
| MoE chunk tile: 64 rows with matrix units. Without them, 32 rows (8x8 simdgroup matrices), and 8 rows in short chunks. | src/model.zig `program`; src/kernels.zig `MOE_TILE_ROWS`, `MOE_SIMD_TILE_ROWS`, `MOE_SMALL_TILE_ROWS` | 32, 8 in short chunks | 32, 8 in short chunks | verified on M5 Pro only |
| Short-chunk limit: 768 rows with matrix units, else 256. | src/model.zig `nax_small_chunk_rows`, `small_chunk_rows` | 256 | 256 | verified on M5 Pro only |
| Packed weights (`OPENMX_MX`, `mx_matvec`, `mx_hc`; `auto` in the `fast` profile): matrix units and Metal 4.1 (macOS 27). Without them the engine keeps the plain matvec and the dense tiles, without a message. | src/kernels.zig `packs` | Off | Off | verified on M5 Pro only |
| Packed expert banks (`OPENMX_BANK_ONE`, on in the `fast` profile): matrix units and Metal 4.1. Without them the kernels read the file's banks. | src/kernels.zig `banks`; src/model.zig `packBanks` | Off | Off | verified on M5 Pro only |
| The output head in two stages (`OPENMX_SCREEN`, on in the `fast` profile): matrix units and Metal 4.1. Without them the load repacks the head to q4_1. | src/kernels.zig `coarsens`; src/model.zig `makeScreen`, `repackSpec` | Off | Off | verified on M5 Pro only |
| The last tokens of a prompt, 24 at most, go through decode forwards: matrix units. Without them, as many as one decode forward takes. | src/model.zig `short_read` | 8 (4 on a small machine) | 8 (4 on a small machine) | verified on M5 Pro only |
| Idle work that keeps the GPU awake between forwards (`OPENMX_AWAKE`): matrix units and 20 cores, where it was timed. | src/model.zig `load` | Off | Off | verified on M5 Pro only |
| Dense tiles (`OPENMX_TILE`, `dense_tile`): matrix units only. The `fast` profile asks for them; without matrix units the request is ignored without a message. | src/model.zig `speed_profile`, `tiles` | Off | Off | verified on M5 Pro only |
| Wide copy rounds (`OPENMX_WIDE`, on in the `fast` profile): matrix units only. Without them the engine prints `wide rounds need matrix units: off` and turns them off. | src/model.zig `load` | Off | Off | verified on M5 Pro only |

Every speed constant in the `fast` profile (`speed_profile` in src/model.zig) and the per-path tunings above were chosen by
measurement on an M5 Pro. On other GPUs they may not be the fastest choice.

### Memory

| Assumption | Source | 16 to 32 GB | Status |
|---|---|---|---|
| The load aims to stay under 80% of Metal's `recommendedMaxWorkingSetSize`. | src/model.zig `working_set_share`, `Model.free` | The budget scales with the working set | verified on M5 Pro only |
| The default context is the longest that fits the budget, from 4,096 to 131,072 tokens in steps of 1,024. When little is left, the context falls to 4,096 tokens. | src/model.zig `Model.fitCtx` | Shorter default context | verified on M5 Pro only |
| Chunk (prompt) rows a forward are fitted to what is left of the budget at 585 KB a row. The scratch takes 682 KB a row, and 180 to 370 MB that do not grow with the rows: up to about 1.1 GB more than the fit counts. `OPENMX_FIT_WHOLE` (bench) counts all of it. | src/model.zig `Model.fitChunkRows`, `fit_row_bytes` | Fewer rows a chunk, slower prompt reading | verified on M5 Pro only |
| State copies kept for draft checks: 6 when the working set is 20 GiB or more, else 4. | src/model.zig `slots_memory` | Depends on the working set Metal reports | verified on M5 Pro only |
| The loader does not refuse a model that is larger than the budget. Where the weights, the buffers and the full conversations come to more than the whole working set, a line at the load says so. The `models` command marks a pack "does not fit" when its weights plus the vision tower plus 1 GiB exceed 80% of the working set. | src/model.zig `Model.load`, src/models.zig `show` | A pack marked "does not fit" still loads; how it runs then is not measured | verified on M5 Pro only |

The measured memory footprint is 24.4 GB with the 15.5 GB weight file (M5 Pro, 48 GB, macOS 27). The record
does not give the context size, slot count or profile; this number will be measured again (see the README). The working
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

1. Run the kernel tests: `./build.sh kernels`. They use synthetic weights and need no model file.
2. Run the engine's `models` command with input from `/dev/null` (for example `out/openmx models </dev/null`). It
   prints the GPU budget the engine computes for this Mac ("this Mac's GPU can hold N GB"). On a terminal the
   command goes on to offer a download of more than 15 GB; the redirect skips that question.
3. Add the result to this page with the Mac model, memory size and macOS version.
