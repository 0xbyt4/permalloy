// The weight side of every kernel: macro TY (a GGUF tensor type id) picks the block decoder, K is the weights per
// row. Defines BE / BB (weights and bytes per block), UNIT (weights per decode unit), UPB, NB, ROWB and
// DEQ_AT(w, row, blk, u, o): decode unit u of block blk of row `row` of the raw ggml bytes at w into emitter o
// (blocks/common.h). UNIT32 asks for 32-weight units from the K-quants' wider ones (their `_s` slice decoders), and
// DEQ_UNIT(w, row, u, o) then decodes the row's unit u, w word-aligned and K % 64 == 0.
// GG_STAGE, first statement of a kernel, copies an IQ codebook into threadgroup memory: read at data-dependent
// indices from `constant` memory those loads serialize. GG_NO_STAGE (one-thread-per-unit kernels) reads it in place.
// Decoders and tables are lifted verbatim from mlx-serve (src/sdk/quant/gguf/metal), tables generated from llama.cpp
// ggml-common.h (MIT).
#include <metal_stdlib>
using namespace metal;

// The built-in inputs every kernel names the same way (kernel bodies ported from MLX metal_kernel sources use them).
#define GG_ARGS \
    uint3 thread_position_in_grid [[thread_position_in_grid]], \
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], \
    uint3 threadgroups_per_grid [[threadgroups_per_grid]], \
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], \
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], \
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], \
    uint simdgroups_per_threadgroup [[simdgroups_per_threadgroup]], \
    uint threads_per_simdgroup [[threads_per_simdgroup]]

#include "blocks/common.h"

#include "quant_types.h"

#define GG_STAGE_LANE (simdgroup_index_in_threadgroup * threads_per_simdgroup + thread_index_in_simdgroup)
#define GG_STAGE_STEP (simdgroups_per_threadgroup * threads_per_simdgroup)

#if defined(GG_GRID) && !defined(GG_NO_STAGE)
#if defined(GG_DEQ_H) && GG_GRID_HALF4S == 1
// The IQ3 grids, 4 magnitudes an entry, as a half4 each (exact), for a kernel that defines GG_HALF_IQ3 ahead of this
// file: 4 KB of threadgroup memory for 2.
#define GG_STAGE \
    threadgroup half4 gg_grid[GG_GRID_LEN]; \
    for (uint gg_i = GG_STAGE_LANE; gg_i < GG_GRID_LEN; gg_i += GG_STAGE_STEP) gg_grid[gg_i] = half4(gg_grid4(GG_GRID[gg_i])); \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define DEQ_AT(w, row, blk, u, o) GG_DEQ_H((w) + (size_t(row) * NB + (blk)) * BB, u, o, gg_grid)
#elif defined(GG_DEQ_H)
// The IQ2 grids of 8 magnitudes an entry stage as two half4 each (exact): a lookup skips the byte unpack.
#define GG_STAGE \
    threadgroup half4 gg_grid[2 * GG_GRID_LEN]; \
    for (uint gg_i = GG_STAGE_LANE; gg_i < GG_GRID_LEN; gg_i += GG_STAGE_STEP) { \
        const uint64_t gg_e = GG_GRID[gg_i]; \
        gg_grid[2 * gg_i] = half4(gg_grid4(uint32_t(gg_e))); \
        gg_grid[2 * gg_i + 1] = half4(gg_grid4(uint32_t(gg_e >> 32))); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define DEQ_AT(w, row, blk, u, o) GG_DEQ_H((w) + (size_t(row) * NB + (blk)) * BB, u, o, gg_grid)
#else
#define GG_STAGE \
    threadgroup GG_GRID_T gg_grid[GG_GRID_LEN]; \
    for (uint gg_i = GG_STAGE_LANE; gg_i < GG_GRID_LEN; gg_i += GG_STAGE_STEP) gg_grid[gg_i] = GG_GRID[gg_i]; \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define DEQ_AT(w, row, blk, u, o) GG_DEQ((w) + (size_t(row) * NB + (blk)) * BB, u, o, gg_grid)
#endif
#else
#define GG_STAGE
#define DEQ_AT(w, row, blk, u, o) GG_DEQ((w) + (size_t(row) * NB + (blk)) * BB, u, o)
#endif

#ifndef DEQ_UNIT
#define DEQ_UNIT(w, row, u, o) DEQ_AT(w, row, (u) / UPB, (u) % UPB, o)
#endif
