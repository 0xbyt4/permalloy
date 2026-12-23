// Which decoder, block layout and codebook macro TY (a GGUF tensor type id) names, for the Metal kernels (quant.h).
// Defines BE / BB (weights and bytes per block), UNIT (weights per decode unit), UPB, NB, ROWB, and GG_DEQ (the block
// decoder), with GG_GRID, GG_GRID_T and GG_GRID_LEN for a codebook. UNIT32 asks for 32-weight units from the K-quants'
// wider ones. The decoders are in blocks/*.h.
#define BE 256
#define UNIT 32

#if TY == 0 || TY == 1 || TY == 30
#undef BE
#undef UNIT
#ifdef FLOAT_UNIT
#define UNIT FLOAT_UNIT
#else
#define UNIT 32
#endif
#define BE UNIT
#include "blocks/float.h"
#if TY == 0
#define BB (4 * UNIT)
#define GG_DEQ deq_f32
#elif TY == 1
#define BB (2 * UNIT)
#define GG_DEQ deq_f16
#else
#define BB (2 * UNIT)
#define GG_DEQ deq_bf16
#endif

#elif TY == 2 || TY == 3 || TY == 6 || TY == 7
#include "blocks/q4_legacy.h"
#undef BE
#define BE 32
#if TY == 2
#define BB 18
#define GG_DEQ deq_q4_0
#elif TY == 3
#define BB 20
#define GG_DEQ deq_q4_1
#elif TY == 6
#define BB 22
#define GG_DEQ deq_q5_0
#else
#define BB 24
#define GG_DEQ deq_q5_1
#endif

#elif TY == 8
#include "blocks/q8_0.h"
#undef BE
#define BE 32
#define BB 34
#define GG_DEQ deq_q8_0
#define DEQ_UNIT(w, row, u, o) deq_q8_0_words((w) + (size_t(row) * NB + (u)) * BB, (u) & 1, o)

#elif TY >= 10 && TY <= 14
#include "blocks/k_quants.h"
#ifndef UNIT32
#undef UNIT
#endif
#if TY == 10
#define BB 84
#ifdef UNIT32
#define GG_DEQ deq_q2_k_s
#else
#define UNIT 128
#define GG_DEQ deq_q2_k
#endif
#elif TY == 11
#define BB 110
#ifdef UNIT32
#define GG_DEQ deq_q3_k_s
#else
#define UNIT 128
#define GG_DEQ deq_q3_k
#endif
#elif TY == 12
#define BB 144
#ifdef UNIT32
#define GG_DEQ deq_q4_k_s
#else
#define UNIT 64
#define GG_DEQ deq_q4_k
#endif
#elif TY == 13
#define BB 176
#ifdef UNIT32
#define GG_DEQ deq_q5_k_s
#else
#define UNIT 64
#define GG_DEQ deq_q5_k
#endif
#else
#define BB 210
#ifdef UNIT32
#define GG_DEQ deq_q6_k_s
#else
#define UNIT 128
#define GG_DEQ deq_q6_k
#endif
#endif

#elif TY == 16
#include "tables/iq2xxs_grid.h"
#include "blocks/iq2_xxs.h"
#define BB 66
#define GG_DEQ deq_iq2_xxs
#define GG_DEQ_H deq_iq2_xxs_h
#define GG_GRID iq2xxs_grid
#define GG_GRID_LEN 256

#elif TY == 17
#include "tables/iq2xs_grid.h"
#include "blocks/iq2_xs.h"
#define BB 74
#define GG_DEQ deq_iq2_xs
#define GG_DEQ_H deq_iq2_xs_h
#define GG_GRID iq2xs_grid
#define GG_GRID_LEN 512

#elif TY == 22
#include "tables/iq2s_grid.h"
#include "blocks/iq2_s.h"
#define BB 82
#define GG_DEQ deq_iq2_s
#ifndef GG_PLAIN_GRID
#define GG_DEQ_H deq_iq2_s_h
#endif
#define GG_GRID iq2s_grid
#define GG_GRID_T uint64_t
#define GG_GRID_LEN 1024

#elif TY == 18
#include "tables/iq3xxs_grid.h"
#include "blocks/iq3_xxs.h"
#define BB 98
#define GG_DEQ deq_iq3_xxs
#ifdef GG_HALF_IQ3
#define GG_DEQ_H deq_iq3_xxs_h
#define GG_GRID_HALF4S 1
#endif
#define GG_GRID iq3xxs_grid
#define GG_GRID_T uint32_t
#define GG_GRID_LEN 256

#elif TY == 21
#include "tables/iq3s_grid.h"
#include "blocks/iq3_s.h"
#define BB 110
#define GG_DEQ deq_iq3_s
#ifdef GG_HALF_IQ3
#define GG_DEQ_H deq_iq3_s_h
#define GG_GRID_HALF4S 1
#endif
#define GG_GRID iq3s_grid
#define GG_GRID_T uint32_t
#define GG_GRID_LEN 512

#elif TY == 20 || TY == 23
#include "tables/kvalues_iq4nl.h"
#include "blocks/iq4.h"
#if TY == 20
#undef BE
#define BE 32
#define BB 18
#define GG_DEQ deq_iq4_nl
#else
#define BB 136
#define GG_DEQ deq_iq4_xs
#endif

// IQ1's 8 KB grid stays in `constant` memory: staged, it costs the kernels more occupancy than its reads cost.
#elif TY == 19 || TY == 29
#include "tables/iq1s_grid_gpu.h"
#include "blocks/iq1.h"
#if TY == 19
#define BB 50
#define GG_DEQ deq_iq1_s
#else
#define BB 56
#define GG_DEQ deq_iq1_m
#endif

#elif TY == 40
#include "blocks/i4.h"
#undef BE
#define BE 128
#define BB 66
#define GG_DEQ deq_i4

#elif TY == 42
#include "blocks/i4.h"
#undef BE
#define BE 256
#define BB 138
#define GG_DEQ deq_i4s

#else
#error "quant.h: no decoder for this TY"
#endif

#define UPB (BE / UNIT)
#define NB (K / BE)
#define ROWB (NB * BB)

