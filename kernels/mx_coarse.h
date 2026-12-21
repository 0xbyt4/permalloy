// A weight at 2 bits a value, for a first look at every row: value = scale * (q + 0.5), q -2 to 1, one half scale for 64
// values of a row, fitted by least squares (mx_coarse_pack.metal). The matrix units read the integers from memory.
// Rows stand in groups of 32, in order: a run of groups is a run of rows. A group is its steps of 64 values, a step the
// 32 rows' scales and then their integers, row after row, the first value in a byte's low bits.
// The activations: 8 rows of K 8-bit integers, then for each row and step a scale and the sum of its 64 activations
// (mx_coarse_x.metal). Their rounding is far under the weight's.
#include <metal_stdlib>
using namespace metal;

#define CS_K 64
#define CS_ROWS 32
#define CS_HEAD 64
#define CS_STEP (CS_HEAD + CS_ROWS * CS_K / 4)
#define CS_GROUP (size_t(K / CS_K) * CS_STEP)
