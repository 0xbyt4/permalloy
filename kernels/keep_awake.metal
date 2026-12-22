// One thread's idle work behind a forward, for the GPU not to go idle while the CPU samples: a command buffer that
// comes to a busy GPU starts 0.06 ms sooner. Nothing reads what it writes.
// Macro: ROUNDS (13 ns each on an M5 Pro).
#include <metal_stdlib>
using namespace metal;

kernel void keep_awake(const device float *behind [[buffer(0)]], device float *to [[buffer(1)]]) {
    float x = behind[0];
    for (uint i = 0; i < ROUNDS; i++) x = fma(x, 1.0001f, 0.5f);
    to[0] = x;
}
