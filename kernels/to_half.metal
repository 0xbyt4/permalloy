// Rows of floats as the halfs the matrix units multiply: out[m][K] from x[m], rows XS floats apart, four values a
// thread. LO rows on, out[LO + m] is what the half left out of x[m] (x - float(half(x))): the two rows' products
// summed give the product at about twice the half's 11 bits. Macros: K, XS, LO.
#include "model.h"

#ifndef LO
#define LO 0
#endif

kernel void to_half(const device float *x [[buffer(0)]], device half *out [[buffer(1)]],
                    const device Ctl *ctl [[buffer(2)]], uint3 t [[thread_position_in_grid]]) {
    const uint i = t.x * 4;
    const uint m = t.y;
    if (i >= K || m >= ctl->n) return;
    const device float *p = x + size_t(m) * XS + i;
    const float4 v = float4(p[0], p[1], p[2], p[3]);
    const half4 h = half4(v);
    *(device packed_half4 *)(out + size_t(m) * K + i) = h;
#if LO
    *(device packed_half4 *)(out + size_t(LO + m) * K + i) = half4(v - float4(h));
#endif
}
