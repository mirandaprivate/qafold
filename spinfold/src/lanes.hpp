#pragma once
// Keep the reference benchmark unchanged. Reuse its field, BLAKE3, sampling
// primitives, bit/point generator, independently evaluated claim and multiproof.
#define main reference_pcs_main
#include "spin_pcs.cpp"
#undef main
namespace {
namespace spinfold {
// Four independent polynomial-basis products. Reduce the high half using
// X^128 = X^7 + X^2 + X + 1. The carry after the first reduction has <=7 bits.
#if defined(__VPCLMULQDQ__) && defined(__AVX512F__) && defined(__AVX512BW__) &&                    \
    !defined(SPINFOLD_SCALAR)
#define SPINFOLD_LANES 1
using Quad = __m512i;
inline Quad splat(F x) { return _mm512_set_epi64(x >> 64, x, x >> 64, x, x >> 64, x, x >> 64, x); }
inline Quad load4(const F *x) { return _mm512_loadu_si512(x); }
inline void save4(F *x, Quad a) { _mm512_storeu_si512(x, a); }
struct RawProduct {
    Quad lo, hi;
};
inline RawProduct clprod(Quad x, Quad y) {
    auto cross = _mm512_clmulepi64_epi128(x, y, 1) ^ _mm512_clmulepi64_epi128(x, y, 16);
    return {_mm512_clmulepi64_epi128(x, y, 0) ^ _mm512_bslli_epi128(cross, 8),
            _mm512_clmulepi64_epi128(x, y, 17) ^ _mm512_bsrli_epi128(cross, 8)};
}
inline Quad reduce4(RawProduct r) {
    const Quad poly = _mm512_set1_epi64(0x87);
    const auto a = _mm512_clmulepi64_epi128(r.hi, poly, 0);
    const auto b = _mm512_clmulepi64_epi128(r.hi, poly, 1);
    return r.lo ^ a ^ _mm512_bslli_epi128(b, 8) ^ _mm512_clmulepi64_epi128(b, poly, 1);
}
inline Quad mul4(Quad x, Quad y) { return reduce4(clprod(x, y)); }
inline Quad sum4(Quad x, Quad a, Quad y, Quad b) {
    auto u = clprod(x, a), v = clprod(y, b);
    return reduce4({u.lo ^ v.lo, u.hi ^ v.hi});
}
inline void self_check_lanes() {
    Transcript t;
    for (unsigned r = 0; r < 200; r++) {
        F a[16], z[4];
        t.draw("check all SIMD lanes", a, sizeof(a));
        if (r == 0)
            for (auto &x : a)
                x = ~F(0);
        save4(z, mul4(load4(a), load4(a + 4)));
        for (size_t i = 0; i < 4; ++i)
            check(z[i] == slow_mul(a[i], a[4 + i]), "SIMD product");
        save4(z, sum4(load4(a), splat(a[4]), load4(a + 8), splat(a[12])));
        for (size_t i = 0; i < 4; ++i)
            check(z[i] == (slow_mul(a[i], a[4]) ^ slow_mul(a[8 + i], a[12])), "SIMD dot");
    }
}
#else
#define SPINFOLD_LANES 0
inline void self_check_lanes() {}
#endif
} // namespace spinfold
} // namespace
