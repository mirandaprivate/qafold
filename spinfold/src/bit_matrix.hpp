#pragma once
#include "common.hpp"

// A GFNI affine instruction with constant zero applies a binary 8x8
// matrix to each byte. This is an XOR projection of eight rows at once.
// No tower embedding or change of basis in GF(2^128) is involved.
#if SPINFOLD_LANES && defined(__GFNI__) && defined(__AVX512VBMI__)
#define SPINFOLD_GFNI 1
namespace {
namespace spinfold::packed_bits {

// A group contains eight bytes from the same column of eight records.
// The three unpacks below are local to each 128-bit lane.
constexpr size_t column(size_t q, size_t group) {
    return 16 * (group / 2) + 2 * q + group % 2;
}
template<bool reverse, class T> inline void interleave(const T *in, size_t stride, Quad (&x)[8]) {
    Quad a[8], b[8], c[8];
#pragma GCC unroll 8
    for (unsigned j = 0; j < 8; ++j)
        a[j] = _mm512_loadu_si512(in + (reverse ? 7 - j : j) * stride);
#pragma GCC unroll 4
    for (unsigned j = 0; j < 8; j += 2) {
        b[j] = _mm512_unpacklo_epi8(a[j], a[j + 1]);
        b[j + 1] = _mm512_unpackhi_epi8(a[j], a[j + 1]);
    }
#pragma GCC unroll 4
    for (unsigned j = 0; j < 4; ++j) {
        unsigned p = (j / 2) * 4 + j % 2;
        c[2 * j] = _mm512_unpacklo_epi16(b[p], b[p + 2]);
        c[2 * j + 1] = _mm512_unpackhi_epi16(b[p], b[p + 2]);
    }
#pragma GCC unroll 4
    for (unsigned j = 0; j < 4; ++j) {
        x[2 * j] = _mm512_unpacklo_epi32(c[j], c[j + 4]);
        x[2 * j + 1] = _mm512_unpackhi_epi32(c[j], c[j + 4]);
    }
}

// GFNI numbers the matrix rows from the most significant byte.
// Reverse row order when producing matrix operands.
inline Quad matrix(Quad x) {
    return _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(0x0102040810204080ULL), x, 0);
}

V left(const Matrix &in, size_t k, Pt weights) {
    const size_t stripes = in.size() / k;
    V out(stripes * 512);
    alignas(64) byte map[64];
    for (size_t i = 0; i < 64; ++i)
        map[i] = (7 - i % 8) * 16 + i / 8;
    const Quad order = _mm512_load_si512(map);
    const Quad basis = _mm512_set1_epi64(0x8040201008040201ULL);
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < stripes; ++g) {
        Quad sum[16][8]{};
        for (size_t i = 0; i < k; i += 8) {
            Quad x[8];
            interleave<true>(&in[g * k + i], 1, x);
#pragma GCC unroll 8
            for (size_t j = 0; j < 8; ++j)
                x[j] = _mm512_gf2p8affine_epi64_epi8(basis, x[j], 0);
            auto a = load4(&weights[i]), b = load4(&weights[i + 4]);
            for (unsigned p = 0; p < 2; ++p) {
                auto indices = _mm512_add_epi8(order, _mm512_set1_epi8(8 * p));
                auto w = matrix(_mm512_permutex2var_epi8(a, indices, b));
#pragma GCC unroll 8
                for (unsigned t = 0; t < 8; ++t) {
                    auto u = _mm512_permutexvar_epi64(_mm512_set1_epi64(t), w);
#pragma GCC unroll 8
                    for (unsigned j = 0; j < 8; ++j)
                        sum[8 * p + t][j] ^= _mm512_gf2p8affine_epi64_epi8(x[j], u, 0);
                }
            }
        }
        auto *dst = reinterpret_cast<byte *>(out.data() + g * 512);
        for (size_t t = 0; t < 16; ++t)
            for (size_t q = 0; q < 8; ++q) {
                alignas(64) byte row[64];
                _mm512_store_si512(row, sum[t][q]);
                for (size_t j = 0; j < 8; ++j)
                    for (size_t u = 0; u < 8; ++u)
                        dst[16 * (8 * column(q, j) + u) + t] = row[8 * j + u];
            }
    }
    return out;
}

// Each stripe reuses 8 KiB of matrices. Every output byte is a sum
// of the 64 independent maps for the bytes of a packed record.
struct RightMap {
    Quad mat[16][8];
    void init(const F *r) {
        for (unsigned q = 0; q < 8; ++q)
            for (unsigned t = 0; t < 16; ++t) {
                alignas(64) byte m[64];
                for (unsigned j = 0; j < 8; ++j)
                    for (unsigned i = 0; i < 8; ++i)
                        m[8 * j + i] = byte(r[column(q, j) * 8 + 7 - i] >> (8 * t));
                mat[t][q] = matrix(_mm512_load_si512(m));
            }
    }
    template<class T> void add_rows(const T *in, size_t stride, F *out) const {
        Quad x[8];
        interleave<false>(in, stride, x);
        alignas(64) uint64_t u[16];
#pragma GCC unroll 4
        for (unsigned t = 0; t < 16; ++t) {
            Quad a[8];
#pragma GCC unroll 8
            for (unsigned q = 0; q < 8; ++q)
                a[q] = _mm512_gf2p8affine_epi64_epi8(x[q], mat[t][q], 0);
            auto z = (a[0] ^ a[1] ^ a[2] ^ a[3]) ^ (a[4] ^ a[5] ^ a[6] ^ a[7]);
            auto v = _mm512_extracti64x4_epi64(z, 1) ^ _mm512_castsi512_si256(z);
            auto y = _mm256_castsi256_si128(v) ^ _mm256_extracti128_si256(v, 1);
            u[t] = _mm_extract_epi64(y, 0) ^ _mm_extract_epi64(y, 1);
        }
        // Transpose the sixteen byte planes back to eight field elements.
        static constexpr auto order = [] {
            std::array<byte, 64> v{};
            for (int i = 0; i < 64; ++i)
                v[i] = 8 * (i % 16) + i / 16;
            return v;
        }();
        auto m = _mm512_loadu_si512(order.data());
        auto z = _mm512_load_si512(u), y = _mm512_load_si512(u + 8);
        save4(out, load4(out) ^ _mm512_permutex2var_epi8(z, m, y));
        m = _mm512_add_epi8(m, _mm512_set1_epi8(4));
        save4(out + 4, load4(out + 4) ^ _mm512_permutex2var_epi8(z, m, y));
    }
};

V right(const Matrix &x, size_t k, Pt r) {
    const size_t stripes = x.size() / k;
    V out(k);
    vector<RightMap> tab(stripes);
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < stripes; ++g)
        tab[g].init(r.data() + 512 * g);
#pragma omp parallel
    {
        // Identical static schedules keep each group of eight outputs
        // on one worker across all stripes, without a per-stripe barrier.
        for (size_t g = 0; g < stripes; ++g) {
#pragma omp for schedule(static) nowait
            for (size_t i = 0; i < k; i += 8)
                tab[g].add_rows(&x[g * k + i], 1, out.data() + i);
        }
    }
    return out;
}
// Sampled rows are in proof order. Project them directly, including a
// zero-padded local group for the final (usually incomplete) eight rows.
V sampled(const Bytes &rows, Pt r) {
    const size_t width = r.size() / 8, stripes = width / 64;
    const size_t count = rows.size() / width;
    V out(count);
    vector<RightMap> tab(stripes);
#pragma omp parallel for schedule(static) if (stripes >= 8)
    for (size_t g = 0; g < stripes; ++g)
        tab[g].init(r.data() + 512 * g);
    const size_t full = count / 8 * 8;
#pragma omp parallel for schedule(static) if (count >= 256)
    for (size_t i = 0; i < full; i += 8)
        for (size_t g = 0; g < stripes; ++g)
            tab[g].add_rows(rows.data() + i * width + 64 * g, width, out.data() + i);
    if (count > full) {
        F last[8]{};
        alignas(64) byte tile[8 * 64]{};
        for (size_t g = 0; g < stripes; ++g) {
            for (size_t i = full; i < count; ++i)
                std::memcpy(tile + (i - full) * 64, rows.data() + i * width + 64 * g, 64);
            tab[g].add_rows(tile, 64, last);
        }
        std::copy_n(last, count - full, out.begin() + full);
    }
    return out;
}
} // namespace spinfold::packed_bits
} // namespace
#else
#define SPINFOLD_GFNI 0
#endif
