#pragma once
#include "matrix.hpp"
#include "rs8/Rs8.h"
#include "certified22/productionMap.h"

namespace {
namespace spinfold {
constexpr size_t D = 22;
using Mat22 = std::array<uint32_t, D>;
using State = std::array<F, D>;
constexpr auto &A = spin::detail::certified22::map::oldColumns;
Mat22 eye() {
    Mat22 a{};
    for (unsigned i = 0; i < D; ++i)
        a[i] = 1u << i;
    return a;
}
Mat22 trans(const Mat22 &a) {
    Mat22 b{};
    for (size_t i = 0; i < D; ++i)
        for (auto q = a[i]; q; q &= q - 1)
            b[std::countr_zero(q)] |= 1u << i;
    return b;
}
Mat22 mm(const Mat22 &a, const Mat22 &b) {
    Mat22 y{};
    for (size_t i = 0; i < D; ++i)
        for (auto q = a[i]; q; q &= q - 1)
            y[i] ^= b[std::countr_zero(q)];
    return y;
}
Mat22 inverse22(Mat22 a) {
    auto b = eye();
    for (unsigned i = 0; i < D; ++i) {
        auto j = i;
        while (j < D && !((a[j] >> i) & 1))
            ++j;
        check(j < D, "expected invertible state transition");
        std::swap(a[i], a[j]);
        std::swap(b[i], b[j]);
        for (size_t h = 0; h < D; ++h)
            if (i != h && ((a[h] >> i) & 1)) {
                a[h] ^= a[i];
                b[h] ^= b[i];
            }
    }
    return b;
}
F select_sum(Pt x, uint32_t b) {
    F v = 0;
    for (; b; b &= b - 1)
        v ^= x[std::countr_zero(b)];
    return v;
}
State matvec(const Mat22 &m, Pt x) {
    State z{};
    for (size_t i = 0; i < D; ++i)
        z[i] = select_sum(x, m[i]);
    return z;
}
State tmatvec(const Mat22 &m, Pt x) {
    State z{};
    for (size_t i = 0; i < D; ++i)
        if (x[i])
            for (auto q = m[i]; q; q &= q - 1)
                z[std::countr_zero(q)] ^= x[i];
    return z;
}
State At(Pt x) {
    State z{};
    for (size_t i = 0; i < 64; ++i)
        if (x[i])
            for (auto b = A[i]; b; b &= b - 1)
                z[std::countr_zero(b)] ^= x[i];
    return z;
}
// Extract only the public setup. The verifier never needs these arrays in
// reduced mode. Matrix fields contain binary row masks, never dense k*k.
struct Factors {
    size_t k, t;
    vector<Mat22> p, q;
    vector<uint32_t> perm, scalar;
    // Retain the public plan used for the generator factors so the Turbo
    // transpose can also expose the two intermediate vectors to the prover.
    unique_ptr<spin::detail::rs8::Plan> turbo;
    explicit Factors(size_t dimension, uint64_t route = 17, uint64_t inner = 41)
        : k(dimension), t(k / 32), p(t), q(t), perm(k / 2) {
        turbo = make_unique<spin::detail::rs8::Plan>(k, route, inner);
        auto &plan = *turbo;
        auto &native = plan.certified22Plan.value();
        scalar = move(plan.scalars);
        vector<bool> unique(k / 2);
        for (size_t i = 0; i < perm.size(); ++i) {
            auto off = native.route[i]; // library adds four scratch coordinates per 256
            check((off % 260) < 256 && off % 4 == 0, "packet layout");
            size_t target = (off / 260) * 64 + (off % 260) / 4;
            check(target < perm.size() && !unique[target], "packet permutation");
            unique[target] = true;
            perm[i] = target;
        }
        // P_i=M_{i-1}...M_0. Q_i=P_{i+1}^{-1}, not P_i^{-1}.
        Mat22 acc = eye();
        for (size_t i = 0; i < t; ++i) {
            p[i] = acc;
            acc = mm(trans(native.reverseMatrices[i]), acc);
        }
#pragma omp parallel for
        for (size_t i = 0; i < t; ++i)
            q[i] = inverse22(i + 1 < t ? p[i + 1] : acc);
        // The adjoint reuses only the public outer map.
        plan.certified22Plan.reset();
        decltype(plan.adjoint){}.swap(plan.adjoint);
    }
    // H = I + diag(A P_i) (strictPrefix x I_22) diag(Q_j A^T).
    // Prefix is exclusive. It carries across all packet regions.
    V H(Pt x) const {
        check(x.size() == 2 * k, "H width");
        V y(x.begin(), x.end());
        State sum{};
        for (size_t i = 0; i < t; ++i) {
            auto state = matvec(p[i], sum);
            for (size_t j = 0; j < 64; ++j)
                y[64 * i + j] ^= select_sum(state, A[j]);
            auto f = matvec(q[i], At(x.subspan(i * 64, 64)));
            for (size_t c = 0; c < D; ++c)
                sum[c] ^= f[c];
        }
        return y;
    }
    V Ht(V y) const {
        check(y.size() == 2 * k, "Ht width");
        const Pt x(y);
        constexpr size_t tile = 256;
        size_t count = (t + tile - 1) / tile;
        vector<State> suffix(count);
// The state changes only at epochs touched by the selector. Compute
// an exclusive suffix of block contributions before parallel expansion.
#pragma omp parallel for
        for (size_t g = 0; g < count; ++g) {
            auto &total = suffix[g];
            for (size_t i = g * tile; i < std::min(t, (g + 1) * tile); ++i) {
                auto b = At(x.subspan(i * 64, 64));
                auto change = tmatvec(p[i], b);
                for (size_t c = 0; c < D; ++c)
                    total[c] ^= change[c];
            }
        }
        State sum{};
        for (size_t g = count; g-- > 0;) {
            for (size_t c = 0; c < D; ++c) {
                auto v = suffix[g][c];
                suffix[g][c] = sum[c];
                sum[c] ^= v;
            }
        }
#pragma omp parallel for
        for (size_t g = 0; g < count; ++g) {
            auto local = suffix[g];
            for (size_t i = std::min(t, (g + 1) * tile); i-- > g * tile;) {
                // Read the last input used by this step before overwriting
                // it. The suffix pass has already joined, and tiles are disjoint.
                auto change = tmatvec(p[i], At(x.subspan(i * 64, 64)));
                auto state = tmatvec(q[i], local);
                for (size_t j = 0; j < 64; ++j)
                    y[64 * i + j] ^= select_sum(state, A[j]);
                for (size_t c = 0; c < D; ++c)
                    local[c] ^= change[c];
            }
        }
        return y;
    }
    V route(Pt x, bool tr = false) const {
        check(x.size() == 2 * k, "route size");
        V y(x.size());
#pragma omp parallel for
        for (size_t i = 0; i < perm.size(); ++i) {
            size_t a = i, b = perm[i];
            if (tr)
                std::swap(a, b);
            std::memcpy(&y[4 * a], &x[4 * b], 4 * 16);
        }
        return y;
    }
};
// Small fixed basis for the outer. No group-dependent data in this function.
unsigned gf16(unsigned a, unsigned b) {
    unsigned r = 0;
    while (b) {
        if (b & 1)
            r ^= a;
        b >>= 1;
        a <<= 1;
        if (a & 16)
            a ^= 0x13;
    }
    return r;
}
unsigned lagrange(unsigned j, unsigned t) {
    unsigned n = 1, d = 1;
    for (unsigned h = 0; h < 4; ++h)
        if (h != j) {
            n = gf16(n, t ^ h);
            d = gf16(d, j ^ h);
        }
    for (unsigned i = 0; i < 14; ++i)
        n = gf16(n, d);
    return n;
}
struct Outer {
    using Row = std::array<F, 32>;
    // b[symbol][scalar bit][output coordinate]
    std::array<std::array<Row, 32>, 8> b{};
    explicit Outer(Pt lo) {
        check(lo.size() == 7, "outer local input");
        auto r = eq(lo);
        static const auto matrices = []() {
            std::array<std::array<uint32_t, 32>, 32> mats{};
            for (unsigned j = 0; j < 32; ++j)
                mats[j] = spin::detail::rs8::reverseColumns(uint32_t{1} << j);
            return mats;
        }();
        for (size_t t = 0; t < 8; ++t) {
            Row coded{};
            for (size_t row = 0; row < 8; ++row)
                for (unsigned u = 0; u < 16; ++u) {
                    unsigned mask = gf16(lagrange(u / 4, t), 1u << (u % 4));
                    for (; mask; mask &= mask - 1)
                        coded[4 * row + std::countr_zero(mask)] ^= r[16 * row + u];
                }
            for (size_t j = 0; j < 32; ++j)
                for (size_t v = 0; v < 32; ++v)
                    b[t][j][v] = select_sum(coded, matrices[j][v]);
        }
    }
    V weights(Pt local_out) const {
        auto l = eq(local_out);
        check(l.size() == 256, "outer local output");
        V out(256);
        for (size_t t = 0; t < 8; ++t)
            for (size_t j = 0; j < 32; ++j)
                out[32 * t + j] = dot(Pt(l).subspan(32 * t, 32), b[t][j]);
        return out;
    }
    // Evaluate B chi_y in the same bit basis as the public encoder, solely
    // from the scalar bits and fixed local map.
    V apply(const Factors &f, Pt high) const {
        V beta = eq(high), out(f.k * 2);
        check(beta.size() * 128 == f.k, "outer groups");
        using Table = std::array<Row, 256>;
        vector<Table> tab(32);
        for (size_t t = 0; t < 8; ++t)
            for (size_t j = 0; j < 4; ++j) {
                auto &v = tab[t * 4 + j];
                for (unsigned mask = 1; mask < 256; ++mask) {
                    auto &base = b[t][j * 8 + std::countr_zero(mask)];
                    for (unsigned h = 0; h < 32; ++h)
                        v[mask][h] = v[mask & (mask - 1)][h] ^ base[h];
                }
            }
#pragma omp parallel for
        for (size_t i = 0; i < f.scalar.size(); ++i) {
            auto z = f.scalar[i];
            auto *a = &tab[4 * (i % 8)];
            for (unsigned h = 0; h < 32; ++h) {
                F v = a[0][z & 255][h] ^ a[1][(z >> 8) & 255][h] ^ a[2][(z >> 16) & 255][h] ^
                      a[3][z >> 24][h];
                out[32 * i + h] = mul(v, beta[i / 8]);
            }
        }
        return out;
    }
};
// Sum_{j<i} chi_u(i)*chi_z(j)*chi_t(j), in O(log T). With t omitted,
// this is the two-input MLE of strictPrefix. The order is MSB first.
F prefix_eval(Pt u, Pt z, Pt t = {}) {
    check(u.size() == z.size() && (t.empty() || z.size() == t.size()), "prefix dimension");
    F larger = 0, equal = 1;
    for (size_t j = u.size(); j-- > 0;) {
        F v0 = z[j] ^ 1, v1 = z[j];
        if (!t.empty()) {
            v0 = mul(v0, t[j] ^ 1);
            v1 = mul(v1, t[j]);
        }
        larger = mul(larger, v0 ^ v1) ^ mul(equal, mul(u[j], v0));
        equal = mul(equal, mul(u[j] ^ 1, v0) ^ mul(u[j], v1));
    }
    return larger;
}
} // namespace spinfold
} // namespace
