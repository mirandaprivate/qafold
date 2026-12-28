#pragma once
#include "lanes.hpp"
#include <fstream>
#include <numeric>
#include <unordered_set>
#include <memory>
#include <sys/resource.h>
#include <limits>
#include <optional>

namespace {
namespace spinfold {
using V = vector<F>;
using Pt = span<const F>;
using Ind = vector<size_t>;
using Bytes = vector<byte>;
using std::make_unique;
using std::move;
using std::string;
using std::unique_ptr;
constexpr unsigned qrows = 2045; // δ'=0.03333, 100 bits per row event
constexpr size_t bit(unsigned n) { return size_t(1) << n; }
unsigned lg(size_t n) {
    check(std::has_single_bit(n), "expected power of two");
    return std::countr_zero(n);
}
F dot(Pt a, Pt b) {
    check(a.size() == b.size(), "dot size");
    F s = 0;
#pragma omp parallel for reduction(^ : s) if (a.size() >= 65536)
    for (size_t i = 0; i < a.size(); ++i)
        s ^= mul(a[i], b[i]);
    return s;
}
F chi(Pt z, size_t index) {
    F y = 1;
    for (F x : z) {
        y = mul(y, x ^ 1 ^ (index & 1));
        index >>= 1;
    }
    return y;
}
[[maybe_unused]] F eq_pt(Pt a, Pt b) {
    check(a.size() == b.size(), "eq size");
    F v = 1;
    for (size_t j = 0; j < a.size(); ++j)
        v = mul(v, 1 ^ a[j] ^ b[j]);
    return v;
}
// A general rank-one tensor. Pairs may have sum zero. Never divide by their sum.
struct Tensor {
    vector<std::array<F, 2>> w;
    Tensor() = default;
    explicit Tensor(Pt x) {
        for (auto a : x)
            w.push_back({1 ^ a, a});
    }
    F eval(Pt x) const {
        check(x.size() == w.size(), "tensor length");
        F s = 1;
        for (size_t i = 0; i < x.size(); ++i)
            s = mul(s, w[i][0] ^ mul(x[i], w[i][0] ^ w[i][1]));
        return s;
    }
    V table() const {
        V v(bit(w.size()));
        v[0] = 1;
        size_t n = 1;
        for (auto [a, b] : w) {
            for (size_t i = 0; i < n; ++i) {
                v[i + n] = mul(v[i], b);
                v[i] = mul(v[i], a);
            }
            n *= 2;
        }
        return v;
    }
};
struct Count {
    size_t rows = 0, aux = 0, paths = 0, tail = 0, u = 0, gproof = 0;
    double outer = 0, route = 0, inner = 0, g = 0, sc = 0, batch = 0, compress = 0, hash = 0,
           next = 0;
    void print(const char *id) const {
        std::cout << ",\"" << id << "\":{\"gen\":" << g << ",\"outer_ip\":" << outer
                  << ",\"route\":" << route << ",\"inner\":" << inner << ",\"switch_sc\":" << sc
                  << ",\"batch\":" << batch << ",\"compress\":" << compress << ",\"auth\":" << hash
                  << ",\"next\":" << next << ",\"rows_B\":" << rows << ",\"aux_rows_B\":" << aux
                  << ",\"paths_B\":" << paths << ",\"tail_B\":" << tail << ",\"u_B\":" << u
                  << ",\"gen_B\":" << gproof << "}";
    }
};
// A verifier channel can only read the wire and the public statement.
// Lengths, order and challenge labels are public. Every message is absorbed.
struct Channel {
    bool prove;
    Bytes &wire;
    size_t offset = 0;
    Transcript t;
    Count stats;
    vector<std::pair<string, size_t>> landmarks;
    Channel(bool p, Bytes &bytes) : prove(p), wire(bytes) {
        if (p)
            check(bytes.empty(), "proof not empty");
    }
    void msg(const char *label, void *data, size_t len) {
        if (!len)
            return;
        if (prove) {
            auto b = static_cast<const byte *>(data);
            if (landmarks.empty() || landmarks.back().first != label)
                landmarks.emplace_back(label, offset);
            wire.insert(wire.end(), b, b + len);
        } else {
            check(offset <= wire.size() && len <= wire.size() - offset, "truncated proof");
            std::memcpy(data, wire.data() + offset, len);
        }
        offset += len;
        t.put(label, data, len);
    }
    F send(const char *label, F a = 0) {
        msg(label, &a, 16);
        return a;
    }
    F rand(const char *label) {
        F r;
        t.draw(label, &r, 16);
        return r;
    }
    V random(const char *label, size_t n) {
        V r(n);
        t.draw(label, r.data(), n * 16);
        return r;
    }
    Ind indices(size_t n) {
        check(n >= qrows && std::has_single_bit(n), "sampling range");
        // Distinct indices, sampled without replacement. Masking is exact here.
        std::unordered_set<size_t> seen;
        Ind idx;
        uint32_t buf[4096];
        while (idx.size() < qrows) {
            t.draw("row indices", buf, sizeof(buf));
            for (auto b : buf) {
                size_t x = b & (n - 1);
                if (seen.insert(x).second)
                    idx.push_back(x);
                if (idx.size() == qrows)
                    break;
            }
        }
        std::sort(idx.begin(), idx.end());
        return idx;
    }
    void finish() const { check(offset == wire.size(), "extra proof bytes"); }
};
struct PairIP {
    V a, b;
};
struct SCTerm {
    V x, a, b;
    F y;
};
// Tensor products in the reference driver's LSB-first order. Two small
// selector tables replace the repeated full-vector expansion passes.
V selector(Pt z) {
    if (z.size() < 15)
        return eq(z);
    const auto lo = eq(z.first(10)), hi = eq(z.subspan(10));
    V out(lo.size() * hi.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < hi.size(); ++i) {
        F *row = out.data() + i * lo.size();
#if SPINFOLD_LANES
        const auto scale = splat(hi[i]);
        for (size_t j = 0; j < lo.size(); j += 4)
            save4(row + j, mul4(scale, load4(lo.data() + j)));
#else
        for (size_t j = 0; j < lo.size(); ++j)
            row[j] = mul(hi[i], lo[j]);
#endif
    }
    return out;
}

// Bind the previous challenge and accumulate the next polynomial in the
// same scan, as in Castor. Each worker owns disjoint quarter positions.
// Products used only in the sum can be XORed before GF(2^128) reduction.
template<bool bind> std::pair<F, F> ip_coefficients(PairIP &p, size_t n, F prior) {
    F s0 = 0, s2 = 0;
    auto *a = p.a.data(), *b = p.b.data();
#if SPINFOLD_LANES
    if (n >= 4) {
        const Quad r = splat(prior);
#pragma omp parallel reduction(^ : s0, s2) if (n >= 32768)
        {
            RawProduct c{}, q{};
#pragma omp for schedule(static)
            for (size_t i = 0; i < n; i += 4) {
                auto ax = load4(a + i), bx = load4(b + i);
                auto ay = load4(a + n + i), by = load4(b + n + i);
                if constexpr (bind) {
                    ax ^= mul4(r, ax ^ load4(a + 2 * n + i));
                    bx ^= mul4(r, bx ^ load4(b + 2 * n + i));
                    ay ^= mul4(r, ay ^ load4(a + 3 * n + i));
                    by ^= mul4(r, by ^ load4(b + 3 * n + i));
                    save4(a + i, ax);
                    save4(b + i, bx);
                    save4(a + n + i, ay);
                    save4(b + n + i, by);
                }
                const auto u = clprod(ax, bx), v = clprod(ax ^ ay, bx ^ by);
                c.lo ^= u.lo;
                c.hi ^= u.hi;
                q.lo ^= v.lo;
                q.hi ^= v.hi;
            }
            F u[4], v[4];
            save4(u, reduce4(c));
            save4(v, reduce4(q));
            for (unsigned j = 0; j < 4; ++j) {
                s0 ^= u[j];
                s2 ^= v[j];
            }
        }
        return {s0, s2};
    }
#endif
#pragma omp parallel for schedule(static) reduction(^ : s0, s2) if (n >= 32768)
    for (size_t i = 0; i < n; ++i) {
        if constexpr (bind) {
            a[i] ^= mul(prior, a[i] ^ a[i + 2 * n]);
            b[i] ^= mul(prior, b[i] ^ b[i + 2 * n]);
            a[i + n] ^= mul(prior, a[i + n] ^ a[i + 3 * n]);
            b[i + n] ^= mul(prior, b[i + n] ^ b[i + 3 * n]);
        }
        s0 ^= mul(a[i], b[i]);
        s2 ^= mul(a[i] ^ a[i + n], b[i] ^ b[i + n]);
    }
    return {s0, s2};
}
// Sum of dot products, characteristic two. At each round send c0 and c2.
// g(0)+g(1)=claim fixes c1=claim+c2. The value 2 would equal 0 here.
SCTerm sc(Channel &ch, F claim, unsigned logn, vector<PairIP> &pairs) {
    size_t n = bit(logn);
    V x;
    if (ch.prove)
        for (auto &p : pairs)
            check(p.a.size() == n && p.b.size() == n, "IP input");
    for (unsigned d = 0; d < logn; ++d) {
        n >>= 1;
        F p0 = 0, p2 = 0;
        if (ch.prove)
            for (auto &p : pairs) {
                const auto [s0, s2] = d == 0 ? ip_coefficients<false>(p, n, 0)
                                              : ip_coefficients<true>(p, n, x.back());
                p0 ^= s0;
                p2 ^= s2;
            }
        p0 = ch.send("ip constant", p0);
        p2 = ch.send("ip quadratic", p2);
        F r = ch.rand("ip challenge");
        x.push_back(r);
        claim = p0 ^ mul(r, claim ^ p2 ^ mul(p2, r));
        // All other folds are consumed by the next coefficient pass.
        if (ch.prove && n == 1)
            for (auto &p : pairs) {
                p.a[0] ^= mul(r, p.a[0] ^ p.a[1]);
                p.b[0] ^= mul(r, p.b[0] ^ p.b[1]);
            }
    }
    std::reverse(x.begin(), x.end());
    SCTerm out{move(x), {}, {}, claim};
    if (ch.prove) {
        F v = 0;
        for (auto &p : pairs) {
            out.a.push_back(p.a[0]);
            out.b.push_back(p.b[0]);
            v ^= mul(p.a[0], p.b[0]);
        }
        check(v == claim, "IP prover identity");
    }
    pairs.clear();
    return out;
}
SCTerm one_ip(Channel &c, F claim, unsigned n, V a, V b) {
    vector<PairIP> p;
    if (c.prove)
        p.push_back({move(a), move(b)});
    return sc(c, claim, n, p);
}
// Keep all points in LSB-first order including the reference bit layout.
V fused(Pt lo, Pt hi) {
    V v(lo.begin(), lo.end());
    v.insert(v.end(), hi.begin(), hi.end());
    return v;
}
// The published Turbo distance table lists only even exponents 14..26.
// PacketRs8T64 also accepts other sizes, which the finite theorem does not cover.
constexpr bool listed_size(unsigned l) { return l >= 14 && l <= 26 && l % 2 == 0; }
size_t message_size(unsigned l) {
    check(listed_size(l), "length outside the finite Turbo SPIN distance table");
    return bit(l);
}
struct Profile {
    unsigned logk;
    size_t k, n;
    spin::Code code;
    explicit Profile(unsigned l)
        : logk(l), k(message_size(l)), n(2 * k), code({.message_size = k,
                                              .parameters = spin::Parameters::PacketRs8T64,
                                              .route_seed = 17,
                                              .inner_seed = 41}) {
        check(code.supports_forward() && code.supports_transpose(), "spin ops");
    }
    V forward(Pt m) const {
        auto w = code.make_workspace();
        V y(n);
        code.forward<F>(m, y, w);
        return y;
    }
    V transpose(Pt m) const {
        auto w = code.make_workspace();
        V y(k);
        code.transpose<F>(m, y, w);
        return y;
    }
};
struct Sparse {
    const Ind &ind;
    Pt weights;
    F eval(Pt x) const {
        F a = 0;
        for (size_t i = 0; i < ind.size(); ++i)
            a ^= mul(weights[i], chi(x, ind[i]));
        return a;
    }
    V dense(size_t n) const {
        V out(n);
        for (size_t i = 0; i < ind.size(); ++i)
            out[ind[i]] = weights[i];
        return out;
    }
    F apply(Pt v) const {
        F a = 0;
        for (size_t i = 0; i < ind.size(); ++i)
            a ^= mul(v[ind[i]], weights[i]);
        return a;
    }
};
} // namespace spinfold
} // namespace
