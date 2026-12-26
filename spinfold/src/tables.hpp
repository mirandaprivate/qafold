#pragma once
#include "structure.hpp"
namespace {
namespace spinfold {
struct LinearClaim {
    Tensor z;
    V weights;
    F y;
    bool continuation = false; // next summand of one family, not another assertion
};
using Claims = vector<LinearClaim>;
// Each family is a set of binary planes with a common row dimension. Split
// long planes into columns and pair short planes before zero padding. All are committed together.
struct Layout {
    size_t start = 0, n = 0, planes = 0, blocks = 0;
    size_t pack = 1;
    size_t end() const { return start + blocks * (planes / pack); }
    void make(size_t offset, size_t N, size_t width, size_t rows) {
        start = offset;
        n = N;
        planes = width;
        pack = n < rows && planes % 2 == 0 ? 2 : 1;
        blocks = std::max<size_t>(1, n / rows);
        check(std::has_single_bit(n) && std::has_single_bit(rows), "bad layout");
    }
};
struct Info {
    size_t input = 0, rows = 0, width = 0, pairs = 0;
    Layout outer, route, pre, inv;
    Digest root{};
    Info() = default;
    Info(size_t k, size_t next) : input(k), rows(next) {
        outer.make(0, k / 128, 256, next);
        pre.make(outer.end(), k / 32, D * D, next);
        inv.make(pre.end(), k / 32, D * D, next);
        route.make(inv.end(), k / 2, lg(k / 2), next);
        width = ((route.end() + 511) / 512) * 512;
        // One extra Boolean plane joins a pair of packet address bits.
        // Fill otherwise unused SIMD lanes without adding a stripe.
        pairs = std::min<size_t>(lg(k / 2) / 2, (width - route.end()) / route.blocks);
        route.make(inv.end(), k / 2, lg(k / 2) + pairs, next);
        check(route.end() <= width, "packet table width");
    }
    // Change an assertion about a family of binary planes into a linear
    // form on columns of the common, shorter, committed matrix.
    LinearClaim assertion(const Layout &t, Tensor z, Pt coeff, F y, size_t half = 0) const {
        check(z.w.size() == lg(t.n) && coeff.size() == t.planes, "family mismatch");
        Tensor hi;
        if (t.n > rows) {
            hi.w.assign(z.w.begin() + lg(rows), z.w.end());
            z.w.resize(lg(rows));
        }
        if (t.pack == 2)
            z.w.push_back({F(1 ^ half), F(half)});
        while (z.w.size() < lg(rows))
            z.w.push_back({1, 0});
        auto s = hi.table();
        V w(width);
        check(s.size() == t.blocks, "column split");
        for (size_t h = 0; h < t.planes / t.pack; ++h)
            for (size_t b = 0; b < t.blocks; ++b)
                w[t.start + h * t.blocks + b] = mul(s[b], coeff[h + half * (t.planes / t.pack)]);
        return {move(z), move(w), y, half == 1};
    }
    void bind(Claims &claims, const Layout &t, const Tensor &z, Pt coeff, F y) const {
        for (size_t h = 0; h < t.pack; ++h)
            claims.push_back(assertion(t, z, coeff, h ? 0 : y, h));
    }
};
struct Advice {
    Factors f;
    Matrix bits;
    unique_ptr<Tree> tree;
    Advice(Info &h, const Profile &next)
        : f(h.input), bits(h.width / 512 * h.rows), tree(make_unique<Tree>(next, h.width, true)) {
        auto put = [&](const Layout &l, size_t i, size_t plane) {
            if (l.pack == 2 && plane >= l.planes / 2) {
                i += l.n;
                plane -= l.planes / 2;
            }
            size_t col = l.start + plane * l.blocks + i / h.rows;
            bits[(col / 512) * h.rows + i % h.rows].b[(col % 512) / 8] |= byte(1u << (col % 8));
        };
// A thread owns both packed halves of its family. Distinct families can
// share a byte, so their writes are separated by worksharing barriers.
#pragma omp parallel for schedule(static)
        for (size_t r = 0; r < h.rows; ++r) {
            for (size_t i = r; i < h.outer.n; i += h.rows)
                for (size_t t = 0; t < 8; ++t)
                    for (uint32_t x = f.scalar[8 * i + t]; x; x &= x - 1)
                        put(h.outer, i, 32 * t + std::countr_zero(x));
        }
#pragma omp parallel for schedule(static)
        for (size_t r = 0; r < h.rows; ++r) {
            for (size_t i = r; i < h.route.n; i += h.rows) {
                for (uint32_t x = f.perm[i]; x; x &= x - 1)
                    put(h.route, i, std::countr_zero(x));
                for (unsigned j = 0; j < h.pairs; ++j)
                    if (((f.perm[i] >> (j * 2)) & 3) == 3)
                        put(h.route, i, lg(h.route.n) + j);
            }
        }
#pragma omp parallel for schedule(static)
        for (size_t r = 0; r < h.rows; ++r) {
            for (size_t i = r; i < h.pre.n; i += h.rows)
                for (size_t a = 0; a < D; ++a) {
                    for (uint32_t x = f.p[i][a]; x; x &= x - 1)
                        put(h.pre, i, D * a + std::countr_zero(x));
                    for (uint32_t x = f.q[i][a]; x; x &= x - 1)
                        put(h.inv, i, D * a + std::countr_zero(x));
                }
        }
        h.root = tree->commit(next, bits, {});
    }
};
struct Pending {
    V z;
    F y;
};
// Reduce the incoming witness and table queries to one linear assertion
// about the same left projection. No assumption that their points agree.
[[maybe_unused]] Pending merge(Channel &ch, size_t k, Pt witness, const Matrix *bits,
                               Claims &claims, Pt point, F value) {
    check(!claims.empty(), "expected auxiliary claims");
    auto width = bit(point.size()) / k, aux = claims[0].weights.size();
    auto mix = ch.random("merge public claims", claims.size());
    for (size_t i = 0; i < claims.size(); ++i)
        if (claims[i].continuation) {
            check(i > 0 && !claims[i - 1].continuation && claims[i].y == 0, "misplaced table half");
            mix[i] = mix[i - 1];
        }
    auto cw = eq(point.subspan(lg(k)));
    Tensor lw(point.first(lg(k)));
    vector<PairIP> ip;
    if (ch.prove)
        ip.push_back({lw.table(), f_right(witness, k, cw)});
    for (size_t i = 0; i < claims.size(); ++i) {
        auto &t = claims[i];
        check(t.weights.size() == aux, "aux width");
        value ^= mul(mix[i], t.y);
        if (ch.prove) {
            V l = t.z.table();
            for (auto &x : l)
                x = mul(x, mix[i]);
            ip.push_back({move(l), bit_right(*bits, k, t.weights)});
        }
    }
    auto st = sc(ch, value, lg(k), ip);
    V combined(width + aux);
    auto a = lw.eval(st.x);
    for (size_t i = 0; i < width; ++i)
        combined[i] = mul(cw[i], a);
    for (size_t j = 0; j < claims.size(); ++j) {
        auto factor = mul(mix[j], claims[j].z.eval(st.x));
        for (size_t i = 0; i < aux; ++i)
            combined[i + width] ^= mul(factor, claims[j].weights[i]);
    }
    claims.clear();
    claims.push_back({{}, move(combined), st.y});
    return {move(st.x), st.y};
}
} // namespace spinfold
} // namespace
