#pragma once
#include "tables.hpp"
namespace {
namespace spinfold {
// Packet permutation claim:
//   sum_p h(p) prod_b (1+x_b+pi_b(p)).
// h includes contraction with the two low (intra-packet) coordinates.
// The product identity is used only on Boolean p before sumcheck.
struct RouteResult {
    V z;
    F value;
    LinearClaim binding;
};
RouteResult prove_route(Channel &c, const Info &info, const Factors *f, Pt point, F target, Pt wh) {
    Pt x = point.subspan(2);
    unsigned d = x.size();
    size_t n = bit(d);
    check(d < 27 && n == info.route.n, "permutation degree");
    const unsigned pairs = info.pairs, blocks = d - pairs, terms = blocks + 1, evals = terms + 1;
    // First-touch all routing arrays in their parallel writers. Every slot is
    // assigned before the first round, including the final contraction below.
    vector<unique_ptr<F[]>> v;
    if (c.prove) {
        auto four = eq(point.first(2));
        v.reserve(terms);
        for (unsigned j = 0; j < terms; ++j)
            v.emplace_back(std::make_unique_for_overwrite<F[]>(n));
#pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            F a = 0;
            for (unsigned b = 0; b < 4; ++b)
                a ^= mul(wh[i * 4 + b], four[b]);
            v[blocks][i] = a;
        }
        constexpr size_t chunk = 8192;
#pragma omp parallel for collapse(2) schedule(static)
        for (unsigned j = 0; j < blocks; ++j) {
            for (size_t lo = 0; lo < n; lo += chunk) {
                size_t end = std::min(lo + chunk, n);
                if (j < pairs) {
                    const F a = 1 ^ x[2 * j], b = 1 ^ x[2 * j + 1], ab = mul(a, b);
                    const F lut[4] = {ab, ab ^ b, ab ^ a, ab ^ a ^ b ^ 1};
                    for (size_t i = lo; i < end; ++i)
                        v[j][i] = lut[(f->perm[i] >> (2 * j)) & 3u];
                } else {
                    for (size_t i = lo; i < end; ++i)
                        v[j][i] = 1 ^ x[j + pairs] ^ ((f->perm[i] >> (j + pairs)) & 1u);
                }
            }
        }
    }
    V proof(evals), r;
    for (unsigned round = 0; round < d; ++round) {
        n >>= 1;
        if (c.prove) {
            std::fill(proof.begin(), proof.end(), 0);
#pragma omp parallel if (n >= 512)
            {
                F acc[32] = {};
                size_t done = 0;
#if SPINFOLD_LANES
                // Keep four independent rows in the lanes. The polynomial
                // recurrence now needs no cross-lane shifts or padding.
                done = n / 4 * 4;
                Quad sums[32]{};
#pragma omp for schedule(static) nowait
                for (size_t i = 0; i < done; i += 4) {
                    Quad poly[32];
                    poly[0] = load4(&v[0][i]);
                    poly[1] = poly[0] ^ load4(&v[0][i + n]);
                    for (unsigned j = 1; j < terms; ++j) {
                        const Quad a = load4(&v[j][i]), b = a ^ load4(&v[j][i + n]);
                        poly[j + 1] = mul4(poly[j], b);
                        for (unsigned k = j; k > 0; --k)
                            poly[k] = sum4(poly[k], a, poly[k - 1], b);
                        poly[0] = mul4(poly[0], a);
                    }
                    for (unsigned k = 0; k < evals; ++k)
                        sums[k] ^= poly[k];
                }
                for (unsigned k = 0; k < evals; ++k) {
                    F x[4];
                    save4(x, sums[k]);
                    acc[k] = x[0] ^ x[1] ^ x[2] ^ x[3];
                }
#endif
#pragma omp for schedule(static) nowait
                for (size_t i = done; i < n; ++i) {
                    // Multiply the terms as polynomials and aggregate coefficients.
                    // Coefficient representation works directly in characteristic two.
                    F poly[32];
                    poly[0] = v[0][i];
                    poly[1] = v[0][i] ^ v[0][i + n];
                    for (unsigned j = 1; j < terms; ++j) {
                        F a = v[j][i], b = a ^ v[j][i + n];
                        if (!b) {
                            poly[j + 1] = 0;
                            for (unsigned k = 0; k <= j; ++k)
                                poly[k] = mul(poly[k], a);
                        } else if (b == 1) {
                            poly[j + 1] = poly[j];
                            for (unsigned k = j; k > 0; --k)
                                poly[k] = mul(poly[k], a) ^ poly[k - 1];
                            poly[0] = mul(poly[0], a);
                        } else {
                            poly[j + 1] = mul(poly[j], b);
                            for (unsigned k = j; k > 0; --k)
                                poly[k] = mul(poly[k], a) ^ mul(poly[k - 1], b);
                            poly[0] = mul(poly[0], a);
                        }
                    }
                    for (unsigned k = 0; k < evals; ++k)
                        acc[k] ^= poly[k];
                }
#pragma omp critical
                {
                    for (unsigned k = 0; k < evals; ++k)
                        proof[k] ^= acc[k];
                }
            }
        }
        c.msg("routing polynomial", proof.data(), 16 * evals);
        F sum = 0;
        for (unsigned j = 1; j < evals; ++j)
            sum ^= proof[j];
        check(sum == target, "invalid routing sum");
        F s = c.rand("routing coordinate");
        r.push_back(s);
        target = proof.back();
        for (unsigned j = terms; j-- > 0;)
            target = mul(target, s) ^ proof[j];
        if (c.prove) {
#if SPINFOLD_LANES
            if (n >= 4) {
                const Quad t = splat(s);
#pragma omp parallel for collapse(2) schedule(static) if (n >= 1024)
                for (unsigned j = 0; j < terms; ++j)
                    for (size_t i = 0; i < n; i += 4) {
                        Quad a = load4(&v[j][i]), b = load4(&v[j][i + n]);
                        save4(&v[j][i], a ^ mul4(t, a ^ b));
                    }
                continue;
            }
#endif
#pragma omp parallel for collapse(2) schedule(static) if (n >= 1024)
            for (unsigned j = 0; j < terms; ++j)
                for (size_t i = 0; i < n; ++i)
                    v[j][i] ^= mul(s, v[j][i] ^ v[j][i + n]);
        }
    }
    std::reverse(r.begin(), r.end());
    F h = c.send("inner MLE", c.prove ? v[blocks][0] : 0);
    V factors(blocks);
    if (c.prove)
        for (unsigned j = 0; j < blocks; ++j)
            factors[j] = v[j][0];
    c.msg("route factors", factors.data(), 16 * blocks);
    F g = h;
    for (auto xj : factors)
        g = mul(g, xj);
    check(g == target, "invalid route terminal");
    V mix = c.random("route factor batch", blocks);
    V weights(d + pairs);
    F folded = dot(mix, factors);
    // Expand (a + bit_0)(b + bit_1) against the three bound bit planes.
    // Only at Boolean inputs is their product the third plane. Its evaluation
    // at r must be opened independently of the first two evaluations.
    for (unsigned j = 0; j < blocks; ++j) {
        if (j < pairs) {
            F a = 1 ^ x[2 * j], b = 1 ^ x[2 * j + 1];
            folded ^= mul(mix[j], mul(a, b));
            weights[2 * j] = mul(mix[j], b);
            weights[2 * j + 1] = mul(mix[j], a);
            weights[d + j] = mix[j];
        } else {
            folded ^= mul(mix[j], 1 ^ x[j + pairs]);
            weights[j + pairs] = mix[j];
        }
    }
    auto binding = info.assertion(info.route, Tensor(r), weights, folded);
    return {fused(point.first(2), r), h, move(binding)};
}
} // namespace spinfold
} // namespace
