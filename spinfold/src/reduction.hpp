#pragma once
#include "route.hpp"
namespace {
namespace spinfold {
// Reuse the two vectors required by the generator proof to form the
// adjoint B^T P^T H^T d. The Turbo outer routine reads groups of 256
// coordinates at a stride of 260, with four words of padding.
struct Adjoint {
    V w, wh;
    V apply(const Factors &f, const Sparse &d) {
        namespace rs = spin::detail::rs8;
        const auto &plan = *f.turbo;
        static_assert(sizeof(rs::Block) == sizeof(F) && rs::groupStride == 260);
        static_assert(alignof(Stripe) >= 64 && sizeof(Stripe) == 4 * sizeof(F));
        check(plan.k == f.k && plan.groups * 256 == 2 * f.k, "Turbo adjoint dimensions");
        wh = f.Ht(d.dense(2 * f.k));
        w = f.route(wh, true);
        auto tmp = std::make_unique_for_overwrite<Stripe[]>(plan.scratchBlocks() / 4);
#pragma omp parallel for schedule(static)
        for (size_t g = 0; g < plan.groups; ++g)
            std::memcpy(tmp.get() + (rs::groupStride / 4) * g, &w[g * 256], 256 * sizeof(F));
        V result(f.k);
        rs::outerFast(reinterpret_cast<const rs::Block *>(tmp.get()),
                      reinterpret_cast<rs::Block *>(result.data()), plan);
        return result;
    }
};

// A generator MLE has a tensor on both sides. A folded row check has a
// sparse left side. Both use the same reduction and table opening protocol.
struct TensorLeft {
    Pt x;
    F eval(Pt z) const { return eq_pt(x, z); }
    V dense(size_t n) const {
        check(n == bit(x.size()), "tensor length");
        return selector(x);
    }
};
[[maybe_unused]] void left_coefficients(const Sparse &d, V &u) {
    for (size_t j = 0; j < d.ind.size(); ++j) {
        size_t i = d.ind[j] / 64;
        for (auto mask = A[d.ind[j] % 64]; mask; mask &= mask - 1)
            u[i * 32 + std::countr_zero(mask)] ^= d.weights[j];
    }
}
[[maybe_unused]] void left_coefficients(const TensorLeft &d, V &u) {
    auto low = At(eq(d.x.first(6)));
    auto high = eq(d.x.subspan(6));
    for (size_t i = 0; i < high.size(); ++i)
        for (size_t a = 0; a < D; ++a)
            u[i * 32 + a] = mul(high[i], low[a]);
}
[[maybe_unused]] F fixed_left(const Sparse &d, Pt zt, Pt t1, Pt za) {
    F s = 0;
    for (size_t i = 0; i < d.ind.size(); ++i) {
        size_t t = d.ind[i] / 64;
        F wt = mul(chi(zt, t), chi(t1, t));
        s ^= mul(mul(wt, d.weights[i]), select_sum(za, A[d.ind[i] % 64]));
    }
    return s;
}
[[maybe_unused]] F fixed_left(const TensorLeft &d, Pt zt, Pt t1, Pt za) {
    F s = dot(za.first(D), At(eq(d.x.first(6))));
    for (size_t i = 0; i < zt.size(); ++i) {
        F a = d.x[i + 6], b = zt[i], c = t1[i];
        s = mul(s, mul(mul(a, b), c) ^ mul(mul(1 ^ a, 1 ^ b), 1 ^ c));
    }
    return s;
}
// Prove d^T H chi_z. d has q nonzero entries. No dense factor is used by V.
// u_{i,a}=(d_i^T A)_a, b=A^T chi_{z_lo}.
// L_{i,c}=sum_a u_{i,a} P_i[a,c]
// S_{i,c}=sum_{j<i} chi_{z_hi}(j) (Q_j b)_c
// Reduce <L,S> over time and the 22 states (zero-padded to 32).
template <class Left>
void inner(Channel &ch, const Info &info, const Factors *f, const Left &d, Pt z, F value,
           Claims &out) {
    Pt high = z.subspan(6);
    auto b = At(eq(z.first(6)));
    size_t T = bit(high.size());
    check(T == info.input / 32, "state dimension");
    V l, s, u;
    F base = d.eval(z);
    if (ch.prove) {
        l.resize(32 * T);
        s.resize(32 * T);
        u.resize(32 * T);
        left_coefficients(d, u);
        auto hi = eq(high);
#pragma omp parallel for
        for (size_t i = 0; i < T; ++i) {
            auto v = tmatvec(f->p[i], Pt(u).subspan(i * 32, D)), r = matvec(f->q[i], b);
            for (size_t a = 0; a < D; ++a) {
                l[i * 32 + a] = v[a];
                s[i * 32 + a] = mul(r[a], hi[i]);
            }
        }
        State acc{};
        for (size_t i = 0; i < T; ++i)
            for (size_t a = 0; a < D; ++a) {
                F v = s[i * 32 + a];
                s[i * 32 + a] = acc[a];
                acc[a] ^= v;
            }
    }
    auto term = one_ip(ch, value ^ base, lg(T) + 5, move(l), move(s));
    F left = ch.send("prefix left", ch.prove ? term.a[0] : 0);
    F right = ch.send("prefix right", ch.prove ? term.b[0] : 0);
    check(mul(left, right) == term.y, "bad prefix dot");
    Pt zt = Pt(term.x).subspan(5);
    auto zc = eq(Pt(term.x).first(5));
    // Left endpoint. The sparse multiplier of the P-table MLE is evaluated
    // directly at the final sumcheck point, using only d and A.
    V p;
    if (ch.prove) {
        p.resize(32 * T);
        auto a = eq(zt);
#pragma omp parallel for
        for (size_t i = 0; i < T; ++i) {
            auto v = matvec(f->p[i], zc);
            for (size_t j = 0; j < D; ++j) {
                u[i * 32 + j] = mul(u[i * 32 + j], a[i]);
                p[i * 32 + j] = v[j];
            }
        }
    }
    auto lterm = one_ip(ch, left, lg(T) + 5, move(u), move(p));
    auto za = eq(Pt(lterm.x).first(5));
    Pt t1 = Pt(lterm.x).subspan(5);
    F lfixed = fixed_left(d, zt, t1, za);
    F pre = ch.send("prefix matrix", ch.prove ? lterm.b[0] : 0);
    check(mul(pre, lfixed) == lterm.y, "prefix P opening");
    V pweights(D * D);
    for (size_t a = 0; a < D; ++a)
        for (size_t c = 0; c < D; ++c)
            pweights[D * a + c] = mul(za[a], zc[c]);
    info.bind(out, info.pre, Tensor(t1), pweights, pre);
    // Right endpoint. The strict triangular matrix is never stored.
    V q, w;
    if (ch.prove) {
        auto a = eq(zt);
        w = eq(high);
        q.resize(T);
        F acc = 0;
        for (size_t j = T; j-- > 0;) {
            w[j] = mul(w[j], acc);
            acc ^= a[j];
        }
#pragma omp parallel for
        for (size_t j = 0; j < T; ++j) {
            auto v = matvec(f->q[j], b);
            F sum = 0;
            for (size_t c = 0; c < D; ++c)
                sum ^= mul(zc[c], v[c]);
            q[j] = sum;
        }
    }
    auto rterm = one_ip(ch, right, lg(T), move(w), move(q));
    F inv = ch.send("prefix inverse", ch.prove ? rterm.b[0] : 0);
    check(mul(inv, prefix_eval(zt, high, rterm.x)) == rterm.y, "prefix Q opening");
    V qweights(D * D);
    for (size_t a = 0; a < D; ++a)
        for (size_t c = 0; c < D; ++c)
            qweights[D * a + c] = mul(zc[a], b[c]);
    info.bind(out, info.inv, Tensor(rterm.x), qweights, inv);
}
// This is the actual generator query left by the batched SwitchFold check.
// Its right argument is a tensor and the left argument is sparse.
// Both the packet map and the outer are reduced at the SAME IP endpoint.
template <class Left>
Claims generator(Channel &ch, const Info &info, const Advice *a, const Left &d, Pt y,
                 F target, Adjoint adj = {}) {
    const Factors *f = a ? &a->f : nullptr;
    const size_t k = info.input;
    double started = now();
    auto &[w, wh] = adj;
    V r;
    Outer outer(y.first(7));
    if (ch.prove) {
        if (w.empty()) {
            wh = f->Ht(d.dense(2 * k));
            w = f->route(wh, true);
        }
        check(w.size() == 2 * k && wh.size() == 2 * k, "adjoint dimensions");
        r = outer.apply(*f, y.subspan(7));
    }
    auto split = one_ip(ch, target, lg(2 * k), move(w), move(r));
    F a1 = ch.send("permuted adjoint", ch.prove ? split.a[0] : 0);
    F b1 = ch.send("outer MLE", ch.prove ? split.b[0] : 0);
    check(mul(a1, b1) == split.y, "outer dot terminal");
    Claims out;
    Pt x = split.x;
    // B is block-diagonal across the 128->256 outer groups. Contract a
    // fixed RS basis with the low coordinates, then query the scalar bits.
    Tensor groups(x.subspan(8));
    for (size_t i = 0; i < groups.w.size(); ++i) {
        groups.w[i][0] = mul(groups.w[i][0], 1 ^ y[i + 7]);
        groups.w[i][1] = mul(groups.w[i][1], y[i + 7]);
    }
    auto bweights = outer.weights(x.first(8));
    info.bind(out, info.outer, move(groups), bweights, b1);
    ch.stats.outer += now() - started;
    started = now();
    auto routed = prove_route(ch, info, f, x, a1, wh);
    out.push_back(move(routed.binding));
    ch.stats.route += now() - started;
    started = now();
    inner(ch, info, f, d, routed.z, routed.value, out);
    ch.stats.inner += now() - started;
    check(out.size() == info.outer.pack + 1 + info.pre.pack + info.inv.pack,
          "expected four public families");
    return out;
}
} // namespace spinfold
} // namespace
