#include "reduction.hpp"
namespace {
namespace spinfold {
// The standalone diagnostic discharges all four final assertions directly
// from the packed binary tables. The PCS uses the next recursive level instead.
size_t check_mle(const Info &info, const Advice &a, Pt x, Pt y, F v) {
    Bytes wire;
    for (bool prove : {true, false}) {
        Channel ch(prove, wire);
        ch.t.put("standalone MLE", info.root.data(), 32);
        ch.t.put("left", x.data(), 16 * x.size());
        ch.t.put("right", y.data(), 16 * y.size());
        ch.t.put("value", &v, 16);
        auto assertions = generator(ch, info, prove ? &a : nullptr, TensorLeft{x}, y, v);
        F residual = 0;
        for (const auto &query : assertions) {
            if (!query.continuation)
                check(residual == 0, "table MLE mismatch");
            auto projected = bit_left(a.bits, info.rows, query.z.table());
            residual ^= dot(projected, query.weights) ^ query.y;
        }
        check(residual == 0, "last table MLE mismatch");
        ch.finish();
    }
    return wire.size();
}
void check_one(unsigned logk, unsigned reps) {
    Profile p(logk);
    Profile smaller(logk == 23 ? 18u : std::max(14u, logk - 6));
    Info info(p.k, smaller.k);
    Advice advice(info, smaller);
    const auto &f = advice.f;
    auto T = lg(f.t);
    Transcript tr;
    tr.put("dimension", &logk, 4);
    auto point = [&](unsigned d) {
        V v(d);
        tr.draw("point", v.data(), 16 * d);
        return v;
    };
    for (size_t i = 0; i < f.t - 1; ++i)
        check(mm(f.p[i + 1], f.q[i]) == eye(), "prefix inverse");
    for (unsigned h = 0; h < reps; ++h) {
        auto a = point(T), b = point(T), c = point(T);
        auto l = eq(a), r = eq(b), v = eq(c);
        F s = 0, s3 = 0, total = 0;
        for (size_t i = f.t; i-- > 0;) {
            s ^= mul(r[i], total);
            s3 ^= mul(v[i], mul(r[i], total));
            total ^= l[i];
        }
        check(prefix_eval(a, b) == s && prefix_eval(a, b, c) == s3, "prefix evaluation");
        if (T <= 10) {
            F naive = 0;
            for (size_t i = 0; i < f.t; ++i)
                for (size_t j = 0; j < i; ++j)
                    naive ^= mul(l[i], r[j]);
            check(s == naive, "naive strict triangular");
        }
        V x = point(logk + 1), y = point(logk);
        if (h == 1) {
            x.assign(logk + 1, 0);
            y.assign(logk, 0);
        }
        if (h == 2) {
            x.assign(logk + 1, 1);
            y.assign(logk, 1);
        }
        if (h == 3) {
            for (size_t i = 0; i < x.size(); ++i)
                x[i] = i & 1;
            for (size_t i = 0; i < y.size(); ++i)
                y[i] = (i + 1) & 1;
        }
        auto left = eq(x), right = eq(y);
        auto official = p.forward(right);
        F g = dot(left, official);
        auto reverse = p.transpose(left);
        check(g == dot(reverse, right), "reference transpose");
        Outer outer(Pt(y).first(7));
        V br = outer.apply(f, Pt(y).subspan(7));
        auto out = f.H(f.route(br));
        check(out == official, "full output != H (permutation) B");
        auto a0 = f.route(f.Ht(left), true);
        check(dot(a0, br) == g, "transposed factors");
        const size_t q = std::min<size_t>(2045, p.n);
        auto sig = point(q);
        Ind ix(q);
        for (size_t i = 0; i < q; ++i)
            ix[i] = (98453 * i + 1367 * h) % p.n;
        Sparse sel{ix, sig};
        check(sel.apply(official) == dot(f.route(f.Ht(sel.dense(p.n)), true), br),
              "sparse selector");
        auto mle_bytes = check_mle(info, advice, x, y, g);
        std::cout << "{\"mle_reduction_bytes\":" << mle_bytes << ",\"log_k\":" << logk
                  << ",\"case\":" << h << ",\"all_outputs\":" << p.n
                  << ",\"equal\":true,\"prefix\":true,\"transpose\":true,\"sparse\":true,\"mle\":\""
                  << hex(&g, 16) << "\"}\n";
    }
}
} // namespace spinfold
} // namespace
int main(int argc, char **argv) {
    try {
        spinfold::self_check_lanes();
        check(argc >= 3, "usage: check_generator reps logK ...");
        for (int i = 2; i < argc; ++i)
            spinfold::check_one(std::stoul(argv[i]), std::stoul(argv[1]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
