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
// Check all BLAKE3 chunk/parent flags, counters and lane positions
// against the reference hasher without changing the PCS transcript.
void check_hashes() {
    Transcript rng;
    constexpr size_t lanes = hash_batch;
    Matrix rows(lanes * 64);
    rng.draw("hash rows", rows.data(), rows.size() * sizeof(Stripe));
    std::array<Digest, lanes> digests;
    for (size_t bytes : {64, 128, 256, 512, 1024}) {
        const auto *input = reinterpret_cast<const byte *>(rows.data());
        hash_full_blocks(input, bytes, digests.data());
        for (size_t i = 0; i < lanes; ++i)
            check(digests[i] == hash(input + i * bytes, bytes), "batched digest");
    }
    hash_stripes(rows.data(), lanes, digests.data());
    for (size_t i = 0; i < lanes; ++i) {
        byte row[4096];
        for (size_t j = 0; j < 64; ++j)
            std::memcpy(row + j * 64, rows[j * lanes + i].b, 64);
        check(digests[i] == hash(row, sizeof(row)), "batched packed digest");
    }
}

// Compare both binary projections with literal row-by-row XORs. Shapes
// include asymmetric unit bits to catch row, lane and byte reversals.
void check_projections() {
    constexpr size_t k = 32, stripes = 3;
    Matrix packed(k * stripes);
    V l(k), r(stripes * 512);
    Transcript rng;
    rng.draw("packed witnesses", packed.data(), packed.size() * sizeof(Stripe));
    rng.draw("left weights", l.data(), l.size() * sizeof(F));
    rng.draw("right weights", r.data(), r.size() * sizeof(F));
    for (unsigned t = 0; t < 2; ++t) {
        if (t) {
            std::fill(packed.begin(), packed.end(), Stripe{});
            for (size_t i = 0; i < packed.size(); ++i)
                packed[i].b[(i * 11 + 5) % 64] = 1u << (i % 8);
        }
        V left(r.size()), right(k);
        for (size_t j = 0; j < r.size(); ++j)
            for (size_t i = 0; i < k; ++i)
                if (packed[(j / 512) * k + i].b[(j % 512) / 8] & (1u << (j % 8))) {
                    left[j] ^= l[i];
                    right[i] ^= r[j];
                }
        check(bit_left(packed, k, l) == left, "packed left projection");
        check(bit_right(packed, k, r) == right, "packed right projection");
#if SPINFOLD_GFNI
        for (size_t rows : {1, 7, 8, 9, 16, 29, 32}) {
            Bytes opened(rows * 64 * stripes);
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = 0; j < stripes; ++j)
                    std::memcpy(opened.data() + (i * stripes + j) * 64, packed[j * k + i].b, 64);
            check(packed_bits::sampled(opened, r) == V(right.begin(), right.begin() + rows),
                  "GFNI sampled projections");
        }
        check(packed_bits::left(packed, k, l) == left, "GFNI left projection");
        check(packed_bits::right(packed, k, r) == right, "GFNI right projection");
#endif
    }
}

void check_one(unsigned logk, unsigned reps) {
    Profile p(logk);
    Profile smaller(logk == 22 ? 18u : std::max(14u, logk - 6));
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
#if SPINFOLD_LANES
        if (p.code.backend() == spin::Backend::Avx512) {
            Adjoint shared;
            check(shared.apply(f, sel) == p.transpose(sel.dense(p.n)), "shared Turbo adjoint");
            check(shared.wh == f.Ht(sel.dense(p.n)), "shared H transpose");
            check(shared.w == f.route(shared.wh, true), "shared packet permutation");
        }
#endif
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
        spinfold::check_hashes();
        spinfold::check_projections();
        check(argc >= 3, "usage: check_generator reps logK ...");
        for (int i = 2; i < argc; ++i)
            spinfold::check_one(std::stoul(argv[i]), std::stoul(argv[1]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
