// Experimental single opening over GF(2^128). Not a production security claim.
#include "reduction.hpp"
namespace {
namespace spinfold {
struct Model {
    bool reduced;
    unsigned inputlog;
    vector<unsigned> powers;
    vector<Info> info; // auxiliary preprocessing for source j lives under code j+1
    vector<std::optional<Profile>> profiles;
    Model(bool reduce, unsigned n, const vector<unsigned> &l, bool prover)
        : reduced(reduce), inputlog(n), powers(l), info(l.size()), profiles(l.size()) {
        check(depth() >= 2 && inputlog <= 37 && inputlog >= 25 && l[0] <= 26 &&
                  inputlog >= l[0] + 9,
              "input profile");
        for (size_t j = 0; j < depth(); ++j) {
            check(listed_size(l[j]), "length outside the finite Turbo SPIN distance table");
            if (j)
                check(l[j] < l[j - 1], "non-decreasing sizes");
            if (prover || !reduced || j + 1 == depth())
                profiles[j].emplace(l[j]);
            if (j && reduced)
                info[j] = Info(k(j - 1), k(j));
        }
    }
    size_t depth() const { return powers.size(); }
    size_t k(size_t j) const { return bit(powers[j]); }
    size_t width(size_t j) const { return j ? k(j - 1) / k(j) : bit(inputlog - powers[0]); }
    const Profile &code(size_t j) const { return profiles[j].value(); }
    void bind(Channel &c, const Statement &a) const {
        check(a.z.size() == inputlog, "point dimension");
        const uint64_t v[] = {inputlog, depth(), qrows, 0x87, 17, 41, reduced};
        c.t.put("SwitchFold.SPINFold.v1.TurboSPIN-RS8", v, sizeof(v));
        for (size_t j = 0; j < depth(); ++j) {
            const uint64_t u[] = {k(j), width(j), info[j].width, info[j].pairs};
            c.t.put("size", u, sizeof(u));
            if (info[j].width)
                c.t.put("setup root", info[j].root.data(), 32);
        }
        c.t.put("commit", a.root.data(), 32);
        c.t.put("point", a.z.data(), 16 * a.z.size());
        c.t.put("value", &a.y, 16);
    }
};
struct Secrets {
    Matrix input;
    double preprocessing_s = 0;
    vector<unique_ptr<Advice>> aux;
    vector<unique_ptr<Tree>> trees;
    Secrets(Model &model, Matrix &&in, bool split)
        : input(move(in)), aux(model.depth()), trees(model.depth()) {
        for (size_t j = 0; j < model.depth(); ++j) {
            auto &p = model.code(j);
            trees[j] = make_unique<Tree>(p, model.width(j), !j, !j && split);
            if (j && model.reduced) {
                double started = now();
                aux[j] = make_unique<Advice>(model.info[j], p);
                preprocessing_s += now() - started;
            }
        }
    }
};
// For j>0 the incoming witness MLE is indexed by row bits followed by column
// bits. The initial point uses the exact benchmark layout (low 9 bits packed).
void opening(Channel &c, const Model &p, const Statement &stmt, Secrets *sec) {
    check(c.prove == (sec != nullptr), "prover state separation");
    p.bind(c, stmt);
    Digest cm = stmt.root;
    V point = fused(Pt(stmt.z).subspan(9, p.powers[0]),
                    fused(Pt(stmt.z).first(9), Pt(stmt.z).subspan(9 + p.powers[0])));
    F value = stmt.y;
    V witness;
    Claims claims;
    for (size_t j = 0; j < p.depth(); ++j) {
        const bool first = j == 0, last = j + 1 == p.depth();
        const size_t k = p.k(j), w = p.width(j), a = p.info[j].width;
        check(point.size() == lg(k * w), "claim length");
        const auto *advice = (sec && a) ? sec->aux[j].get() : nullptr;
        double t = now();
        V left(point.begin(), point.begin() + p.powers[j]);
        auto right = eq(Pt(point).subspan(p.powers[j]));
        if (a) {
            auto reduced =
                merge(c, k, witness, advice ? &advice->bits : nullptr, claims, point, value);
            left = move(reduced.z);
            value = reduced.y;
        } else
            check(claims.empty(), "unresolved generator");
        c.stats.batch += now() - t;
        t = now();
        // Prove the linear combination of whole columns before deriving
        // the Freivalds challenge. A merged assertion has weights (1, aux...).
        V u(w + a), l;
        if (c.prove) {
            l = selector(left);
            V b = !first ? f_left(witness, k, l)
                  : sec->trees[0]->split ? bit_left<32>(sec->input, k, l)
                                          : bit_left(sec->input, k, l);
            if (a)
                b = fused(b, bit_left(advice->bits, k, l));
            check(b.size() == u.size(), "projected width");
            u = move(b);
        }
        c.msg("left projections", u.data(), 16 * u.size());
        c.stats.u += 16 * u.size();
        if (a) {
            // At a merged node the verifier receives combined weights in claims.
            check(claims.size() == 1 && claims[0].weights.size() == u.size(), "missing merge");
            check(dot(u, claims[0].weights) == value, "batched claim");
            claims.clear();
        } else
            check(dot(u, right) == value, "opening claim");
        V r = c.random("column compression", w + a);
        F folded = dot(r, u);
        V m;
        if (c.prove) {
            m = !first ? f_right(witness, k, Pt(r).first(w))
                : sec->trees[0]->split ? bit_right<32>(sec->input, k, r)
                                        : bit_right(sec->input, k, r);
            if (a)
                add(m, bit_right(advice->bits, k, Pt(r).subspan(w)));
        }
        c.stats.compress += now() - t;
        t = now();
        Digest next{};
        if (!last) {
            if (c.prove)
                next = sec->trees[j + 1]->commit(p.code(j + 1), {}, m);
            c.msg("target commitment", next.data(), 32);
        } else {
            if (!c.prove)
                m.resize(k);
            c.msg("terminal message", m.data(), 16 * k);
            c.stats.tail += 16 * k;
        }
        c.stats.next += now() - t;
        // The commitment or terminal message has already entered the transcript.
        Ind idx = c.indices(2 * k);
        auto selected = query(c, sec ? sec->trees[j].get() : nullptr, cm, 2 * k,
                              first ? w / 8 : 16 * w, idx, false);
        auto targets = rows_right(selected, first, Pt(r).first(w));
        if (a) {
            auto data = query(c, advice ? advice->tree.get() : nullptr, p.info[j].root, 2 * k,
                              a / 8, idx, true);
            add(targets, rows_right(data, true, Pt(r).subspan(w)));
        }
        if (last) {
            if (!c.prove) {
                check(dot(m, eq(left)) == folded, "terminal evaluation");
                auto encoded = p.code(j).forward(m);
                for (size_t i = 0; i < idx.size(); ++i)
                    check(targets[i] == encoded[idx[i]], "terminal codeword");
            }
            break;
        }
        V sigma = c.random("row batching", idx.size());
        Sparse d{idx, sigma};
        F claim = folded ^ dot(targets, sigma);
        t = now();
        V h;
        Adjoint adj;
        if (c.prove) {
#if SPINFOLD_LANES
            if (p.reduced && p.code(j).code.backend() == spin::Backend::Avx512)
                h = adj.apply(sec->aux[j + 1]->f, d);
            else
#endif
                h = p.code(j).transpose(d.dense(2 * k));
            add(h, l);
        }
        // One inner-product sumcheck proves the desired MLE and all sampled
        // rows in random linear combination. The prover retains m for recursion.
        auto term = one_ip(c, claim, p.powers[j], c.prove ? V(m) : V{}, move(h));
        point = move(term.x);
        value = c.send("folded value", c.prove ? term.a[0] : 0);
        F identity = eq_pt(left, point);
        c.stats.sc += now() - t;
        t = now();
        const auto before = c.offset;
        F g;
        if (p.reduced) {
            g = c.send("generator claim", c.prove ? term.b[0] ^ identity : 0);
            check(mul(identity ^ g, value) == term.y, "sumcheck terminal");
            claims =
                generator(c, p.info[j + 1], sec ? sec->aux[j + 1].get() : nullptr, d, point, g, move(adj));
        } else {
            // Diagnostic direct verifier. Its top-level linear computation
            // is intentionally excluded from the reduced variant.
            g = c.prove ? term.b[0] ^ identity : d.apply(p.code(j).forward(eq(point)));
            check(mul(identity ^ g, value) == term.y, "sumcheck direct terminal");
        }
        c.stats.g += now() - t;
        c.stats.gproof += c.offset - before;
        cm = next;
        witness = move(m);
    }
    check(claims.empty(), "undischarged claims");
    c.finish();
}
bool verify(const Model &p, const Statement &stmt, Bytes &wire, Count *timing = nullptr,
            bool quiet = true) {
    try {
        Channel ch(false, wire);
        opening(ch, p, stmt, nullptr);
        if (timing)
            *timing = ch.stats;
        return true;
    } catch (const std::exception &e) {
        if (!quiet)
            std::cerr << e.what() << "\n";
        return false;
    }
}
void validate(const Profile &p) {
    self_check_lanes();
    V x(p.k), y(p.n);
    Transcript rng;
    rng.draw("test left", x.data(), x.size() * 16);
    rng.draw("test right", y.data(), y.size() * 16);
    for (size_t i = 0; i < 60; ++i)
        check(slow_mul(x[i], y[i]) == mul(x[i], y[i]), "field product");
    check(dot(x, p.transpose(y)) == dot(p.forward(x), y), "SPIN adjoint");
}
int run_benchmark(int argc, char **argv) {
    check(argc >= 7, "usage: spinfold direct|spinfold log_bits trial check|time|time512 log_K_top log_K_1 "
                     "[log_K_2 ...]");
    bool reduce = string(argv[1]) == "spinfold", test = string(argv[4]) == "check";
    const bool wide_control = string(argv[4]) == "time512";
    check((reduce || string(argv[1]) == "direct") && (test || string(argv[4]) == "time" || wide_control),
          "mode");
    unsigned n = std::stoul(argv[2]), trial = std::stoul(argv[3]);
    vector<unsigned> levels;
    for (int i = 5; i < argc; ++i)
        levels.push_back(std::stoul(argv[i]));
    check(!wide_control || levels.front() == 24, "time512 is the K=2^24 control");
    double started = now();
    Model pp(reduce, n, levels, true), vk(reduce, n, levels, false);
    auto setup_codes = now() - started;
    const unsigned claimlog = std::min(18u, n - 14);
    Config ref(true, n, claimlog);
    Instance s(ref, 0x51f01d0000000000ULL + trial);
    Statement stmt{{}, s.z, 0};
    started = now();
    stmt.y = evaluate(ref, s);
    double claim_s = now() - started;
    started = now();
    // Packing is a local implementation choice. It never enters the transcript.
    const bool split = levels.front() == 24 && !wide_control;
    Secrets sec(pp, move(s.input), split);
    vk.info = pp.info;
    double setup = now() - started + setup_codes;
    if (test)
        for (size_t j = 0; j < pp.depth(); j++)
            validate(pp.code(j));
    Bytes wire;
    // Include the wide-layout rows in the initial capacity. Resizing the
    // vector must not copy the entire first opening in the matched control.
    wire.reserve(16 * 1024 * 1024 + qrows * (pp.width(0) / 8));
    Channel ch(true, wire);
    Tree &tree = *sec.trees[0];
    double a = now();
    stmt.root = tree.commit_input(pp.code(0), sec.input);
    double b = now();
    opening(ch, pp, stmt, &sec);
    double e = now();
    Count vs;
    bool ok = verify(vk, stmt, wire, &vs, false);
    double f = now();
    check(ok, "verification failed");
    size_t negative = 0;
    if (test) {
        auto reject = [&](const Model &m, const Statement &st) {
            check(!verify(m, st, wire), "tampered verification passed");
            ++negative;
        };
        auto bad = stmt;
        bad.y ^= 1;
        reject(vk, bad);
        bad = stmt;
        bad.z.back() ^= 1;
        reject(vk, bad);
        bad = stmt;
        bad.root[0] ^= 1;
        reject(vk, bad);
        if (reduce)
            for (size_t j = 1; j < vk.depth(); ++j) {
                vk.info[j].root[0] ^= 1;
                reject(vk, stmt);
                vk.info[j].root[0] ^= 1;
            }
        std::unordered_set<string> seen;
        for (auto &[name, off] : ch.landmarks)
            if (seen.insert(name).second) {
                wire.at(off) ^= 1;
                reject(vk, stmt);
                wire.at(off) ^= 1;
            }
        wire.push_back(1);
        reject(vk, stmt);
        wire.pop_back();
        byte last = wire.back();
        wire.pop_back();
        reject(vk, stmt);
        wire.push_back(last);
        check(verify(vk, stmt, wire), "clean recheck");
    }
    rusage rss{};
    getrusage(RUSAGE_SELF, &rss);
    auto digest = hash(wire.data(), wire.size());
    auto backend = pp.code(0).code.backend();
    const char *isa = backend == spin::Backend::Avx512 ? "avx512"
                      : backend == spin::Backend::Avx2 ? "avx2"
                                                       : "other";
    std::cout << std::setprecision(12) << "{\"variant\":\"" << argv[1] << "\",\"isa\":\"" << isa
              << "\",\"threads\":" << omp_get_max_threads() << ",\"log_bits\":" << n
              << ",\"encode_workers\":" << tree.encode_workers
              << ",\"encode_stripes\":" << tree.lanes()
              << ",\"encode_width_bits\":" << tree.stride() * 8
              << ",\"pack_input_s\":" << tree.pack_s
              << ",\"listed_lengths\":"
              << (std::all_of(levels.begin(), levels.end(), listed_size) ? "true" : "false")
              << ",\"trial\":" << trial << ",\"log_k\":[";
    for (unsigned j = 0; j < levels.size(); ++j)
        std::cout << (j ? "," : "") << levels[j];
    std::cout << "],\"aux_width_bits\":[";
    for (unsigned j = 0; j < levels.size(); ++j)
        std::cout << (j ? "," : "") << pp.info[j].width;
    std::cout << "],\"q\":" << qrows << ",\"x4\":" << SPINFOLD_LANES
              << ",\"params_s\":" << setup_codes + sec.preprocessing_s
              << ",\"tables_s\":" << sec.preprocessing_s << ",\"setup_s\":" << setup
              << ",\"claim_s\":" << claim_s << ",\"claim\":\"" << hex(&stmt.y, 16)
              << "\",\"commitment\":\"" << hex(stmt.root.data(), 32) << "\",\"proof_hash\":\""
              << hex(digest.data(), 32) << "\",\"encode_s\":" << tree.enc_s
              << ",\"leaves_s\":" << tree.leaf_s << ",\"parents_s\":" << tree.node_s
              << ",\"commit_s\":" << b - a << ",\"open_s\":" << e - b << ",\"prover_s\":" << e - a
              << ",\"with_claim_s\":" << e - a + claim_s << ",\"verify_ms\":" << 1000 * (f - e)
              << ",\"proof_bytes\":" << wire.size() << ",\"rss_KiB\":" << rss.ru_maxrss;
    ch.stats.print("P");
    vs.print("V");
    std::cout << ",\"accepted\":true,\"negative\":" << negative << "}\n";
    return 0;
}
} // namespace spinfold
} // namespace
int main(int argc, char **argv) {
    try {
        return spinfold::run_benchmark(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
