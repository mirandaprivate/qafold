// Independent functional check only. Neither path is used to time a PCS here.
#pragma GCC diagnostic push
// The test exercises commit only. The included PCS also defines the opening helpers.
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../src/matrix.hpp"
#pragma GCC diagnostic pop

// Compare storage layouts, including both witness projections. No timing from
// this test enters the performance comparison. Free the first workspaces
// before allocating the second set on the 16 GiB problem.
static void compare_split(unsigned bits, unsigned trial, Matrix &input) {
    using namespace spinfold;
    const unsigned logk = bits == 37 ? 24 : 18;
    Profile code(logk);
    const size_t width = bit(bits - logk);
    Tree wide(code, width, true);
    const Digest root = wide.commit(code, input, {});
    wide.mem.clear();
    V l(code.k), r(width);
    Transcript t;
    t.draw("layout left", l.data(), l.size() * sizeof(F));
    t.draw("layout right", r.data(), r.size() * sizeof(F));
    const V left = bit_left(input, code.k, l);
    const V right = bit_right(input, code.k, r);
    Tree halves(code, width, true, true);
    check(root == halves.commit_input(code, input), "different split commitment");
    check(bit_left<32>(input, code.k, l) == left, "different split left projection");
    check(bit_right<32>(input, code.k, r) == right, "different split right projection");
    check(halves.nodes == wide.nodes, "different split Merkle nodes");
    int mismatch = 0;
#pragma omp parallel reduction(| : mismatch)
    {
        Bytes a(wide.row_B()), b(halves.row_B());
#pragma omp for schedule(static)
        for (size_t i = 0; i < code.n; ++i) {
            wide.read(i, a.data());
            halves.read(i, b.data());
            mismatch |= a != b;
        }
    }
    check(!mismatch, "different split codewords");
    check(halves.lanes() == 2 * wide.lanes() && wide.row_B() == halves.row_B(), "split shape");
    check(halves.encode_workers == std::min<size_t>(omp_get_max_threads(), halves.lanes()),
          "split parallelism");
    std::cout << "{\"log_bits\":" << bits << ",\"log_k\":" << logk << ",\"trial\":" << trial
              << ",\"threads\":" << omp_get_max_threads() << ",\"encoded_bytes\":" << code.n * wide.row_B()
              << ",\"nodes\":" << wide.nodes.size() - 1 << ",\"root\":\""
              << hex(root.data(), root.size()) << "\",\"encode_workers\":" << halves.encode_workers
              << ",\"wide_workers\":" << wide.encode_workers
              << ",\"projections_equal\":true,\"equal\":true}\n";
}

int main(int argc, char **argv) {
    try {
        const bool split = argc == 3 && std::string(argv[2]) == "split";
        check(argc == 2 || split, "expected log bit count (32 or 37) and optional split");
        const unsigned bits = std::stoul(argv[1]);
        check(bits == 32 || bits == 37, "unsupported test size");
        const unsigned trial = bits == 32 ? 0 : 1;
        constexpr unsigned logk = 18;
        Config ref(true, bits, logk);
        Instance s(ref, 0x51f01d0000000000ULL + trial);
        if (split) {
            compare_split(bits, trial, s.input);
            return 0;
        }
        Commitment baseline(ref);
        spinfold::Profile code(logk);
        spinfold::Tree candidate(code, ref.r, true);
        check(baseline.wide && code.code.supports_forward(spin::Width::Bits512), "wide encoder");
        check(ref.code.descriptor() == code.code.descriptor(), "different Turbo SPIN descriptor");
        const Digest a = baseline.commit(ref, s);
        const Digest b = candidate.commit(code, s.input, {});
        check(a == b, "different commitment roots");
        check(baseline.encoded.size() == candidate.bits.size(), "different codeword sizes");
        check(baseline.tree.size() == candidate.nodes.size(), "different tree sizes");
        const size_t len = candidate.bits.size() * sizeof(Stripe);
        check(len == (size_t(2) << (bits - 3)), "wrong encoded length");
        check(std::memcmp(baseline.encoded.data(), candidate.bits.data(), len) == 0,
              "different codewords");
        check(std::equal(baseline.tree.begin() + 1, baseline.tree.end(), candidate.nodes.begin() + 1),
              "different Merkle nodes");
        std::cout << "{\"log_bits\":" << bits << ",\"log_k\":" << logk << ",\"trial\":" << trial
                  << ",\"threads\":" << omp_get_max_threads() << ",\"encoded_bytes\":" << len
                  << ",\"nodes\":" << candidate.nodes.size() - 1 << ",\"root\":\""
                  << hex(a.data(), a.size()) << "\",\"equal\":true}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
