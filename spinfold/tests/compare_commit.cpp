// Independent functional check only. Neither path is used to time a PCS here.
#pragma GCC diagnostic push
// The test exercises commit only. The included PCS also defines the opening helpers.
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../src/matrix.hpp"
#pragma GCC diagnostic pop

int main(int argc, char **argv) {
    try {
        check(argc == 2, "expected log bit count (32 or 37)");
        const unsigned bits = std::stoul(argv[1]);
        check(bits == 32 || bits == 37, "unsupported test size");
        const unsigned trial = bits == 32 ? 0 : 1;
        constexpr unsigned logk = 18;
        Config ref(true, bits, logk);
        Instance s(ref, 0x51f01d0000000000ULL + trial);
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
