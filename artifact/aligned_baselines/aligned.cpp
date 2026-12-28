// The matrix header includes the staged SPIN driver via lanes.hpp.
// Both protocols therefore use exactly the same input, field, parallel
// encoder, 4 KiB leaf routine, parent routine and GFNI projection map.
#include "matrix.hpp"
#if !SPINFOLD_GFNI
#error "The matched SPIN experiment requires GFNI, AVX-512 VBMI and VPCLMULQDQ"
#endif
namespace {
vector<F> aligned_weights(span<const F> point) { return spinfold::selector(point); }
F aligned_dot(span<const F> a, span<const F> b) { return spinfold::dot(a, b); }
using spinfold::hash_batch;
using spinfold::hash_full_blocks;
using spinfold::packed_bits::RightMap;

// The original K=2^18 layout has a 64 KiB leaf instead of 4 KiB.
// K=2^20 has a 16 KiB leaf. Hash each of sixteen independent columns in 1 KiB tiles. The BLAKE3
// chunk counter belongs to the leaf, never to the SIMD lane.
template<size_t CHUNKS> static void wide_hash(const Stripe *src, size_t n, Digest *out) {
    constexpr size_t B = hash_batch;
    alignas(64) byte tile[B][BLAKE3_CHUNK_LEN];
    alignas(64) Digest chunks[CHUNKS][B];
    alignas(64) Digest pair[B][2];
    const byte *ptr[B];
    for (size_t i = 0; i < B; ++i)
        ptr[i] = tile[i];
    for (size_t c = 0; c < CHUNKS; ++c) {
        for (size_t col = 0; col < 16; ++col)
            for (size_t i = 0; i < B; ++i)
                std::memcpy(tile[i] + 64 * col, src[(16 * c + col) * n + i].b, 64);
        blake3_hash_many(ptr, B, 16, IV, c, false, 0, CHUNK_START, CHUNK_END,
                         reinterpret_cast<byte *>(chunks[c]));
    }
    for (size_t i = 0; i < B; ++i)
        ptr[i] = reinterpret_cast<const byte *>(pair[i]);
    for (size_t level = CHUNKS / 2; level; level >>= 1) {
        for (size_t j = 0; j < level; ++j) {
            for (size_t i = 0; i < B; ++i) {
                pair[i][0] = chunks[2 * j][i];
                pair[i][1] = chunks[2 * j + 1][i];
            }
            auto *dst = level == 1 ? out : chunks[j];
            blake3_hash_many(ptr, B, 1, IV, 0, false, level == 1 ? PARENT | ROOT : PARENT,
                             0, 0, reinterpret_cast<byte *>(dst));
        }
    }
}

void aligned_leaves(const Config &p, const Matrix &data, vector<Digest> &tree) {
    check(p.stripes == 64 || p.stripes == 256 || p.stripes == 1024, "unexpected packed column size");
#pragma omp parallel for schedule(static)
    for (size_t off = 0; off < p.n; off += hash_batch) {
        auto *dst = tree.data() + p.n + off;
        auto *src = data.data() + off;
        if (p.stripes == 64)
            spinfold::hash_stripes(src, p.n, dst);
        else if (p.stripes == 256)
            wide_hash<16>(src, p.n, dst);
        else
            wide_hash<64>(src, p.n, dst);
    }
}
void aligned_parents(size_t n, vector<Digest> &tree) {
    for (size_t d = n / 2; d > 0; d >>= 1) {
        if (d < hash_batch) {
            for (size_t j = d; j < 2 * d; ++j)
                tree[j] = hash(tree.data() + 2 * j, 64);
            continue;
        }
#pragma omp parallel for schedule(static) if (d >= 2048)
        for (size_t j = d; j < 2 * d; j += hash_batch)
            hash_full_blocks(reinterpret_cast<const byte *>(tree.data() + 2 * j),
                             64, tree.data() + j);
    }
}

// Two independent projections of identical packed columns. One thread
// owns a block of output locations across all stripes. No per-thread K
// arrays and no reduction of 32 complete pairs of field vectors.
void aligned_fold(const Config &p, const vector<F> &a, const vector<F> &b, size_t width,
                  const Matrix &in, bool sampled, vector<F> &mt, vector<F> &me) {
    check(width && a.size() == p.r && b.size() == p.r && in.size() == width * p.stripes,
          "bad fold shape");
    mt.assign(width, F{});
    me.assign(width, F{});
    struct Maps { RightMap test, eval; };
    vector<Maps> map(p.stripes);
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < p.stripes; ++g) {
        map[g].test.init(a.data() + PACK * g);
        map[g].eval.init(b.data() + PACK * g);
    }
    const size_t stride = sampled ? p.stripes : 1;
    const size_t block = sampled ? 8 : 1024;
    const size_t full = width / 8 * 8;
#pragma omp parallel for schedule(static)
    for (size_t start = 0; start < full; start += block) {
        const auto end = std::min(full, start + block);
        for (size_t g = 0; g < p.stripes; ++g) {
            auto *src = in.data() + (sampled ? g : g * width);
            for (size_t i = start; i < end; i += 8) {
                map[g].test.add_rows(src + i * stride, stride, mt.data() + i);
                map[g].eval.add_rows(src + i * stride, stride, me.data() + i);
            }
        }
    }
    if (full != width) {
        F t[8]{}, e[8]{};
        Stripe pad[8]{};
        for (size_t g = 0; g < p.stripes; ++g) {
            for (size_t i = full; i < width; ++i)
                pad[i - full] = in[sampled ? i * stride + g : g * width + i];
            map[g].test.add_rows(pad, 1, t);
            map[g].eval.add_rows(pad, 1, e);
        }
        std::copy_n(t, width - full, mt.begin() + full);
        std::copy_n(e, width - full, me.begin() + full);
    }
}
} // namespace
int main(int argc, char **argv) { return reference_pcs_main(argc, argv); }
