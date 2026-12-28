#pragma once
#include "common.hpp"
#include "bit_matrix.hpp"
#include <blake3_impl.h>
namespace {
namespace spinfold {
// Like Castor, batch equal-length Merkle inputs across SIMD lanes. The
// pinned BLAKE3 backend dispatches at run time. These leaves are unkeyed.
// Keep sixteen rows of one chunk in L1 instead of transposing sixteen
// complete 4 KiB rows. Each row has its own chunk counter and root.
constexpr size_t hash_batch = 16;
inline void hash_full_blocks(const byte *source, size_t bytes, Digest *output) {
    const byte *ptr[hash_batch];
    for (size_t i = 0; i < hash_batch; ++i)
        ptr[i] = source + i * bytes;
    // Each input is an independent single-chunk hash, including the 64-byte
    // concatenation at an application-level Merkle node.
    blake3_hash_many(ptr, hash_batch, bytes / BLAKE3_BLOCK_LEN, IV, 0, false,
                     0, CHUNK_START, CHUNK_END | ROOT, reinterpret_cast<byte *>(output));
}
inline void hash_stripes(const Stripe *src, size_t n, Digest *out) {
    constexpr size_t B = hash_batch;
    alignas(64) byte tile[B][BLAKE3_CHUNK_LEN];
    alignas(64) Digest chunks[4][B], halves[2][B];
    alignas(64) Digest pair[B][2];
    const byte *ptr[B];
    for (size_t i = 0; i < B; ++i)
        ptr[i] = tile[i];
    for (size_t c = 0; c < 4; ++c) {
        for (size_t col = 0; col < 16; ++col)
            for (size_t i = 0; i < B; ++i)
                std::memcpy(tile[i] + 64 * col, src[(16 * c + col) * n + i].b, 64);
        blake3_hash_many(ptr, B, 16, IV, c, false, 0, CHUNK_START, CHUNK_END,
                         reinterpret_cast<byte *>(chunks[c]));
    }
    for (size_t i = 0; i < B; ++i)
        ptr[i] = reinterpret_cast<const byte *>(pair[i]);
    auto parents = [&](const Digest *lo, const Digest *hi, Digest *dst, uint8_t flags) {
        for (size_t i = 0; i < B; ++i) {
            pair[i][0] = lo[i];
            pair[i][1] = hi[i];
        }
        blake3_hash_many(ptr, B, 1, IV, 0, false, flags, 0, 0, reinterpret_cast<byte *>(dst));
    };
    parents(chunks[0], chunks[1], halves[0], PARENT);
    parents(chunks[2], chunks[3], halves[1], PARENT);
    parents(halves[0], halves[1], out, PARENT | ROOT);
}

// Source leaves are concatenated binary records or field elements, with a
// separate tree for setup. The public input packs 512 columns into each record.
// A 256-bit encoding job takes either half, without changing the leaf order.
struct Tree {
    size_t k, n, w;
    bool binary, split;
    vector<Digest> nodes;
    Matrix bits, upper; // two equally sized output banks for split encoding
    V field;
    vector<spin::Workspace> mem;
    size_t encode_workers = 0;
    double pack_s = 0, enc_s = 0, leaf_s = 0, node_s = 0;
    Tree(const Profile &p, size_t width, bool is_bits, bool split_512 = false)
        : k(p.k), n(p.n), w(width), binary(is_bits), split(split_512), nodes(2 * n) {
        check((!binary || w % 512 == 0) && w && (!split || binary), "tree width");
        if (binary) {
            bits.resize((split ? k : n) * (w / 512));
            if (split)
                upper.resize(bits.size());
        } else {
            field.resize(n * w);
        }
        const auto width_tag = !binary ? spin::Width::Bits128
                              : split ? spin::Width::Bits256 : spin::Width::Bits512;
        check(p.code.supports_forward(width_tag), "unsupported Turbo SPIN record width");
        for (size_t i = 0; i < std::min<size_t>(omp_get_max_threads(), lanes()); ++i)
            mem.emplace_back(p.code.make_workspace(width_tag));
    }
    size_t lanes() const { return binary ? w / (split ? 256 : 512) : w; }
    size_t stride() const { return binary ? (split ? 32 : 64) : 16; }
    size_t row_B() const { return binary ? w / 8 : 16 * w; }
  private:
    // Stripe storage keeps 64-byte alignment for the library's streaming stores.
    // Each Stripe now holds two consecutive records of the same 256-column group.
    void pack_halves(const Matrix &input, size_t part) {
        const auto *src = input.data() + part * (k / 2);
        auto *lo = upper.data() + (part / 2) * k + (part % 2) * (k / 4);
        auto *hi = lo + k / 2;
        for (size_t i = 0; i < k / 4; ++i) {
            const auto *a = src[2 * i].b;
            const auto *b = src[2 * i + 1].b;
#ifdef __AVX512F__
            const __m512i x = _mm512_load_si512(a), y = _mm512_load_si512(b);
            _mm512_stream_si512(reinterpret_cast<__m512i *>(lo[i].b),
                                _mm512_shuffle_i64x2(x, y, 0x44));
            _mm512_stream_si512(reinterpret_cast<__m512i *>(hi[i].b),
                                _mm512_shuffle_i64x2(x, y, 0xee));
#else
            for (unsigned j = 0; j < 2; ++j) {
                auto *dst = reinterpret_cast<__m256i *>((j ? hi : lo)[i].b);
                const auto *x = reinterpret_cast<const __m256i *>(a + 32 * j);
                const auto *y = reinterpret_cast<const __m256i *>(b + 32 * j);
                _mm256_stream_si256(dst, _mm256_load_si256(x));
                _mm256_stream_si256(dst + 1, _mm256_load_si256(y));
            }
#endif
        }
    }

  public:
    void read(size_t j, byte *out) const {
        if (split) {
            for (size_t g = 0; g < w / 512; ++g) {
                const size_t i = g * k + j / 2, offset = 32 * (j % 2);
                std::memcpy(out + 64 * g, bits[i].b + offset, 32);
                std::memcpy(out + 64 * g + 32, upper[i].b + offset, 32);
            }
        } else if (binary) {
            for (size_t g = 0; g < lanes(); ++g)
                std::memcpy(out + g * 64, &bits[g * n + j], 64);
        } else {
            for (size_t g = 0; g < w; ++g)
                std::memcpy(out + g * 16, &field[g * n + j], 16);
        }
    }
    // The prover owns this input. Keep its packed form for the two projections
    // and reuse the original allocation as the upper output bank.
    Digest commit_input(const Profile &p, Matrix &input) {
        check(binary && p.k == k && input.size() == k * (w / 512), "initial table size");
        if (split) {
            const double start = now();
#pragma omp parallel num_threads(mem.size())
            {
#pragma omp for schedule(static) nowait
                for (size_t part = 0; part < lanes(); ++part)
                    pack_halves(input, part);
                _mm_sfence();
            }
            input.swap(upper);
            pack_s = now() - start;
        }
        return commit_records(p, input, {});
    }
    Digest commit(const Profile &p, const Matrix &a, Pt m) {
        check(!split, "use commit_input for a split matrix");
        return commit_records(p, a, m);
    }

  private:
    Digest commit_records(const Profile &p, const Matrix &a, Pt m) {
        check(p.k == k, "profile length");
        check(binary ? (a.size() == k * (w / 512)) : (m.size() == k * w), "wrong table size");
        const double t0 = now();
        size_t workers = 0;
#pragma omp parallel num_threads(mem.size()) reduction(+ : workers)
        {
            auto &wk = mem[omp_get_thread_num()];
            bool used = false;
#pragma omp for schedule(static)
            for (size_t g = 0; g < lanes(); ++g) {
                if (split) {
                    auto output = span((g & 1) ? upper : bits).subspan((g / 2) * k, k);
                    auto input = span(a).subspan(g * (k / 2), k / 2);
                    p.code.forward_bytes(std::as_bytes(input), std::as_writable_bytes(output), wk);
                } else if (binary)
                    p.code.forward<Stripe>({a.data() + g * k, k}, {bits.data() + g * n, n}, wk);
                else
                    p.code.forward<F>(m.subspan(g * k, k), {field.data() + g * n, n}, wk);
                used = true;
            }
            workers += used;
        }
        encode_workers = workers;
        const double t1 = now();
#pragma omp parallel
        {
            constexpr size_t B = hash_batch;
            const bool packed = binary && !split && row_B() == 4096;
            Bytes tile(packed ? 0 : row_B() * B);
#pragma omp for schedule(static)
            for (size_t off = 0; off < n; off += B) {
                if (packed) {
                    hash_stripes(bits.data() + off, n, nodes.data() + n + off);
                    continue;
                }
                if (split) {
                    // Restore canonical byte order inside the existing hash tile.
                    for (size_t g = 0; g < w / 512; ++g)
                        for (size_t j = 0; j < B; j += 2) {
                            const size_t i = g * k + (off + j) / 2;
                            auto *dst = tile.data() + j * row_B() + 64 * g;
                            std::memcpy(dst, bits[i].b, 32);
                            std::memcpy(dst + 32, upper[i].b, 32);
                            std::memcpy(dst + row_B(), bits[i].b + 32, 32);
                            std::memcpy(dst + row_B() + 32, upper[i].b + 32, 32);
                        }
                } else if (binary) {
                    for (size_t g = 0; g < lanes(); ++g)
                        for (size_t j = 0; j < B; ++j)
                            std::memcpy(tile.data() + j * row_B() + g * 64, &bits[g * n + off + j],
                                        64);
                } else {
                    for (size_t g = 0; g < w; ++g)
                        for (size_t j = 0; j < B; ++j)
                            std::memcpy(tile.data() + j * row_B() + g * 16, &field[g * n + off + j],
                                        16);
                }
                if (row_B() <= BLAKE3_CHUNK_LEN && row_B() % BLAKE3_BLOCK_LEN == 0)
                    hash_full_blocks(tile.data(), row_B(), nodes.data() + n + off);
                else
                    for (size_t j = 0; j < B; ++j)
                        nodes[n + off + j] = hash(tile.data() + j * row_B(), row_B());
            }
        }
        const double t2 = now();
        for (size_t d = n / 2; d > 0; d >>= 1) {
            if (d < hash_batch) {
                for (size_t j = d; j < 2 * d; ++j)
                    nodes[j] = hash(nodes.data() + 2 * j, 64);
                continue;
            }
#pragma omp parallel for schedule(static) if (d >= 2048)
            for (size_t j = d; j < 2 * d; j += hash_batch)
                hash_full_blocks(reinterpret_cast<const byte *>(nodes.data() + 2 * j),
                                 64, nodes.data() + j);
        }
        enc_s = pack_s + (t1 - t0);
        leaf_s = t2 - t1;
        node_s = now() - t2;
        return nodes[1];
    }
};
[[maybe_unused]] Bytes query(Channel &c, const Tree *tree, const Digest &root, size_t n,
                             size_t width, const Ind &idx, bool aux) {
    const double t = now();
    Bytes opened(width * idx.size());
    auto pos = authentication_nodes(n, idx);
    vector<Digest> paths(pos.size());
    if (c.prove) {
        check(tree != nullptr && tree->nodes[1] == root && tree->row_B() == width,
              "query dimensions");
#pragma omp parallel for
        for (size_t i = 0; i < idx.size(); ++i)
            tree->read(idx[i], opened.data() + i * width);
        for (size_t i = 0; i < paths.size(); ++i)
            paths[i] = tree->nodes[pos[i]];
    }
    c.msg(aux ? "setup rows" : "witness rows", opened.data(), opened.size());
    c.msg(aux ? "setup paths" : "witness paths", paths.data(), 32 * paths.size());
    if (!c.prove) {
        vector<Digest> h(idx.size());
        auto ids = idx;
#pragma omp parallel for
        for (size_t i = 0; i < idx.size(); ++i)
            h[i] = hash(opened.data() + i * width, width);
        size_t k = 0;
        while (n > 1) {
            size_t end = 0;
            Digest pairs[hash_batch][2];
            for (size_t i = 0; i < ids.size(); ++i) {
                size_t j = ids[i];
                auto &pair = pairs[end % hash_batch];
                pair[j & 1] = h[i];
                if (!(j & 1) && i + 1 < ids.size() && ids[i + 1] == j + 1)
                    pair[1] = h[++i];
                else {
                    check(k < paths.size(), "missing sibling");
                    pair[1 - (j & 1)] = paths[k++];
                }
                ids[end++] = j / 2;
                // A level stays in left-to-right order. The output range
                // ends at or before the first unread child.
                if (end % hash_batch == 0)
                    hash_full_blocks(reinterpret_cast<const byte *>(pairs), 64,
                                     h.data() + end - hash_batch);
            }
            for (size_t j = 0; j < end % hash_batch; ++j)
                h[end - end % hash_batch + j] = hash(pairs[j], 64);
            ids.resize(end);
            n /= 2;
        }
        check(k == paths.size() && ids.size() == 1 && ids[0] == 0 && h[0] == root, "wrong root");
    }
    c.stats.paths += paths.size() * 32;
    if (aux)
        c.stats.aux += opened.size();
    else
        c.stats.rows += opened.size();
    c.stats.hash += now() - t;
    return opened;
}
// Each word of the histogram is the XOR of row weights at one byte value.
// Read the existing 512- or 256-column records without a repacking pass in Open.
template<size_t B> inline const byte *packed_record(const Matrix &a, size_t i) {
    static_assert(B == 64 || B == 32);
    return a[i / (64 / B)].b + (i % (64 / B)) * B;
}
template<size_t B = 64> V bit_left(const Matrix &packed, size_t k, Pt l) {
    const size_t records = packed.size() * (64 / B);
    check(k && k == l.size() && records && records % k == 0, "bit_left height");
    const size_t stripes = records / k;
#if SPINFOLD_GFNI
    if constexpr (B == 64) {
        if (k % 8 == 0 && stripes >= size_t(omp_get_max_threads()))
            return packed_bits::left(packed, k, l);
    }
#endif
    const size_t parts = std::min<size_t>(1 + (omp_get_max_threads() - 1) / stripes,
                                          std::max<size_t>(1, k / (1u << 14)));
    vector<V> local(parts, V(8 * B * stripes));
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < stripes * parts; ++g) {
        const size_t s = g / parts, b = g % parts;
        // Keep each binary-field element in one native XOR lane. The
        // two limbs of a coefficient travel together for each table hit.
        alignas(64) __m128i hist[B][256]{};
        for (size_t i = k * b / parts; i < k * (b + 1) / parts; ++i) {
            const auto *row = packed_record<B>(packed, s * k + i);
            const auto weight = std::bit_cast<__m128i>(l[i]);
#pragma GCC unroll 64
            for (unsigned j = 0; j < B; ++j)
                hist[j][row[j]] ^= weight;
        }
        for (unsigned j = 0; j < B; ++j)
            for (unsigned a = 1; a < 256; ++a) {
                for (unsigned x = a; x; x &= x - 1)
                    local[b][s * (8 * B) + 8 * j + std::countr_zero(x)] ^= std::bit_cast<F>(hist[j][a]);
            }
    }
    for (size_t i = 1; i < parts; ++i)
        for (size_t j = 0; j < local[i].size(); ++j)
            local[0][j] ^= local[i][j];
    return move(local[0]);
}
template<size_t B> struct alignas(64) Tab {
    F d[B][256];
    void init(const F *r) {
        for (size_t j = 0; j < B; ++j) {
            d[j][0] = 0;
            for (unsigned a = 1; a < 256; ++a)
                d[j][a] = d[j][a & (a - 1)] ^ r[j * 8 + std::countr_zero(a)];
        }
    }
    inline F eval(const byte *p) const {
        // Four independent accumulators hide the latency of indexed loads.
        __m128i acc[4]{};
#pragma GCC unroll 64
        for (unsigned j = 0; j < B; ++j)
            acc[j % 4] ^= std::bit_cast<__m128i>(d[j][p[j]]);
        return std::bit_cast<F>((acc[0] ^ acc[1]) ^ (acc[2] ^ acc[3]));
    }
};
template<size_t B = 64> V bit_right(const Matrix &packed, size_t k, Pt r) {
    const size_t s = r.size() / (8 * B);
    check(s * (8 * B) == r.size() && s * k == packed.size() * (64 / B),
          "bit_right dimensions");
#if SPINFOLD_GFNI
    if constexpr (B == 64) {
        if (k && k % 8 == 0 && s && k >= 4096)
            return packed_bits::right(packed, k, r);
    }
#endif
    V m(k);
#pragma omp parallel
    {
        Tab<B> t;
        for (size_t g = 0; g < s; ++g) {
            t.init(r.data() + (8 * B) * g);
#pragma omp for schedule(static) nowait
            for (size_t i = 0; i < k; ++i)
                m[i] ^= t.eval(packed_record<B>(packed, g * k + i));
        }
    }
    return m;
}
[[maybe_unused]] V f_left(Pt matrix, size_t k, Pt l) {
    check(l.size() == k && matrix.size() % k == 0, "field left dimensions");
    V out(matrix.size() / k);
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < out.size(); ++g) {
        F u = 0;
        for (size_t i = 0; i < k; ++i)
            u ^= mul(matrix[g * k + i], l[i]);
        out[g] = u;
    }
    return out;
}
V f_right(Pt matrix, size_t k, Pt r) {
    check(matrix.size() == r.size() * k, "field right dimensions");
    V m(k);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < k; ++i) {
        F v = 0;
        for (size_t j = 0; j < r.size(); ++j)
            v ^= mul(r[j], matrix[k * j + i]);
        m[i] = v;
    }
    return m;
}
[[maybe_unused]] V rows_right(const Bytes &rows, bool binary, Pt r) {
    size_t n = binary ? r.size() / 8 : r.size() * 16;
    check(n && rows.size() % n == 0, "row shape");
    if (binary)
        check(r.size() % 512 == 0, "bit width");
#if SPINFOLD_GFNI
    if (binary)
        return packed_bits::sampled(rows, r);
#endif
    V v(rows.size() / n);
    if (binary) {
        vector<Tab<64>> tabs(r.size() / 512);
        for (size_t j = 0; j < tabs.size(); ++j)
            tabs[j].init(r.data() + 512 * j);
#pragma omp parallel for
        for (size_t i = 0; i < v.size(); ++i) {
            F sum = 0;
            for (size_t j = 0; j < tabs.size(); ++j)
                sum ^= tabs[j].eval(rows.data() + i * n + j * 64);
            v[i] = sum;
        }
    } else {
#pragma omp parallel for
        for (size_t i = 0; i < v.size(); ++i) {
            F sum = 0;
            for (size_t j = 0; j < r.size(); ++j) {
                F x;
                std::memcpy(&x, rows.data() + i * n + j * 16, 16);
                sum ^= mul(r[j], x);
            }
            v[i] = sum;
        }
    }
    return v;
}
[[maybe_unused]] void add(V &a, Pt b) {
    check(a.size() == b.size(), "add dims");
    for (size_t i = 0; i < a.size(); ++i)
        a[i] ^= b[i];
}
} // namespace spinfold
} // namespace
