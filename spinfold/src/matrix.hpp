#pragma once
#include "common.hpp"
namespace {
namespace spinfold {
// Source leaves are concatenated binary records or field elements, with a
// separate tree for setup. One 512-bit stripe comprises 512 binary columns.
struct Tree {
    size_t k, n, w;
    bool binary;
    vector<Digest> nodes;
    Matrix bits;
    V field;
    vector<spin::Workspace> mem;
    size_t encode_workers = 0;
    double enc_s = 0, leaf_s = 0, node_s = 0;
    Tree(const Profile &p, size_t width, bool is_bits)
        : k(p.k), n(p.n), w(width), binary(is_bits), nodes(2 * n) {
        check((!binary || w % 512 == 0) && w, "tree width");
        if (binary)
            bits.resize(n * (w / 512));
        else
            field.resize(n * w);
        for (size_t i = 0; i < std::min<size_t>(omp_get_max_threads(), lanes()); ++i)
            mem.emplace_back(
                p.code.make_workspace(binary ? spin::Width::Bits512 : spin::Width::Bits128));
    }
    size_t lanes() const { return binary ? w / 512 : w; }
    size_t stride() const { return binary ? 64 : 16; }
    size_t row_B() const { return stride() * lanes(); }
    void read(size_t j, byte *out) const {
        if (binary)
            for (size_t g = 0; g < lanes(); ++g)
                std::memcpy(out + g * 64, &bits[g * n + j], 64);
        else
            for (size_t g = 0; g < w; ++g)
                std::memcpy(out + g * 16, &field[g * n + j], 16);
    }
    Digest commit(const Profile &p, const Matrix &a, Pt m) {
        check(p.k == k, "profile length");
        check(binary ? (a.size() == k * lanes()) : (m.size() == k * w), "wrong table size");
        const double t0 = now();
        size_t workers = 0;
#pragma omp parallel num_threads(mem.size()) reduction(+ : workers)
        {
            auto &wk = mem[omp_get_thread_num()];
            bool used = false;
#pragma omp for schedule(static)
            for (size_t g = 0; g < lanes(); ++g) {
                if (binary)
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
            constexpr size_t B = 32;
            Bytes tile(row_B() * B);
#pragma omp for schedule(static)
            for (size_t off = 0; off < n; off += B) {
                if (binary) {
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
                for (size_t j = 0; j < B; ++j)
                    nodes[n + off + j] = hash(tile.data() + j * row_B(), row_B());
            }
        }
        const double t2 = now();
        for (size_t d = n / 2; d > 0; d >>= 1) {
#pragma omp parallel for schedule(static) if (d >= 512)
            for (size_t j = d; j < 2 * d; ++j)
                nodes[j] = hash(nodes.data() + 2 * j, 64);
        }
        enc_s = t1 - t0;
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
            for (size_t i = 0; i < ids.size(); ++i) {
                size_t j = ids[i];
                Digest pair[2];
                pair[j & 1] = h[i];
                if (!(j & 1) && i + 1 < ids.size() && ids[i + 1] == j + 1)
                    pair[1] = h[++i];
                else {
                    check(k < paths.size(), "missing sibling");
                    pair[1 - (j & 1)] = paths[k++];
                }
                ids[end] = j / 2;
                h[end++] = hash(pair, 64);
            }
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
// This gives all 512 output coordinates without transposing the entire input.
V bit_left(const Matrix &packed, size_t k, Pt l) {
    size_t stripes = packed.size() / k;
    check(k * l.size() != 0 && k == l.size() && stripes * k == packed.size(), "bit_left height");
    const size_t parts = std::min<size_t>(1 + (omp_get_max_threads() - 1) / stripes,
                                          std::max<size_t>(1, k / (1u << 14)));
    vector<V> local(parts, V(512 * stripes));
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < stripes * parts; ++g) {
        const size_t s = g / parts, b = g % parts;
        alignas(64) F hist[64][256]{};
        for (size_t i = k * b / parts; i < k * (b + 1) / parts; ++i) {
            const auto *row = packed[s * k + i].b;
            for (unsigned j = 0; j < 64; ++j)
                hist[j][row[j]] ^= l[i];
        }
        for (unsigned j = 0; j < 64; ++j)
            for (unsigned a = 1; a < 256; ++a) {
                for (unsigned x = a; x; x &= x - 1)
                    local[b][s * 512 + 8 * j + std::countr_zero(x)] ^= hist[j][a];
            }
    }
    for (size_t i = 1; i < parts; ++i)
        for (size_t j = 0; j < local[i].size(); ++j)
            local[0][j] ^= local[i][j];
    return move(local[0]);
}
struct alignas(64) Tab {
    F d[64][256];
    void init(const F *r) {
        for (size_t j = 0; j < 64; ++j) {
            d[j][0] = 0;
            for (unsigned a = 1; a < 256; ++a)
                d[j][a] = d[j][a & (a - 1)] ^ r[j * 8 + std::countr_zero(a)];
        }
    }
    inline F eval(const byte *p) const {
        F a = 0, b = 0, c = 0, e = 0;
        for (unsigned j = 0; j < 64; j += 4) {
            a ^= d[j][p[j]];
            b ^= d[j + 1][p[j + 1]];
            c ^= d[j + 2][p[j + 2]];
            e ^= d[j + 3][p[j + 3]];
        }
        return a ^ b ^ c ^ e;
    }
};
V bit_right(const Matrix &packed, size_t k, Pt r) {
    const size_t s = r.size() / 512;
    check(s * 512 == r.size() && s * k == packed.size(), "bit_right dimensions");
    V m(k);
#pragma omp parallel
    {
        Tab t;
        for (size_t g = 0; g < s; ++g) {
            t.init(r.data() + 512 * g);
#pragma omp for schedule(static) nowait
            for (size_t i = 0; i < k; ++i)
                m[i] ^= t.eval(packed[g * k + i].b);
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
    V v(rows.size() / n);
    if (binary) {
        check(r.size() % 512 == 0, "bit width");
        vector<Tab> tabs(r.size() / 512);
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
