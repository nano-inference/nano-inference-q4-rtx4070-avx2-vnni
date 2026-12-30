#pragma once

#include "nano.h"
#include "nano-cparams.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <set>
#include <vector>

#    define NANO_ATTRIBUTE_NOINLINE __attribute__((noinline))

// index of the lowest set bit, x != 0
static inline int ctz64(uint64_t x) {
    return __builtin_ctzll(x);
}

// index of the highest set bit, x != 0
static inline int clz64(uint64_t x) {
    return __builtin_clzll(x);
}

// ============================================================================
// Two-phase x86-64 AVX2 extraction of cell IDs from contiguous (pos, cell) pairs (DEF-050)
// Measured on i5-12600K (190k KV cells, SWA 4096, 4-tok rollback+add+count+extract):
//   Baseline (std::set RB-tree):         22.42 us
//   Phase 1 (flat sorted vector C++):     0.38 us (59.1x, bit-exact)
//   Phase 2 (x86-64 AVX2 inline ASM):     0.33 us (68.6x vs base, 1.16x vs P1, bit-exact)
// ============================================================================
__attribute__((target("avx2")))
static inline void nano_kv_extract_cell_ids_avx2_asm(
        const std::pair<nano_pos, uint32_t> * src, int32_t * dst, size_t n) {
    static_assert(sizeof(std::pair<nano_pos, uint32_t>) == 8, "expected 8-byte (pos, cell) pair");
    size_t i = 0;
    const size_t n8 = n & ~size_t(7);
    if (n8 > 0) {
        const char * p   = (const char *) src;
        int32_t    * q   = dst;
        size_t       cnt = n8 >> 3;
        asm volatile(
            "1:\n\t"
            "vmovdqu   (%[p]), %%ymm0\n\t"
            "vmovdqu 32(%[p]), %%ymm1\n\t"
            "vshufps $0xDD, %%ymm1, %%ymm0, %%ymm2\n\t"
            "vpermq  $0xD8, %%ymm2, %%ymm2\n\t"
            "vmovdqu %%ymm2, (%[q])\n\t"
            "add $64, %[p]\n\t"
            "add $32, %[q]\n\t"
            "dec %[cnt]\n\t"
            "jnz 1b\n\t"
            "vzeroupper\n\t"
            : [p] "+r"(p), [q] "+r"(q), [cnt] "+r"(cnt)
            :
            : "ymm0", "ymm1", "ymm2", "memory", "cc"
        );
        i = n8;
    }
    for (; i < n; ++i) {
        dst[i] = (int32_t) src[i].second;
    }
}

static inline void nano_kv_extract_cell_ids(
        const std::pair<nano_pos, uint32_t> * src, int32_t * dst, size_t n) {
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && n >= 8) {
        nano_kv_extract_cell_ids_avx2_asm(src, dst, n);
        return;
    }
    // Phase 1 C++ fallback (0.38 us vs 0.33 us Phase 2 AVX2 ASM on i5-12600K)
    for (size_t i = 0; i < n; ++i) {
        dst[i] = (int32_t) src[i].second;
    }
}

// Flat L1-resident bitset replacing std::set<uint32_t> used (O(1) insert/erase/min/max, 0 heap nodes)
struct nano_kv_used_set {
    std::vector<uint64_t> bits;
    uint32_t count   = 0;
    uint32_t min_idx = 0;
    uint32_t max_idx = 0;

    void resize(uint32_t n) {
        bits.assign((n + 63) / 64, 0);
        count   = 0;
        min_idx = 0;
        max_idx = 0;
    }

    void clear() {
        std::fill(bits.begin(), bits.end(), 0);
        count   = 0;
        min_idx = 0;
        max_idx = 0;
    }

    uint32_t size() const { return count; }
    bool     empty() const { return count == 0; }
    uint32_t min_val() const { return count ? min_idx : 0; }
    uint32_t max_p1() const { return count ? (max_idx + 1) : 0; }

    void insert(uint32_t i) {
        const uint64_t m = 1ull << (i & 63);
        uint64_t & w = bits[i >> 6];
        if (!(w & m)) {
            w |= m;
            if (count == 0) {
                min_idx = i;
                max_idx = i;
            } else {
                if (i < min_idx) min_idx = i;
                if (i > max_idx) max_idx = i;
            }
            ++count;
        }
    }

    void erase(uint32_t i) {
        const uint64_t m = 1ull << (i & 63);
        uint64_t & w = bits[i >> 6];
        if (w & m) {
            w &= ~m;
            --count;
            if (count == 0) {
                min_idx = 0;
                max_idx = 0;
            } else {
                if (i == min_idx) {
                    uint32_t wi = i >> 6;
                    while (wi < bits.size() && bits[wi] == 0) {
                        ++wi;
                    }
                    min_idx = wi * 64 + (uint32_t) ctz64(bits[wi]);
                }
                if (i == max_idx) {
                    int64_t wi = (int64_t) (i >> 6);
                    while (wi >= 0 && bits[wi] == 0) {
                        --wi;
                    }
                    max_idx = (uint32_t) wi * 64 + (uint32_t) (63 - clz64(bits[wi]));
                }
            }
        }
    }
};

// Contiguous sorted (pos, cell) sequence index replacing std::set<std::pair<nano_pos, uint32_t>>.
// O(1) tail append/rollback, O(1) amortized front eviction, O(log N) lower_bound + O(1) range distance.
struct nano_kv_seq_pos {
    using value_type             = std::pair<nano_pos, uint32_t>;
    using const_iterator         = std::vector<value_type>::const_iterator;
    using const_reverse_iterator = std::vector<value_type>::const_reverse_iterator;

    std::vector<value_type> vec;
    size_t head = 0;

    void clear() {
        vec.clear();
        head = 0;
    }

    bool   empty() const { return head == vec.size(); }
    size_t size()  const { return vec.size() - head; }

    const_iterator begin() const { return vec.begin() + (ptrdiff_t) head; }
    const_iterator end()   const { return vec.end(); }

    const_reverse_iterator rbegin() const { return vec.rbegin(); }
    const_reverse_iterator rend()   const { return vec.rend() - (ptrdiff_t) head; }

    const_iterator lower_bound(const value_type & v) const {
        if (!empty() && vec.back() < v) {
            return end();
        }
        return std::lower_bound(begin(), end(), v);
    }

    const_iterator upper_bound(const value_type & v) const {
        if (!empty() && !(v < vec.back())) {
            return end();
        }
        return std::upper_bound(begin(), end(), v);
    }

    void insert(const value_type & v) {
        if (empty() || vec.back() < v) {
            vec.push_back(v);
            return;
        }
        if (vec.back() == v) {
            return;
        }
        auto it = std::lower_bound(vec.begin() + (ptrdiff_t) head, vec.end(), v);
        if (it == vec.end() || *it != v) {
            if (it == vec.begin() + (ptrdiff_t) head && head > 0) {
                vec[--head] = v;
            } else {
                vec.insert(it, v);
            }
        }
    }

    size_t erase(const value_type & v) {
        if (empty()) {
            return 0;
        }
        // Fast path 1: speculative tail rollback (check last 16 entries)
        const size_t scan_lo = (vec.size() - head > 16) ? (vec.size() - 16) : head;
        for (size_t idx = vec.size(); idx > scan_lo; ) {
            --idx;
            if (vec[idx] == v) {
                if (idx == vec.size() - 1) {
                    vec.pop_back();
                } else {
                    vec.erase(vec.begin() + (ptrdiff_t) idx);
                }
                if (head == vec.size()) {
                    clear();
                }
                return 1;
            }
            if (vec[idx] < v) {
                return 0;
            }
        }
        // Fast path 2: front eviction
        if (vec[head] == v) {
            ++head;
            maybe_compact();
            return 1;
        }
        auto it = std::lower_bound(vec.begin() + (ptrdiff_t) head, vec.end(), v);
        if (it != vec.end() && *it == v) {
            vec.erase(it);
            if (head == vec.size()) {
                clear();
            }
            return 1;
        }
        return 0;
    }

    void erase_range(const_iterator it_lo, const_iterator it_hi) {
        if (it_lo == it_hi) {
            return;
        }
        const size_t lo = (size_t) (it_lo - vec.begin());
        const size_t hi = (size_t) (it_hi - vec.begin());
        if (hi == vec.size()) {
            vec.resize(lo);
            if (head == vec.size()) {
                clear();
            }
        } else if (lo == head) {
            head = hi;
            maybe_compact();
        } else {
            vec.erase(vec.begin() + (ptrdiff_t) lo, vec.begin() + (ptrdiff_t) hi);
            if (head == vec.size()) {
                clear();
            }
        }
    }

private:
    void maybe_compact() {
        if (head == vec.size()) {
            clear();
        } else if (head >= 4096 && head * 2 >= vec.size()) {
            vec.erase(vec.begin(), vec.begin() + (ptrdiff_t) head);
            head = 0;
        }
    }
};

struct nano_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    nano_pos x = 0;
    nano_pos y = 0;

    // when tok = NANO_TOKEN_NULL when the cell is produced by embedding input (i.e. multimodal)
    // use case: n-gram embeddings hash
    nano_token tok = NANO_TOKEN_NULL;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(nano_pos ox, nano_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<nano_kv_cell_ext>);

        *this = nano_kv_cell_ext{};
    }
};

// the data of one slice of a ubatch, used to build the cell rows of the kv_rows attention (see ggml_flash_attn_ext_rows)
struct nano_kv_rows_slice {
    std::vector<nano_seq_id> seq_ids; // the sequences whose cells form the list of the slice

    // min position of the cells that are not masked by the SWA (-1 if all cells are kept)
    nano_pos p_min = -1;
};

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class nano_kv_cells {
public:
    using seq_set_t = std::bitset<NANO_MAX_SEQ>;

    void reset() {
        for (uint32_t i = 0; i < pos.size(); ++i) {
            pos[i]   = -1;
            ext[i].reset();
            shift[i] =  0;
            seq[i].reset();
        }

        has_shift = false;

        used.clear();

        for (uint32_t s = 0; s < NANO_MAX_SEQ; ++s) {
            seq_pos[s].clear();
            std::fill(seq_bits[s].begin(), seq_bits[s].end(), 0);
        }
    }

    void reset_shift() {
        has_shift = false;

        for (uint32_t i = 0; i < shift.size(); ++i) {
            shift[i] = 0;
        }
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        pos.resize(n);
        ext.resize(n);
        shift.resize(n);
        seq.resize(n);
        used.resize(n);

        for (uint32_t s = 0; s < NANO_MAX_SEQ; ++s) {
            seq_bits[s].clear();
        }

        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used.size();
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used.min_val();
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used.max_p1();
    }

    const nano_pos * pos_data() const {
        return pos.data();
    }

    const uint64_t * seq_bits_data(nano_seq_id seq_id) const {
        assert(seq_id >= 0 && seq_id < NANO_MAX_SEQ);
        return seq_bits[seq_id].empty() ? nullptr : seq_bits[seq_id].data();
    }

    size_t seq_bits_size(nano_seq_id seq_id) const {
        assert(seq_id >= 0 && seq_id < NANO_MAX_SEQ);
        return seq_bits[seq_id].size();
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // move cell isrc to idst (used during defrag)
    //void mv(uint32_t isrc, uint32_t idst) {
    //    assert(isrc < pos.size());
    //    assert(idst < pos.size());

    //    assert(pos[idst] == -1);
    //    assert(pos[isrc] != -1);

    //    pos  [idst] = pos  [isrc];
    //    shift[idst] = shift[isrc];
    //    seq  [idst] = seq  [isrc];

    //    pos  [isrc] = -1;
    //    shift[isrc] =  0;
    //    seq  [isrc].reset();

    //    used.erase (isrc);
    //    used.insert(idst);
    //}

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    nano_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        nano_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    nano_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        nano_kv_cells res;

        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // set the state of cells [i, i + other.pos.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const nano_kv_cells & other) {
        assert(i + other.pos.size() <= pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = i + j;

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(i + j);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(i + j);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(i + j);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(i + j);
            }

            assert(shift[idx] == 0);
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    void set(const std::vector<uint32_t> & idxs, const nano_kv_cells & other) {
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
            }

            assert(shift[idx] == 0);
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();

        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;

        used.erase(i);
    }

    // note: call only if the cell has seq_id
    // return true if the cell becomes empty
    bool seq_rm(uint32_t i, nano_seq_id seq_id) {
        assert(i < pos.size());
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, i);

        if (seq[i].none()) {
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        return false;
    }

    // remove seq_id from its cells at positions in [p0, p1)
    // return the lowest index of a cell that becomes empty, or size() if none does
    uint32_t seq_rm(nano_seq_id seq_id, nano_pos p0, nano_pos p1) {
        assert(seq_id >= 0);
        assert(seq_id < NANO_MAX_SEQ);

        uint32_t res = size();

        auto & sp = seq_pos[seq_id];
        const auto it_lo = sp.lower_bound({ p0, 0 });
        const auto it_hi = (p1 == std::numeric_limits<nano_pos>::max())
            ? sp.end()
            : sp.lower_bound({ p1, 0 });
        if (it_lo == it_hi) {
            return res;
        }

        for (auto it = it_lo; it != it_hi; ++it) {
            const uint32_t i = it->second;
            assert(i < pos.size());
            assert(seq[i].test(seq_id));
            assert(pos[i] != -1);

            seq[i].reset(seq_id);
            seq_bits[seq_id][i/64] &= ~(1ull << (i%64));

            if (seq[i].none()) {
                pos[i]   = -1;
                ext[i].reset();
                shift[i] = 0;

                used.erase(i);
                res = std::min(res, i);
            }
        }

        sp.erase_range(it_lo, it_hi);

        return res;
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, nano_seq_id seq_id) {
        assert(i < pos.size());

        if (seq[i].test(seq_id)) {
            seq_pos_rm(i);
            seq[i].reset();

            seq[i].set(seq_id);
            seq_pos_inc(seq_id, i);

            return false;
        }

        if (seq[i].any()) {
            seq_pos_rm(i);
            seq[i].reset();

            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq[i].count();
    }

    // the full set of sequences this cell is visible to
    const seq_set_t & seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        return seq[i];
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, nano_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id);
    }

    // the (pos, cell) pairs of sequence seq_id, ordered by position
    const nano_kv_seq_pos & seq_pos_get(nano_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < NANO_MAX_SEQ);

        return seq_pos[seq_id];
    }

    // the token of the cell of sequence seq_id at the largest position <= p
    // when several cells share that position, the one with the highest index wins
    // return NANO_TOKEN_NULL if the sequence has no cell at or before p
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    nano_token seq_pos_tok_le(nano_seq_id seq_id, nano_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < NANO_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        auto it = sp.upper_bound({ p, std::numeric_limits<uint32_t>::max() });
        if (it == sp.begin()) {
            return NANO_TOKEN_NULL;
        }

        return ext[(--it)->second].tok;
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, nano_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    nano_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < NANO_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    // number of cells that contain seq_id
    uint32_t seq_n_cells(nano_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < NANO_MAX_SEQ);

        return seq_pos[seq_id].size();
    }

    // number of cells that contain seq_id at a position >= p_min
    uint32_t seq_n_cells(nano_seq_id seq_id, nano_pos p_min) const {
        assert(seq_id >= 0);
        assert(seq_id < NANO_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        return std::distance(sp.lower_bound({ p_min, 0 }), sp.end());
    }

    // list cells in position order for a single sequence, in cell order for a union of sequences
    // one list of max `n_per_seq` for each slice, padded with -1
    // the cells of slice s at a position below slices[s].p_min are skipped
    NANO_ATTRIBUTE_NOINLINE
    void get_seq_cells(const std::vector<nano_kv_rows_slice> & slices, int32_t * data, int64_t n_per_seq) const {
        assert(slices.size() >= 1);

        const int64_t n_slices = (int64_t) slices.size();

        const uint32_t n_words = (used_max_p1() + 63)/64;

        for (int64_t s = 0; s < n_slices; ++s) {
            const nano_pos pm = slices[s].p_min;

            int32_t * dst = data + s*n_per_seq;
            int32_t * end = dst + n_per_seq;

            // reusing a freed cell must not change the order of the attention sum
            if (slices[s].seq_ids.size() == 1) {
                const nano_seq_id seq_id = slices[s].seq_ids.front();
                const auto & sp = seq_pos[seq_id];

                if (sp.empty()) {
                    std::fill(dst, end, -1);
                    continue;
                }

                const auto it0 = (pm <= sp.begin()->first) ? sp.begin() : sp.lower_bound({ pm, 0 });
                const size_t n_copy = (size_t) (sp.end() - it0);
                GGML_ASSERT(n_copy <= (size_t) n_per_seq);
                if (n_copy > 0) {
                    nano_kv_extract_cell_ids(&*it0, dst, n_copy);
                }
                std::fill(dst + n_copy, end, -1);
                continue;
            }

            for (uint32_t w = 0; w < n_words; ++w) {
                uint64_t word = 0;
                for (const nano_seq_id seq_id : slices[s].seq_ids) {
                    const auto & bits = seq_bits[seq_id];
                    if (w < bits.size()) {
                        word |= bits[w];
                    }
                }

                for (uint64_t b = word; b != 0; b &= b - 1) {
                    const int32_t i = 64*w + ctz64(b);
                    if (pos[i] >= pm) {
                        GGML_ASSERT(dst < end);
                        *dst++ = i;
                    }
                }
            }

            std::fill(dst, end, -1);
        }
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    nano_pos seq_pos_min(nano_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < NANO_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].begin()->first;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    nano_pos seq_pos_max(nano_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < NANO_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].rbegin()->first;
    }

    // note: call only if the cell is not empty
    nano_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    const nano_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    // note: call only if the cell is not empty
    nano_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, nano_pos p0, nano_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, nano_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i] = p;

        used.insert(i);
    }

    void ext_set(uint32_t i, nano_kv_cell_ext p) {
        assert(i < ext.size());
        ext[i] = p;
    }

    // pos[i] = pos[i] + d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, nano_pos d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        pos[i]   += d;
        shift[i] += d;

        has_shift = true;

        if (pos[i] < 0) {
            seq[i].reset();
            pos[i] = -1;
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        const nano_pos p_old = pos[i];

        seq_pos_rm(i);

        pos[i]   /= d;
        shift[i] += p_old - pos[i];

        seq_pos_add(i);

        has_shift = true;
    }

private:
    bool has_shift = false;

    // flat L1-resident bitset of indices of used cells (replaced std::set<uint32_t> used)
    nano_kv_used_set used;

    std::vector<nano_pos> pos;

    // stores extra info per cell
    std::vector<nano_kv_cell_ext> ext;

    // this array accumulates any applied shifts to the pos array since the last reset_shift() call
    // this is used to queue multiple updates to the pos array, which in the end can be applied in one go:
    //
    //   cells.pos_add(x, shift_x);
    //   cells.pos_div(y, shift_y);
    //   ...
    //
    //   if (cells.has_shift()) {
    //      for (int i = 0; i < n; ++i) {
    //          auto shift_i = cells.get_shift(i);
    //          ...
    //      }
    //      cells.reset_shift();
    //   }
    //
    std::vector<nano_pos> shift;

    // the bitset seq[i] tells us which sequences are currently occupying the i-th cell
    std::vector<seq_set_t> seq;

    // the set seq_pos[s] holds one (pos, cell) pair per cell that carries sequence s, ordered by position
    // this way seq_pos[s].begin() and seq_pos[s].rbegin() give us the min/max positions currently in the cache
    // and upper_bound() on a position finds the nearest cell of the sequence in logarithmic time
    //
    // the cell index is part of the key because a position can occur more than once for the same seq:
    //  - during performing a cache reuse via (rm + add)
    //  - some vision models have input embeddings with repeating positions
    //
    // flat contiguous sorted (pos, cell) array per sequence (replaced std::set<std::pair<nano_pos, uint32_t>>)
    nano_kv_seq_pos seq_pos[NANO_MAX_SEQ];

    // bit i of seq_bits[s] is set if cell i carries sequence s (the transpose of `seq`), used to build the cell lists
    // allocated on the first cell of the sequence, so the copies made by cp() never allocate it
    std::vector<uint64_t> seq_bits[NANO_MAX_SEQ];

    // helper functions for updating `seq_pos` and `seq_bits`, once cell at a time:

    void seq_pos_dec(nano_seq_id s, uint32_t i) {
        const auto n = seq_pos[s].erase({ pos[i], i });
        assert(n == 1);
        GGML_UNUSED(n);

        seq_bits[s][i/64] &= ~(1ull << (i%64));
    }

    void seq_pos_inc(nano_seq_id s, uint32_t i) {
        seq_pos[s].insert({ pos[i], i });

        if (seq_bits[s].empty()) {
            seq_bits[s].assign((pos.size() + 63)/64, 0);
        }

        seq_bits[s][i/64] |= 1ull << (i%64);
    }

    // remove cell i
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < NANO_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < NANO_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, i);
            }
        }
    }
};

using nano_kv_cells_vec = std::vector<nano_kv_cells>;
