#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "mmq-few.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "quantize-unpack.cuh"
#include "unary.cuh"

#include <type_traits>

using namespace ggml_cuda_mma;

// Few-row MMQ: int8 MMA mat-mul for 2-24 src1 columns.
// A CUDA block has 16 src0 rows (32 for 2 column groups on large matrices).
// Its warps split K in units of 256 values and copy raw src0 rows into their own cp.async ring, src1 is quantized to the MMA fragment layout.
// MUL_MAT_ID: one column group per expert and CUDA block, for short rows the warps split the rows instead of K (64 rows per block).

static constexpr int MMQ_FEW_MAX_NCG = 3;  // max. number of column groups
static constexpr int MMQ_FEW_NROWS   = 16; // src0 rows of one MMA tile
static constexpr int MMQ_FEW_NWARPS  = 4;

template <ggml_type type>
static constexpr __host__ __device__ int mmq_few_unit_size_of() {
    return QK_K/ggml_cuda_type_traits<type>::qk*ggml_cuda_type_traits<type>::bs;
}

// src0 bytes per 256 values, 0 for the types without a few-row decoder.
static constexpr __host__ __device__ int mmq_few_unit_size(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return mmq_few_unit_size_of<GGML_TYPE_Q8_0>();
        case GGML_TYPE_Q4_K:   return mmq_few_unit_size_of<GGML_TYPE_Q4_K>();
        case GGML_TYPE_Q5_K:   return mmq_few_unit_size_of<GGML_TYPE_Q5_K>();
        case GGML_TYPE_Q6_K:   return mmq_few_unit_size_of<GGML_TYPE_Q6_K>();
        default:               return 0;
    }
}

// Units of 256 values per ring stage: 1 for Q6_K, 3 column groups (fewer free registers) and 32-row tiles (2 blocks per SM), else 2.
// Also 1 for fused gate/up (a stage holds a unit of each), Q8_0 (2 blocks per SM), Q4_K with 1 column group (no spills),
// and MUL_MAT_ID, whose short K needs small stages for the loads to overlap.
static constexpr __host__ __device__ int mmq_few_nunits_stage(
        const ggml_type type, const int ncg, const int nmt, const bool has_fusion = false, const bool has_ids = false) {
    return has_fusion || has_ids || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 ||
           (type == GGML_TYPE_Q4_K && ncg == 1) ||
           ncg > 2 || nmt > 1 ? 1 : 2;
}

// A third ring stage keeps 2 full stages in flight for Q6_K and for Q4_K with 1 column group.
// Fused gate/up, MUL_MAT_ID and tall tiles keep 2 stages, a third one costs occupancy.
static constexpr __host__ __device__ int mmq_few_nstages(
        const ggml_type type, const int ncg = 1, const int nmt = 1, const bool has_fusion = false, const bool has_ids = false) {
    if (has_fusion || has_ids || nmt > 1) {
        return 2;
    }
    if (type == GGML_TYPE_Q6_K || (type == GGML_TYPE_Q4_K && ncg == 1)) {
        return 3;
    }
    return 2;
}

// The src0 data of a ring stage does not fill whole 16 byte chunks, it is copied from the preceding 16 byte boundary.
static constexpr __host__ __device__ bool mmq_few_unaligned(const ggml_type type, const int nunits_stage) {
    return (nunits_stage*mmq_few_unit_size(type)) % 16 != 0;
}

// for unaligned data the max. over the 8 possible start offsets
static constexpr __host__ __device__ int mmq_few_nchunks(const ggml_type type, const int nunits_stage) {
    const int nbytes = nunits_stage*mmq_few_unit_size(type);
    return mmq_few_unaligned(type, nunits_stage) ? (14 + nbytes + 15)/16 : nbytes/16;
}

// Unaligned rows are padded to an odd number of 16 byte chunks against bank conflicts, for aligned rows the padding costs more than it saves.
static constexpr __host__ __device__ int mmq_few_sram_stride(const ggml_type type, const int nunits_stage) {
    const int nchunks = mmq_few_nchunks(type, nunits_stage);
    return mmq_few_unaligned(type, nunits_stage) && nchunks % 2 == 0 ? 16*(nchunks + 1) : 16*nchunks;
}

static constexpr __host__ __device__ int mmq_few_nbytes_shared(
        const ggml_type type, const int ncg, const int nmt, const bool has_fusion = false, const bool has_ids = false, const int nwarps = MMQ_FEW_NWARPS) {
    const int nmatrices = has_fusion ? 2 : 1;
    return nwarps*mmq_few_nstages(type, ncg, nmt, has_fusion, has_ids)*nmatrices*nmt*MMQ_FEW_NROWS*
           mmq_few_sram_stride(type, mmq_few_nunits_stage(type, ncg, nmt, has_fusion, has_ids));
}

bool ggml_cuda_mmq_few_fusion_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

// With Q6_K and Q8_0 two CUDA blocks with 32-row tiles would not fit into an SM.
static constexpr __host__ __device__ bool mmq_few_tall_supported(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
}

// MUL_MAT_ID with fewer than 2 units of 256 values per warp: the warps split the rows, each warp has its own 16 rows.
static constexpr __host__ __device__ bool mmq_few_ksplit(const bool has_ids, const int nunits) {
    return !has_ids || nunits >= 2*MMQ_FEW_NWARPS;
}

// The src1 fragments of a lane for one unit of 256 values, see quantize.cuh.
struct mmq_few_y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4*WARP_SIZE + 4*(threadIdx.x % 4) + j];
    }
}

static __device__ __forceinline__ int2 mmq_few_get_b(const mmq_few_y_frag & yf, const int s) {
    const int4 q = yf.qs[s/2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ float2 mmq_few_get_d(const mmq_few_y_frag & yf, const int s) {
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        const float * d = (const float *) &yf.ds[s/2];
        return make_float2(d[2*(s % 2) + 0], d[2*(s % 2) + 1]);
    } else {
        const half2 * ds = (const half2 *) &yf.ds[s/2];
        return make_float2(__low2float(ds[2*(s % 2) + 0]), __low2float(ds[2*(s % 2) + 1]));
    }
}

static __device__ __forceinline__ float2 mmq_few_get_sum(const mmq_few_y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s/2];
    return make_float2(__high2float(ds[2*(s % 2) + 0]), __high2float(ds[2*(s % 2) + 1]));
}

// C.x[0], C.x[1]: row g, columns 2t and 2t+1. C.x[2], C.x[3]: row g+8.
static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma(const int (&lo)[2], const int (&hi)[2], const int2 b) {
    tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma_k16(const int (&a)[2], const int b) {
    tile<16, 4, int> A;
    A.x[0] = a[0];
    A.x[1] = a[1];
    tile<8, 4, int> B;
    B.x[0] = b;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

// sum_d += d * (C * ls) of sub-block s for all column groups, ls are the src0 row scales
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&ls)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C.x[0]*ls[0]);
        sum_d[c][1] += d.y * float(C.x[1]*ls[0]);
        sum_d[c][2] += d.x * float(C.x[2]*ls[1]);
        sum_d[c][3] += d.y * float(C.x[3]*ls[1]);
    }
}

// Same with one k=16 MMA per half of sub-block s, sc_lo and sc_hi are the scales of the halves.
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&sc_lo)[2], const scale_t (&sc_hi)[2], const mmq_few_y_frag (&yf)[ncg], const int s,
        float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int2 b = mmq_few_get_b(yf[c], s);
        const tile<16, 8, int> C_lo = mmq_few_mma_k16(lo, b.x);
        const tile<16, 8, int> C_hi = mmq_few_mma_k16(hi, b.y);

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C_lo.x[0]*sc_lo[0] + C_hi.x[0]*sc_hi[0]);
        sum_d[c][1] += d.y * float(C_lo.x[1]*sc_lo[0] + C_hi.x[1]*sc_hi[0]);
        sum_d[c][2] += d.x * float(C_lo.x[2]*sc_lo[1] + C_hi.x[2]*sc_hi[1]);
        sum_d[c][3] += d.y * float(C_lo.x[3]*sc_lo[1] + C_hi.x[3]*sc_hi[1]);
    }
}

// The int8 scales of the halves are bytes 0 and 1 of sc[r].
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const int (&sc)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
    const int sc_lo[2] = {(int8_t) sc[0], (int8_t) sc[1]};
    const int sc_hi[2] = {(int8_t) (sc[0] >> 8), (int8_t) (sc[1] >> 8)};
    mmq_few_mma_k16_add<type>(lo, hi, sc_lo, sc_hi, yf, s, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_add_scaled(float (&sum)[ncg][4], const float (&d)[2], const float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l];
        }
    }
}

// vec_dot: one unit of 256 values of the 16 rows of a warp, x[0] and x[1] are the rows g and g+8 of lane (g, t).
// The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block, its A fragments.

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q45_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    const int t = threadIdx.x % 4;

    [[maybe_unused]] int qh[2][2]; // Q5_K: bit s holds the high bit of sub-block s
    int   sc[2][2];
    int   mn[2][2];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_t * bx = (const block_t *) x[r];
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh[r][0] = get_int_b4(bx->qh,      t);
            qh[r][1] = get_int_b4(bx->qh + 16, t);
        }
        const int4 hdr = *(const int4 *) bx; // dm and the 12 scale bytes
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(bx->dm);
        d[r]    = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_t * bx = (const block_t *) x[r];
            qs[r][0] = get_int_b4(bx->qs + 32*j,      t);
            qs[r][1] = get_int_b4(bx->qs + 32*j + 16, t);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int s     = 2*j + p;
            const int shift = 4*p;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = (qs[r][0] >> shift) & 0x0F0F0F0F;
                hi[r] = (qs[r][1] >> shift) & 0x0F0F0F0F;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                    hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
                }
            }
            const int   ls[2] = {(sc[0][s/4] >> (8*(s % 4))) & 0xFF, (sc[1][s/4] >> (8*(s % 4))) & 0xFF};
            const float m0    = (mn[0][s/4] >> (8*(s % 4))) & 0xFF;
            const float m1    = (mn[1][s/4] >> (8*(s % 4))) & 0xFF;
            mmq_few_mma_add<type>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const float2 sm = mmq_few_get_sum(yf[c], s);
                sum_m[c][0] += m0 * sm.x;
                sum_m[c][1] += m0 * sm.y;
                sum_m[c][2] += m1 * sm.x;
                sum_m[c][3] += m1 * sm.y;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l] - dmin[l/2]*sum_m[c][l];
        }
    }
}

// Q6_K has a scale per 16 values: one k=16 MMA per half of a sub-block.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q6_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_q6_K *) x[r])->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int ql[2][2][2]; // [row][ql offset 0 or 32][lo or hi]
        int qh[2][2];
        int sc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q6_K * bx = (const block_q6_K *) x[r];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ql[r][k][0] = get_int_b2(bx->ql + 64*n + 32*k,      t);
                ql[r][k][1] = get_int_b2(bx->ql + 64*n + 32*k + 16, t);
            }
            qh[r][0] = get_int_b2(bx->qh + 32*n,      t);
            qh[r][1] = get_int_b2(bx->qh + 32*n + 16, t);
            sc[r][0] = get_int_b2(bx->scales + 8*n, 0);
            sc[r][1] = get_int_b2(bx->scales + 8*n, 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4(((ql[r][j % 2][0] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][0] >> (2*j)) & 0x03030303) << 4), 0x20202020);
                hi[r] = __vsub4(((ql[r][j % 2][1] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][1] >> (2*j)) & 0x03030303) << 4), 0x20202020);
            }
            const int sc_s[2] = {sc[0][j/2] >> (16*(j % 2)), sc[1][j/2] >> (16*(j % 2))}; // scales 2s and 2s+1
            mmq_few_mma_k16_add<GGML_TYPE_Q6_K>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

// Q8_0 has a block with its own scale per 32 values.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q8_0(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int   lo[2];
        int   hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q8_0 * bx = (const block_q8_0 *) x[r] + s;
            lo[r] = get_int_b2(bx->qs,      t);
            hi[r] = get_int_b2(bx->qs + 16, t);
            d[r]  = __half2float(bx->d);
        }
        mmq_few_mma_add<GGML_TYPE_Q8_0>(lo, hi, d, yf, s, sum);
    }
}

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        mmq_few_vec_dot_q8_0<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        mmq_few_vec_dot_q45_K<type, ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        mmq_few_vec_dot_q6_K<ncg>(x, yf, sum);
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

// Writes the sums of a warp to dst, a tensor of type type_dst. Without has_ids, dst points to the sample and channel of the block.
// has_fusion: dst gets the GLU of sum_gate and sum.
template <int ncg, int nmt, bool has_ids, bool has_fusion, ggml_type type_dst>
static __device__ __forceinline__ void mmq_few_write_back(
        const float (&sum)[nmt][ncg][4], const float (&sum_gate)[nmt][ncg][4], ggml_cuda_float_type_t<type_dst> * dst, const int row0, const int nrows_x, const int ncols,
        const int ncols_dst, const int stride_col_dst, const int stride_channel_dst, const int * pair,
        const ggml_glu_op glu_op, const float glu_limit) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
#pragma unroll
    for (int m = 0; m < nmt; ++m) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + MMQ_FEW_NROWS*m + tile<16, 8, int>::get_i(l);
                const int j = c*MMQ_FEW_NCOLS + tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols) {
                    if constexpr (has_ids) {
                        const int e = pair[2 + j]; // token*n_expert_used + slot
                        float result = sum[m][c][l];
                        if constexpr (has_fusion) {
                            result = ggml_cuda_op_glu_single(glu_op, sum_gate[m][c][l], result, glu_limit);
                        }
                        dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                    } else if constexpr (has_fusion) {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(ggml_cuda_op_glu_single(glu_op, sum_gate[m][c][l], sum[m][c][l], glu_limit));
                    } else {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(sum[m][c][l]);
                    }
                }
            }
        }
    }
    GGML_UNUSED_VARS(sum_gate, ncols_dst, stride_channel_dst, pair, glu_op, glu_limit);
}

// has_ids: MUL_MAT_ID, blockIdx.y is a pair of quantize_mmq_few_id_q8_1, its expert is the src0 channel and dst dims 1 and 2 are slot and token.
// has_fusion: fused gate/up/GLU; each ring stage stages 1 unit of x (up) and 1 unit of gate so src1 fragments are reused 2x.
template <ggml_type type, int ncg, int nmt, bool has_ids, bool has_fusion = false, int nwarps_t = MMQ_FEW_NWARPS>
__launch_bounds__(nwarps_t*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_q_few(
        const char * x, const int4 * y_ptr, void * dst,
        const int nunits, const int nrows_x, const int ncols_dst, const int64_t stride_row_x, const int stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int stride_sample_dst, const int * pairs,
        const ggml_type type_dst, const char * gate, const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int nwarps    = nwarps_t;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == WARP_SIZE, "unsupported warp size");
    static_assert(!has_ids || (ncg == 1 && nmt == 1), "unsupported MUL_MAT_ID config");
    static_assert(!has_fusion || nmt == 1, "unsupported fused gate/up config");

    constexpr int  unit_size    = mmq_few_unit_size(type);
    constexpr int  nrows        = nmt*MMQ_FEW_NROWS;
    constexpr int  nunits_stage = mmq_few_nunits_stage(type, ncg, nmt, has_fusion, has_ids);
    constexpr int  nstages      = mmq_few_nstages(type, ncg, nmt, has_fusion, has_ids);
    constexpr int  nmatrices    = has_fusion ? 2 : 1;
    constexpr bool unaligned    = mmq_few_unaligned(type, nunits_stage);
    constexpr int  nchunks      = mmq_few_nchunks(type, nunits_stage);
    constexpr int  sram_stride  = mmq_few_sram_stride(type, nunits_stage);
    constexpr int  nbytes_sub   = nrows*sram_stride;
    constexpr int  nbytes_stage = nmatrices*nbytes_sub;
    constexpr int  ncopies      = nrows*nchunks;
    static_assert(unit_size > 0, "unsupported type");
    static_assert(nwarps*nstages*nbytes_stage >= (nwarps - 1)*nmatrices*nmt*ncg*4*warp_size*int(sizeof(float)),
        "shared memory ring too small for warp reduction");

    extern __shared__ char data_mmq_few[];
    char * ring = data_mmq_few + threadIdx.y*nstages*nbytes_stage;

    const bool ksplit   = nwarps_t > 1 && mmq_few_ksplit(has_ids, nunits);
    const int  row0_blk = blockIdx.x*(ksplit ? nrows : nwarps*nrows);
    const int  row0     = ksplit ? row0_blk : row0_blk + threadIdx.y*nrows;
    const int  iu_begin = ksplit ? nunits_stage*threadIdx.y : 0;
    const int  iu_step  = ksplit ? nunits_stage*nwarps : nunits_stage;

    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int nchannels   = gridDim.y;

    int ncols = ncols_dst;
    int64_t offset_dst = 0; // with has_ids, the pairs give the dst rows
    [[maybe_unused]] const int * pair = nullptr;
    if constexpr (has_ids) {
        pair  = pairs + channel_dst*MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        x += int64_t(pair[0])*stride_channel_x;
        if constexpr (has_fusion) {
            gate += int64_t(pair[0])*stride_channel_x;
        }
    } else {
        const int64_t x_off = int64_t(sample_dst/sample_ratio)*stride_sample_x + int64_t(channel_dst/channel_ratio)*stride_channel_x;
        x += x_off;
        if constexpr (has_fusion) {
            gate += x_off;
        }
        offset_dst = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    }
    const int4 * __restrict__ y = y_ptr + (int64_t(sample_dst)*nchannels + channel_dst)*nunits*ncg*MMQ_FEW_Q8_1_INT4;

    // No bounds check for the units, the gate makes nunits a multiple of nunits_stage.
    // The extra bytes of unaligned data are inside the allocation, which ggml aligns and pads to 128 bytes.
    auto load_matrix = [&](const char * mat, const unsigned int dst_sub, const int iu0) {
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += warp_size) {
            const int c  = c0 + threadIdx.x;
            const int i  = c / nchunks;
            const int ic = c % nchunks;
            if (ncopies % warp_size == 0 || c < ncopies) {
                const int row = min(row0 + i, nrows_x - 1);
                const char * src = mat + int64_t(row)*stride_row_x + int64_t(iu0)*unit_size;
                if constexpr (unaligned) {
                    const int off = (uintptr_t) src % 16;
                    if (16*ic < off + nunits_stage*unit_size) {
                        cp_async_cg_16<0>(dst_sub + i*sram_stride + 16*ic, src - off + 16*ic);
                    }
                } else {
                    cp_async_cg_16<0>(dst_sub + i*sram_stride + 16*ic, src + 16*ic);
                }
            }
        }
    };
    auto load_stage = [&](const int stage, const int iu0) {
        const unsigned int dst_stage = ggml_cuda_cvta_generic_to_shared(ring + stage*nbytes_stage);
        load_matrix(x, dst_stage, iu0);
        if constexpr (has_fusion) {
            load_matrix(gate, dst_stage + nbytes_sub, iu0);
        }
    };

    // offsets of the rows of this lane from their 16 byte boundary
    int off_row[2*nmt] = {0};
    [[maybe_unused]] int off_row_gate[2*nmt] = {0};
    if constexpr (unaligned) {
#pragma unroll
        for (int r = 0; r < 2*nmt; ++r) {
            const int row = min(row0 + int(threadIdx.x)/4 + 8*r, nrows_x - 1);
            off_row[r] = (uintptr_t) (x + int64_t(row)*stride_row_x) % 16;
            if constexpr (has_fusion) {
                off_row_gate[r] = (uintptr_t) (gate + int64_t(row)*stride_row_x) % 16;
            }
        }
    }

#pragma unroll
    for (int stage = 0; stage < nstages - 1; ++stage) {
        const int iu0 = iu_begin + stage*iu_step;
        if (iu0 < nunits) {
            load_stage(stage, iu0);
        }
        cp_async_commit_group();
    }

    auto load_y = [&](mmq_few_y_frag (&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (int64_t(iu)*ncg + c)*MMQ_FEW_Q8_1_INT4);
        }
    };

    // The next src1 fragments are loaded right after the MMAs that use the current ones, an earlier load is slower.
    mmq_few_y_frag yf[nunits_stage][ncg];
    if (iu_begin < nunits) {
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
            load_y(yf[k], iu_begin + k);
        }
    }

    float sum[nmt][ncg][4] = {{{0.0f}}};
    [[maybe_unused]] float sum_gate[nmt][ncg][4] = {{{0.0f}}};

    for (int iter = 0, iu0 = iu_begin; iu0 < nunits; ++iter, iu0 += iu_step) {
        const int iu_load = iu0 + (nstages - 1)*iu_step;
        if (iu_load < nunits) {
            load_stage((iter + nstages - 1) % nstages, iu_load);
        }
        cp_async_commit_group();

        const bool has_next = iu0 + iu_step < nunits;

        cp_async_wait_group<nstages - 1>();
        ggml_cuda_syncwarp();

        const char * xs = ring + (iter % nstages)*nbytes_stage;
        const int off_stage = unaligned ? (iu0*unit_size) % 16 : 0;
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                const char * const xr[2] = {
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 0)*sram_stride + (off_row[2*m + 0] + off_stage) % 16 + k*unit_size,
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 8)*sram_stride + (off_row[2*m + 1] + off_stage) % 16 + k*unit_size,
                };
                mmq_few_vec_dot<type, ncg>(xr, yf[k], sum[m]);
                if constexpr (has_fusion) {
                    const char * const xg = xs + nbytes_sub;
                    const char * const gr[2] = {
                        xg + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 0)*sram_stride + (off_row_gate[2*m + 0] + off_stage) % 16 + k*unit_size,
                        xg + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 8)*sram_stride + (off_row_gate[2*m + 1] + off_stage) % 16 + k*unit_size,
                    };
                    mmq_few_vec_dot<type, ncg>(gr, yf[k], sum_gate[m]);
                }
            }
            if (has_next) {
                load_y(yf[k], iu0 + iu_step + k);
            }
        }

        ggml_cuda_syncwarp(); // the stage is overwritten in the next iteration
    }
    cp_async_wait_all();

    // reduce the sums over the warps as one flat array
    if (ksplit) {
        constexpr int nsum     = nmt*ncg*4;
        constexpr int nsum_tot = has_fusion ? 2*nsum : nsum;
        float * sum_flat = &sum[0][0][0];
        [[maybe_unused]] float * sum_gate_flat = &sum_gate[0][0][0];

        float * buf_sum = (float *) data_mmq_few;
        __syncthreads();
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((threadIdx.y - 1)*nsum_tot + i)*warp_size + threadIdx.x] = sum_flat[i];
                if constexpr (has_fusion) {
                    buf_sum[((threadIdx.y - 1)*nsum_tot + nsum + i)*warp_size + threadIdx.x] = sum_gate_flat[i];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                sum_flat[i] += buf_sum[(w*nsum_tot + i)*warp_size + threadIdx.x];
                if constexpr (has_fusion) {
                    sum_gate_flat[i] += buf_sum[(w*nsum_tot + nsum + i)*warp_size + threadIdx.x];
                }
            }
        }
    }

    // The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
    switch (type_dst) {
        case GGML_TYPE_F32:
            mmq_few_write_back<ncg, nmt, has_ids, has_fusion, GGML_TYPE_F32>(
                sum, sum_gate, (float *) dst + offset_dst, row0, nrows_x, ncols, ncols_dst, stride_col_dst, stride_channel_dst, pair,
                glu_op, glu_limit);
            break;
        case GGML_TYPE_BF16:
            mmq_few_write_back<ncg, nmt, has_ids, has_fusion, GGML_TYPE_BF16>(
                sum, sum_gate, (nv_bfloat16 *) dst + offset_dst, row0, nrows_x, ncols, ncols_dst, stride_col_dst, stride_channel_dst, pair,
                glu_op, glu_limit);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }
}

// MUL_MAT_ID: grid y is the pairs, the kernel takes the expert from the pair and does not use the channel and sample ratios.
template <ggml_type type, int ncg, int nmt, bool has_ids = false, bool has_fusion = false, int nwarps_t = MMQ_FEW_NWARPS>
static void launch_mul_mat_q_few(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, cudaStream_t stream,
        const int * pairs = nullptr, const int npairs_max = 0,
        const ggml_tensor * gate = nullptr, const ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, const float glu_limit = 0.0f) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const int nunits = ne00 / QK_K;
    GGML_ASSERT(nunits % mmq_few_nunits_stage(type, ncg, nmt, has_fusion, has_ids) == 0);

    const int warp_size     = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int nbytes_shared = mmq_few_nbytes_shared(type, ncg, nmt, has_fusion, has_ids, nwarps_t);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few<type, ncg, nmt, has_ids, has_fusion, nwarps_t>), nbytes_shared);

    const int  nrows_blk = (nwarps_t > 1 && mmq_few_ksplit(has_ids, nunits) ? 1 : nwarps_t)*nmt*MMQ_FEW_NROWS;
    const dim3 block_nums((ne01 + nrows_blk - 1) / nrows_blk, has_ids ? npairs_max : ne12, ne13);
    const dim3 block_dims(warp_size, nwarps_t, 1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, nbytes_shared, stream);
    const size_t ts_dst = ggml_type_size(dst->type);
    ggml_cuda_kernel_launch(mul_mat_q_few<type, ncg, nmt, has_ids, has_fusion, nwarps_t>, params,
        (const char *) src0->data, src1_q, dst->data,
        nunits, (int) ne01, (int) ne1, (int64_t) nb01, (int) (nb1/ts_dst),
        (int) (ne12/ne02), (int64_t) nb02, (int) (nb2/ts_dst),
        (int) (ne13/ne03), (int64_t) nb03, (int) (nb3/ts_dst), pairs, dst->type,
        gate ? (const char *) gate->data : nullptr, glu_op, glu_limit);
}

static int mmq_few_ncg(const int64_t ncols) {
    return (ncols + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
}

// With 2 column groups, 32-row tiles halve the src1 loads per src0 byte. With 3 column groups they spill registers.
static int mmq_few_nmt(const ggml_type type, const int ncg, const int64_t nrows_x) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return mmq_few_tall_supported(type) && ncg == 2 && nrows_x >= int64_t(nsm)*2*MMQ_FEW_NROWS ? 2 : 1;
}

template <ggml_type type>
static void launch_mul_mat_q_few_tall(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, cudaStream_t stream) {
    if constexpr (mmq_few_tall_supported(type)) {
        if (mmq_few_nmt(type, 2, src0->ne[1]) == 2) {
            launch_mul_mat_q_few<type, 2, 2, false>(src0, src1, dst, src1_q, stream);
            return;
        }
    }
    launch_mul_mat_q_few<type, 2, 1, false>(src0, src1, dst, src1_q, stream);
}

template <ggml_type type>
static void launch_mul_mat_q_few_switch_ncg(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const int * pairs, const int npairs_max, const int ncg, cudaStream_t stream,
        const ggml_tensor * gate = nullptr, const ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, const float glu_limit = 0.0f) {
    if (pairs) {
        if (gate) {
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                launch_mul_mat_q_few<type, 1, 1, true, true, 2>(src0, src1, dst, src1_q, stream, pairs, npairs_max, gate, glu_op, glu_limit);
            } else {
                launch_mul_mat_q_few<type, 1, 1, true, true>(src0, src1, dst, src1_q, stream, pairs, npairs_max, gate, glu_op, glu_limit);
            }
            return;
        }
        launch_mul_mat_q_few<type, 1, 1, true>(src0, src1, dst, src1_q, stream, pairs, npairs_max);
        return;
    }
    if (gate) {
        switch (ncg) {
            case 1:
                launch_mul_mat_q_few<type, 1, 1, false, true>(src0, src1, dst, src1_q, stream, nullptr, 0, gate, glu_op, glu_limit);
                return;
            case 2:
                launch_mul_mat_q_few<type, 2, 1, false, true>(src0, src1, dst, src1_q, stream, nullptr, 0, gate, glu_op, glu_limit);
                return;
            default:
                GGML_ABORT("unsupported ncg for fused few-row MMQ");
        }
    }
    switch (ncg) {
        case 1:
            launch_mul_mat_q_few<type, 1, 1, false>(src0, src1, dst, src1_q, stream);
            break;
        case 2:
            launch_mul_mat_q_few_tall<type>(src0, src1, dst, src1_q, stream);
            break;
        case 3:
            launch_mul_mat_q_few<type, 3, 1, false>(src0, src1, dst, src1_q, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));
    GGML_ASSERT(ne00 % QK_K == 0);

    const ggml_tensor * gate      = fusion ? fusion->gate      : nullptr;
    const ggml_glu_op   glu_op    = fusion ? fusion->glu_op    : GGML_GLU_OP_SWIGLU;
    const float         glu_limit = fusion ? fusion->glu_limit : 0.0f;
    if (gate) {
        GGML_ASSERT(ggml_cuda_mmq_few_fusion_supported(src0->type) && gate->type == src0->type &&
            ggml_are_same_shape(src0, gate) && ggml_are_same_stride(src0, gate) &&
            !fusion->x_bias && !fusion->gate_bias &&
            !fusion->shared_up && !fusion->shared_gate && !fusion->shared_dst);
    } else {
        GGML_ASSERT(!fusion);
    }

    cudaStream_t stream = ctx.stream();

    const int nunits = ne00 / QK_K;
    const int ncg    = ids ? 1 : mmq_few_ncg(ne11);

    ggml_cuda_pool_alloc<int>  pairs(ctx.pool());
    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool());
    int4 * src1_q_ptr = nullptr;
    int npairs_max = 0;
    if (ids) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32);
        GGML_ASSERT(ids->nb[0] == ggml_type_size(ids->type));
        GGML_ASSERT(ne1 == ids->ne[0] && ne13 == 1 && ne3 == 1);

        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_tokens      = ids->ne[1];
        const int64_t nentries      = n_tokens*n_expert_used;
        const int64_t nused         = std::min(ne02, nentries);
        // an expert with c > 0 entries has ceil(c/MMQ_FEW_NCOLS) pairs, c <= n_tokens holds only without the hash kernel (it allows repeated ids in a token)
        npairs_max = (int) (nused + (nentries - nused)/MMQ_FEW_NCOLS);
        if (!quantize_mmq_few_id_use_hash(ne02, n_expert_used, n_tokens)) {
            npairs_max = (int) std::min<int64_t>(npairs_max, ne02*((n_tokens + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS));
        }

        pairs.alloc(int64_t(npairs_max)*MMQ_FEW_PAIR_INTS);
        src1_q.alloc(int64_t(npairs_max)*nunits*MMQ_FEW_Q8_1_INT4);
        src1_q_ptr = src1_q.get();
        quantize_mmq_few_id_q8_1_cuda(src1->data, src1->type, (const int32_t *) ids->data, src1_q_ptr, pairs.get(), mmq_few_ds_layout(src0->type),
            ne00, nb11/nb10, nb12/nb10, ne11, ne02, n_expert_used, n_tokens, ids->nb[1]/sizeof(int32_t), npairs_max,
            dst->data, ne0, nb1/nb0, nb2/nb0, dst->type, stream);
    } else {
        GGML_ASSERT(ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS);
        GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

        const int64_t n_int4 = int64_t(ne12)*ne13*nunits*ncg*MMQ_FEW_Q8_1_INT4;
        const size_t  nbytes = (size_t) n_int4 * sizeof(int4);
        const mmq_q8_1_ds_layout ds_layout = mmq_few_ds_layout(src0->type);
        const int slot_idx = ds_layout == MMQ_Q8_1_DS_LAYOUT_D4  ? ggml_cuda_q8_1_cache::SLOT_MMQ_FEW_D4 :
                             ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4 ? ggml_cuda_q8_1_cache::SLOT_MMQ_FEW_DS4 : -1;

        const ggml_cuda_q8_1_cache::key_t cache_key = ggml_cuda_q8_1_cache::make_key(src1);

        bool cache_hit = false;
        src1_q_ptr = (int4 *) ctx.q8_1_cache.lookup_or_acquire(
            slot_idx, ctx.device, src1, cache_key, nbytes, cache_hit);
        if (src1_q_ptr == nullptr) {
            src1_q.alloc(n_int4);
            src1_q_ptr = src1_q.get();
        }
        if (!cache_hit) {
            quantize_mmq_few_q8_1_cuda(src1->data, src1->type, src1_q_ptr, ds_layout,
                ne10, nb11/nb10, nb12/nb10, nb13/nb10, ne11, ne12, ne13, stream);
        }
    }

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q8_0>(src0, src1, dst, src1_q_ptr, pairs.get(), npairs_max, ncg, stream, gate, glu_op, glu_limit);
            break;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q4_K>(src0, src1, dst, src1_q_ptr, pairs.get(), npairs_max, ncg, stream, gate, glu_op, glu_limit);
            break;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q5_K>(src0, src1, dst, src1_q_ptr, pairs.get(), npairs_max, ncg, stream, gate, glu_op, glu_limit);
            break;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q6_K>(src0, src1, dst, src1_q_ptr, pairs.get(), npairs_max, ncg, stream, gate, glu_op, glu_limit);
            break;
        default:
            GGML_ABORT("unsupported type for few-row MMQ");
    }
}

// Min. number of src1 columns (MUL_MAT_ID: tokens) for the few-row MMQ, 0 if it is not used for this type and row length.
static int ggml_cuda_mmq_few_min_ncols(const ggml_type type, const int64_t ne00, const bool has_ids) {
    // with fewer than 8 units of 256 values per row the warps idle, MMVQ and MMQ are better there (MUL_MAT_ID splits the rows instead)
    if (mmq_few_unit_size(type) == 0 || (!has_ids && ne00 < 8*QK_K)) {
        return 0;
    }
    if (has_ids) { // after MMVQ, which is faster up to its max. batch size
        return MMVQ_MAX_BATCH_SIZE + 1;
    }
    switch (type) { // tuned on RTX 4070 / Ada Lovelace
        case GGML_TYPE_Q5_K:   return 3;
        case GGML_TYPE_Q4_K:   return 4;
        case GGML_TYPE_Q6_K:   return 4;
        case GGML_TYPE_Q8_0:   return 5;
        default:               return 0;
    }
}

static bool mmq_few_usable(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int min_ncols) {
    GGML_UNUSED(dst);
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }
    const int64_t ncols = ids ? ids->ne[1] : src1->ne[1];
    const int max_ncols = MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS;
    if (min_ncols == 0 || ncols < min_ncols || ncols > max_ncols) {
        return false;
    }
    // MUL_MAT: the src1 quantizer launches ne12*ne13 CUDA blocks in z, the limit is 65535
    if (!ids && src1->ne[2]*src1->ne[3] > 65535) {
        return false;
    }
    // MUL_MAT_ID: without the hash kernel the pairs are built in shared memory with 2 ints per expert
    if (ids && !quantize_mmq_few_id_use_hash(src0->ne[2], ids->ne[0], ids->ne[1])) {
        const size_t  smpb    = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
        const int64_t max_exp = smpb >= sizeof(int) ? (int64_t) ((smpb / sizeof(int) - 1) / 2) : 0;
        if (src0->ne[2] > max_exp) {
            return false;
        }
    }
    // MUL_MAT_ID needs >= 2 units for cp.async overlap (k=256 also keeps upstream MMQ dispatch for dup expert IDs)
    if (ids && src0->ne[0] < 2*QK_K) {
        return false;
    }
    // the row must hold a whole number of ring stages of the launched kernel
    const int ncg          = ids ? 1 : mmq_few_ncg(ncols);
    const int nmt          = ids ? 1 : mmq_few_nmt(src0->type, ncg, src0->ne[1]);
    const int nunits_stage = mmq_few_nunits_stage(src0->type, ncg, nmt, /*has_fusion=*/false, ids != nullptr);
    if (src0->ne[0] % (nunits_stage*QK_K) != 0) {
        return false;
    }
    // unaligned data needs the alignment of the decoder loads
    const int x_alignment = mmq_few_unaligned(src0->type, nunits_stage) ? (mmq_few_unit_size(src0->type) % 4 == 0 ? 4 : 2) : 16;
    return ggml_cuda_is_aligned(src0, x_alignment) && ggml_cuda_is_aligned(src1, 16);
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    return mmq_few_usable(src0, src1, ids, dst, ggml_cuda_mmq_few_min_ncols(src0->type, src0->ne[0], ids != nullptr));
}

bool ggml_cuda_should_group_experts(const ggml_tensor * mm) {
    const ggml_type type = mm->src[0]->type;
    return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) &&
        mmq_few_usable(mm->src[0], mm->src[1], mm->src[2], mm, /*min_ncols=*/5);
}

bool ggml_cuda_should_fuse_mmq_few(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    GGML_UNUSED(glu);
    const ggml_tensor * x_up   = up->src[0];
    const ggml_tensor * x_gate = gate->src[0];
    const ggml_tensor * src1   = up->src[1];
    if (up->op != GGML_OP_MUL_MAT || !ggml_cuda_mmq_few_fusion_supported(x_up->type) || x_gate->type != x_up->type) {
        return false;
    }
    if (x_up->nb[0] != ggml_type_size(x_up->type) || x_gate->nb[0] != ggml_type_size(x_gate->type) ||
        src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }
    if (x_up->ne[0] % QK_K != 0) {
        return false;
    }
    const int64_t ncols     = src1->ne[1];
    const int     min_ncols = ggml_cuda_mmq_few_min_ncols(x_up->type, x_up->ne[0], /*has_ids=*/false);
    if (min_ncols == 0 || ncols < min_ncols || ncols > 2*MMQ_FEW_NCOLS) {
        return false;
    }
    if (src1->ne[2]*src1->ne[3] > 65535) {
        return false;
    }
    const int ncg = mmq_few_ncg(ncols);
    if (mmq_few_nbytes_shared(x_up->type, ncg, 1, /*has_fusion=*/true, /*has_ids=*/false) >
        int(ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo)) {
        return false;
    }
    const int x_alignment = mmq_few_unaligned(x_up->type, 1) ? (ggml_type_size(x_up->type) % 4 == 0 ? 4 : 2) : 16;
    return ggml_cuda_is_aligned(x_up, x_alignment) && ggml_cuda_is_aligned(x_gate, x_alignment) && ggml_cuda_is_aligned(src1, 16);
}
