#pragma once
#include "common-context.cuh"

#define CUDA_NEG_BLOCK_SIZE 256
#define CUDA_STEP_BLOCK_SIZE 256
#define CUDA_SILU_BLOCK_SIZE 256
#define CUDA_TANH_BLOCK_SIZE 256
#define CUDA_SIGMOID_BLOCK_SIZE 256
#define CUDA_EXP_BLOCK_SIZE 256
#define CUDA_SQRT_BLOCK_SIZE 256
#define CUDA_GLU_BLOCK_SIZE 256

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_unary_mul_strided_cont(
        ggml_backend_cuda_context & ctx, const ggml_tensor * cont_src,
        ggml_tensor * unary_node, ggml_tensor * mul_node, int64_t ne0_2d, int64_t nb01_2d);

// q8_1_rows: block_q8_1 rows of the SILU output for MMVQ, or nullptr
void ggml_cuda_op_scale_silu_fused(ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * silu_node, bool write_scale_dst, void * q8_1_rows);

void ggml_cuda_op_sigmoid_bcast_mul_add(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_in, const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst);

// MUL_MAT(w_gate [K, 1], x) -> SIGMOID -> MUL(shexp) -> ADD(moe_out)
void ggml_cuda_op_dot_sigmoid_bcast_mul_add(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * x,
        const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst);

struct ggml_cuda_q8_1_targets;

// also write q8_1 copies of the output for the matmuls that read it
void ggml_cuda_op_silu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1);
void ggml_cuda_op_swiglu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1);
void ggml_cuda_op_unary_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node, const ggml_cuda_q8_1_targets & q8_1);

__device__ __forceinline__ float ggml_cuda_op_silu_single(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float ggml_cuda_op_glu_single(ggml_glu_op op, float gate, float up, float /*limit*/) {
    switch (op) {
        case GGML_GLU_OP_SWIGLU:
            return up * ggml_cuda_op_silu_single(gate);
        default:
            return up * gate;
    }
}
