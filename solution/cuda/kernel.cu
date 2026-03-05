/*
 * GDN Baseline Kernels — FlashInfer MLSys 2026 Contest
 *
 * Naive but correct CUDA implementations for:
 *   1. gdn_decode_qk16_v32_d128_k_last  (single-token decode)
 *   2. gdn_prefill_qk16_v32_d128_k_last (variable-length prefill)
 *
 * Both: 16 qk heads, 32 v heads (GVA ratio 2), head_dim 128.
 * State layout: [B/N, Hv=32, V=128, K=128] f32 (k-last).
 *
 * Parallelization: one block per (batch/seq, v_head), 128 threads per
 * block (one thread per k-index). State lives in registers (128 floats
 * per thread). Matvecs use tree reductions over shared memory — O(V)
 * syncthreads per matvec, so this is slow. Correct, not fast.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#define K_DIM 128
#define V_DIM 128
#define NUM_QK_HEADS 16
#define NUM_V_HEADS 32
#define GVA_RATIO 2

__device__ __forceinline__ float softplus(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}

/*
 * Block-wide sum reduction for 128 threads.
 * Returns the sum to ALL threads. Includes trailing barrier so the
 * caller can immediately reuse smem in the next call.
 */
__device__ float reduce_sum(float val, float* smem, int tid) {
    smem[tid] = val;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float r = smem[0];
    __syncthreads();
    return r;
}

/* ================================================================
 * Decode kernel — one token per (batch, v_head)
 * Grid(batch_size, 32), Block(128)
 * ================================================================ */
__global__ __launch_bounds__(128, 1)
void gdn_decode_kernel(
    __nv_bfloat16* __restrict__ output,       // [B, 1, 32, 128]
    float*         __restrict__ new_state,     // [B, 32, 128, 128]
    const __nv_bfloat16* __restrict__ q,       // [B, 1, 16, 128]
    const __nv_bfloat16* __restrict__ k,       // [B, 1, 16, 128]
    const __nv_bfloat16* __restrict__ v,       // [B, 1, 32, 128]
    const float*         __restrict__ state,   // [B, 32, 128, 128]
    const float*         __restrict__ A_log,   // [32]
    const __nv_bfloat16* __restrict__ a_in,    // [B, 1, 32]
    const float*         __restrict__ dt_bias, // [32]
    const __nv_bfloat16* __restrict__ b_in,    // [B, 1, 32]
    float scale
) {
    const int bid = blockIdx.x;   // batch
    const int hv  = blockIdx.y;   // v-head [0, 32)
    const int tid = threadIdx.x;  // k-index [0, 128)
    const int hqk = hv / GVA_RATIO;

    __shared__ float smem[K_DIM];
    __shared__ float v_buf[V_DIM];

    // --- Gates (scalar, uniform across block) ---
    float a_val = __bfloat162float(a_in[bid * NUM_V_HEADS + hv]);
    float g     = expf(-expf(A_log[hv]) * softplus(a_val + dt_bias[hv]));
    float beta  = 1.0f / (1.0f + expf(-__bfloat162float(b_in[bid * NUM_V_HEADS + hv])));

    // --- Load state row: logical S[k=tid, v=0..127] ---
    // Memory [B, Hv, V, K]: offset = (bid*32 + hv)*128*128 + v*128 + k
    float s[V_DIM];
    const int soff = (bid * NUM_V_HEADS + hv) * V_DIM * K_DIM;
    for (int vi = 0; vi < V_DIM; vi++)
        s[vi] = state[soff + vi * K_DIM + tid];

    // --- k vector (GVA-expanded from qk head) ---
    float k_val = __bfloat162float(k[bid * NUM_QK_HEADS * K_DIM + hqk * K_DIM + tid]);

    // --- Decay: S *= g ---
    for (int vi = 0; vi < V_DIM; vi++) s[vi] *= g;

    // --- Predict: v_old[v] = Σ_k S[k,v] · k[k] ---
    for (int vi = 0; vi < V_DIM; vi++) {
        float r = reduce_sum(s[vi] * k_val, smem, tid);
        if (tid == 0) v_buf[vi] = r;
    }
    __syncthreads();

    // --- Correct: v_corr[v] = β · (v_in[v] - v_old[v]) ---
    // 128 threads fill 128 v-values in parallel (tid doubles as v-index)
    {
        float v_in = __bfloat162float(v[bid * NUM_V_HEADS * V_DIM + hv * V_DIM + tid]);
        v_buf[tid] = beta * (v_in - v_buf[tid]);
    }
    __syncthreads();

    // --- Update: S[k,v] += k[k] · v_corr[v] ---
    for (int vi = 0; vi < V_DIM; vi++) s[vi] += k_val * v_buf[vi];

    // --- Output: o[v] = scale · Σ_k S[k,v] · q[k] ---
    float q_val = __bfloat162float(q[bid * NUM_QK_HEADS * K_DIM + hqk * K_DIM + tid]);
    for (int vi = 0; vi < V_DIM; vi++) {
        float r = reduce_sum(s[vi] * q_val, smem, tid);
        if (tid == 0)
            output[bid * NUM_V_HEADS * V_DIM + hv * V_DIM + vi] =
                __float2bfloat16(scale * r);
    }

    // --- Store new state ---
    for (int vi = 0; vi < V_DIM; vi++)
        new_state[soff + vi * K_DIM + tid] = s[vi];
}

/* ================================================================
 * Prefill kernel — loop over tokens in a packed sequence
 * Grid(num_seqs, 32), Block(128)
 * ================================================================ */
__global__ __launch_bounds__(128, 1)
void gdn_prefill_kernel(
    __nv_bfloat16* __restrict__ output,       // [total_seq_len, 32, 128]
    float*         __restrict__ new_state,     // [num_seqs, 32, 128, 128]
    const __nv_bfloat16* __restrict__ q,       // [total_seq_len, 16, 128]
    const __nv_bfloat16* __restrict__ k,       // [total_seq_len, 16, 128]
    const __nv_bfloat16* __restrict__ v,       // [total_seq_len, 32, 128]
    const float*         __restrict__ state,   // [num_seqs, 32, 128, 128]
    const float*         __restrict__ A_log,   // [32]
    const __nv_bfloat16* __restrict__ a_in,    // [total_seq_len, 32]
    const float*         __restrict__ dt_bias, // [32]
    const __nv_bfloat16* __restrict__ b_in,    // [total_seq_len, 32]
    const int64_t*       __restrict__ cu_seqlens, // [num_seqs + 1]
    float scale
) {
    const int sid = blockIdx.x;   // sequence index
    const int hv  = blockIdx.y;   // v-head
    const int tid = threadIdx.x;  // k-index
    const int hqk = hv / GVA_RATIO;

    __shared__ float smem[K_DIM];
    __shared__ float v_buf[V_DIM];

    const int t0 = (int)cu_seqlens[sid];
    const int t1 = (int)cu_seqlens[sid + 1];

    // --- Load initial state (or zero) ---
    float s[V_DIM];
    const int soff = (sid * NUM_V_HEADS + hv) * V_DIM * K_DIM;
    if (state != nullptr) {
        for (int vi = 0; vi < V_DIM; vi++)
            s[vi] = state[soff + vi * K_DIM + tid];
    } else {
        for (int vi = 0; vi < V_DIM; vi++) s[vi] = 0.0f;
    }

    // Precompute constant part of gate
    const float A    = expf(A_log[hv]);
    const float dt_b = dt_bias[hv];

    // --- Token loop ---
    for (int t = t0; t < t1; t++) {
        // Gates
        float a_val = __bfloat162float(a_in[t * NUM_V_HEADS + hv]);
        float g     = expf(-A * softplus(a_val + dt_b));
        float beta  = 1.0f / (1.0f + expf(-__bfloat162float(b_in[t * NUM_V_HEADS + hv])));

        float k_val = __bfloat162float(k[t * NUM_QK_HEADS * K_DIM + hqk * K_DIM + tid]);

        // Decay
        for (int vi = 0; vi < V_DIM; vi++) s[vi] *= g;

        // Predict
        for (int vi = 0; vi < V_DIM; vi++) {
            float r = reduce_sum(s[vi] * k_val, smem, tid);
            if (tid == 0) v_buf[vi] = r;
        }
        __syncthreads();

        // Correct
        {
            float v_in = __bfloat162float(v[t * NUM_V_HEADS * V_DIM + hv * V_DIM + tid]);
            v_buf[tid] = beta * (v_in - v_buf[tid]);
        }
        __syncthreads();

        // Update
        for (int vi = 0; vi < V_DIM; vi++) s[vi] += k_val * v_buf[vi];

        // Output
        float q_val = __bfloat162float(q[t * NUM_QK_HEADS * K_DIM + hqk * K_DIM + tid]);
        for (int vi = 0; vi < V_DIM; vi++) {
            float r = reduce_sum(s[vi] * q_val, smem, tid);
            if (tid == 0)
                output[t * NUM_V_HEADS * V_DIM + hv * V_DIM + vi] =
                    __float2bfloat16(scale * r);
        }
    }

    // --- Store final state ---
    for (int vi = 0; vi < V_DIM; vi++)
        new_state[soff + vi * K_DIM + tid] = s[vi];
}

/* ================================================================
 * Host launchers (extern "C" for ctypes binding)
 * ================================================================ */

extern "C" void launch_gdn_decode(
    void* output, void* new_state,
    void* q, void* k, void* v, void* state,
    void* A_log, void* a, void* dt_bias, void* b_gate,
    float scale, int batch_size
) {
    dim3 grid(batch_size, NUM_V_HEADS);
    dim3 block(K_DIM);
    gdn_decode_kernel<<<grid, block>>>(
        (__nv_bfloat16*)output, (float*)new_state,
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k,
        (const __nv_bfloat16*)v, (const float*)state,
        (const float*)A_log, (const __nv_bfloat16*)a,
        (const float*)dt_bias, (const __nv_bfloat16*)b_gate,
        scale
    );
}

extern "C" void launch_gdn_prefill(
    void* output, void* new_state,
    void* q, void* k, void* v, void* state,
    void* A_log, void* a, void* dt_bias, void* b_gate,
    void* cu_seqlens, float scale, int num_seqs
) {
    dim3 grid(num_seqs, NUM_V_HEADS);
    dim3 block(K_DIM);
    gdn_prefill_kernel<<<grid, block>>>(
        (__nv_bfloat16*)output, (float*)new_state,
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k,
        (const __nv_bfloat16*)v, (const float*)state,
        (const float*)A_log, (const __nv_bfloat16*)a,
        (const float*)dt_bias, (const __nv_bfloat16*)b_gate,
        (const int64_t*)cu_seqlens, scale
    );
}
