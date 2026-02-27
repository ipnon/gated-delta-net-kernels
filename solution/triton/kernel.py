"""
GDN Decode Kernel — FlashInfer MLSys 2026 Contest, Track C

Gated Delta Net single-token decode with GVA (4 qk heads → 8 v heads).
State layout: [B, H_v, V, K] (k-last, K contiguous).

Algorithm (per v-head):
  1. Compute gates: g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b)
  2. Decay state: S *= g
  3. Delta update: v_corr = beta * (v - S^T @ k) ; S += k ⊗ v_corr
  4. Read output: o = scale * S^T @ q

Tiling: BK=128 (full K dim), BV=8 (16 tiles across V=128).
One program per (batch, v_head, v_tile). State tile [BK, BV] in registers.
"""

import triton
import triton.language as tl


@triton.jit
def _gdn_decode_kernel(
    # Outputs (DPS)
    output_ptr, new_state_ptr,
    # Inputs
    q_ptr, k_ptr, v_ptr, state_ptr,
    A_log_ptr, a_ptr, dt_bias_ptr, b_ptr,
    scale,
    # Strides for state [B, H_v, V, K] — k-last
    s_state_b: tl.constexpr, s_state_h: tl.constexpr,
    s_state_v: tl.constexpr, s_state_k: tl.constexpr,
    # Constants
    NUM_V_HEADS: tl.constexpr,
    GVA_RATIO: tl.constexpr,  # num_v_heads // num_qk_heads = 2
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    # Program indices
    i_v = tl.program_id(0)   # v-tile index
    i_bh = tl.program_id(1)  # batch * num_v_heads
    i_b = i_bh // NUM_V_HEADS
    i_hv = i_bh % NUM_V_HEADS
    i_hq = i_hv // GVA_RATIO  # which qk head this v-head maps to

    offs_k = tl.arange(0, BK)  # [BK] = [128]
    offs_v = i_v * BV + tl.arange(0, BV)  # [BV] = [8]

    # --- Load state tile [BK, BV] from [B, H_v, V, K] layout ---
    # State is [V, K] in memory (k-last). We want [K, V] for computation.
    # state[i_b, i_hv, offs_v, offs_k] → load as [BV, BK] then view as [BK, BV]
    p_state = state_ptr + i_b * s_state_b + i_hv * s_state_h
    mask_h = (offs_k[:, None] < K) & (offs_v[None, :] < V)
    # Load [K, V] tile: for each k in offs_k, v in offs_v, load state[b, h, v, k]
    b_h = tl.load(
        p_state + offs_v[None, :] * s_state_v + offs_k[:, None] * s_state_k,
        mask=mask_h,
        other=0.0,
    ).to(tl.float32)  # [BK, BV]

    # --- Load q, k (from qk head), v (from v head) ---
    # q: [B, 1, num_q_heads, K] — contiguous last dim is K
    p_q = q_ptr + i_b * 1 * 4 * K + i_hq * K + offs_k
    b_q = tl.load(p_q, mask=offs_k < K, other=0.0).to(tl.float32)  # [BK]

    p_k = k_ptr + i_b * 1 * 4 * K + i_hq * K + offs_k
    b_k = tl.load(p_k, mask=offs_k < K, other=0.0).to(tl.float32)  # [BK]

    p_v = v_ptr + i_b * 1 * NUM_V_HEADS * V + i_hv * V + offs_v
    b_v = tl.load(p_v, mask=offs_v < V, other=0.0).to(tl.float32)  # [BV]

    # --- Compute gates ---
    # g = exp(-exp(A_log) * softplus(a + dt_bias))
    # beta = sigmoid(b)
    # A_log, dt_bias: [num_v_heads], a, b: [B, 1, num_v_heads]
    A_log_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
    a_val = tl.load(a_ptr + i_b * 1 * NUM_V_HEADS + i_hv).to(tl.float32)
    b_val = tl.load(b_ptr + i_b * 1 * NUM_V_HEADS + i_hv).to(tl.float32)

    x = a_val + dt_bias_val
    softplus_x = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = tl.exp(-tl.exp(A_log_val) * softplus_x)
    beta = tl.sigmoid(b_val)

    # --- Delta rule ---
    # 1. Decay
    b_h = b_h * g

    # 2. Predict: v_old = S^T @ k = sum over K → [BV]
    b_v_old = tl.sum(b_h * b_k[:, None], axis=0)

    # 3. Correct: v_corr = beta * (v - v_old)
    b_v_corr = beta * (b_v - b_v_old)

    # 4. Update: S += k ⊗ v_corr  → [BK, BV]
    b_h += b_k[:, None] * b_v_corr[None, :]

    # 5. Read: o = scale * S^T @ q → [BV]
    b_o = tl.sum(b_h * b_q[:, None], axis=0) * scale

    # --- Store output tile ---
    # output: [B, 1, num_v_heads, V]
    p_o = output_ptr + i_b * 1 * NUM_V_HEADS * V + i_hv * V + offs_v
    tl.store(p_o, b_o.to(tl.bfloat16), mask=offs_v < V)

    # --- Store new state tile [B, H_v, V, K] ---
    p_ns = new_state_ptr + i_b * s_state_b + i_hv * s_state_h
    tl.store(
        p_ns + offs_v[None, :] * s_state_v + offs_k[:, None] * s_state_k,
        b_h,
        mask=mask_h,
    )


def kernel(output, new_state, q, k, v, state, A_log, a, dt_bias, b, scale):
    B = q.shape[0]
    NUM_Q_HEADS = 4
    NUM_V_HEADS = 8
    K_DIM = 128
    V_DIM = 128
    GVA_RATIO = NUM_V_HEADS // NUM_Q_HEADS  # 2
    BK = 128
    BV = 8
    NV = V_DIM // BV  # 16 tiles

    grid = (NV, B * NUM_V_HEADS)

    _gdn_decode_kernel[grid](
        output, new_state,
        q, k, v, state,
        A_log, a, dt_bias, b,
        scale,
        # State strides (in elements, not bytes)
        s_state_b=state.stride(0),
        s_state_h=state.stride(1),
        s_state_v=state.stride(2),
        s_state_k=state.stride(3),
        NUM_V_HEADS=NUM_V_HEADS,
        GVA_RATIO=GVA_RATIO,
        K=K_DIM,
        V=V_DIM,
        BK=BK,
        BV=BV,
        num_warps=1,
        num_stages=1,
    )
