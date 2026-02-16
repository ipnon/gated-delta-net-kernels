# Gated Delta Net: From Zero to B200 Kernels

Research document for the FlashInfer AI Kernel Generation Contest @ MLSys 2026, Track C.

**Goal:** Build working intuition fast enough to write competitive Triton kernels for the Gated Delta Net (GDN) linear attention layer on NVIDIA Blackwell B200 GPUs.

**Reading order:** Intuition → Code → Math → Hardware. If you can explain each section without looking back, you're ready to move on.

---

## 1. The Problem GDN Solves

Standard attention is an associative memory. You store (key, value) pairs and retrieve by query similarity. Every query looks at every key, so it's O(n²) in sequence length.

**Linear attention** fixes the O(n²) cost by maintaining a running state matrix S that accumulates key-value associations. Instead of the query attending to all keys explicitly, S absorbs each (k, v) pair as a rank-1 outer product: `S += k ⊗ v`. To read from memory, the query just does `output = q @ S`. This is O(n) — one matmul per token, no lookback over the full sequence.

The problem: naive accumulation is **lossy**. If two keys are similar, their values interfere. The state can't distinguish between "this key maps to value A" and "this key maps to value B that was stored later." Stale associations pollute the memory.

**The delta rule** fixes this. Before writing a new (k, v) pair, it first asks: "what does the state *already* predict for this key?" That's `v_old = k @ S`. Then it writes only the *correction*: `S += k ⊗ (v - v_old)`. This erases the stale association and replaces it with the new one. The state now stores correct key-value mappings even when keys overlap.

**Gating** controls how fast old memories decay. Each timestep multiplies S by a scalar `exp(g) < 1`, shrinking old associations before adding new ones. This gives the model a learnable forget rate — recent tokens matter more, distant tokens fade.

**GDN = linear attention + delta rule + gating.** It's O(n) in sequence length, supports selective overwriting of stale memories, and has a learnable decay rate. Qwen3-Next uses it for 75% of its attention layers (the other 25% are standard softmax attention).

---

## 2. The Algorithm in Code

### 2.1 The Naive Recurrence (15 lines that define everything)

From `flash-linear-attention/fla/ops/gated_delta_rule/naive.py`:

```python
# q, k, v: [B, H, T, D]   g, beta: [B, H, T]   h (state): [B, H, K, V]
for i in range(T):
    b_q = q[:, :, i]                                    # [B, H, K]
    b_k = k[:, :, i]                                    # [B, H, K]
    b_v = v[:, :, i].clone()                             # [B, H, V]

    h = h.clone() * g[:, :, i].exp()[..., None, None]   # 1. decay state by exp(g)
    b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)    # 2. delta: v - S^T @ k
    b_v = b_v * beta[:, :, i][..., None]                 # 3. scale by write strength
    h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)  # 4. rank-1 update: S += k ⊗ v'
    o[:, :, i] = einsum('bhd,bhdm->bhm', b_q, h)        # 5. read: output = q @ S
```

Read it as five operations per timestep:

| Step | Code | What it does |
|------|------|-------------|
| 1 | `h *= exp(g)` | Decay old state (forget gate) |
| 2 | `v' = v - S^T @ k` | Delta: how wrong is the current memory for this key? |
| 3 | `v' *= beta` | Scale the correction by write strength (sigmoid gate) |
| 4 | `S += k ⊗ v'` | Rank-1 update: write the corrected value |
| 5 | `o = q @ S` | Read output from updated state |

### 2.2 The Math

The same five steps in one equation:

```
S_t = exp(g_t) · S_{t-1} + β_t · k_t ⊗ (v_t − S_{t-1}^T k_t)
o_t = q_t^T · S_t
```

Where `S ∈ R^{K×V}` is the state matrix, `⊗` is outer product, and `β_t = sigmoid(b_t)`.

### 2.3 Gate Computation (Qwen3-Next Parameterization)

The contest kernels receive raw gate parameters, not pre-computed gates:

```python
# g = exp(-exp(A_log) * softplus(a + dt_bias))   — decay (scalar per head)
# beta = sigmoid(b)                                — write strength (scalar per head)
```

- `A_log` [H]: learnable log-decay parameter (constant across batch/time)
- `dt_bias` [H]: learnable bias (constant across batch/time)
- `a` [B, T, H]: input-dependent decay from projection (bf16)
- `b` [B, T, H]: update gate input from projection (bf16)

This is the Mamba2 gating parameterization. The softplus ensures the argument to exp is positive; `A_log` is log-space for numerical stability.

### 2.4 Worked Example: 2×2 State, 3 Timesteps

State `S` is 2×2 (K=2, V=2). Decay g=-0.1, beta=0.8 at each step.

```
Initial S = [[0, 0], [0, 0]]

Step 0: k=[1,0], v=[3,1]
  1. decay:  S *= exp(-0.1) ≈ 0.905 → S = [[0, 0], [0, 0]]
  2. delta:  v' = [3,1] - S^T @ [1,0] = [3,1] - [0,0] = [3,1]
  3. scale:  v' = 0.8 * [3,1] = [2.4, 0.8]
  4. update: S += [1,0]^T @ [2.4, 0.8] = [[2.4, 0.8], [0, 0]]

Step 1: k=[0,1], v=[0,5]
  1. decay:  S *= 0.905 → [[2.17, 0.72], [0, 0]]
  2. delta:  v' = [0,5] - S^T @ [0,1] = [0,5] - [0,0] = [0,5]
  3. scale:  v' = 0.8 * [0,5] = [0, 4.0]
  4. update: S += [0,1]^T @ [0, 4.0] = [[2.17, 0.72], [0, 4.0]]

Step 2: k=[1,0], v=[7,2]  (re-using key [1,0] — this is where delta matters)
  1. decay:  S *= 0.905 → [[1.97, 0.65], [0, 3.62]]
  2. delta:  v' = [7,2] - S^T @ [1,0] = [7,2] - [1.97, 0.65] = [5.03, 1.35]
  3. scale:  v' = 0.8 * [5.03, 1.35] = [4.03, 1.08]
  4. update: S += [1,0]^T @ [4.03, 1.08] = [[5.99, 1.73], [0, 3.62]]
```

Key insight at Step 2: when key [1,0] is reused, the delta rule subtracts what S already stores for that key (Step 2.2), then writes the corrected value. Without the delta rule, the old [3,1] and new [7,2] would collide. With it, the state converges toward the latest value.

---

## 3. The Contest Target: Qwen3-Next GDN Layer

The contest provides two kernel definitions, captured from Qwen3-Next with TP=4.

### 3.1 Decode Kernel: `gdn_decode_qk4_v8_d128_k_last`

Single-token generation with recurrent state update.

**Shapes (TP=4):**

| Tensor | Shape | Dtype | Notes |
|--------|-------|-------|-------|
| `q` | `[B, 1, 4, 128]` | bf16 | 4 qk heads (16/TP) |
| `k` | `[B, 1, 4, 128]` | bf16 | 4 qk heads |
| `v` | `[B, 1, 8, 128]` | bf16 | 8 v heads (32/TP) |
| `state` | `[B, 8, 128, 128]` | f32 | **k-last layout: [B, H_v, V, K]** |
| `A_log` | `[8]` | f32 | log decay parameter |
| `a` | `[B, 1, 8]` | bf16 | input-dependent decay |
| `dt_bias` | `[8]` | f32 | decay bias |
| `b` | `[B, 1, 8]` | bf16 | update gate input |
| `scale` | scalar | f32 | 1/√128 ≈ 0.0884 |
| **output** | `[B, 1, 8, 128]` | bf16 | |
| **new_state** | `[B, 8, 128, 128]` | f32 | k-last layout |

**GVA (Grouped Value Attention):** 4 qk heads → 8 v heads. Each qk head is shared by 2 v heads via `repeat_interleave`. The state has 8 head slices (one per v head), each 128×128 = 64 KB in f32. Total state per sequence: **512 KB**.

**Workload:** Contest tests batch_size=1 only.

**Kernel signature (DPS):**
```python
def kernel(output, new_state, q, k, v, state, A_log, a, dt_bias, b, scale):
```

### 3.2 Prefill Kernel: `gdn_prefill_qk4_v8_d128_k_last`

Packed ragged-batch processing of variable-length sequences.

**Shapes (TP=4):**

| Tensor | Shape | Dtype | Notes |
|--------|-------|-------|-------|
| `q` | `[total_len, 4, 128]` | bf16 | packed ragged format |
| `k` | `[total_len, 4, 128]` | bf16 | |
| `v` | `[total_len, 8, 128]` | bf16 | |
| `state` | `[num_seqs, 8, 128, 128]` | f32 | initial state, k-last |
| `A_log` | `[8]` | f32 | |
| `a` | `[total_len, 8]` | bf16 | |
| `dt_bias` | `[8]` | f32 | |
| `b` | `[total_len, 8]` | bf16 | |
| `cu_seqlens` | `[num_seqs+1]` | i64 | cumulative seq lengths |
| `scale` | scalar | f32 | |
| **output** | `[total_len, 8, 128]` | bf16 | |
| **new_state** | `[num_seqs, 8, 128, 128]` | f32 | k-last layout |

**Workloads:** total_seq_len from 6 to 8192; num_seqs from 1 to 34.

**Kernel signature (DPS):**
```python
def kernel(output, new_state, q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
```

### 3.3 k-last Layout

The state is stored as `[B, H_v, V, K]` — K is the *last* (fastest-moving) dimension. This is transposed from FLA's internal `[B, H, K, V]` layout. The contest reference implementations explicitly transpose:

```python
h_state = state[b_idx, h_idx].clone().transpose(-1, -2)  # [V,K] -> [K,V] for computation
# ... do the recurrence in [K,V] layout ...
new_state[b_idx, h_idx] = h_state.transpose(-1, -2)      # [K,V] -> [V,K] for storage
```

Why k-last? During decode, the delta rule reads S^T @ k = sum over K dimension. With K as the fast dimension, this read is contiguous. During prefill's h-propagation, the update `S += k^T @ v'` is a [K,BT] @ [BT,V] matmul — having K contiguous in the source makes the transpose-load pattern natural for Triton's `tl.make_block_ptr`.

### 3.4 Contest Reference: Decode `run()` Function

From the contest definition JSON (this is what your kernel must match):

```python
@torch.no_grad()
def run(q, k, v, state, A_log, a, dt_bias, b, scale):
    B, T, num_q_heads, K = q.shape  # T=1 for decode
    num_v_heads = v.shape[2]

    if scale is None or scale == 0.0:
        scale = 1.0 / math.sqrt(K)

    # Compute gates from raw parameters
    x = a.float() + dt_bias.float()                       # [B, 1, HV]
    g = torch.exp(-torch.exp(A_log.float()) * F.softplus(x))  # decay ∈ (0, 1)
    beta = torch.sigmoid(b.float())                        # write strength ∈ (0, 1)

    # Expand qk heads to match v heads (GVA)
    q_exp = q.repeat_interleave(num_v_heads // num_q_heads, dim=2)
    k_exp = k.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    for b_idx in range(B):
        for h_idx in range(num_heads):
            h_state = state[b_idx, h_idx].clone().transpose(-1, -2)  # [V,K] -> [K,V]

            old_state = g_val * h_state                    # decay
            old_v = k_h @ old_state                        # what state predicts for this key
            new_v = beta_val * v_h + (1 - beta_val) * old_v  # blend new and old
            state_remove = k_h.unsqueeze(1) @ old_v.unsqueeze(0)
            state_update = k_h.unsqueeze(1) @ new_v.unsqueeze(0)
            h_state = old_state - state_remove + state_update

            output[b_idx, h_idx] = scale * (q_h @ h_state)
            new_state[b_idx, h_idx] = h_state.transpose(-1, -2)  # [K,V] -> [V,K]
```

Note: the reference uses a different but mathematically equivalent formulation — `β·v + (1-β)·(k@S)` instead of `β·(v - k@S)`. They produce the same update when expanded.

---

## 4. Decode Kernel: Anatomy

The decode kernel is **memory-bound**. One token per sequence — the work is reading 512 KB of state, updating it, and writing it back. The actual compute (one rank-1 update per head) is negligible relative to the memory transfer.

### 4.1 FLA Fused Recurrent Kernel

From `flash-linear-attention/fla/ops/gated_delta_rule/fused_recurrent.py` — the Triton kernel that processes the recurrence one timestep at a time:

```python
@triton.jit
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q, k, v, g, beta, o, h0, ht, cu_seqlens, scale,
    T, B, H, HV, K, V,
    BK: tl.constexpr,  # = next_power_of_2(K) = 128
    BV: tl.constexpr,  # = 8 (!)
    ...
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    # Each thread block owns a [BK, BV] = [128, 8] slice of state in registers
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        b_h += tl.load(h0 + ...)

    for _ in range(0, T):
        b_q = tl.load(p_q, ...) * scale      # [BK]
        b_k = tl.load(p_k, ...)              # [BK]
        b_v = tl.load(p_v, ...)              # [BV]
        b_beta = tl.load(p_beta, ...)        # scalar

        b_h *= exp(b_g)                       # 1. decay
        b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))  # 2-3. delta + scale
        b_h += b_k[:, None] * b_v             # 4. rank-1 update
        b_o = tl.sum(b_h * b_q[:, None], 0)   # 5. readout
        tl.store(p_o, b_o, ...)
```

**Grid:** `(ceil(V/BV), B * HV)` = `(ceil(128/8), B * 8)` = `(16, 8B)` blocks.

**Key design decision:** BV=8 means each block holds only 8 columns of the 128×128 state. This keeps the state tile (128 × 8 × 4B = 4 KB) in registers. It takes 16 blocks per head to cover all 128 V columns. The kernel uses only 1 warp because the per-step computation is trivially small — the bottleneck is sequential iteration over T timesteps.

### 4.2 FlashInfer CuTe DSL Decode Kernel

FlashInfer's decode kernel (`flashinfer/gdn_decode.py`) uses CUTLASS CuTe DSL instead of Triton:

- **TMA pipeline:** 2-stage load/compute overlap via Tensor Memory Accelerator
- **Tile:** TILE_V=8, TILE_K=128, NUM_BLOCKS_PER_STATE=8
- **Threads:** 128 (4 warps), each warp processes one row
- **Vectorized:** vec_size=4 (128-bit loads)
- **Gate fusion:** softplus, sigmoid, L2 norm all fused into the kernel

### 4.3 Contest Optimization Axes (Decode)

For the contest, the decode kernel is straightforward since batch_size=1:

1. **Fuse gate computation.** The raw `A_log, a, dt_bias, b` → `g, beta` conversion is cheap but saves a kernel launch if fused.
2. **State I/O dominates.** 8 heads × 128 × 128 × 4B = 512 KB read + 512 KB write = 1 MB of HBM traffic per decode step. On B200 with ~8 TB/s HBM bandwidth, the theoretical minimum is ~0.12 μs. Any compute you add is free if it doesn't increase register pressure enough to spill.
3. **k-last layout.** The state is [H, V, K] in memory. The delta rule does `S^T @ k = sum over K (contiguous)` → fast. The update `k ⊗ v'` writes to [K, V] in computation but stores as [V, K] → need a transpose on write-back.
4. **GVA head mapping.** With 4 qk heads → 8 v heads, each qk head serves 2 v heads. Load q,k once, reuse for 2 state updates.

---

## 5. Prefill Kernel: The Chunk Algorithm

The prefill kernel is **compute-bound** for long sequences. The fundamental tension: each timestep's state depends on the previous state (sequential), but we need parallelism to use the GPU. The solution: **chunk** the sequence into blocks of BT tokens, use matrix ops *within* each chunk, and propagate state *between* chunks sequentially.

### 5.1 Why Chunking Works

The recurrence `S_t = exp(g_t) · S_{t-1} + β_t · k_t ⊗ (v_t − S_{t-1}^T k_t)` is sequential — each step depends on the previous state. But if we fix the *inter-chunk* state (what S looks like at chunk boundaries), then everything *within* a chunk can be computed in parallel using matrix operations.

The trick: batch BT timesteps worth of keys and values into matrices K, V ∈ R^{BT×D}, compute the intra-chunk attention as a matrix product `(Q @ K^T) · mask @ V`, and handle the cross-chunk contribution via `Q @ S_chunk_start`. The delta rule complicates this — it introduces data dependencies within the chunk (each timestep's delta correction depends on the *running* state within the chunk, not just the chunk-start state). The WY representation resolves this.

### 5.2 The 6-Stage Pipeline

From `flash-linear-attention/fla/ops/gated_delta_rule/chunk.py`:

```python
def chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, initial_state, ...):
    # Stage 1: Cumulative gate sums within each chunk
    g = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens)

    # Stage 2: Intra-chunk attention matrix: β · K @ K^T · exp(g_diff)
    A = chunk_scaled_dot_kkt_fwd(k=k, g=g, beta=beta, ...)

    # Stage 3: WY inversion: solve (I + A_tril) via block elimination
    A = solve_tril(A=A, ...)

    # Stage 4: Corrected keys (w) and values (u) from WY representation
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g=g, ...)

    # Stage 5a: Inter-chunk state propagation (THE SEQUENTIAL BOTTLENECK)
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=initial_state, ...)

    # Stage 5b: Output = inter-chunk contribution + intra-chunk attention
    o = chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=g, scale=scale, ...)

    return g, o, A, final_state, initial_state
```

| Stage | Kernel | What it computes | Parallelism |
|-------|--------|-----------------|-------------|
| 1 | `chunk_local_cumsum` | Cumulative sum of log-decay `g` within each chunk | Fully parallel over chunks |
| 2 | `chunk_scaled_dot_kkt` | Per-chunk `A = β · K @ K^T · exp(g_cumsum_diff)` | Fully parallel |
| 3 | `solve_tril` | `(I + A_strict_lower_tri)^{-1}` via forward substitution | Parallel per chunk |
| 4 | `recompute_w_u` | `w = A @ (exp(g) · k)`, `u = A @ (β · v)` | Fully parallel |
| 5a | `chunk_fwd_h` | Inter-chunk state recurrence: `S_c = decay · S_{c-1} + k^T @ v'` | **Sequential over chunks** |
| 5b | `chunk_fwd_o` | `o = q @ h_chunk + (q @ k^T · mask) @ v_new` | Fully parallel |

### 5.3 The WY Representation Explained

The delta rule creates *intra-chunk* dependencies: timestep i's value correction depends on the state *after* timestep i-1's update, not just the chunk-start state. Naively, this forces sequential processing within each chunk.

The WY representation resolves all these dependencies at once. Here's the intuition:

Within a chunk of BT tokens, the delta corrections form a system of linear equations:
```
v'_0 = β_0 · (v_0 - S_start^T k_0)
v'_1 = β_1 · (v_1 - (S_start + k_0 ⊗ v'_0)^T k_1)
v'_2 = β_2 · (v_2 - (S_start + k_0 ⊗ v'_0 + k_1 ⊗ v'_1)^T k_2)
...
```

Each v'_i depends on all prior v'_j (j < i) through the running state. But if you rearrange, this is a **lower-triangular linear system**:

```
(I + L) · v' = β · (v - K · S_start^T · K^T_diag_β)
```

where L is the strict lower triangle of `β · K @ K^T · exp(g_diff)`. Solving this system (Stage 3: `solve_tril`) gives you all the corrected values v' simultaneously, without stepping through the chunk sequentially.

The outputs of `solve_tril` are used to compute `w` (corrected keys) and `u` (corrected values), which are then used in the inter-chunk recurrence (Stage 5a) and output computation (Stage 5b).

### 5.4 The h-Propagation Kernel (Stage 5a) — The Sequential Bottleneck

From `flash-linear-attention/fla/ops/common/chunk_delta_h.py` — this is the kernel that limits parallelism:

```python
@triton.jit
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k, v, w, v_new, g, h, h0, ht, cu_seqlens, chunk_offsets,
    T, H, K, V, BT, BV, ...
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H

    # State held in registers, split into 64-wide K tiles
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)   # K dims [0:64]
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)  # K dims [64:128]

    # Sequential scan over chunks
    for i_t in range(NT):
        # Store h at chunk boundary (needed by Stage 5b)
        tl.store(h + ..., b_h1, ...)

        # Compute delta: v' = u - w @ h (corrected value minus state prediction)
        b_v = tl.dot(b_w, b_h1)              # w @ h for K[0:64]
        if K > 64:
            b_v += tl.dot(b_w, b_h2)         # + w @ h for K[64:128]
        b_v = tl.load(v + ...) - b_v          # v' = u - w @ h

        # Apply gating
        b_v *= exp(b_g_last - b_g)[:, None]   # re-weight within chunk
        b_h1 *= exp(b_g_last)                 # decay state to chunk end
        if K > 64:
            b_h2 *= exp(b_g_last)

        # Update state: h += k^T @ v'
        b_h1 += tl.dot(b_k, b_v)             # [64, BT] @ [BT, BV]
        if K > 64:
            b_h2 += tl.dot(b_k, b_v)
```

**Grid:** `(ceil(V/BV), N*H)` — parallelize over V tiles and batch×heads. **Sequential** over NT chunks within each program.

**Key design points:**
- K dimension split into 64-wide tiles (manually unrolled, not looped — Triton constraint)
- BV autotuned over {32, 64}
- State lives in registers across the entire chunk scan
- Each chunk requires one [64, BT] × [BT, BV] matmul (the `tl.dot` calls)

This kernel is the **sequential bottleneck**: it processes chunks one at a time within each (batch, head) pair. For a 4096-token sequence with BT=64, that's 64 sequential chunk iterations. The parallelism comes from spreading across V tiles and heads — 8 heads × ceil(128/32)=4 V tiles = 32 concurrent programs — but the sequential depth is fixed.

### 5.5 Output Computation (Stage 5b)

The final output combines inter-chunk and intra-chunk contributions:

```
o_t = q_t @ S_chunk_start · exp(g_cumsum)   +   (Q @ K^T · causal_mask · exp(g_diff)) @ v'
       ↑ inter-chunk (state from 5a)              ↑ intra-chunk (local attention)
```

This is fully parallel over chunks. Each chunk loads its chunk-start state h (stored by Stage 5a), computes the two terms, and writes the output.

---

## 6. Blackwell B200 Optimization Map

### 6.1 Hardware Specs That Matter

| Resource | B200 (SM100) | Notes |
|----------|-------------|-------|
| SMs | 148 | ~2x H100 |
| Registers/SM | 64K × 32-bit | Same as Hopper |
| Shared memory/L1 | Up to 228 KB/SM | Configurable (vs 228 KB on H100) |
| TMEM (new) | 256 KB/SM | Tensor-core-dedicated memory |
| HBM bandwidth | ~8 TB/s | ~2x H100 |
| Max warps/SM | 64 | Same as Hopper |
| Max blocks/SM | 32 | Same as Hopper |
| Tensor cores | 5th gen | FP32 accumulate, BF16/FP16 inputs |

### 6.2 What This Means for GDN Kernels

**Decode kernel (memory-bound):**
- State is 512 KB per sequence (8 heads × 128 × 128 × 4B). At ~8 TB/s HBM bandwidth, the floor is ~0.06 μs for read+write. Real kernels will be 5-10x slower due to overhead.
- B200's 2x bandwidth vs H100 directly helps here.
- Larger shared memory (228 KB) could cache state tiles for multi-token decode (MTP mode).

**Prefill kernel (compute-bound for long seqs):**
- The tl.dot calls in h-propagation (Stage 5a) map to tensor core matmuls. B200's 5th-gen tensor cores are faster.
- TMEM (256 KB tensor-core-dedicated memory) could hold state tiles during the sequential scan, freeing registers for other use.
- TMA (Tensor Memory Accelerator) enables bulk data movement without burning registers on pointer arithmetic.

### 6.3 Known Issues

**Triton SM100 support:** As of early 2026, Triton's Blackwell backend has known issues:
- `triton-lang/triton#8695`: `safe_dot` workaround needed for TMEMAlloc pass — when using `tl.dot`, you may need to ensure inputs are properly aligned or use workarounds.
- The autotuner may need SM100-specific configurations (different BV, num_warps, num_stages than SM90).

**float32 accumulation:** The contest requires `atol=1e-2` and `rtol=1e-2`. The state matrix is f32, and all intermediate accumulations should be in f32. BF16 inputs are promoted to f32 for computation, outputs cast back to bf16.

### 6.4 Where to Win

| Kernel | Bottleneck | Optimization opportunity |
|--------|-----------|------------------------|
| Decode | HBM bandwidth (state I/O) | Fuse gates, minimize state traffic, vectorize loads |
| Prefill Stage 5a | Sequential chunks | Reduce BT (more parallelism, more overhead), or find ways to pipeline chunk iterations |
| Prefill Stages 2-4 | Launch overhead for small seqs | Fuse multiple stages into fewer kernels |
| Prefill Stage 5b | Compute (matmul) | Tile for tensor cores, maximize occupancy |

The h-propagation kernel (Stage 5a) is the sequential bottleneck and the hardest to optimize — this is where creative kernel design wins contests.

---

## 7. Evaluation & Submission Cheatsheet

### 7.1 Correctness

- Shape match → dtype match → no inf/nan → `max_abs_error < 1e-2` AND `max_rel_error < 1e-2`
- Both outputs (`output` and `new_state`) must match the reference
- Gate computation must exactly match: `g = exp(-exp(A_log) * softplus(a + dt_bias))`, `beta = sigmoid(b)`

### 7.2 Performance

- 5 trials × 100 iterations per trial
- L2 cache cleared between runs
- Inputs cloned per iteration (so you can mutate them)
- DPS (destination passing style): outputs are pre-allocated and passed as arguments

### 7.3 Submission

```bash
# 1. Edit config.toml
[solution]
name = "my-gdn-decode-v1"
definition = "gdn_decode_qk4_v8_d128_k_last"  # or gdn_prefill_...
author = "christian"

[build]
language = "triton"
entry_point = "kernel"

# 2. Implement in solution/triton/kernel.py

# 3. Pack
python scripts/pack_solution.py

# 4. Test locally
python scripts/run_local.py

# 5. Test on B200 via Modal
modal run scripts/run_modal.py

# 6. Submit
git add solution.json && git commit -m "submission"
git tag submission-v1
git push --tags
```

One repo per kernel — decode and prefill need separate repos or branches.

---

## 8. Annotated Bibliography

### Layer 1: The Conceptual Stack (read in order to build the mental model)

| # | Paper | Why read it, and when |
|---|-------|-----------------------|
| 1 | **Katharopoulos et al. "Transformers are RNNs"** (ICML 2020) [2006.16236](https://arxiv.org/abs/2006.16236) | The identity that starts everything: softmax-free attention = linear recurrence `S_t = S_{t-1} + v_t k_t^T`. Read this to understand *what* the state matrix is and why O(n²) becomes O(n). |
| 2 | **Schlag et al. "Linear Transformers Are Secretly Fast Weight Programmers"** (ICML 2021) [2102.11174](https://arxiv.org/abs/2102.11174) | Why vanilla linear attention breaks: key collisions when L > d. Proposes the delta rule (erase-then-write) as the fix. Read this to understand *why* GDN needs the delta correction. |
| 3 | **Dao & Gu, Mamba2 "Transformers are SSMs"** (2024) [2405.21060](https://arxiv.org/abs/2405.21060) | The SSD framework + the gating parameterization (A_log, dt_bias, softplus) GDN directly uses. Read this to understand *where the gate comes from*. |
| 4 | **Yang, Kautz, Hatamizadeh, "Gated Delta Networks"** (ICLR 2025) [2412.06464](https://arxiv.org/abs/2412.06464) | The target architecture. Combines Mamba2 gating + delta rule. Read Sections 3-4 for the formal algorithm *after* building intuition from entries 1-3. |

### Layer 2: The Algorithm (read to understand the kernel you're writing)

| # | Paper | Why read it, and when |
|---|-------|-----------------------|
| 5 | **Yang et al. GLA "Gated Linear Attention"** (ICML 2024) [2312.06635](https://arxiv.org/abs/2312.06635) | The chunkwise-parallel algorithm template. GDN's prefill kernel is GLA's chunk algorithm + delta correction. Read this to understand *how chunking works* before tackling WY. |
| 6 | **Yang et al. "Parallelizing Linear Transformers with the Delta Rule"** (NeurIPS 2024) [2406.06484](https://arxiv.org/abs/2406.06484) | The algorithmic breakthrough: WY representation makes the delta rule parallelizable. This is the direct predecessor to GDN's prefill kernel. Read this to understand *why WY is needed*. |
| 7 | **Songlin Yang's DeltaNet blog series** [Part I](https://sustcsonglin.github.io/blog/2024/deltanet-1/), [Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/), [Part III](https://sustcsonglin.github.io/blog/2024/deltanet-3/) | **The single best pedagogical resource.** Walks through linear attention → delta rule → WY → chunked parallel with diagrams and code. Read *before* the papers if you want intuition first. |

### Layer 3: Kernel Design Philosophy (read to write fast kernels, not just correct ones)

| # | Paper | Why read it, and when |
|---|-------|-----------------------|
| 8 | **Dao, FlashAttention** (NeurIPS 2022) [2205.14135](https://arxiv.org/abs/2205.14135) | Introduces IO-aware tiling: analyze HBM reads/writes, not just FLOPs. The lens through which all kernel optimization is evaluated. Read Section 3 for the tiling strategy. |
| 9 | **Dao, FlashAttention-2** (2023) [2307.08691](https://arxiv.org/abs/2307.08691) | Warp partitioning, reducing non-matmul FLOPs, parallelizing across sequence length. These ideas transfer directly to GDN kernel work distribution. |

### Layer 4: Hardware Target (read when tuning for B200)

| # | Resource | Why read it, and when |
|---|----------|-----------------------|
| 10 | **NVIDIA Blackwell Architecture Whitepaper** [nvidia.com](https://resources.nvidia.com/en-us-blackwell-architecture) | Official specs: 148 SMs, 228 KB SMEM/L1, 256 KB TMEM, 64K registers/SM. Read for tile size and occupancy decisions. |
| 11 | **Blackwell Tuning Guide** [docs.nvidia.com](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) | SMEM configurations (0-228 KB), max 64 warps/SM, max 32 blocks/SM. The practical knobs. |
| 12 | **Jarmusch & Chandrasekaran, "Microbenchmarking Blackwell"** (2025) [2512.02189](https://arxiv.org/abs/2512.02189) | Independent microbenchmarks: actual TMA, TMEM, SMEM, register, tensor core latencies/bandwidths. For building a realistic roofline model. |
| 13 | **CUTLASS SM100 docs** [docs.nvidia.com/cutlass](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html) | CTA pairs, TMEM usage, TMA patterns. Even in Triton, understanding what the compiler targets tells you what to enable. |

### Layer 5: Implementation References (read while coding)

| # | Resource | Why read it, and when |
|---|----------|-----------------------|
| 14 | **FLA library** [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Production Triton kernels for GDN. `fla/ops/gated_delta_rule/` for the algorithm, `fla/ops/common/` for shared chunk machinery. **This is the code to study and beat.** Local: `flash-linear-attention/` |
| 15 | **NVlabs/GatedDeltaNet** [github](https://github.com/NVlabs/GatedDeltaNet) | Official ICLR impl. Simpler than FLA but less optimized. Good for first reading. |
| 16 | **Triton Fused Attention tutorial** [tutorial 06](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) | The closest official Triton tutorial to what you're building. Start here for Triton mechanics. |
| 17 | **GPU MODE Lecture 14** [writeup](https://christianjmills.com/posts/cuda-mode-notes/lecture-014/) | CUDA-to-Triton translation guide. Best bridge for your background. |
| 18 | **"Demystify OpenAI Triton"** [fkong.tech](https://fkong.tech/posts/2023-04-23-triton-cuda/) | Maps threadIdx→program_id, shared_memory→tl.load, syncthreads→implicit. |

### Layer 6: Context (reference only)

| # | Resource | Why read it, and when |
|---|----------|-----------------------|
| 19 | **Bischof & Van Loan, "WY Representation"** (SIAM 1987) | The math identity behind chunked DeltaNet. Consult when you need to prove to yourself *why* the WY trick works. |
| 20 | **Gu & Dao, Mamba** (2023) [2312.00752](https://arxiv.org/abs/2312.00752) | Selective SSMs. Background for understanding Mamba2; not directly needed for kernels. |
| 21 | **Qwen3 Technical Report** [2505.09388](https://arxiv.org/abs/2505.09388) | The production model (80B, 75% GDN layers, MoE). Read for context on why this kernel matters, not for implementation. |

### Recommended Reading Order

**Week 1 (build the model):** 7 (blog series) → 1 → 2 → 4 (Sections 3-4) → 3 (Section 3 only)

**Week 2 (understand the kernel):** 5 → 6 → 8 (Section 3) → 15 (read code) → 14 (read code)

**Week 3+ (write and tune):** 16 → 17 → 18 → 10 → 11 → 12 (as needed while optimizing)

---

## Local Source File Map

Key files in this repo for studying the implementations:

```
flash-linear-attention/fla/ops/gated_delta_rule/
├── naive.py              # 15-line reference recurrence (Section 2.1)
├── fused_recurrent.py    # Triton fused recurrent kernel (Section 4.1)
├── chunk.py              # Chunked forward pipeline orchestration (Section 5.2)
└── wy_fast.py            # WY representation: recompute_w_u_fwd, prepare_wy_repr_bwd

flash-linear-attention/fla/ops/common/
├── chunk_delta_h.py      # h-propagation kernel (Section 5.4)
├── chunk_o.py            # Output kernel: chunk_fwd_o (Section 5.5)
└── chunk_scaled_dot_kkt.py  # Intra-chunk attention matrix

flashinfer/tests/gdn/
├── reference_delta_rule.py   # FlashInfer's reference impl (both decode + prefill)
├── test_decode_delta_rule.py
└── test_prefill_delta_rule.py

mlsys26-contest/definitions/gdn/
├── gdn_decode_qk4_v8_d128_k_last.json   # Contest decode definition + reference
└── gdn_prefill_qk4_v8_d128_k_last.json  # Contest prefill definition + reference
```
