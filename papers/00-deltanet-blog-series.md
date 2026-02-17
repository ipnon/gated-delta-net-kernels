## Songlin Yang's DeltaNet Blog Series — 2026-02-17

- [Part I: Linear Attention](https://sustcsonglin.github.io/blog/2024/deltanet-1/)
- [Part II: Delta Rule](https://sustcsonglin.github.io/blog/2024/deltanet-2/)
- [Part III: Chunkwise Parallel](https://sustcsonglin.github.io/blog/2024/deltanet-3/)

**Why this is first:** This is the single best pedagogical resource for the entire GDN stack. It walks through linear attention → delta rule → WY → chunked parallel with diagrams and code, written by the first author of the FLA library. Reading this before the papers gives you the intuition scaffold that makes the formal papers click faster.

### Before reading (15 min)
**Prediction:**
Linear attention is a mechanism to approximate the attention mechanism in O(n). Normal attention requires expensive reads of all previous tokens generated. 

**Questions I'm bringing:**
Formally how is linear attention defined differently than normal attention?
How is normal attention defined? What is its name to distinguish it from linear attention?
Who developed linear attention? Why did they develop it?
What is the delta rule? Why is it called such?
Why does the delta rule require chunkwise parallel?
What are the compute and memory tradeoffs between normal attention and linear attention?
What has linear attention evolved into?

### Core idea (after reading, 30 min)

Linear attention replaces softmax attention with a recurrent state matrix S (K×V), reducing O(n²) to O(n) — but S has finite capacity, so when sequence length exceeds head dimension, keys collide and values interfere. The delta rule fixes this by error-correcting each write: before storing (k, v), subtract what S already predicts for that key, writing only the correction. This makes the state an online learner that converges to correct associations. But the delta rule's data-dependent transition matrix breaks standard parallel scan, so the WY representation is needed — not as a hardware optimization, but as an algorithmic unlock that converts sequential intra-chunk dependencies into a single matrix inverse, making GPU parallelism possible at all.

### The mechanism (1-2 hours)

Derive or prove each of the following. Stars mark the four most important for kernel writing.

**Part I: Linear Attention**

1. **The kernel trick.** [kernel-critical]Show that `softmax(Q K^T) V` becomes `φ(Q) φ(K)^T V`, and that reassociating from `(Q K^T) V` to `Q (K^T V)` changes complexity from O(n²d) to O(nd²).

2. **The recurrence.** [kernel-critical]Derive that `Q (K^T V)` with causal masking is equivalent to the recurrence `S_t = S_{t-1} + k_t ⊗ v_t`, `o_t = q_t^T S_t`. Show they produce identical outputs on a small numerical example.

3. **The capacity limit.** Show that when L > K, the state matrix S (rank at most K) cannot store L independent key-value associations. Construct a concrete example where two non-orthogonal keys produce retrieval errors.

**Part II: Delta Rule**

4. **The update rule derivation.** Starting from the objective "minimize retrieval error for all stored associations," derive that the optimal online update is `S += k ⊗ β(v - S^T k)`. Show why the subtraction term appears — it's the gradient of the retrieval loss.

5. **Convergence with repeated keys.** Take a sequence where the same key appears with different values at different timesteps. Run naive accumulation (`S += k ⊗ v`) and the delta rule side by side. Show that delta converges to the latest value while naive doesn't.

6. **Connection to Widrow-Hoff.** Show that the delta rule update is exactly the LMS/Widrow-Hoff learning rule applied to the state matrix. This grounds it in classical learning theory.

**Part III: Chunkwise Parallel**

7. **Why parallel scan fails.** [kernel-critical]Write out the recurrence `S_t = S_{t-1} + k_t ⊗ β(v_t - S_{t-1}^T k_t)` and show that the transition operator is not associative because `S_{t-1}` appears inside the correction term. Contrast with plain linear attention where the scan is trivially associative.

8. **The lower-triangular system.** [kernel-critical]Expand the intra-chunk delta corrections for 3-4 timesteps and show they form the system `(I + L) v' = β(v - K S_start^T ...)` where L is strict lower triangular. Show that solving this system gives all corrected values simultaneously.

9. **The Householder connection.** Show that each delta update `S + k ⊗ β(v - S^T k)` can be written as a rank-1 perturbation of the identity applied to S, and that this has the same structure as a Householder reflection. This is what makes WY applicable.

### Code artifact (1.5-2 hours)
Suggested: implement the basic linear attention recurrence (`S += k ⊗ v`, `o = q @ S`) as a Triton kernel. Small dimensions (K=V=16, T=64). Verify against PyTorch `(Q @ K^T).tril() @ V`. This is your first Triton kernel — keep it simple, get the program_id / tl.load / tl.store mechanics down.

### What I can't explain yet

- **WY / Householder math:** Can't yet explain why a product of rank-1 state updates factors into the I - WY^T form, or why this factorization is what enables parallelism within a chunk.
- **Lower-triangular system:** Don't see how expanding the intra-chunk recurrence mechanically produces a triangular linear system that can be solved in one shot.
- **Why scan breaks:** Can't clearly articulate why the delta rule's state-dependent correction term (S_{t-1} inside the update) prevents the standard associative scan trick that works for plain linear attention.
- **Capacity limit (formal):** Understand intuitively that finite-rank S can't store more associations than its rank, but can't construct the concrete 2-key failure example from scratch.

### Connects to

- **01 (Transformers are RNNs):** The linear attention identity S_t = S_{t-1} + k_t v_t^T originates here. Blog Part I is a walkthrough of this paper's core result.
- **02 (Fast Weight Programmers):** The delta rule (erase-then-write) and the capacity problem it solves. Blog Part II covers the same ground with more intuition.
- **03 (Gated Delta Networks):** The target architecture combines delta rule + Mamba2 gating. Blog doesn't cover gating but provides the delta rule foundation GDN builds on.
- **05 (GLA):** The chunkwise parallel template. Blog Part III walks through the same chunking strategy that GLA formalizes.
- **06 (Parallelizing Delta Rule):** The WY representation that makes delta rule parallelizable. Blog Part III is a gentler version of this paper's core contribution.
- **14 (WY Representation):** The 1987 math identity behind the Householder connection in derivation 9. Blog references this implicitly but doesn't derive it.
