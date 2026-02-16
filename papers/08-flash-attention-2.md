## Dao "FlashAttention-2" — [date read]

[arxiv:2307.08691](https://arxiv.org/abs/2307.08691) (2023)

**Why read this:** Warp partitioning, reducing non-matmul FLOPs, and parallelizing across the sequence length dimension. These three ideas transfer directly to how you distribute work in GDN kernels — especially the prefill kernel where you need to balance compute across SMs.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: study the official Triton fused attention tutorial (bibliography #16) and write a simplified version. Focus on understanding how `tl.dot` maps to tensor core matmuls, how the loop over K/V tiles works, and how causal masking is applied. This is the Triton pattern closest to what you'll write for GDN's intra-chunk attention.

### What I can't explain yet


### Connects to

