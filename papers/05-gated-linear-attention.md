## Yang et al. "Gated Linear Attention" (GLA) — [date read]

[arxiv:2312.06635](https://arxiv.org/abs/2312.06635) (ICML 2024)

**Why read this:** The chunkwise-parallel algorithm template. GDN's prefill kernel is GLA's chunk algorithm + the delta correction. This paper teaches you *how chunking works* — splitting a sequence into blocks, using matrix ops within each block, propagating state between blocks. Understand this before tackling WY, because GLA is the simpler version without the intra-chunk delta dependencies.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: implement the chunked forward pass for *plain gated linear attention* (no delta rule) in Triton. Split a sequence into BT=64 chunks, compute intra-chunk attention as a matrix product, propagate state between chunks sequentially. Verify against the full recurrent computation. This isolates the chunking pattern from the WY complexity.

### What I can't explain yet


### Connects to

