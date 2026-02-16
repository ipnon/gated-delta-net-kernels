## Qwen3 Technical Report — [date read]

[arxiv:2505.09388](https://arxiv.org/abs/2505.09388) (2025)

**Why read this:** Context only. Qwen3-Next is the production model these kernels serve — 80B parameters, MoE, 75% GDN layers + 25% softmax attention. Read for understanding *why* this kernel matters at scale (what workloads it serves, how it fits into the full model), not for implementation details. Skim the architecture section, skip the training details.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)
Focus areas:
- Architecture section: how GDN layers are interleaved with softmax attention
- Why 75/25 split? What does each layer type contribute?
- Per-layer shapes at different TP levels (TP=1, TP=4, TP=8)
- The MoE interaction: does expert routing affect GDN layer inputs?

### Code artifact (1.5-2 hours)
Suggested: no kernel artifact. Instead, compute the arithmetic: for a single GDN layer at TP=4 with batch_size=32 and seq_len=4096, calculate total FLOPs (prefill) and total bytes moved (decode). Derive the roofline crossover point on B200. This gives you concrete numbers for whether your kernel is compute-bound or memory-bound at production workload sizes.

### What I can't explain yet


### Connects to

