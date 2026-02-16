## Triton Mechanics — [date read]

- [Triton Fused Attention Tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
- [GPU MODE Lecture 14](https://christianjmills.com/posts/cuda-mode-notes/lecture-014/) (CUDA-to-Triton translation)
- ["Demystify OpenAI Triton"](https://fkong.tech/posts/2023-04-23-triton-cuda/) (threadIdx→program_id mapping)

**Why read this:** These three resources together are the fastest path from CUDA fluency to Triton fluency. The GPU MODE writeup is the best bridge for your background — it explicitly maps CUDA concepts to Triton equivalents. The "Demystify" post fills in the compiler model. The tutorial is the closest official example to GDN's intra-chunk attention.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: take the Triton fused attention tutorial, strip it down to the minimal forward pass, and modify it to use a different masking pattern (e.g. sliding window instead of causal). This forces you to understand the tiling loop well enough to change it, rather than just running the tutorial as-is.

### What I can't explain yet


### Connects to

