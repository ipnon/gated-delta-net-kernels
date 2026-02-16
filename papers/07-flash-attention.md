## Dao "FlashAttention" — [date read]

[arxiv:2205.14135](https://arxiv.org/abs/2205.14135) (NeurIPS 2022)

**Why read this:** Read Section 3 specifically. Introduces IO-aware tiling — the idea that you should analyze HBM reads/writes, not just FLOPs. This is the lens through which *all* kernel optimization is evaluated, including your GDN kernels. The tiling strategy (load blocks into SRAM, compute, write back) and the roofline analysis framework transfer directly.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: take your linear attention recurrence kernel from Paper 01 and add IO analysis. Count the HBM reads and writes. Compute the arithmetic intensity. Determine whether it's compute-bound or memory-bound on B200. Then try a tiled version that loads state into shared memory in blocks. This shifts your thinking from "does it compute the right answer" to "does it compute the right answer *efficiently*."

### What I can't explain yet


### Connects to

