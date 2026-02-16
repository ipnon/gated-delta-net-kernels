## Yang et al. "Parallelizing Linear Transformers with the Delta Rule" — [date read]

[arxiv:2406.06484](https://arxiv.org/abs/2406.06484) (NeurIPS 2024)

**Why read this:** The algorithmic breakthrough. The delta rule creates intra-chunk sequential dependencies (each timestep's correction depends on the running state). This paper shows how the WY representation resolves those dependencies into a single matrix inverse, making the delta rule parallelizable. This is the direct predecessor to GDN's prefill kernel. Without this, you can't understand why Stages 2-4 of the chunk pipeline exist.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: implement the WY solve for a single chunk. Construct the lower-triangular matrix `I + β·K@K^T·exp(g_diff)`, invert it, and use it to compute corrected values. Verify that the chunk output matches the sequential recurrence. This is the hardest conceptual piece — if your code matches, you understand WY. Start with BT=4 (4×4 matrix) so you can print and inspect every intermediate.

### What I can't explain yet


### Connects to

