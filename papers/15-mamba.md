## Gu & Dao "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" — [date read]

[arxiv:2312.00752](https://arxiv.org/abs/2312.00752) (2023)

**Why read this:** Background for understanding Mamba2, which GDN directly builds on. Mamba introduced selective state spaces — the idea that gate parameters should be input-dependent rather than fixed. This is why GDN has the `a` input (input-dependent decay) rather than just `A_log` (fixed decay). Not directly needed for writing kernels, but fills the gap between "why does this gate exist" and "where did this parameterization come from."

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: implement a minimal selective SSM scan in Triton. The core is a parallel prefix scan: given sequences A_t and B_t, compute `h_t = A_t * h_{t-1} + B_t` for all t. This is the same scan primitive that underlies GDN's sequential state propagation, just without the delta correction. Getting this right in Triton teaches you the scan pattern you'll need.

### What I can't explain yet


### Connects to

