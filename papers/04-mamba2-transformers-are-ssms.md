## Dao & Gu "Transformers are SSMs" (Mamba-2) — [date read]

[arxiv:2405.21060](https://arxiv.org/abs/2405.21060) (2024)

**Why read this:** Focus on Section 3 only. Defines the SSD (Structured State Space Duality) framework and the gating parameterization that GDN directly inherits: `A_log`, `dt_bias`, `softplus`. Understanding *where the gate comes from* and why it's parameterized this way (log-space for stability, softplus for positivity) prevents the gate computation from feeling like arbitrary magic.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: write a Triton kernel that computes the full Mamba2 gate parameterization (`A_log, dt_bias, a → g`) and visualizes how different parameter values affect the decay curve. Sweep `A_log` from -3 to 0 and `a` from -2 to 2, compute `exp(-exp(A_log) * softplus(a + dt_bias))`, write results to a tensor and plot with matplotlib. The goal: develop intuition for what these knobs actually control (fast vs. slow forget, input-dependent vs. fixed decay).

### What I can't explain yet


### Connects to

