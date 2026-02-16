## Yang, Kautz, Hatamizadeh "Gated Delta Networks" — [date read]

[arxiv:2412.06464](https://arxiv.org/abs/2412.06464) (ICLR 2025)

**Why read this:** The target architecture. Combines Mamba2's gating with the delta rule. Read Sections 3-4 for the formal algorithm *after* building intuition from the blog series and prior papers. This paper defines the exact computation your contest kernels must implement.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: implement the full GDN recurrence with gating as a Triton kernel — the 5-step loop from ARCHITECTURE.md Section 2.1. Include the Mamba2-style gate computation (`g = exp(-exp(A_log) * softplus(a + dt_bias))`, `beta = sigmoid(b)`). Verify against the contest reference `run()` function from the definition JSON. This is the kernel you're going to optimize — having your own working version is the foundation.

### What I can't explain yet


### Connects to

