## NVlabs/GatedDeltaNet (Official ICLR Implementation) — [date read]

[github.com/NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet)

**Why read this:** The official implementation from the GDN paper authors. Simpler than FLA but less optimized — making it better for a *first* code reading. `gated_delta_net.py` shows the full layer (projections, norms, gating), `chunk.py` shows the NVLabs kernel variants. Read this before FLA (paper 11) to build familiarity with the codebase structure without drowning in FLA's optimization details.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)
Key files to trace:
1. `gated_delta_net.py` — the full GDN layer (how q, k, v, gates are produced from input)
2. `chunk.py` — the chunked kernel (compare to FLA's version)
3. How the gate parameterization maps to Mamba2's (A_log, dt_bias, softplus)

### Code artifact (1.5-2 hours)
Suggested: run the NVLabs reference on a small input and trace the intermediate values at each stage. Compare the chunk boundary states against your naive recurrence implementation from paper 03. Any mismatch reveals a misunderstanding in how the chunked algorithm relates to the recurrence.

### What I can't explain yet


### Connects to

