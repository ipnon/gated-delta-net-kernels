## FLA Library Code Study — [date read]

[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
Local: `flash-linear-attention/fla/ops/gated_delta_rule/`

**Why read this:** This is the production Triton implementation you're trying to beat. Not a paper — a code study. Read the actual kernels and understand every design decision: why BV=8 in the fused recurrent, why K is split into 64-wide tiles in chunk_delta_h, why the WY solve is a separate kernel rather than fused.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)
Key files to trace through:
1. `naive.py` — reference (already annotated in ARCHITECTURE.md)
2. `fused_recurrent.py` — the decode kernel to beat
3. `chunk.py:chunk_gated_delta_rule_fwd()` — the pipeline orchestration
4. `wy_fast.py` — WY representation kernels
5. `../common/chunk_delta_h.py` — h-propagation (the sequential bottleneck)
6. `../common/chunk_o.py` — output computation

### Code artifact (1.5-2 hours)
Suggested: run the FLA kernels on the contest workloads and profile them. Measure per-kernel timing to see where time is actually spent. This tells you which stage to optimize first.

### What I can't explain yet


### Connects to

