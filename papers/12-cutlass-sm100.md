## CUTLASS SM100 / Blackwell Functionality — [date read]

[docs.nvidia.com/cutlass](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)

**Why read this:** CTA pairs, TMEM usage, TMA patterns at the CUTLASS level. Even writing Triton, understanding what the compiler is targeting tells you what to enable and what shapes to pick. When a Triton autotuner config works well and you can't explain why, the answer is usually in how CUTLASS/PTX maps your tile sizes to the hardware. Read when tuning, not before.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: this is reference material, not a paper with a single core idea. The artifact here is an annotated cheat sheet: for each Blackwell-specific feature (TMEM, TMA, CTA pairs, SMEM configurations), write down what it is, what tile sizes / occupancy it implies, and whether Triton can use it today. One page max.

### What I can't explain yet


### Connects to

