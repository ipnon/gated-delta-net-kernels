## NVIDIA Blackwell Architecture + Tuning Guide — [date read]

- [Blackwell Architecture Whitepaper](https://resources.nvidia.com/en-us-blackwell-architecture)
- [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)
- [Jarmusch & Chandrasekaran "Microbenchmarking Blackwell"](https://arxiv.org/abs/2512.02189) (2025)

**Why read this:** You're targeting B200 hardware. Read these when you start tuning — not before. The key numbers: 148 SMs, 228 KB SMEM, 256 KB TMEM (new), ~8 TB/s HBM, 64K regs/SM. The microbenchmarks paper gives you actual measured latencies for TMA, TMEM, tensor cores — what the tuning guide promises vs. what the hardware delivers.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: write a Triton microbenchmark that measures actual HBM bandwidth on your target GPU. Load and store a large tensor in a tight loop, measure wall time, compute achieved GB/s. Compare to the spec sheet. Then do the same for a `tl.dot` of different sizes to find the compute-bound / memory-bound crossover. This gives you your own roofline rather than trusting the spec sheet.

### What I can't explain yet


### Connects to

