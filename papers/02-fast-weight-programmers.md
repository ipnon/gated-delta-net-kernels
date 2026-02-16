## Schlag et al. "Linear Transformers Are Secretly Fast Weight Programmers" — [date read]

[arxiv:2102.11174](https://arxiv.org/abs/2102.11174) (ICML 2021)

**Why read this:** Explains *why* vanilla linear attention breaks — key collisions when sequence length exceeds head dimension. Proposes the delta rule (erase-then-write) as the fix. This is the paper that motivates the "delta" in GDN. After this, the correction term `v - S^T k` will feel inevitable rather than arbitrary.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: extend your linear attention kernel to add the delta correction. Run both vanilla (`S += k ⊗ v`) and delta (`S += k ⊗ β(v - S^T k)`) on a sequence where the same key appears multiple times with different values. Show that vanilla linear attention's retrieval degrades while delta's converges to the latest value. This is the "aha" moment for why the delta rule matters.

### What I can't explain yet


### Connects to

