## Katharopoulos et al. "Transformers are RNNs" — [date read]

[arxiv:2006.16236](https://arxiv.org/abs/2006.16236) (ICML 2020)

**Why read this:** The identity that starts everything. Shows that removing softmax from attention turns the O(n^2) pairwise computation into an O(n) linear recurrence: `S_t = S_{t-1} + v_t k_t^T`. This paper defines what the state matrix *is* and why the quadratic-to-linear reduction works. Without this, nothing else in the GDN stack makes sense.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: implement both the quadratic (`(Q @ K^T).tril() @ V`) and linear (`S += k ⊗ v`) forms in Triton and verify they produce identical outputs. This is the kernel duality at the heart of everything — seeing them match numerically makes the identity concrete. Use K=V=32, T=128.

### What I can't explain yet


### Connects to

