## Songlin Yang's DeltaNet Blog Series — [date read]

- [Part I: Linear Attention](https://sustcsonglin.github.io/blog/2024/deltanet-1/)
- [Part II: Delta Rule](https://sustcsonglin.github.io/blog/2024/deltanet-2/)
- [Part III: Chunkwise Parallel](https://sustcsonglin.github.io/blog/2024/deltanet-3/)

**Why this is first:** This is the single best pedagogical resource for the entire GDN stack. It walks through linear attention → delta rule → WY → chunked parallel with diagrams and code, written by the first author of the FLA library. Reading this before the papers gives you the intuition scaffold that makes the formal papers click faster.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)


### Code artifact (1.5-2 hours)
Suggested: implement the basic linear attention recurrence (`S += k ⊗ v`, `o = q @ S`) as a Triton kernel. Small dimensions (K=V=16, T=64). Verify against PyTorch `(Q @ K^T).tril() @ V`. This is your first Triton kernel — keep it simple, get the program_id / tl.load / tl.store mechanics down.

### What I can't explain yet


### Connects to

