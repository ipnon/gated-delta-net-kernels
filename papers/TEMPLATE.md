# Paper Reading Template

## Why This Format

Each section targets a specific learning mechanism with strong evidence from cognitive science research:

**Before reading (prediction + questions):** The *generation effect* — producing an answer before seeing the correct one creates stronger memory encoding than passive reading, even when the prediction is wrong. Committing a prediction forces your brain to activate relevant prior knowledge, which primes deeper processing of what follows. The questions create a *desirable difficulty* — you're reading with purpose rather than letting your eyes slide over text.

**Core idea (3-sentence constraint):** *Elaborative interrogation* under compression. Summarizing is weak; explaining *why* something works is strong. The 3-sentence limit forces you to compress to the transferable insight rather than restating the paper's structure. If you can't hit 3 sentences, you're still at the "what" level and haven't reached "why."

**The mechanism (worked examples):** *Concrete examples* beat abstract descriptions for long-term retention by 2-3x in controlled studies. Walking through an algorithm with actual numbers forces you to confront every step — you can't hand-wave past a gap when you need the next number. This is where most understanding actually happens.

**Code artifact (Triton kernel):** The *testing effect* — retrieval practice (producing something from memory/understanding) is the single most effective learning intervention known. Writing code that runs is the hardest form of retrieval practice: the machine either does the thing or it doesn't. No partial credit, no self-deception. Using Triton specifically serves a dual purpose: it tests paper understanding AND builds fluency with the tool you'll use for the contest. Your CUDA background makes the mapping mechanical (threadIdx→program_id, __shared__→tl.load), so tool friction won't block concept understanding.

**What I can't explain yet:** *Metacognitive monitoring* — calibrating what you know vs. don't know. Most learners are overconfident about their understanding until tested. Explicitly naming gaps prevents the illusion of fluency (reading something and feeling like you understand it). These gaps become retrieval targets for spaced review.

**Connects to:** *Interleaving* — linking new concepts to prior ones builds a web of associations rather than isolated facts. Transfer (applying knowledge to new problems) depends on seeing the same principle in multiple contexts.

---

## Template

```markdown
## [Paper title] — [date read]

[arxiv/url link]

### Before reading (15 min)
**Prediction:** What do I think this paper contributes, based on what I already know?

**Questions I'm bringing:** What specifically am I trying to learn from this?

### Core idea (after reading, 30 min)
3 sentences max. The transferable insight, not a summary of the paper.
If you can't say it in 3 sentences, you don't understand it yet.

### The mechanism (1-2 hours)
Walk through the core algorithm/technique step by step.
Use small concrete examples with actual numbers.
Diagrams if they help (ASCII is fine).

### Code artifact (1.5-2 hours)
A self-contained Triton kernel (or PyTorch+Triton) that demonstrates the core idea.
Not a full implementation — the minimal code that makes the paper's contribution concrete.
Must run. Must produce output you can verify.

### What I can't explain yet
1-3 specific things that are still fuzzy. These become retrieval targets for later.

### Connects to
Which other papers/concepts this links to and how.
```
