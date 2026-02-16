## Bischof & Van Loan "The WY Representation for Products of Householder Matrices" — [date read]

SIAM J. Sci. Stat. Comput., Vol. 8, No. 1 (1987)

**Why read this:** The original math identity behind chunked DeltaNet. The WY representation factorizes a product of rank-1 updates into a compact form that can be applied as a single matrix operation. This is what makes the delta rule parallelizable within a chunk. Consult when you need to prove to yourself *why* the WY trick works — not for implementation, but for conviction that the algebra is sound.

### Before reading (15 min)
**Prediction:**

**Questions I'm bringing:**

### Core idea (after reading, 30 min)


### The mechanism (1-2 hours)
This is a 1987 numerical linear algebra paper. The relevant result: a product of Householder reflections `(I - 2 w_1 w_1^T)(I - 2 w_2 w_2^T)...` can be written as `I - W Y^T` where W and Y are thin matrices. The DeltaNet adaptation: a product of rank-1 state updates can be collapsed into a single matrix inverse applied to the value corrections.

Work through the factorization on a 3×3 example by hand.

### Code artifact (1.5-2 hours)
Suggested: implement the WY factorization for Householder reflections in Triton or NumPy. Take 4 random Householder vectors, compute the product of reflections both naively (sequential matrix multiplies) and via WY (construct W, Y, apply `I - W Y^T`). Verify they match. Then connect back to the DeltaNet use: show that `solve_tril` in FLA is computing the same object in a different basis.

### What I can't explain yet


### Connects to

