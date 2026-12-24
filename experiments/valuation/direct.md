# A full-precision baseline for paired square measurements

If the target is a homogeneous quadratic form and the full labels are already
available, the fastest method in this comparison is to eliminate a whole
direction at once. The digit lift retains a useful role when observations
arrive one digit at a time or only a shorter prefix can be recovered.

## Same inputs, paired timings

Both solvers get the same $2dw$ scalar values at $e_i+z_j$ and $e_i-z_j$
for each seed. They use the same polarization identity and signed int64
arithmetic. On the CPU, we alternate which solver runs first, time polarization
plus fitting, and exclude teacher evaluation and validation. The ratio is the
median of 32 within-seed time ratios. All trials count, including early stops.
The last two columns count teachers for which every one of 128 new inputs
is correct modulo 243. This check can miss errors on unseen inputs.

| Dimension | Scalar labels | Lift median ms | Direct median ms | Median lift/direct | Lift pass | Direct pass |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3,584 | 1.94 | 0.42 | 4.35 | 31/32 | 31/32 |
| 512 | 14,336 | 5.98 | 1.15 | 5.28 | 32/32 | 32/32 |
| 2,048 | 57,344 | 21.05 | 3.68 | 5.65 | 32/32 | 32/32 |
| 8,192 | 229,376 | 103.36 | 18.02 | 5.85 | 32/32 | 32/32 |

Seeds 60000 through 60031, eight teacher units, width $w=14$, depth $K=5$,
NumPy 2.3.5. At dimension 128, seed 60002 gives rank loss after projecting
the teacher rows modulo 3. The digit lift stops at depth two and the direct
solver reports a failed pivot. The timings are a local CPU run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.valuation.direct
python -m pytest -q experiments/valuation/direct_test.py
```

## Symmetric elimination without a dense coefficient matrix

Write $M=3^K$, $S=QZ$ and $G=Z^T S$ modulo $M$. Find the smallest
valuation $s$ among entries of $G$ and put $t=3^s$. Choose a vector $b$
such that $b^T G b=ta$ with $a$ a unit. Use a coordinate vector when a
diagonal entry has valuation $s$. Otherwise take the sum of two coordinate
vectors corresponding to a minimal off-diagonal entry. Both diagonal
terms still contribute at higher precision.

Assuming $S$ is divisible by $t$, form

$$
u=Sb/t\pmod{M/t},\qquad
\lambda=t(a^{-1}\bmod M/t).
$$

Subtract $\lambda u u^T$ through its action on the probes. The new residual
annihilates $Zb$ because $u^T Z b=a\pmod{M/t}$. All earlier eliminated
directions remain in its kernel by symmetry. Only $S$ and $G$ are updated.
A scalar square root normalizes each readout to $t$ or $2t$ and absorbs
its other unit digits into the row. This keeps the result compatible with
the precision convention in `lift.step`.

A sufficient visibility condition is $Q=B^T A B$ with $BZ$ full row rank
modulo 3 and $B$ having at most the permitted number of rows. Then $BZ$
has a right inverse $T$ modulo $M$, so $A=T^T G T$. Hence $G$ and $A$ have
the same minimum valuation, which also divides every entry of $S$. Each
new row is in the span of the rows of $B$ to its needed precision. The
condition therefore continues to hold for residuals. Each eliminated
direction adds a linearly independent direction in the coordinates of $B$
modulo 3, since the next pivot has minimal valuation while every earlier
direction is in the kernel. With enough capacity the zero residual sketch
then implies a zero residual form. Without visibility even a zero sketch
can hide a nonzero form.

For $r\le w\le d$, forming the initial Gram matrix costs $O(dw^2)$.
The $r$ updates cost $O(r(dw+w^2))$ plus $O(Kw^2)$ for all valuation
scans together and $O(Kr)$ scalar normalization steps. Space is
$O(dw+w^2)$. These are fixed-width operation counts. As in the lift,
choose signed integer sizes with room for the intermediate sums and
products. Both solvers require structured observations here. These timings
do not apply to arbitrary batches of scalar labels.
