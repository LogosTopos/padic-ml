# Joint refinement of dense squares

The fitted function is $x^T Q x=\sum_i a_i(u_i^Tx)^2$ over the integers
modulo $3^K$. Each active row has a scale $a_i=3^{s_i}b_i$ with
$b_i\in\{1,2\}$. At output depth $k$ it has only $k-s_i$ digits. The first
coordinate of $u_i$ is free. Relaxing the original fixed anchor is essential
for the cancellation example in [the scheduling audit](audit.md).
The number of hidden units is bounded by a supplied capacity.

## A simultaneous digit update

Use the current rows $U$ and write $R=(Q-U^T\operatorname{diag}(a)U)/3^k$
modulo 3. For the existing units change $u_i$ by $3^{k-s_i}d_i$. Since
$k>s_i$, the quadratic term in the change does not contribute to this digit.
Writing $L_i=b_i d_i$, the tangent contribution is $U^TL+L^TU$.

Choose $C$ so that $UC=I$ modulo 3. Set

$$
L=C^TR-\tfrac12(C^TRC)U,\qquad
N=R-U^TL-L^TU=(I-CU)^TR(I-CU).
$$

This is one choice among the different factorizations of the same function.
We add one unit for each rank-one term of the symmetric form $N$.
A pivot $z$ with $a=z^TNz\ne0$ yields a term
$(Nz)(Nz)^T/a$ and reduces the rank by one. When the diagonal vanishes,
a sum of two basis vectors gives a pivot. This step resolves all units at
once and uses only data through the current digit.

## Two observation protocols

**Ordinary samples.** With $M=d(d+1)/2$, the design of the $M$ monomials
must have full column rank modulo 3. A cached left inverse recovers the
current residual digit. Each round checks all training labels through that
digit. Dense preprocessing costs $O(B M^2)$ time and $O(B M)$ space for
$B\ge M$. This is a small-dimensional reference. Direct coefficient fitting
also solves this task. No speed advantage over that baseline is claimed.

**Paired evaluations.** Draw $Z$ of shape $d\times w$ uniformly modulo 3.
The only observations are $2dw$ scalar responses. For every pair of indices,

$$
(QZ)_{ij}=\big(f(e_i+z_j)-f(e_i-z_j)\big)/4.
$$

Here 4 is a unit modulo $3^K$. The benchmark evaluates the two sets of
labels in batches, and the solver gets only the probes and their polarized
observations. It cannot assume these queries are available for a passive
dataset. The training calculation stores $RZ$ and chooses $C=ZT$ with
$T$ a right inverse of $UZ$ modulo 3. Then $C^TR=T^T(RZ)^T$.
New pivots can be taken from $Z^T N Z$. Thus for rank at most $r\le w\le d$
there is no $d\times d$ array in this path. Per digit the work is
$O(dw^2)$ and the storage is $O(dw+w^2)$, in bounded integer arithmetic.
This excludes data acquisition and evaluation. Increasing rank increases
the required width and the cost. Arrays use signed integer arithmetic.
The tested bounds are $K=5$, $d\le8192$, $w\le38$ and 64-bit input
representatives reduced modulo 243. Reduce inputs before wider runs and
check accumulation bounds before increasing precision.

### When the projection identifies the function

A sufficient condition is a factorization $Q=B^T H B$ with $B$ having $r$
independent rows modulo 3 and $BZ$ also having rank $r$ modulo 3. Assume
capacity at least $r$. The following induction explains why late directions
are covered. At depth $k$, write each active row as
$u_i=m_i B+3^{k-s_i}e_i$. This starts vacuously. Modulo 3 the residual
has the form
$B^T H' B-U^T E-E^T U$ with $E_i=b_i e_i$. Indeed the quadratic
error terms vanish, and divisibility of the middle coefficient matrix
follows by applying a right inverse of $B$ on both sides.
The correction $L$ is $-E$ plus rows in the span of $B$. Hence the refined
rows have the required form one digit deeper. The normal term has both
spaces inside the span of $B$ modulo 3. The probes preserve its rank,
and its new directions are independent of the old ones because $NC=0$
and $UC=I$. This completes the induction, including rank-deficient digits.

For fixed such $B$ and independent random probes, the probability that
$BZ$ has full row rank is $\prod_{i=0}^{r-1}(1-3^{i-w})$. A probe can
miss an entire component. Matching the training sketch alone does not
certify recovery. For example, a single probe $e_1$ cannot distinguish
$\mathrm{diag}(1,3)$ from $\mathrm{diag}(1,0)$. Always score fresh inputs.
A stopped fit returns its last successful depth.

## CPU measurements

Run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.valuation.lift_bench --max-dim 8192
python -m pytest -q experiments/valuation/lift_test.py
```

On the two passive sets (seeds 3000–3999 and 52000–52999), the new
parameterization recovered the entire form modulo 243 on 1000/1000
and 1000/1000. The full coefficient baseline already achieved 1000/1000
on the original set. The measured improvement concerns factor recovery
at the function level, not uniqueness of hidden parameters.

Paired inputs, five digits, seeds 60000–60031. A trial passes when all 128
fresh random inputs agree modulo 243. Times include polarization and
training, excluding label generation and testing. NumPy 2.3.5, single
thread, shared AMD EPYC CPU. These are observations, not throughput targets.

| d | units | probes | labels | passes / 32 | median ms | p90 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 8 | 14 | 896 | 32 | 1.34 | 2.00 |
| 128 | 8 | 14 | 3584 | 31 | 2.10 | 3.54 |
| 512 | 8 | 14 | 14336 | 32 | 5.85 | 7.60 |
| 2048 | 8 | 14 | 57344 | 32 | 21.50 | 23.61 |
| 8192 | 8 | 14 | 229376 | 32 | 99.74 | 112.60 |
| 512 | 8 | 8 | 8192 | 22 | 3.17 | 3.60 |
| 512 | 8 | 10 | 10240 | 30 | 4.24 | 5.11 |
| 512 | 16 | 22 | 22528 | 32 | 18.03 | 22.35 |
| 512 | 32 | 38 | 38912 | 32 | 61.10 | 70.56 |
