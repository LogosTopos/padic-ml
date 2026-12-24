# Small-network reference

Appendix F.4 of [Salazar et al.](https://arxiv.org/pdf/2609.25501#page=35)
uses two anchored linear units, two squares and one scalar output over Z₃.
This reproduction fixes a single batch of 32 and samples new seeds. The
target here is the entire quadratic form modulo 243, not just the observed
training labels. Neither SGD nor Adam from the paper is rerun here.

Run from this directory after installing the repository with pip.

```sh
python check_digits.py
python benchmark.py
JAX_ENABLE_X64=1 python check_jax.py
python noise.py
python expressivity.py
```

The first command checks the increment and vote rules against enumeration.
The second writes results.csv. On seeds 3000–3999, using all parameters at
the same precision recovers 436/1000 functions. Waiting for a nonzero
readout and then refining its input weights at the precision visible to the
output gives 992/1000. Direct fitting of 10 monomials gives 1000/1000.
The JAX replay checks the disk centers, depths and accept/reject decisions.
For the separate corruption test, four of 32 labels are changed by ±1.
With a known allowance of four mismatches per step on surviving rows,
the two schedules recover 82 and 196 functions out of 200 respectively.
Exact matching recovers none. These are synthetic tasks with known depth.

The reference enumerates up to 3^d choices **per unit**, with d=4 here.
Only use it to test small cases. The edge Muon example is a separate smoke
test and did not produce the above results.
