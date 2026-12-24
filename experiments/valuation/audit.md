# When does delaying a digit help?

For two anchored squares over $\mathbb Z_3$, the benefit concentrates on
functions that lose rank on reduction modulo 3. The tie rule also matters.
On the fresh set, valuation scheduling gained 21.63 percentage points with
uniform sampling of distinct children and 55.27 points with an explicit
preference for leaving unused units off.

## Paired experiment

Run from the repository root. NumPy suffices. Each command uses 1,000
independent teachers and a fixed 32-example batch per teacher.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/valuation/audit.py
python experiments/valuation/audit.py --start 52000
```

For a row-by-row check, generate the reference CSV by running
`python benchmark.py` from `experiments/valuation/oracle`. Add
`--reference experiments/valuation/oracle/results.csv` to the first audit
command from the root. Each of the 2,000 reference outcomes matched.

The audit recomputes the integer forward pass for every possible child of
each unit. A 32-trit signature identifies each vector of batch residues
without collisions. The 81 by 81 pair comparison deliberately uses exhaustive
search to check the small model. This audit does not measure runtime scaling.

The uniform schedule fixes one digit of every parameter at every step.
The adaptive schedule leaves the input coefficients of an off unit
undetermined. With readout $v$ at precision $t=3^k$, its input coefficients
have precision $t/\gcd(t,v)$. Both schedules get the same teacher, data and
random priority for each pair of digit labels at every depth. No restarts
are pooled. Success requires recovering every coefficient modulo 243.

| Tie policy | Original uniform | Original adaptive | Fresh uniform | Fresh adaptive |
| --- | ---: | ---: | ---: | ---: |
| Lexicographic | 436/1000 | 992/1000 | 439/1000 | 994/1000 |
| Random raw labels | 1304/3000 | 2889/3000 | 1322/3000 | 2869/3000 |
| Random distinct children | 1304/3000 | 1957/3000 | 1322/3000 | 1971/3000 |
| Prefer off, then random distinct children | 1305/3000 | 2976/3000 | 1324/3000 | 2982/3000 |

Original seeds are 3000–3999, fresh seeds 52000–52999. Random rows use
three independent tie streams per teacher. The script reports paired
standard errors across teachers after averaging the three differences
within each teacher. The fresh standard errors of the gains were 1.51,
1.12 and 1.57 percentage points respectively.

Why do the two random rules differ? When the readout remains zero, all 27
possible triples of fresh input digits describe the same adaptive child.
Raw priorities count all 27. Distinct priorities count one. For a zero
quadratic form modulo 3, two inactive units have $27^2$ raw labels, while
54 pairs of active units cancel. After collapsing duplicate labels, the
chance of selecting the two inactive units drops from $729/783$ to $1/55$.
The last policy minimizes the number of nonzero readouts before breaking
ties. It makes the preference explicit for both schedules.

## Effect by rank of the target quadratic form modulo 3

| Rank | Original uniform | Original adaptive | Fresh uniform | Fresh adaptive |
| --- | ---: | ---: | ---: | ---: |
| 2 | 429/429 | 429/429 | 430/430 | 430/430 |
| 1 | 7/463 | 463/463 | 9/457 | 457/457 |
| 0 | 0/108 | 100/108 | 0/113 | 107/113 |

This table uses the lexicographic policy. A rank-two target forces two
independent active units immediately. The schedules then coincide. A
rank-one target can be represented with a dormant unit whose direction is
undetermined. Delaying the choice leaves it available at the first depth
where a second independent direction becomes visible. A rank-zero target
also admits cancellations, which expose a limit of the fixed anchor.

## Why the remaining 14 failures are irreversible

Consider a teacher

$$
F=3^s\big(a h^2+b(h+3g)^2\big),
\qquad a+b=3c,\qquad s\leq 3,
$$

where $a,b,c$ are units, $h$ has coefficient 1 on $x_0$ and $g$ has
coefficient 0 there with $g\not\equiv 0\pmod 3$. Both lexicographic
selection and the explicit preference for dormant units choose zero
readouts through depth $s+1$. Each readout is then constrained to be
divisible by $3^{s+1}$.

The next visible digit of the teacher is

$$
F/3^{s+1}\equiv c h^2 + 2b h g \pmod 3.
$$

In the independent forms $(h,g)$ its matrix has determinant $-b^2=2$ in
$\mathbb F_3$. Any proposed representation by two anchored squares at
this depth has two nonzero readouts $u,v$ since the target has rank two.
Their forms must span the same plane, and comparing the coefficient of
$x_0^2$ gives $u+v=c\ne 0$. Hence $u=v$ and $uv=1$. A basis change
multiplies a determinant by a nonzero square, always 1 in $\mathbb F_3$.
The determinants cannot agree. Once both zero prefixes are committed,
no subsequent lift can recover this function.

All eight original failures and all six fresh failures under the stated
deterministic policy met these conditions. Under this teacher distribution,
the event probability is

$$
\sum_{s=0}^3 3^{-2s}
\left(\frac23\right)^2\frac12\frac23\frac1{27}\frac{26}{27}
\approx 0.5943\%.
$$

The factors encode the common prefix, two units, opposite residues, a
nonzero next digit of the sum, coincident hidden forms modulo 3, and a
difference modulo 9. Thus a policy that always commits both zero prefixes
on a zero target prefix and never revisits them has a recovery ceiling
of about 99.406% here. Alternative anchors, an explicit cancellation
branch, or backtracking change the assumptions. The proof concerns
the two-unit model and exact function recovery only.
