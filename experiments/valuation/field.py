"""Small-prime CPU kernels. Storage and outputs follow the signed operand dtype."""
import numpy as np


def right_inverse(a, block=16):
    """Right inverse mod 3; return None when the rows are dependent.

    Reduce a panel of rows locally. Once the panel pivots form an identity,
    all other rows can be cleared by one dense matrix multiply. The internal
    double workspace is exact: each dot adds at most block products in 0..4.
    """
    m, n = a.shape
    if m > n:
        return None
    aug = np.column_stack((a % 3, np.eye(m, dtype=a.dtype))).astype(np.float64)
    pivots = []
    for start in range(0, m, block):
        panel = aug[start:start+block]
        for i, row in enumerate(panel):
            nonzero = np.flatnonzero(row[:n])
            if not len(nonzero):
                return None
            j = nonzero[0]
            if row[j] == 2:
                row[:] = (row * 2) % 3
            col = panel[:, j].copy()
            col[i] = 0
            panel -= col[:, None] * row
            # The difference lies in [-4,2]. Keep remainders nonnegative.
            panel += 3 * (panel < 0)
            panel += 3 * (panel < 0)
            pivots.append(j)
        use = pivots[start:]
        for other in (aug[:start], aug[start+len(panel):]):
            if len(other):
                other -= other[:, use] @ panel
                other -= 3 * np.floor(other / 3)
    out = np.zeros((n, m), dtype=a.dtype)
    if m:
        out[pivots] = aug[:, n:].astype(a.dtype)
    return out


def matmul(a, b):
    """Exact small-integer product via BLAS for the benchmark bounds.

    Inputs are reduced representatives. Require k*max|a|*max|b| < 2**53
    and a result fitting the operand dtype, where k is the inner dimension.
    This covers signed int64, K<=5 and k<=8192 in these experiments.
    """
    return np.matmul(a, b, dtype=np.float64).astype(np.result_type(a, b))
