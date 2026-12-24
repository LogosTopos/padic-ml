import numpy as np
import pytest

from experiments.valuation.field import matmul, right_inverse


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_panel_inverse_matches_independent_rows(dtype):
    rng = np.random.default_rng(49)
    for m in [1, 15, 16, 17, 32, 47, 65]:
        a = rng.integers(-100, 101, size=(m, m+12), dtype=dtype)
        inverse = right_inverse(a)
        assert inverse.dtype == a.dtype
        np.testing.assert_array_equal(a @ inverse % 3, np.eye(m))


def test_dependent_row_across_block_boundary():
    rng = np.random.default_rng(9)
    a = rng.integers(3, size=(35, 80))
    a[34] = (a[1]+a[16]) % 3
    assert right_inverse(a) is None


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_blas_product_matches_integer_arithmetic(dtype):
    rng = np.random.default_rng(948)
    a = rng.integers(-242, 243, size=(9, 8192), dtype=dtype)
    b = rng.integers(-242, 243, size=(8192, 10), dtype=dtype)
    c = matmul(a, b)
    assert c.dtype == a.dtype
    np.testing.assert_array_equal(c, a @ b)
