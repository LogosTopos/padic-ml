"""Check joint center changes against the upstream JAX tree arithmetic."""
import numpy as np
import pytest

from experiments.valuation.cubic import Cubic
from experiments.valuation.disk import levels, train


@pytest.mark.parametrize('seed', range(12))
def test_cubic_disk_update_recovers_heldout_targets(seed):
    rng = np.random.default_rng(94000+seed)
    teacher = Cubic(np.array([1, 6, 81, 0]), rng.integers(243, size=(4, 5)), 5)
    x, g = rng.integers(243, size=(170, 6)), rng.integers(243, size=(170, 4))
    y = teacher.predict(x, g, 243)
    net, disks, trace = train(x[:42], g[:42], y[:42])
    assert len(trace) == 5
    assert all(a > b for a, b in trace)
    np.testing.assert_array_equal(-np.array(disks.log_radius), levels(net))
    np.testing.assert_array_equal(np.array(disks.unit) * 3**np.array(disks.valuation),
                                  np.column_stack((net.readout, net.rows)))
    np.testing.assert_array_equal(net.predict(x[42:], g[42:], 243), y[42:])
