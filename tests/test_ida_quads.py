import pytest
import numpy as np

from sksundae.ida import IDA

# fmt: off


def dae(t, y, yp, res):
    res[0] = yp[0] - 0.1
    res[1] = 2*y[0] - y[1]


def test_ida_quadfn_setup():
    y0 = np.array([1, 2])
    yp0 = np.array([0.1, 0.2])

    log = []

    def quadfn(t, y, yp, qdot):
        log.append(t)
        qdot[0] = y[0]

    solver = IDA(dae, algebraic_idx=[1], quadfn=quadfn, num_quads=1)

    # quadfn is evaluated after setup, and after each re-initialization
    for q0 in (None, [1.0]):
        log.clear()
        _ = solver.solve([0, 1], y0, yp0, q0=q0)
        assert len(log) > 0

    # q0 must match 'num_quads'
    with pytest.raises(ValueError, match='num_quads'):
        _ = solver.init_step(0, y0, yp0, q0=[1.0, 2.0])

    # q0 is ignored without quadfn
    with pytest.warns(UserWarning, match="'q0' will be ignored"):
        _ = IDA(dae, algebraic_idx=[1]).init_step(0, y0, yp0, q0=[1.0])

    # exceptions propagate, and inputs other than qdot are read-only
    def bad_quadfn(t, y, yp, qdot):
        y[0] = 0.0

    solver = IDA(dae, algebraic_idx=[1], quadfn=bad_quadfn, num_quads=1)
    with pytest.raises(ValueError, match='read-only'):
        _ = solver.solve([0, 1], y0, yp0)
