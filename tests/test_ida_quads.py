import pytest
import numpy as np
import numpy.testing as npt

from sksundae.ida import IDA, IDAResult

# fmt: off


def dae(t, y, yp, res):
    res[0] = yp[0] - 0.1
    res[1] = 2*y[0] - y[1]


def ode(t, y, yp, res):
    res[:] = yp + y  # y = y0*exp(-t)


def quadfn(t, y, yp, qdot):
    qdot[0] = y[0]
    qdot[1] = 1.


def quad_soln(t, q0=(0., 0.)):
    # Integrating 'quadfn' with y[0] = exp(-t), from 'ode' with y0 = [1, 2],
    # gives q = q0 + [1 - exp(-t), t].
    t = np.asarray(t)
    q = np.stack([1. - np.exp(-t), t], axis=-1)
    return q + np.asarray(q0)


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


@pytest.mark.parametrize('tspan', [np.linspace(0, 10, 11), np.array([0, 10])])
def test_ida_quads_solve(tspan):
    y0 = np.array([1., 2.])
    yp0 = -y0

    solver = IDA(ode, rtol=1e-9, atol=1e-12, quadfn=quadfn, num_quads=2)

    soln = solver.solve(tspan, y0, yp0)
    assert soln.q.shape == (soln.t.size, 2)
    npt.assert_allclose(soln.q, quad_soln(soln.t), atol=1e-6)

    # offset from nonzero initial values
    soln = solver.solve(tspan, y0, yp0, q0=[1., 2.])
    npt.assert_allclose(soln.q, quad_soln(soln.t, [1., 2.]), atol=1e-6)

    # quadrature storage grows with the onestep storage
    solver = IDA(ode, rtol=1e-9, atol=1e-12, quadfn=quadfn, num_quads=2,
                 max_step=0.005, max_num_steps=5000)

    soln = solver.solve(tspan[[0, -1]], y0, yp0)
    assert soln.t.size > 1000
    npt.assert_allclose(soln.q, quad_soln(soln.t), atol=1e-6)


def test_ida_quads_step():
    y0 = np.array([1., 2.])
    yp0 = -y0

    solver = IDA(ode, rtol=1e-9, atol=1e-12, quadfn=quadfn, num_quads=2)

    soln = solver.init_step(0, y0, yp0, q0=[1., 2.])
    npt.assert_allclose(soln.q, [1., 2.])

    for method in ('normal', 'onestep'):
        soln = solver.step(10, method=method)
        assert soln.q.shape == (2,)
        npt.assert_allclose(soln.q, quad_soln(soln.t, [1., 2.]), atol=1e-6)

    # restarting from a mid-solve state matches a single solve
    full = solver.solve(np.linspace(0, 10, 11), y0, yp0)

    _ = solver.init_step(full.t[5], full.y[5], full.yp[5], q0=full.q[5])
    soln = solver.step(10)
    npt.assert_allclose(soln.q, full.q[-1], atol=1e-6)


def test_ida_quads_events():
    y0 = np.array([1., 2.])
    yp0 = -y0

    def eventsfn(t, y, yp, events):
        events[0] = y[0] - 0.5  # at t = ln(2)

    solver = IDA(ode, rtol=1e-9, atol=1e-12, quadfn=quadfn, num_quads=2,
                 eventsfn=eventsfn, num_events=1)

    soln = solver.solve(np.linspace(0, 10, 11), y0, yp0)
    npt.assert_allclose(soln.events.q, quad_soln([np.log(2)]), atol=1e-6)
    npt.assert_allclose(soln.events.q[0], soln.q[-1])  # terminal event

    _ = solver.init_step(0, y0, yp0)
    soln = solver.step(10)
    npt.assert_allclose(soln.events.q, [soln.q])

    # without quadfn, q is None at the top level and in events
    solver = IDA(ode, eventsfn=eventsfn, num_events=1)

    for soln in (solver.init_step(0, y0, yp0), solver.solve([0, 10], y0, yp0)):
        assert soln.q is None
        assert soln.events.q is None


def test_ida_quads_failure(tmp_path):
    y0 = np.array([1., 2.])
    yp0 = -y0

    # cannot satisfy constraints, q stays aligned with the other outputs
    solver = IDA(ode, rtol=1e-9, atol=1e-12, quadfn=quadfn, num_quads=2,
                 constraints_idx=[0, 1], constraints_type=[-2, -2])

    soln = solver.solve([0, 10], y0, yp0)
    assert not soln.success
    assert soln.q.shape == (soln.t.size, 2)

    # save and reload
    solver = IDA(ode, quadfn=quadfn, num_quads=2)
    soln = solver.solve([0, 10], y0, yp0)

    np.savez(tmp_path / 'soln.npz', **soln.to_dict())
    with np.load(tmp_path / 'soln.npz') as data:
        loaded = IDAResult.from_dict(data)

    npt.assert_allclose(loaded.q, soln.q)
