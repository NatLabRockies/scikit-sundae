import pickle

import pytest
import numpy as np
import numpy.testing as npt

from sksundae.ida import IDA, IDAQuad, IDAResult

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


def test_IDAQuad():

    # defaults
    quad = IDAQuad(quadfn)
    assert quad.quadfn is quadfn
    assert quad.errcon is False
    assert quad.rtol == 1e-5 and quad.atol == 1e-6

    # validation
    with pytest.raises(TypeError):
        _ = IDAQuad('quadfn')

    with pytest.raises(TypeError):
        _ = IDAQuad(quadfn, errcon=1)

    for name in ('rtol', 'atol'):
        with pytest.raises(TypeError):
            _ = IDAQuad(quadfn, **{name: [1e-6]})  # scalar only

        with pytest.raises(ValueError):
            _ = IDAQuad(quadfn, **{name: -1.})  # must be positive

    # the solver checks the type and the 'quadfn' signature
    with pytest.raises(TypeError, match='IDAQuad'):
        _ = IDA(ode, quad=quadfn)

    with pytest.raises(ValueError, match='inconsistent'):
        _ = IDA(ode, quad=IDAQuad(lambda t, y, qdot: None))


def test_ida_quads_setup(tmp_path):
    y0 = np.array([1, 2])
    yp0 = np.array([0.1, 0.2])

    log = []

    def logged_quadfn(t, y, yp, qdot):
        log.append(t)
        qdot[0] = y[0]

    solver = IDA(dae, algebraic_idx=[1], quad=IDAQuad(logged_quadfn))

    # 'quadfn' is evaluated after setup, and after each re-initialization
    for _ in range(2):
        log.clear()
        _ = solver.solve([0, 1], y0, yp0, q0=[0.])
        assert len(log) > 0

    # q0 is required with quad, and not allowed without it
    with pytest.raises(ValueError, match='required'):
        _ = solver.init_step(0, y0, yp0)

    with pytest.raises(ValueError, match="requires the 'quad'"):
        _ = IDA(dae, algebraic_idx=[1]).init_step(0, y0, yp0, q0=[0.])

    for q0 in ([], [[0.]]):
        with pytest.raises(ValueError, match='non-empty 1D'):
            _ = solver.init_step(0, y0, yp0, q0=q0)

    # exceptions propagate, and inputs other than qdot are read-only
    def bad_quadfn(t, y, yp, qdot):
        y[0] = 0.0

    solver = IDA(dae, algebraic_idx=[1], quad=IDAQuad(bad_quadfn))
    with pytest.raises(ValueError, match='read-only'):
        _ = solver.solve([0, 1], y0, yp0, q0=[0.])

    # pickling keeps the quad settings
    solver = IDA(ode, quad=IDAQuad(quadfn, errcon=True))

    with open(tmp_path / 'solver.pkl', 'wb') as f:
        pickle.dump(solver, f)

    with open(tmp_path / 'solver.pkl', 'rb') as f:
        loaded = pickle.load(f)

    soln = solver.solve([0, 1], [1., 2.], [-1., -2.], q0=[0., 0.])
    loaded_soln = loaded.solve([0, 1], [1., 2.], [-1., -2.], q0=[0., 0.])
    npt.assert_allclose(loaded_soln.q, soln.q)


def test_ida_quads_resize():

    def quadfn(t, y, yp, qdot):
        qdot[:] = y[0]  # one or more copies of the same integral

    solver = IDA(ode, rtol=1e-9, atol=1e-12, quad=IDAQuad(quadfn))

    # the number of quadratures follows 'q0', like the states follow 'y0'
    for nq in (1, 3, 2):
        soln = solver.solve([0, 1], [1.], [-1.], q0=np.zeros(nq))
        assert soln.q.shape == (soln.t.size, nq)
        npt.assert_allclose(soln.q[-1], 1. - np.exp(-1.), atol=1e-6)


@pytest.mark.parametrize('tspan', [np.linspace(0, 10, 11), np.array([0, 10])])
def test_ida_quads_solve(tspan):
    y0 = np.array([1., 2.])
    yp0 = -y0
    q0 = np.zeros(2)

    solver = IDA(ode, rtol=1e-9, atol=1e-12, quad=IDAQuad(quadfn))

    soln = solver.solve(tspan, y0, yp0, q0=q0)
    assert soln.q.shape == (soln.t.size, 2)
    npt.assert_allclose(soln.q, quad_soln(soln.t), atol=1e-6)

    # offset from nonzero initial values
    soln = solver.solve(tspan, y0, yp0, q0=[1., 2.])
    npt.assert_allclose(soln.q, quad_soln(soln.t, [1., 2.]), atol=1e-6)

    # quadrature storage grows with the onestep storage
    solver = IDA(ode, rtol=1e-9, atol=1e-12, quad=IDAQuad(quadfn),
                 max_step=0.005, max_num_steps=5000)

    soln = solver.solve(tspan[[0, -1]], y0, yp0, q0=q0)
    assert soln.t.size > 1000
    npt.assert_allclose(soln.q, quad_soln(soln.t), atol=1e-6)


def test_ida_quads_errcon():
    y0 = np.array([1, 2])
    yp0 = np.array([0.1, 0.2])

    def quadfn(t, y, yp, qdot):
        qdot[0] = y[0]

    def exact(t):
        return t + 0.05*t**2  # y[0] = 1 + 0.1*t from 'dae'

    # The 'dae' states are linear in time, so steps get large and quadratures
    # are inaccurate unless they are included in the error control.
    quad = IDAQuad(quadfn)
    solver = IDA(dae, rtol=1e-9, atol=1e-12, algebraic_idx=[1], quad=quad)

    soln = solver.solve([0, 10], y0, yp0, q0=[0.])
    assert not np.allclose(soln.q[:, 0], exact(soln.t), rtol=1e-2)

    quad = IDAQuad(quadfn, errcon=True, rtol=1e-7, atol=1e-10)
    solver = IDA(dae, rtol=1e-9, atol=1e-12, algebraic_idx=[1], quad=quad)

    soln = solver.solve([0, 10], y0, yp0, q0=[0.])
    npt.assert_allclose(soln.q[:, 0], exact(soln.t), rtol=1e-4)


def test_ida_quads_step():
    y0 = np.array([1., 2.])
    yp0 = -y0

    solver = IDA(ode, rtol=1e-9, atol=1e-12, quad=IDAQuad(quadfn))

    soln = solver.init_step(0, y0, yp0, q0=[1., 2.])
    npt.assert_allclose(soln.q, [1., 2.])

    for method in ('normal', 'onestep'):
        soln = solver.step(10, method=method)
        assert soln.q.shape == (2,)
        npt.assert_allclose(soln.q, quad_soln(soln.t, [1., 2.]), atol=1e-6)

    # restarting from a mid-solve state matches a single solve
    full = solver.solve(np.linspace(0, 10, 11), y0, yp0, q0=np.zeros(2))

    _ = solver.init_step(full.t[5], full.y[5], full.yp[5], q0=full.q[5])
    soln = solver.step(10)
    npt.assert_allclose(soln.q, full.q[-1], atol=1e-6)


def test_ida_quads_events():
    y0 = np.array([1., 2.])
    yp0 = -y0
    q0 = np.zeros(2)

    def eventsfn(t, y, yp, events):
        events[0] = y[0] - 0.5  # at t = ln(2)

    solver = IDA(ode, rtol=1e-9, atol=1e-12, quad=IDAQuad(quadfn),
                 eventsfn=eventsfn, num_events=1)

    soln = solver.solve(np.linspace(0, 10, 11), y0, yp0, q0=q0)
    npt.assert_allclose(soln.events.q, quad_soln([np.log(2)]), atol=1e-6)
    npt.assert_allclose(soln.events.q[0], soln.q[-1])  # terminal event

    _ = solver.init_step(0, y0, yp0, q0=q0)
    soln = solver.step(10)
    npt.assert_allclose(soln.events.q, [soln.q])

    # without quad, q is None at the top level and in events
    solver = IDA(ode, eventsfn=eventsfn, num_events=1)

    for soln in (solver.init_step(0, y0, yp0), solver.solve([0, 10], y0, yp0)):
        assert soln.q is None
        assert soln.events.q is None


def test_ida_quads_failure(tmp_path):
    y0 = np.array([1., 2.])
    yp0 = -y0
    q0 = np.zeros(2)

    # cannot satisfy constraints, q stays aligned with the other outputs
    solver = IDA(ode, rtol=1e-9, atol=1e-12, quad=IDAQuad(quadfn),
                 constraints_idx=[0, 1], constraints_type=[-2, -2])

    soln = solver.solve([0, 10], y0, yp0, q0=q0)
    assert not soln.success
    assert soln.q.shape == (soln.t.size, 2)

    # save and reload
    solver = IDA(ode, quad=IDAQuad(quadfn))
    soln = solver.solve([0, 10], y0, yp0, q0=q0)

    np.savez(tmp_path / 'soln.npz', **soln.to_dict())
    with np.load(tmp_path / 'soln.npz') as data:
        loaded = IDAResult.from_dict(data)

    npt.assert_allclose(loaded.q, soln.q)
