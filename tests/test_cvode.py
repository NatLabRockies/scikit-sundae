import pickle

import pytest
import numpy as np
import numpy.testing as npt

from sksundae.cvode import CVODE, CVODEResult

# fmt: off


def ode(t, y, yp):
    yp[0] = 0.1
    yp[1] = y[1]


def ode_soln(t, y0):
    if hasattr(t, 'size'):
        y = np.zeros([t.size, 2])
        y[:, 0] = 0.1*t + y0[0]
        y[:, 1] = y0[1]*np.exp(t)
    else:
        y = np.zeros([2])
        y[0] = 0.1*t + y0[0]
        y[1] = y0[1]*np.exp(t)
    return y


def test_cvode_solve():
    y0 = np.array([1, 2])

    solver = CVODE(ode, rtol=1e-9, atol=1e-12)

    tspan = np.linspace(0, 10, 11)  # normal solve - user picks times
    soln = solver.solve(tspan, y0)
    assert len(tspan) > 2 and len(tspan) == len(soln.t)
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))

    tspan = np.array([0, 10])  # onestep solve - integrator picks times
    soln = solver.solve(tspan, y0)
    assert len(tspan) == 2 and len(soln.t) > 2
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))


def test_cvode_step():
    y0 = np.array([1, 2])

    solver = CVODE(ode, rtol=1e-9, atol=1e-12)

    with pytest.raises(ValueError):  # have to call init_step first
        _ = solver.step(10)

    soln_0 = solver.init_step(0, y0)
    npt.assert_allclose(soln_0.y, ode_soln(soln_0.t, y0))

    soln_10 = solver.step(10)
    npt.assert_allclose(soln_10.y, ode_soln(soln_10.t, y0))

    soln_1000 = solver.step(1000, method='onestep', tstop=1000)
    assert soln_1000.t > 10 and soln_1000.t < 1000
    npt.assert_allclose(soln_1000.y, ode_soln(soln_1000.t, y0))


def test_cvode_userdata():
    y0 = np.array([1, 2])

    def ode_w_data(t, y, yp, userdata):
        yp[0] = userdata['rate']
        yp[1] = y[1]

    with pytest.raises(ValueError):  # userdata keyword arg cannot be None
        _ = CVODE(ode_w_data, rtol=1e-9, atol=1e-12)

    solver = CVODE(ode_w_data, rtol=1e-9, atol=1e-12, userdata={'rate': 0.1})

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))


def test_cvode_init_step():

    def rhsfn(t, y, yp):  # works for any size
        yp[:] = -y

    solver = CVODE(rhsfn, rtol=1e-9, atol=1e-12)

    soln = solver.init_step(0, [1, 2])
    npt.assert_allclose(soln.y, [1, 2])

    # re-initializing with a new problem size rebuilds the solver
    soln = solver.init_step(0, [1, 2, 3])
    npt.assert_allclose(soln.y, [1, 2, 3])

    soln = solver.step(1)
    npt.assert_allclose(soln.y, np.array([1, 2, 3])*np.exp(-1))


def test_cvode_invalid_inputs():
    y0 = np.array([1, 2])

    solver = CVODE(ode)
    _ = solver.init_step(0, y0)

    with pytest.raises(ValueError):  # invalid method
        _ = solver.step(10, method='invalid')

    with pytest.raises(TypeError):  # invalid tstop
        _ = solver.step(10, tstop='10')

    with pytest.raises(ValueError, match='strictly'):  # tspan not monotonic
        _ = solver.solve([0, 10, 5], y0)

    with pytest.raises(ValueError, match='length'):  # tspan too short
        _ = solver.solve([0], y0)


def test_cvode_method():
    y0 = np.array([1, 2])

    solver = CVODE(ode, method='Adams', rtol=1e-9, atol=1e-12, max_order=12)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))


def test_cvode_atol():
    y0 = np.array([1, 2])

    with pytest.raises(ValueError):  # atol dimension doesn't match y
        solver = CVODE(ode, rtol=1e-9, atol=[1e-12, 1e-12, 1e-12])
        _ = solver.init_step(0, y0)

    solver = CVODE(ode, rtol=1e-9, atol=[1e-12, 1e-12])
    soln_0 = solver.init_step(0, y0)
    npt.assert_allclose(soln_0.y, ode_soln(soln_0.t, y0))


def test_cvode_linsolver():
    y0 = np.array([1, 2])

    with pytest.raises(ValueError):  # forgot bandwidth(s)
        _ = CVODE(ode, rtol=1e-9, atol=1e-12, linsolver='band')

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, linsolver='band', lband=0,
                   uband=0)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))


@pytest.mark.parametrize('linsolver', ['dense', 'band'])
def test_cvode_sparsity(linsolver):  # using cvLSSparseDQJac for dense/band
    y0 = np.array([1, 2])

    sparsity = np.array([[0, 0], [0, 1]])

    options = {}
    if linsolver == 'band':
        options.update({'lband': 0, 'uband': 0})

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, linsolver=linsolver,
                   sparsity=sparsity, **options)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))


@pytest.mark.parametrize('sparsity', [None, np.array([[0, 0], [0, 1]])])
def test_cvode_constraints(sparsity):
    y0 = np.array([1, 2])

    # cannot satisfy constraints
    solver = CVODE(ode, rtol=1e-9, atol=1e-12, constraints_idx=[0, 1],
                   constraints_type=[-2, -2], sparsity=sparsity)

    _ = solver.init_step(0, y0)
    soln = solver.step(10)
    assert not soln.success

    soln = solver.solve(np.linspace(0, 10, 11), y0)  # normal solve
    assert not soln.success

    soln = solver.solve([0, 10], y0)  # onestep solve
    assert not soln.success

    # can satisfy constraints
    solver = CVODE(ode, rtol=1e-9, atol=1e-12, constraints_idx=[0, 1],
                   constraints_type=[2, 2], sparsity=sparsity)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))


def test_cvode_eventsfn():
    y0 = np.array([1, 2])

    def eventsfn(t, y, events):
        events[0] = y[0] - 1.55

    with pytest.raises(ValueError):  # forgot num_events
        _ = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn)

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn, num_events=1)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    assert soln.t[-1] < tspan[-1]  # event was terminal
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))

    npt.assert_allclose(soln.events.i[0], [1])  # event detected correctly
    npt.assert_allclose(soln.events.y[0][0], 1.55)

    npt.assert_allclose(soln.events.t[0], soln.t[-1])  # event was concatenated
    npt.assert_allclose(soln.events.y[0], soln.y[-1])

    eventsfn.terminal = [False]

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn, num_events=1)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.t[-1], tspan[-1])  # event wasn't terminal
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))

    npt.assert_allclose(soln.events.i[0], [1])  # event detected correctly
    npt.assert_allclose(soln.events.y[0][0], 1.55)

    assert not np.isclose(soln.events.t[0], soln.t[-1])  # didn't concatenate
    assert not np.allclose(soln.events.y[0], soln.y[-1])

    eventsfn.direction = [-1]

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn, num_events=1)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.t[-1], tspan[-1])  # event didn't trigger
    npt.assert_allclose(soln.y, ode_soln(soln.t, y0))

    # events group is still present, but empty with consistent shapes
    assert soln.events.t.shape == (0,)  # event didn't trigger
    assert soln.events.i.shape == (0, 1)
    assert soln.events.y.shape == (0, 2)


@pytest.mark.parametrize('tspan', [np.linspace(0, 10, 11), np.array([0, 10])])
def test_cvode_eventsfn_counts(tspan):
    y0 = np.array([1, 2])

    def eventsfn(t, y, events):
        events[0] = np.cos(t)  # zero at pi/2, 3pi/2, 5pi/2, ...

    eventsfn.terminal = [2]  # stop at the second event

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn,
                   num_events=1)

    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.events.t, [np.pi/2, 3*np.pi/2])
    npt.assert_allclose(soln.events.i, [[-1], [1]])  # decrease, increase
    npt.assert_allclose(soln.t[-1], 3*np.pi/2)  # first event wasn't terminal


def test_cvode_eventsfn_step():
    y0 = np.array([1, 2])

    def eventsfn(t, y, events):
        events[0] = y[0] - 1.55

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn,
                   num_events=1)

    _ = solver.init_step(0, y0)
    soln = solver.step(10)
    assert soln.status == 2  # stopped at an event
    npt.assert_allclose(soln.t, 5.5)
    npt.assert_allclose(soln.events.t, [soln.t])
    npt.assert_allclose(soln.events.y, [soln.y])


def test_cvode_eventsfn_reset():
    y0 = np.array([1, 2])

    def eventsfn(t, y, events):
        events[0] = y[0] - 1.55

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn,
                   num_events=1)

    # events from a previous solve don't carry over to the next one
    tspan = np.linspace(0, 10, 11)
    for _ in range(2):
        soln = solver.solve(tspan, y0)
        npt.assert_allclose(soln.events.t, [5.5])
        npt.assert_allclose(soln.t[-1], 5.5)

    # or from steps taken before a call to init_step
    _ = solver.init_step(0, y0)
    _ = solver.step(10)

    soln = solver.init_step(0, y0)
    soln = solver.step(1)
    assert soln.events.t.size == 0

    # the user's eventsfn isn't modified
    assert not hasattr(eventsfn, 'terminal')
    assert not hasattr(eventsfn, 'direction')


@pytest.mark.parametrize('linsolver', ['dense', 'band'])
def test_cvode_jacfn(linsolver):
    y0 = np.array([1, 2])
    tspan = np.linspace(0, 10, 11)

    log = []

    def jacfn(t, y, fy, JJ):
        log.append('jacfn called.')
        JJ[1, 1] = 1

    options = {}
    if linsolver == 'band':
        options.update({'lband': 0, 'uband': 0})

    # warn about preference between sparsity and jacfn
    with pytest.warns(UserWarning):
        solver = CVODE(ode, jacfn=jacfn, sparsity=np.ones((2, 2)),
                       linsolver=linsolver, **options)

    assert log == []  # empty log to start
    soln = solver.solve(tspan, y0)
    assert 'jacfn called.' in log  # jacfn was called, not ignored

    npt.assert_allclose(soln.y, ode_soln(soln.t, y0), rtol=1e-3)

    # without sparsity, still calls jacfn
    solver = CVODE(ode, rtol=1e-9, atol=1e-12, jacfn=jacfn,
                   linsolver=linsolver, **options)

    log.clear()

    assert log == []  # empty log to start
    soln = solver.solve(tspan, y0)
    assert 'jacfn called.' in log  # jacfn was called, not ignored

    npt.assert_allclose(soln.y, ode_soln(soln.t, y0), rtol=1e-3)


def test_failures_on_exceptions():

    # exception in rhsfn
    def bad_ode(t, y, yp):
        if t > 1:
            raise ValueError("propagated exception")

        yp[0] = 0.1
        yp[1] = y[1]

    y0 = np.array([1, 2])

    solver = CVODE(bad_ode, rtol=1e-9, atol=1e-12)

    tspan = np.linspace(0, 10, 11)
    with pytest.raises(ValueError, match='propagated exception'):
        _ = solver.solve(tspan, y0)

    with pytest.raises(ValueError, match='propagated exception'):
        _ = solver.solve([0, 10], y0)  # onestep solve

    _ = solver.init_step(0, y0)
    with pytest.raises(ValueError, match='propagated exception'):
        _ = solver.step(10)

    # exceptions in eventsfn
    def eventsfn(t, y, events):
        if t > 1:
            raise ValueError("propagated exception")

        events[0] = y[0] - 1.55

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn, num_events=1)

    tspan = np.linspace(0, 10, 11)
    with pytest.raises(ValueError, match='propagated exception'):
        _ = solver.solve(tspan, y0)

    # exceptions in jacfn
    def jacfn(t, y, fy, JJ):
        if t > 1:
            raise ValueError("propagated exception")

        JJ[1, 1] = 1

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, jacfn=jacfn)

    tspan = np.linspace(0, 10, 11)
    with pytest.raises(ValueError, match='propagated exception'):
        _ = solver.solve(tspan, y0)


def test_readonly_arrays():
    y0 = np.array([1, 2])
    tspan = np.linspace(0, 10, 11)

    # y is read-only in rhsfn
    def bad_rhsfn(t, y, yp):
        y[0] = 0.0
        yp[0] = 0.1
        yp[1] = y[1]

    solver = CVODE(bad_rhsfn, rtol=1e-9, atol=1e-12)
    with pytest.raises(ValueError, match='read-only'):
        _ = solver.solve(tspan, y0)

    # y is read-only in eventsfn
    def bad_eventsfn(t, y, events):
        y[0] = 0.0
        events[0] = y[0] - 1.55

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=bad_eventsfn,
                   num_events=1)
    with pytest.raises(ValueError, match='read-only'):
        _ = solver.solve(tspan, y0)

    # y is read-only in jacfn
    def bad_jacfn_y(t, y, yp, JJ):
        y[0] = 0.0
        JJ[1, 1] = 1

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, jacfn=bad_jacfn_y)
    with pytest.raises(ValueError, match='read-only'):
        _ = solver.solve(tspan, y0)

    # yp is read-only in jacfn
    def bad_jacfn_yp(t, y, yp, JJ):
        yp[0] = 0.0
        JJ[1, 1] = 1

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, jacfn=bad_jacfn_yp)
    with pytest.raises(ValueError, match='read-only'):
        _ = solver.solve(tspan, y0)


def test_CVODEResult():
    y0 = np.array([1, 2])

    solver = CVODE(ode, rtol=1e-9, atol=1e-12)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)

    result = CVODEResult(**soln.__dict__)
    assert result.message == soln.message
    assert result.success == soln.success
    assert result.status == result.status
    npt.assert_allclose(result.t, soln.t)
    npt.assert_allclose(result.y, soln.y)
    assert result.events is soln.events is None  # no eventsfn
    assert result.nfev == soln.nfev
    assert result.njev == soln.njev

    assert 'events: None' in repr(result)

    with pytest.raises(AttributeError):
        _ = result.not_a_field


def test_CVODEResult_events(tmp_path):
    y0 = np.array([1, 2])

    def eventsfn(t, y, events):
        events[0] = y[0] - 1.55

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, eventsfn=eventsfn,
                   num_events=1)

    soln = solver.solve(np.linspace(0, 10, 11), y0)
    assert 'events: 1 found' in repr(soln)

    # old names still work, with a deprecation warning
    names = {'i_events': 'i', 't_events': 't', 'y_events': 'y'}

    for old, new in names.items():
        with pytest.warns(DeprecationWarning, match=f'events.{new}'):
            npt.assert_allclose(getattr(soln, old), getattr(soln.events, new))

    # return None for old names when no events were found
    soln = solver.init_step(0, y0)
    with pytest.warns(DeprecationWarning):
        assert soln.t_events is None

    # save and reload, with and without events
    soln = solver.solve(np.linspace(0, 10, 11), y0)
    no_events = CVODE(ode).solve([0, 1], y0)

    assert no_events.events is None
    with pytest.warns(DeprecationWarning):
        assert no_events.t_events is None

    for result in (soln, no_events):
        np.savez(tmp_path / 'soln.npz', **result.to_dict())
        with np.load(tmp_path / 'soln.npz') as data:
            loaded = CVODEResult.from_dict(data)

        assert loaded.message == result.message
        npt.assert_allclose(loaded.y, result.y)

        if result.events is None:
            assert loaded.events is None
        else:
            npt.assert_allclose(loaded.events.t, result.events.t)
            npt.assert_allclose(loaded.events.i, result.events.i)
            npt.assert_allclose(loaded.events.y, result.events.y)


def test_pickling(tmp_path):
    y0 = np.array([1, 2])

    solver = CVODE(ode, rtol=1e-9, atol=1e-12)

    tspan = np.linspace(0, 10, 11)
    soln = solver.solve(tspan, y0)

    # pickle the solver
    pickle_path = tmp_path.joinpath('cvode_solver.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(solver, f)

    # unpickle the solver
    with open(pickle_path, 'rb') as f:
        loaded_solver = pickle.load(f)

    # solve again with the unpickled solver
    loaded_soln = loaded_solver.solve(tspan, y0)

    npt.assert_allclose(loaded_soln.t, soln.t)
    npt.assert_allclose(loaded_soln.y, soln.y)
