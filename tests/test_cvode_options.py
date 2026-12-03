import pytest
import numpy as np
import numpy.testing as npt

from sksundae._cy_common import config
from sksundae.cvode import CVODE, CVODEPrecond, CVODEJacTimes

has_superlu = config['SUNDIALS_SUPERLUMT_ENABLED'] == 'True'


def ode(t, y, yp):
    yp[0] = 0.1
    yp[1] = y[1]


def psolvefn(t, y, yp, rvec, zvec, gamma, delta, lr):
    zvec[:] = rvec


def jvsolvefn(t, y, yp, v, Jv):
    Jv[:] = v


def quadfn(t, y, qdot):
    qdot[0] = y[0]


def make_eventsfn(**attrs):
    def eventsfn(t, y, events):
        events[0] = y[0] - 1.55

    for key, value in attrs.items():
        setattr(eventsfn, key, value)

    return eventsfn


invalid_types = [
    {'method': 1},
    {'first_step': 'a'},
    {'min_step': 'a'},
    {'max_step': 'a'},
    {'rtol': 'a'},
    {'atol': None},
    {'atol': ['a', 'b']},
    {'linsolver': 1},
    {'linsolver': 'band', 'lband': 1.5, 'uband': 0},
    {'linsolver': 'band', 'lband': 0, 'uband': 1.5},
    {'sparsity': [[1, 0], [1, 1]]},
    {'linsolver': 'gmres', 'krylov_dim': 1.5},
    {'max_order': 1.5},
    {'max_num_steps': 1.5},
    {'max_nonlin_iters': 1.5},
    {'max_conv_fails': 1.5},
    {'constraints_idx': 1, 'constraints_type': [1]},
    {'constraints_idx': [0.5], 'constraints_type': [1]},
    {'constraints_idx': [0], 'constraints_type': 1},
    {'eventsfn': 'eventsfn', 'num_events': 1},
    {'eventsfn': make_eventsfn(), 'num_events': 1.5},
    {'eventsfn': make_eventsfn(terminal=True), 'num_events': 1},
    {'eventsfn': make_eventsfn(terminal=['a']), 'num_events': 1},
    {'eventsfn': make_eventsfn(direction=1), 'num_events': 1},
    {'quadfn': 'quadfn', 'num_quads': 1},
    {'quadfn': quadfn, 'num_quads': 1.5},
    {'jacfn': 'jacfn'},
    {'linsolver': 'gmres', 'precond': 'precond'},
    {'linsolver': 'gmres', 'jactimes': 'jactimes'},
]


@pytest.mark.parametrize('options', invalid_types)
def test_invalid_types(options):
    with pytest.raises(TypeError):
        _ = CVODE(ode, **options)


invalid_values = [
    {'invalid_keyword': None},
    {'method': 'invalid'},
    {'first_step': -1.0},
    {'min_step': -1.0},
    {'max_step': -1.0},
    {'min_step': 2.0, 'max_step': 1.0},
    {'linsolver': 'invalid'},
    {'linsolver': 'band', 'lband': -1, 'uband': 0},
    {'linsolver': 'band', 'lband': 0, 'uband': -1},
    {'linsolver': 'band', 'lband': 0},
    {'sparsity': np.ones((2, 3))},
    {'linsolver': 'gmres', 'sparsity': np.eye(2)},
    {'max_order': 0},
    {'method': 'bdf', 'max_order': 6},
    {'method': 'adams', 'max_order': 13},
    {'max_num_steps': 0},
    {'max_nonlin_iters': 0},
    {'max_conv_fails': 0},
    {'constraints_type': [3], 'constraints_idx': [0]},
    {'constraints_idx': [0]},
    {'constraints_idx': [0, 1], 'constraints_type': [1]},
    {'eventsfn': make_eventsfn()},
    {'eventsfn': make_eventsfn(), 'num_events': -1},
    {'eventsfn': make_eventsfn(terminal=[-1]), 'num_events': 1},
    {'eventsfn': make_eventsfn(terminal=[True] * 2), 'num_events': 1},
    {'eventsfn': make_eventsfn(direction=[2]), 'num_events': 1},
    {'eventsfn': make_eventsfn(direction=[0] * 2), 'num_events': 1},
    {'quadfn': quadfn},
    {'quadfn': quadfn, 'num_quads': -1},
    {'quadfn': lambda t, qdot: None, 'num_quads': 1},
    {'precond': CVODEPrecond(None, psolvefn)},
    {'jactimes': CVODEJacTimes(None, jvsolvefn)},
]


@pytest.mark.parametrize('options', invalid_values)
def test_invalid_values(options):
    with pytest.raises(ValueError):
        _ = CVODE(ode, **options)


def test_invalid_rhsfn():

    with pytest.raises(TypeError):  # not callable
        _ = CVODE('rhsfn')

    def rhsfn_args(t, y, *yp):
        pass

    with pytest.raises(ValueError, match=r'\*args'):
        _ = CVODE(rhsfn_args)

    def rhsfn_short(t, y):
        pass

    with pytest.raises(ValueError, match='invalid signature'):
        _ = CVODE(rhsfn_short)

    def rhsfn_userdata(t, y, yp, userdata):
        pass

    with pytest.raises(ValueError, match='cannot be None'):
        _ = CVODE(rhsfn_userdata)


ignored_options = [
    {'userdata': {'rate': 0.1}},
    {'krylov_dim': 5},
    {'lband': 1},
    {'nthreads': 2},
    {'num_events': 1},
    {'num_quads': 1},
    {'sparsity': np.eye(2), 'jacfn': lambda t, y, yp, JJ: None},
]


@pytest.mark.parametrize('options', ignored_options)
def test_ignored_options_warn(options):
    with pytest.warns(UserWarning):
        _ = CVODE(ode, **options)


def test_disabled_linsolvers(monkeypatch):
    monkeypatch.setitem(config, 'SUNDIALS_BLAS_LAPACK_ENABLED', 'False')
    monkeypatch.setitem(config, 'SUNDIALS_SUPERLUMT_ENABLED', 'False')

    with pytest.raises(ValueError, match='LAPACK not enabled'):
        _ = CVODE(ode, linsolver='lapackdense')

    with pytest.raises(ValueError, match='SuperLU_MT not enabled'):
        _ = CVODE(ode, linsolver='sparse', sparsity=np.eye(2))


def test_case_insensitive_options():
    y0 = np.array([1, 2])

    solver = CVODE(ode, rtol=1e-9, atol=1e-12, method='BDF', linsolver='DENSE')

    soln = solver.solve([0, 10], y0)
    assert soln.success


def test_option_defaults():
    y0 = np.array([1, 2])
    tspan = np.linspace(0, 10, 11)

    # 'adams' increases the default max_order to 12, which would otherwise
    # be too large for 'bdf'
    solver = CVODE(ode, rtol=1e-9, atol=1e-12, method='adams')
    soln = solver.solve(tspan, y0)
    npt.assert_allclose(soln.y[:, 0], 0.1 * tspan + y0[0])

    # krylov_dim <= 0 falls back to the default
    solver = CVODE(ode, linsolver='gmres', krylov_dim=0)
    soln = solver.solve([0, 10], y0)
    assert soln.success

    # min_step can be set alone, the default max_step = 0 means no limit
    solver = CVODE(ode, min_step=1e-8)
    soln = solver.solve([0, 10], y0)
    assert soln.success


@pytest.mark.skipif(not has_superlu, reason='SuperLU_MT not enabled')
def test_sparse_option_errors_and_defaults():
    y0 = np.array([1, 2])

    with pytest.raises(TypeError):
        _ = CVODE(ode, linsolver='sparse', sparsity=np.eye(2), nthreads=1.5)

    # nthreads == 0 falls back to a single thread
    solver = CVODE(ode, linsolver='sparse', sparsity=np.eye(2), nthreads=0)

    soln = solver.solve([0, 10], y0)
    assert soln.success
