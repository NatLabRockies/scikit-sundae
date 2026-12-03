"""Option checks shared by the IDA and CVODE solvers."""

from __future__ import annotations

import os

from warnings import warn
from typing import Iterable
from numbers import Integral, Real

import numpy as np
from scipy import sparse as sp

from ._cy_common import config

ITERATIVE = {'gmres', 'bicgstab', 'tfqmr'}
DIRECT = {'dense', 'lapackdense', 'band', 'lapackband', 'sparse'}


def check_real(options: dict, name: str, low: float = None) -> None:
    """Check that an option is a float, and optionally that it is >= low."""
    value = options[name]
    if not isinstance(value, Real):
        raise TypeError(f"'{name}' must be type float.")
    elif low is not None and value < low:
        raise ValueError(f"'{name}' must be >= {low}.")


def check_int(
    options: dict, name: str, low: int = None, high: int = None
) -> None:
    """Check that an option is an int, and optionally within [low, high]."""
    value = options[name]
    if not isinstance(value, Integral):
        raise TypeError(f"'{name}' must be type int.")
    elif high is not None and not (low <= value <= high):
        raise ValueError(f"'{name}' must be in range [{low}, {high}].")
    elif low is not None and value < low:
        raise ValueError(f"'{name}' must be >= {low}.")


def check_str_choice(options: dict, name: str, valid: set) -> str | None:
    """Check a case-insensitive str option, and store it as lowercase."""
    value = options[name]
    if value is None and None in valid:
        return None
    elif not isinstance(value, str):
        raise TypeError(f"'{name}' must be type str.")

    value = value.lower()
    if value not in valid:
        raise ValueError(f"{name}={value!r} is invalid. Must be in {valid}.")

    options[name] = value
    return value


def check_indices(options: dict, name: str) -> None:
    """Check that an option is None or an iterable of ints."""
    value = options[name]
    if value is None:
        return
    elif not isinstance(value, Iterable):
        raise TypeError(f"'{name}' must be type Iterable[int].")
    elif not all(isinstance(x, Integral) for x in value):
        raise TypeError(f"All '{name}' values must be type int.")


def check_time_steps(options: dict) -> None:
    """Check 'first_step', 'min_step', and 'max_step'."""
    for name in ('first_step', 'min_step', 'max_step'):
        check_real(options, name, low=0.0)

    # max_step = 0 is the SUNDIALS default, and means there is no limit
    if 0.0 < options['max_step'] < options['min_step']:
        raise ValueError("'max_step' cannot be smaller than 'min_step'.")


def check_tolerances(options: dict) -> None:
    """Check 'rtol' and 'atol'."""
    check_real(options, 'rtol')

    atol = options['atol']
    if isinstance(atol, Real):
        pass
    elif not isinstance(atol, Iterable):
        raise TypeError("'atol' must be type float or Iterable[float].")
    elif not all(isinstance(x, Real) for x in atol):
        raise TypeError("When iterable, all 'atol' values must be float.")


def check_linsolver(options: dict) -> None:
    """
    Check 'linsolver' and its related options: 'lband', 'uband', 'sparsity',
    'nthreads', and 'krylov_dim'. Stores a lowercase 'linsolver', 'sparsity'
    in CSC format, and the defaults for 'nthreads' and 'krylov_dim'.

    """
    linsolver = check_str_choice(options, 'linsolver', ITERATIVE | DIRECT)

    # config values are str, e.g., 'True' or 'False', see setup.py
    has_lapack = config['SUNDIALS_BLAS_LAPACK_ENABLED'] == 'True'
    if 'lapack' in linsolver and not has_lapack:
        raise ValueError("Cannot use 'lapack*' solvers. LAPACK not enabled.")

    has_superlu = config['SUNDIALS_SUPERLUMT_ENABLED'] == 'True'
    if linsolver == 'sparse' and not has_superlu:
        raise ValueError("Cannot use 'sparse' solver. SuperLU_MT not enabled.")

    # lband, uband
    for name in ('lband', 'uband'):
        if options[name] is not None:
            check_int(options, name, low=0)

    bands = (options['lband'], options['uband'])
    if 'band' in linsolver and None in bands:
        raise ValueError("banded solvers require integer 'lband', 'uband'.")
    elif 'band' not in linsolver and bands != (None, None):
        warn("Ignoring 'lband', 'uband' since 'linsolver' is not banded.")

    # sparsity, stored in CSC format
    sparsity = options['sparsity']
    if sparsity is None:
        pass
    elif sp.issparse(sparsity) or isinstance(sparsity, np.ndarray):
        sparsity = options['sparsity'] = sp.csc_matrix(sparsity)
    else:
        raise TypeError(
            "'sparsity' must be either a sparse scipy matrix or a"
            " 2D numpy array."
        )

    if sparsity is not None and sparsity.shape[0] != sparsity.shape[1]:
        raise ValueError("'sparsity' must be a square matrix.")
    elif sparsity is not None and linsolver in ITERATIVE:
        raise ValueError(
            "'sparsity' is not compatible with iterative linear"
            f" solvers: {ITERATIVE}."
        )
    elif sparsity is None and linsolver == 'sparse':
        raise ValueError("'sparse' solver requires 'sparsity' not be None.")

    # nthreads: None or 0 use one thread, < 0 or > cpu count use all cores
    nthreads = options['nthreads']
    if linsolver == 'sparse' and nthreads is None:
        options['nthreads'] = 1
    elif linsolver == 'sparse':
        check_int(options, 'nthreads')

        ncpu_cores = os.cpu_count()
        if nthreads == 0:
            options['nthreads'] = 1
        elif nthreads < 0 or nthreads > ncpu_cores:
            options['nthreads'] = ncpu_cores

    elif nthreads is not None:
        warn("Ignoring 'nthreads' since 'linsolver' is not 'sparse'.")

    # krylov_dim: None or <= 0 use the default (5)
    krylov_dim = options['krylov_dim']
    if linsolver in ITERATIVE and krylov_dim is None:
        options['krylov_dim'] = 5
    elif linsolver in ITERATIVE:
        check_int(options, 'krylov_dim')

        if krylov_dim <= 0:
            options['krylov_dim'] = 5

    elif krylov_dim is not None:
        warn("Ignoring 'krylov_dim' since 'linsolver' is not iterative.")


def check_constraints(options: dict) -> None:
    """Check 'constraints_idx' and 'constraints_type'."""
    check_indices(options, 'constraints_idx')

    idx = options['constraints_idx']
    types = options['constraints_type']

    if types is None:
        pass
    elif not isinstance(types, Iterable):
        raise TypeError("'constraints_type' must be type Iterable.")
    elif not all(x in (-2, -1, 1, 2) for x in types):
        raise ValueError(
            "At least one 'constraints_type' value is invalid. Values must be"
            " in {-2, -1, 1, 2}."
        )

    if (idx is None) ^ (types is None):
        raise ValueError(
            "'constraints_idx' and 'constraints_type' must both be set or"
            " both be None."
        )
    elif idx is not None and len(idx) != len(types):
        raise ValueError(
            "'constraints_idx' and 'constraints_type' lengths must be the same."
        )


def check_event_attrs(options: dict) -> None:
    """Check optional 'eventsfn.terminal' and 'eventsfn.direction' values."""
    eventsfn = options['eventsfn']
    num_events = options['num_events']

    # consistency between eventsfn and num_events
    if eventsfn and not num_events:
        raise ValueError("'num_events' cannot be 0 if 'eventsfn' is set.")
    elif num_events and not eventsfn:
        warn("'num_events' will be ignored since 'eventsfn' is not set.")

    if eventsfn is None:  # no events function, nothing else to check
        return

    check_int(options, 'num_events', low=0)

    # terminal, defaults to all True
    terminal = getattr(eventsfn, 'terminal', [True] * num_events)
    if not isinstance(terminal, Iterable):
        raise TypeError("'eventsfn.terminal' must be type Iterable.")
    elif not all(isinstance(x, (bool, Integral)) for x in terminal):
        raise TypeError("All 'eventsfn.terminal' values must be bool or int.")
    elif not all(int(x) >= 0 for x in terminal):
        raise ValueError(
            "At least one 'eventsfn.terminal' value is invalid. Values must"
            " be interpretable as int(x) >= 0."
        )
    elif len(terminal) != num_events:
        raise ValueError("'eventsfn.terminal' length != 'num_events'.")

    # direction, defaults to all 0
    direction = getattr(eventsfn, 'direction', [0] * num_events)
    if not isinstance(direction, Iterable):
        raise TypeError("'eventsfn.direction' must be type Iterable.")
    elif not all(x in (-1, 0, 1) for x in direction):
        raise ValueError(
            "At least one 'eventsfn.direction' value is invalid. Values must"
            " be in {-1, 0, 1}."
        )
    elif len(direction) != num_events:
        raise ValueError("'eventsfn.direction' length != 'num_events'.")


def check_quads(options: dict) -> None:
    """Check 'num_quads' and its consistency with 'quadfn'."""
    quadfn = options['quadfn']
    num_quads = options['num_quads']

    # consistency between quadfn and num_quads
    if quadfn is not None and not num_quads:
        raise ValueError("'num_quads' cannot be 0 if 'quadfn' is set.")
    elif num_quads and quadfn is None:
        warn("'num_quads' will be ignored since 'quadfn' is not set.")

    if quadfn is None:  # no quadrature function, nothing else to check
        return

    check_int(options, 'num_quads', low=0)
