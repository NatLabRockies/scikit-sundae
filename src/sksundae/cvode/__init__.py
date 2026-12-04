"""
Bindings for the CVODE solver in SUNDIALS, used for solving systems of ordinary
differential equations (ODE). Features variable-order, variable-step integration
with support for direct and iterative linear solvers, root finding, and more.

"""

from ._solver import CVODE
from ._quad import CVODEQuad
from ._results import CVODEResult
from ._precond import CVODEPrecond
from ._jactimes import CVODEJacTimes

__all__ = [
    'CVODE',
    'CVODEQuad',
    'CVODEResult',
    'CVODEPrecond',
    'CVODEJacTimes',
]
