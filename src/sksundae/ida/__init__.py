"""
Bindings for the IDA solver in SUNDIALS, used for solving differential-algebraic
equation (DAE) systems. Supports adaptive time-stepping with support for direct
and iterative linear solvers, root finding, and more.

"""

from ._solver import IDA
from ._quad import IDAQuad
from ._results import IDAResult
from ._precond import IDAPrecond
from ._jactimes import IDAJacTimes

__all__ = [
    'IDA',
    'IDAQuad',
    'IDAResult',
    'IDAPrecond',
    'IDAJacTimes',
]
