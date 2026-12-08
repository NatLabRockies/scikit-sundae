from __future__ import annotations

from numbers import Real
from typing import Callable


class CVODEQuad:
    """Quadrature wrapper."""

    __slots__ = ('quadfn', 'errcon', 'rtol', 'atol')

    def __init__(
        self,
        quadfn: Callable,
        *,
        errcon: bool = False,
        rtol: float = 1e-5,
        atol: float = 1e-6,
    ) -> None:
        """
        Wrapper for passing quadratures to CVODE. Quadratures are integrals of
        user-defined expressions that are integrated alongside the solution
        without being added as states.

        Parameters
        ----------
        quadfn : Callable
            Quadrature function with signature `q(t, y, qdot[, userdata])`.
            It should fill `qdot` with the integrands. See the notes for more
            information.
        errcon : bool, optional
            Whether or not to include the quadratures in the error control that
            determines the adaptive time steps. The default is False.
        rtol : float, optional
            Relative tolerance for the quadratures. Only used when 'errcon' is
            True. The default is 1e-5.
        atol : float, optional
            Absolute tolerance for the quadratures. Only used when 'errcon' is
            True. The default is 1e-6.

        Raises
        ------
        TypeError
            'quadfn' must be type Callable.
        TypeError
            'errcon' must be type bool.
        TypeError
            'rtol' and 'atol' must be type float.
        ValueError
            'rtol' and 'atol' must be > 0.

        Notes
        -----
        The function 'quadfn' must use the same signature form as 'rhsfn',
        i.e., include `userdata` if and only if 'rhsfn' does. Any return values
        are ignored. Instead, the function should fill the pre-allocated memory
        for `qdot`. Don't forget to use `[:]` to fill the array rather than
        overwriting it. For example, `qdot[:] = f(...)` is correct whereas
        `qdot = f(...)` is not. All other input arrays are read-only.

        The number of quadratures is set by the length of the initial values
        'q0', given to the solver's 'init_step' or 'solve' methods. Integrated
        values are reported in the 'q' output, i.e., `q(t) = q0 + int(qdot dt)`.

        By default, quadratures are not included in the error control, which
        is cheaper but means their accuracy relies on the step sizes chosen
        for the states. If the states are easy to integrate (e.g., smooth or
        nearly constant), steps can become large and the quadratures less
        accurate. Use 'errcon' to control the quadrature errors directly, or
        tighten the solver's 'rtol' and 'atol', or limit its 'max_step'.

        """
        if not isinstance(quadfn, Callable):
            raise TypeError("'quadfn' must be type Callable.")

        if not isinstance(errcon, bool):
            raise TypeError("'errcon' must be type bool.")

        for name, value in (('rtol', rtol), ('atol', atol)):
            if not isinstance(value, Real):
                raise TypeError(f"'{name}' must be type float.")
            elif value <= 0.0:
                raise ValueError(f"'{name}' must be > 0.")

        self.quadfn = quadfn
        self.errcon = errcon
        self.rtol = rtol
        self.atol = atol
