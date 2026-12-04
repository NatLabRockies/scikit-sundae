from __future__ import annotations

from warnings import warn

import numpy as np

from sksundae.utils._rich_result import RichResult


class IDAEventsResult(RichResult):
    """Grouped event outputs."""

    _order_keys = ['t', 'i', 'y', 'yp', 'q']

    def _summary(self) -> str:
        return f"{self.t.size} found"


class IDAResult(RichResult):
    """Results container."""

    _order_keys = [
        'message',
        'success',
        'status',
        't',
        'y',
        'yp',
        'q',
        'events',
        'nfev',
        'njev',
    ]

    _group_types = {'events': IDAEventsResult}

    _deprecated = {
        'i_events': 'events.i',
        't_events': 'events.t',
        'y_events': 'events.y',
        'yp_events': 'events.yp',
    }

    def __init__(self, **kwargs) -> None:
        """
        Inherits from :class:`~sksundae.common.RichResult`. The solution class
        groups output from :class:`IDA` into an object. Descriptions of the
        fields are given below.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments for the result fields. The full list of fields is
            given below.
        message : str
            Human-readable description of the status value.
        success : bool
            True if the solver was successful (status >= 0). False otherwise.
        status : int
            Reason for the algorithm termination. Negative values correspond
            to errors, and non-negative values to different successful criteria.
        t : ndarray, shape(n,)
            Solution time(s). The dimension depends on the method. Stepwise
            solutions will only have 1 value whereas solutions across a full
            'tspan' will have many.
        y : ndarray, shape(n, m)
            State variable values at each solution time. Rows correspond to
            indices in 't' and columns match indexing from 'y0'.
        yp : ndarray, shape(n, m)
            State variable time derivate values at each solution time. Row
            and column indexing matches 'y'.
        q : ndarray, shape(n, num_quads) or None
            Quadrature values at each solution time, or None if no quadratures.
            Each row corresponds to a time point in 't'.
        events : RichResult or None
            Grouped event outputs, or None if 'eventsfn' was None. The group
            is present even if no events were found, with entries below:

                * t : ndarray, shape(k,) - times at which events occurred.
                * i : ndarray, shape(k, num_events) - nonzero where 'events[j]'
                  occurred at 't[k]', with the sign giving the direction of
                  the zero-crossing (-1 decreasing, +1 increasing).
                * y : ndarray, shape(k, m) - state variables at each 't[k]'.
                * yp : ndarray, shape(k, m) - time derivatives at each 't[k]'.
                * q : ndarray, shape(k, num_quads) or None - quadratures at
                  each 't[k]', or None if no quadratures.

        nfev : int
            Number of times that 'resfn' was evaluated.
        njev : int
            Number of times the Jacobian was evaluated, 'jacfn' or internal
            finite difference method.

        Warnings
        --------
        DeprecationWarning
            Raised when accessing old events attribute names (e.g., `t_events`,
            `y_events`). Changed in v1.3 to use the `events` group instead.

        Notes
        -----
        Solutions from the solver's `init_step` and `step` are only for one
        integration step and therefore collapse the solution shapes along that
        dimension.

        Terminal events are appended to the end of 't', 'y', and 'yp'. However,
        if an event was not terminal then it will only appear in 'events' and
        not within the main output arrays. Events are reset each time the
        solver is initialized, i.e., by 'init_step' or 'solve'.

        Results can be saved using `np.savez` and `IDAResult.to_dict()`, which
        creates a flattened dictionary and ensures any None are pickled as a
        string `'None'`. Reloading with `np.load` and `IDAResult.from_dict` will
        correctly restore the original result object.

        'nfev' and 'njev' are cumulative for stepwise solution approaches. The
        values are reset each time 'init_step' is called.

        """
        super().__init__(**kwargs)

    def __getattr__(self, name):
        # Handle deprecated i_events, t_events, etc. for at least 1 release.
        if name not in self._deprecated:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}."
            )

        new = self._deprecated[name]
        warn(
            f"'{name}' is deprecated, use '{new}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        value = self
        for key in new.split('.'):
            value = getattr(value, key)
            if value is None:
                return None

        if isinstance(value, np.ndarray) and value.size == 0:
            return None

        return value
