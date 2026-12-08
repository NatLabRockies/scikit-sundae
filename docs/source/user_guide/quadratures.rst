Quadratures
===========
Quadratures are integrals of user-defined expressions that are computed alongside the solution of your differential equations. Given some integrand :math:`g(t, y)`, the solver integrates

.. math::

    q(t) = q_0 + \int_{t_0}^{t} g(\tau, y(\tau)) \, d\tau

at the same time as it advances the states :math:`y`. For IDA, the integrand may also depend on :math:`\dot{y}`.

You could get the same values by adding each :math:`q` as an extra state with :math:`\dot{q} = g`. However, quadratures are handled more efficiently by SUNDIALS because they are excluded from the nonlinear (Newton) iterations and do not increase the size of the linear systems that are solved at each step. This makes quadratures a cheap way to track cumulative quantities without changing your model.

When to Use Quadratures
-----------------------
Quadratures are useful whenever you need the running integral of an output rather than the output itself, for example:

* **Cumulative Quantities:** Track totals like energy, charge throughput, mass flow, or heat generated over time.
* **Averages and Costs:** Compute time-averaged values or integral cost functions, e.g., for fitting or optimization.
* **Monitoring:** Record integrals that do not feed back into the governing equations.

If an integral does feed back into your equations (i.e., another state depends on it), then it is a true state and should be included in the residuals or right-hand-side function instead.

Setting Quadratures in scikit-SUNDAE
------------------------------------
Quadratures are defined with a user-defined function that fills a pre-allocated `qdot` array with the integrands. The function is wrapped in an `IDAQuad` or `CVODEQuad` instance and passed to the solver using the `quad` keyword argument. The initial values are given to `init_step` or `solve` using `q0`.

.. code-block:: python

    import numpy as np
    from sksundae.ida import IDA, IDAQuad

    def resfn(t, y, yp, res):
        res[:] = yp + y  # y = y0*exp(-t)

    def quadfn(t, y, yp, qdot):
        qdot[0] = y[0]       # integral of y[0]
        qdot[1] = y[1]**2    # integral of y[1]**2

    solver = IDA(resfn, quad=IDAQuad(quadfn))

    tspan = np.linspace(0, 10, 11)
    y0 = np.array([1., 2.])
    yp0 = -y0

    soln = solver.solve(tspan, y0, yp0, q0=[0., 0.])

As with all other user-defined functions in the package, any return value from `quadfn` is ignored. The integrands must be written to the `qdot` array, which is the only writable input. If `userdata` is passed to the solver, then `quadfn` must also include it as its last argument, just like all other user-defined functions.

CVODE supports the same settings, but the quadrature function does not include `yp`:

.. code-block:: python

    from sksundae.cvode import CVODE, CVODEQuad

    def rhsfn(t, y, yp):
        yp[:] = -y  # y = y0*exp(-t)

    def quadfn(t, y, qdot):
        qdot[0] = y[0]
        qdot[1] = y[1]**2

    solver = CVODE(rhsfn, quad=CVODEQuad(quadfn))
    soln = solver.solve(tspan, y0, q0=[0., 0.])

Initial Values and Sizes
^^^^^^^^^^^^^^^^^^^^^^^^
The number of quadratures is not set as a solver option. Instead, it is determined by the length of `q0`, similar to how the length of `y0` sets the number of states. This means a generic `quadfn` (e.g., `qdot[:] = y`) can be reused for problems of different sizes, and the solver is rebuilt automatically when the length of `q0` changes between initializations.

When `quad` is given, `q0` is required by both `init_step` and `solve`. When `quad` is not given, `q0` must be left as `None`. Use `q0=np.zeros(n)` to start the integrals from zero, or pass the last values from a previous solution to continue integrating after a restart.

Accessing Results
^^^^^^^^^^^^^^^^^
Quadrature values are reported in the `q` field of the solution object, with one row per solution time and one column per quadrature (i.e., the same layout as `y`). If an events function is also given, the quadrature values at each event are reported in `events.q`. Step-by-step solutions from `step` return `q` as a 1D array. Without quadratures, both `q` and `events.q` are `None`.

Accuracy and Error Control
--------------------------
By default, quadratures are not included in the error control, which is also the default in SUNDIALS. This means their accuracy relies on the step sizes that are chosen for the states. In most problems this is fine, but if the states are easy to integrate (e.g., smooth or nearly constant), the solver can take large steps and the quadratures may be less accurate than expected.

If the accuracy of the quadratures is important, you have a few options:

* Include them in the error control, which also lets you set their tolerances separately from the solver's tolerances:

  .. code-block:: python

      quad = IDAQuad(quadfn, errcon=True, rtol=1e-6, atol=1e-8)

* Tighten the solver's `rtol` and `atol`, or limit the step size with `max_step`.
* Add the integrals as states in the residuals or right-hand-side function instead.

The quadrature tolerances must be scalars, and they are only used when `errcon=True`.

Performance Impact
------------------
Quadratures add one evaluation of `quadfn` per step, but they are excluded from the nonlinear iterations, so they are typically much cheaper than adding the same integrals as states. Including quadratures in the error control (`errcon=True`) can reduce the step sizes and increase the total number of steps, so only enable it when the extra accuracy is needed. Solvers without quadratures are unaffected, since none of the quadrature memory or function calls are set up unless `quad` is given.
