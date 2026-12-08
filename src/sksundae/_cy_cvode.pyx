# Enable embedded signatures for the entire module
# cython: embedsignature=True, embeddedsignature.format='python'

# Standard library
import inspect

from warnings import warn
from numbers import Integral, Real
from typing import Callable, Iterable

# Dependencies
import numpy as np
cimport numpy as np

from scipy.optimize._numdiff import group_columns
from cpython.exc cimport PyErr_Occurred

# Extern cdef headers
from .c_cvode cimport *
from .c_nvector cimport *
from .c_sundials cimport *
from .c_sunmatrix cimport *
from .c_sunlinsol cimport *

# Internal cdef headers
from ._cy_common cimport *
from ._cy_common import DTYPE, INT_TYPE  # Python precisions

# Local python dependencies
from . import _checks as _chk
from .cvode._quad import CVODEQuad
from .cvode._precond import CVODEPrecond
from .cvode._jactimes import CVODEJacTimes
from .cvode._results import CVODEResult, CVODEEventsResult


# Messages shorted from documentation online:
# https://sundials.readthedocs.io/en/latest/cvodes/Constants_link.html
CVMESSAGES = {
    0: "Successful function return.",
    1: "Reached specified tstop.",
    2: "Detected one or more events.",
    99: "Succeeded but something unusual happened.",
    -1: "Could not reach endpoint after 'max_num_steps'.",
    -2: "Could not satisfy demanded accuracy for an internal step.",
    -3: "Error tests failed too many times, or reached min step size.",
    -4: "Convergence tests failed too many times, or reached min step size.",
    -5: "Linear solver initialization routine failed.",
    -6: "Linear solver setup function unrecoverably failed.",
    -7: "Linear solver solve function unrecoverably failed.",
    -8: "The right-hand-side function had a non-recoverable error.",
    -9: "The right-hand-side function failed on the first call.",
    -10: "The right-hand-side function had repeated recoverable errors.",
    -11: "'rhsfn' returned recoverable errors, but the solver cannot recover.",
    -12: "Event-detection routine unrecoverably failed.",
    -13: "Nonlinear solver initialization routine failed.",
    -14: "Nonlinear solver setup function failed.",
    -15: "Inequality constraints could not be met.",
    -16: "The nonlinear solver unrecoverably failed.",    
    -20: "A memory allocation request failed.",
    -21: "The integrator's 'mem' argument is NULL.",
    -22: "One of the function inputs is invalid.",
    -23: "Memory was not allocated by a call to CVodeMalloc.",
    -24: "Bad k value. k must be in range 0, 1, ..., order.",
    -25: "Bad t value. t must be within the last step interval.",
    -26: "The output derivate vector is NULL.",
    -27: "The output and initial times are too close to each other.",
    -30: "Quadrature integration was not activated.",
    -31: "The quadrature function had a non-recoverable error.",
    -32: "The quadrature function failed on the first call.",
    -33: "The quadrature function had repeated recoverable errors.",
    -34: "'quadfn' returned recoverable errors, but the solver cannot recover.",
    -40: "Forward sensitivity integration was not activated.",
    -41: "The sensitivity function had a non-recoverable error.",
    -42: "The sensitivity function failed on the first call.",
    -43: "The sensitivity function had repeated recoverable errors.",
    -44: "'sensfn' returned recoverable errors, but the solver cannot recover.",
    -45: "The sensitivity index is larger than the number of sensitivities.",
    -50: "Quadrature sensitivity integration was not activated.",
    -51: "The quadrature sensitivity function had a non-recoverable error.",
    -52: "The quadrature sensitivity function failed on the first call.",
    -53: "The quadrature sensitivity function had repeated recoverable errors.",
    -54: "'quadsensfn' returned recoverable errors, but cannot recover.",
    -55: "A SUNContext error occurred while initializing the solver.",
    -56: "The projection memory was NULL.",
    -57: "The projection function unrecoverably failed.",
    -58: "The projection function had repeated recoverable errors.",
    -99: "An unrecognized error occurred within the solver.",
}

LSMESSAGES = {
    0: "Successful function return.",
    -1: "The integrator's 'mem' argument is NULL.",
    -2: "The linear solver has not been initialized.",
    -3: "The linear solver is not compatible with the N_Vector module.",
    -4: "A memory allocation request failed.",
    -5: "The preconditioner module has not been initialized.",
    -6: "The Jacobian function unrecoverably failed.",
    -7: "The Jacobian function had a recoverable error.",
    -8: "An error occurred with the current SUNMatrix module.",
    -9: "An error occurred with the current SUNLinearSolver module.",
}


cdef int _rhsfn_wrapper(sunrealtype t, N_Vector yy, N_Vector yp,
                        void* data) except -1:
    """Wraps 'rhsfn' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_yp

    aux = <AuxData> data

    np_yy = svec2np(yy)
    np_yp = svec2np(yp, writable=True)

    _ = aux.rhsfn(t, np_yy, np_yp, *aux.args)

    return 0


cdef int _eventsfn_wrapper(sunrealtype t, N_Vector yy, sunrealtype* ee,
                           void* data) except -1:
    """Wraps 'eventsfn' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_ee

    aux = <AuxData> data

    np_yy = svec2np(yy)
    np_ee = sptr2np(ee, aux.num_events, writable=True)

    _ = aux.eventsfn(t, np_yy, np_ee, *aux.args)
    
    return 0


cdef int _jacfn_wrapper(sunrealtype t, N_Vector yy, N_Vector yp, SUNMatrix JJ,
                        void* data, N_Vector tmp1, N_Vector tmp2,
                        N_Vector tmp3) except -1:
    """Wraps 'jacfn' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_yp
    
    aux = <AuxData> data

    np_yy = svec2np(yy)
    np_yp = svec2np(yp)

    _ = aux.jacfn(t, np_yy, np_yp, aux.np_JJ, *aux.args)

    np2smat(aux.np_JJ, JJ, aux.sparsity)

    return 0


cdef int _quadfn_wrapper(sunrealtype t, N_Vector yy, N_Vector qq,
                         void* data) except -1:
    """Wraps 'quadfn' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_qq

    aux = <AuxData> data
    quadfn = aux.quad.quadfn

    np_yy = svec2np(yy)
    np_qq = svec2np(qq, writable=True)

    _ = quadfn(t, np_yy, np_qq, *aux.args)

    return 0


cdef int _psetup_wrapper(sunrealtype t, N_Vector yy, N_Vector yp,
                         sunbooleantype jok, sunbooleantype* jcurPtr,
                         sunrealtype gamma, void* data) except -1:
    """Wraps 'psetup' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_yp
    
    aux = <AuxData> data
    psetup = aux.precond.setupfn

    np_yy = svec2np(yy)
    np_yp = svec2np(yp)

    jnew = list((jcurPtr[0],))

    _ = psetup(t, np_yy, np_yp, jok, jnew, gamma, *aux.args)

    jcurPtr[0] = 1 if jnew[0] else 0

    return 0


cdef int _psolve_wrapper(sunrealtype t, N_Vector yy, N_Vector yp, N_Vector rv,
                         N_Vector zv, sunrealtype gamma, sunrealtype delta,
                         int lr, void* data) except -1:
    """Wraps 'psolve' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_yp, np_rv, np_zv
    
    aux = <AuxData> data
    psolve = aux.precond.solvefn

    np_yy = svec2np(yy)
    np_yp = svec2np(yp)
    np_rv = svec2np(rv)
    np_zv = svec2np(zv, writable=True)

    _ = psolve(t, np_yy, np_yp, np_rv, np_zv, gamma, delta, lr, *aux.args)

    return 0


cdef int _jvsetup_wrapper(sunrealtype t, N_Vector yy, N_Vector yp,
                          void* data) except -1:
    """Wraps 'jvsetup' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_yp
    
    aux = <AuxData> data
    jvsetup = aux.jactimes.setupfn

    np_yy = svec2np(yy)
    np_yp = svec2np(yp)

    _ = jvsetup(t, np_yy, np_yp, *aux.args)

    return 0


cdef int _jvsolve_wrapper(N_Vector vv, N_Vector Jv, sunrealtype t, N_Vector yy,
                          N_Vector yp, void* data, N_Vector tmp) except -1:
    """Wraps 'jvsolve' by converting between N_Vector and ndarray types."""
    cdef np.ndarray[DTYPE_t, ndim=1] np_yy, np_yp, np_vv, np_Jv
    
    aux = <AuxData> data
    jvsolve = aux.jactimes.solvefn

    np_yy = svec2np(yy)
    np_yp = svec2np(yp)
    np_vv = svec2np(vv)
    np_Jv = svec2np(Jv, writable=True)

    _ = jvsolve(t, np_yy, np_yp, np_vv, np_Jv, *aux.args)

    return 0


cdef class AuxData:
    """
    Auxiliary data.
    
    Used to pre-allocate and store numpy arrays in memory, and to carry data
    to function wrappers.

    """
    cdef np.ndarray np_JJ       # Jacobian matrix (1D or 2D)
    cdef int num_events         # number of event functions

    cdef object events_dir      # np.ndarray[intc], root directions
    cdef object events_max      # np.ndarray, max count per event before stop
    cdef object events_info     # np.ndarray[intc], root info buffer
    cdef object events_cnt      # np.ndarray, count of each event found
    cdef object events_i        # list[np.ndarray], root info at each event
    cdef object events_t        # list[float], time at each event
    cdef object events_y        # list[np.ndarray], y at each event
    cdef object events_q        # list[np.ndarray], q at each event (if quad)

    cdef object args            # () or (userdata,) to unpack in Callables
    cdef object rhsfn           # Callable
    cdef object userdata        # Any
    cdef object eventsfn        # Callable
    cdef object jacfn           # Callable
    cdef object linsolver       # str
    cdef object sparsity        # csc_matrix
    cdef object quad            # CVODEQuad
    cdef object precond         # CVODEPrecond
    cdef object jactimes        # CVODEJacTimes

    def __cinit__(self, sunindextype NEQ, object options):
        self.rhsfn = options["rhsfn"]
        self.userdata = options["userdata"]
        self.args = (self.userdata,) if self.userdata is not None else ()

        self.eventsfn = options["eventsfn"]
        self.num_events = options["num_events"] if self.eventsfn else 0

        # Event settings come from 'eventsfn' attributes, else the defaults.
        # Root info and directions are C int arrays for SUNDIALS, and terminal
        # values convert to the max count before stopping (False or 0 -> inf).
        terminal = getattr(self.eventsfn, "terminal", [True]*self.num_events)
        direction = getattr(self.eventsfn, "direction", [0]*self.num_events)

        self.events_dir = np.array(direction, np.intc)
        self.events_max = np.array([int(x) if x else np.inf for x in terminal])
        self.events_info = np.zeros(self.num_events, np.intc)
        self.reset_events()

        self.jacfn = options["jacfn"]
        self.linsolver = options["linsolver"]
        self.sparsity = options["sparsity"]

        # The jacfn memory is allocated as a 1D or 2D array based on options. A
        # sparse linear solver always allocates a 1D array with the same number
        # of nonzeros as the sparsity pattern. It is left to the user to fill in
        # the indices as they correspond to the sparsity pattern (CSC format).
        # In cases where the linear solver is not sparse, a 2D array allocation
        # is used when SUNDIALS does not internally handle the jacobian (i.e.,
        # when users want to apply the custom sparse FD routines, or provide a
        # user-defined jacfn). In cases where SUNDIALS internally handles the
        # jacobian with its own FD methods, no memory needs to be allocated.
        if self.linsolver == "sparse":
            self.np_JJ = np.zeros(self.sparsity.nnz, DTYPE)
        elif self.sparsity is not None or self.jacfn is not None:
            self.np_JJ = np.zeros((NEQ, NEQ), DTYPE)
        else:
            self.np_JJ = np.empty(0, DTYPE)

        self.quad = options["quad"]
        self.precond = options["precond"]
        self.jactimes = options["jactimes"]

    cdef reset_events(self):
        """Clear stored events, e.g., when the solver is re-initialized."""
        self.events_cnt = np.zeros(self.num_events, INT_TYPE)

        self.events_i = []
        self.events_t = []
        self.events_y = []
        self.events_q = []


cdef class _cvLSSparseDQJac:
    """
    Sparse Jacobian approximation.
    
    This routine generates a sparse difference quotient approximation to the
    system Jacobian. If the dense or banded solvers are being used the routine
    fills a 2D array and is therefore less memory efficient, however, this can
    still improve computational times to evaluate the Jacobian. In contrast,
    if the sparse linear solver is used then a 1D array with NNZ elements is
    used to carry around the output.

    """
    cdef N_Vector constraints
    cdef AuxData aux
    cdef object groups      # dict[int, np.ndarray[int]]

    def __cinit__(self, AuxData aux):

        grouped_cols = group_columns(aux.sparsity)
        ngroups = np.max(grouped_cols) + 1

        groups = {}
        for i in range(ngroups):
            cols = np.where(grouped_cols == i)[0]           
            groups[i] = np.array(cols, INT_TYPE)       
            
        self.aux = aux
        self.groups = groups

    def __call__(
        self,
        sunrealtype t,
        np.ndarray[DTYPE_t, ndim=1] y,
        np.ndarray[DTYPE_t, ndim=1] yp,
        np.ndarray JJ,  # support for 1D (sparse) and 2D (dense, band)
        *userdata,
    ):

        cdef sunrealtype uround, srur
        cdef sunindextype j, k, start, end
        cdef np.ndarray[INT_TYPE_t, ndim=1] cols, indices
        cdef np.ndarray[DTYPE_t, ndim=1] diff, inc, inc_inv, conj, y_tmp, yp_tmp
        
        aux = <AuxData> self.aux
        sparsity = aux.sparsity

        y_tmp = y.copy()
        yp_tmp = yp.copy()

        uround = np.finfo(DTYPE).eps
        srur = np.sqrt(uround)

        sign = (y >= 0).astype(float) * 2 - 1
        inc = srur * sign * np.maximum(srur, np.abs(y))

        if self.constraints is not NULL:
            conj = svec2np(self.constraints)

            mask1 = np.abs(conj) == 1
            flip1 = ((y + inc) * conj < 0)
            inc[mask1 & flip1] *= -1

            mask2 = np.abs(conj) == 2
            flip2 = ((y + inc) * conj <= 0)
            inc[mask2 & flip2] *= -1

        inc_inv = 1. / inc

        ngroups = len(self.groups)
        for k in range(ngroups):
            cols = self.groups[k]

            y_tmp[cols] += inc[cols]
          
            _ = aux.rhsfn(t, y_tmp, yp_tmp, *aux.args)

            diff = yp_tmp - yp
            
            for j in cols:
                start = sparsity.indptr[j]
                end = sparsity.indptr[j+1]

                indices = sparsity.indices[start:end]
                if JJ.ndim == 1:
                    JJ[start:end] = inc_inv[j]*diff[indices]
                elif JJ.ndim == 2:
                    JJ[indices, j] = inc_inv[j]*diff[indices]
                
            y_tmp[cols] = y[cols]

    cdef _setup_constraints(self, N_Vector constraints):
        """
        Share the CVODE constraints N_Vector, if any. Cannot be part of cinit
        because N_Vector is a C pointer type that can't be passed from Python.

        """
        self.constraints = constraints

    def __dealloc__(self):
        self.constraints = NULL


cdef class CVODE:
    cdef void* mem
    cdef SUNContext ctx
    cdef N_Vector atol
    cdef N_Vector constraints
    cdef N_Vector yy
    cdef N_Vector qq
    cdef SUNMatrix A 
    cdef SUNLinearSolver LS
    cdef sunindextype NEQ
    cdef sunindextype NEQ_qq
    cdef AuxData aux

    cdef object _size           # tuple[int] - (NEQ, NEQ_qq)
    cdef object _malloc         # bool - flag for memory allocation
    cdef object _options        # dict[str, Any]
    cdef object _initialized    # bool - flag for init_step completion

    def __cinit__(self, object rhsfn, **options):
        self._free_memory()
        
        self._options = {
            "rhsfn": rhsfn,
            "userdata": None,
            "method": "BDF",
            "first_step": 0.,
            "min_step": 0., 
            "max_step": 0.,
            "rtol": 1e-5, 
            "atol": 1e-6,
            "linsolver": "dense",
            "lband": None,
            "uband": None,
            "sparsity": None,
            "nthreads": None,
            "krylov_dim": None,
            "max_order": 5,
            "max_num_steps": 500,
            "max_nonlin_iters": 3,
            "max_conv_fails": 10,
            "constraints_idx": None,
            "constraints_type": None,
            "eventsfn": None,
            "num_events": 0,
            "jacfn": None,
            "quad": None,
            "precond": None,
            "jactimes": None,
        }

        invalid_keys = set(options.keys()) - set(self._options.keys())
        if invalid_keys:
            raise ValueError(f"Invalid keyword arguments: {invalid_keys}.")
        
        self._options.update(options)

        method = str(options.get("method", ""))  # type checked in options
        if method.lower() == "adams" and "max_order" not in options:
            self._options["max_order"] = 12

        _check_options(self._options)

        self._initialized = False

    cdef _create_linsolver(self):
        linsolver = self._options["linsolver"]

        if "band" in linsolver:
            uband = <int> self._options["uband"]
            lband = <int> self._options["lband"]
        elif linsolver in _chk.ITERATIVE:
            maxl = <int> self._options["krylov_dim"]

            precond = self._options["precond"]
            prectype = SUN_PREC_NONE if precond is None else precond._prectype
        
        if linsolver == "dense":
            self.A = SUNDenseMatrix(self.NEQ, self.NEQ, self.ctx)
            self.LS = SUNLinSol_Dense(self.yy, self.A, self.ctx)

        elif linsolver == "lapackdense":
            self.A = SUNDenseMatrix(self.NEQ, self.NEQ, self.ctx)
            self.LS = SUNLinSol_LapackDense(self.yy, self.A, self.ctx)

        elif linsolver == "band":
            self.A = SUNBandMatrix(self.NEQ, uband, lband, self.ctx)
            self.LS = SUNLinSol_Band(self.yy, self.A, self.ctx)

        elif linsolver == "lapackband":
            self.A = SUNBandMatrix(self.NEQ, uband, lband, self.ctx)
            self.LS = SUNLinSol_LapackBand(self.yy, self.A, self.ctx)

        elif linsolver == "sparse":
            nnz = <sunindextype> self._options["sparsity"].nnz
            nthreads = <int> self._options["nthreads"]

            self.A = SUNSparseMatrix(self.NEQ, self.NEQ, nnz, CSC_MAT, self.ctx)
            self.LS = SUNLinSol_SuperLUMT(self.yy, self.A, nthreads, self.ctx)

        elif linsolver == "gmres":
            self.LS = SUNLinSol_SPGMR(self.yy, prectype, maxl, self.ctx)

        elif linsolver == "bicgstab":
            self.LS = SUNLinSol_SPBCGS(self.yy, prectype, maxl, self.ctx)

        elif linsolver == "tfqmr":
            self.LS = SUNLinSol_SPTFQMR(self.yy, prectype, maxl, self.ctx)

        if (linsolver in _chk.DIRECT) and (self.A is NULL):
            raise MemoryError("SUNMatrix constructor returned NULL.")
        elif self.LS is NULL:
            raise MemoryError("SUNLinSol constructor returned NULL.")

    cdef _set_tolerances(self):
        cdef np.ndarray[DTYPE_t, ndim=1] atol_tmp

        rtol = self._options["rtol"]
        atol = self._options["atol"]

        if isinstance(atol, Iterable):
            rtol = <sunrealtype> rtol
            atol = np.asarray(atol, DTYPE)

            if len(atol) != self.NEQ:
                raise ValueError(f"'atol' length ({atol.size}) differs from"
                                 f" problem size ({self.NEQ}).")

            # set atol via shared-mem np array
            self.atol = N_VNew_Serial(atol.size, self.ctx)
            atol_tmp = svec2np(self.atol, writable=True)
            atol_tmp[:] = atol

            flag = CVodeSVtolerances(self.mem, rtol, self.atol)

        else:
            rtol = <sunrealtype> rtol
            atol = <sunrealtype> atol 

            flag = CVodeSStolerances(self.mem, rtol, atol)

        if flag < 0:
            raise RuntimeError("CVodetolerances - " + CVMESSAGES[flag])

    cdef _free_memory(self):
        if self.mem is not NULL:
            CVodeFree(&self.mem)
            self.mem = NULL

        if self.ctx is not NULL:
            SUNContext_Free(&self.ctx)
            self.ctx = NULL

        if self.atol is not NULL:
            N_VDestroy(self.atol)
            self.atol = NULL

        if self.constraints is not NULL:
            N_VDestroy(self.constraints)
            self.constraints = NULL

        if self.yy is not NULL:
            N_VDestroy(self.yy)
            self.yy = NULL

        if self.qq is not NULL:
            N_VDestroy(self.qq)
            self.qq = NULL

        if self.A is not NULL:
            SUNMatDestroy(self.A)
            self.A = NULL

        if self.LS is not NULL:
            SUNLinSolFree(self.LS)
            self.LS = NULL

        self._size = None
        self._malloc = False

    cdef _setup(
        self,
        sunrealtype t0,
        np.ndarray[DTYPE_t, ndim=1] y0,
        object q0,
    ):

        # Enumerated steps roughly correspond to the SUNDIALS CVODES docs:
        # https://sundials.readthedocs.io/en/latest/cvodes/Usage/SIM.html

        cdef int flag
        cdef np.ndarray np_eventsdir
        cdef np.ndarray[DTYPE_t, ndim=1] y0_tmp, qq_tmp
        cdef np.ndarray[DTYPE_t, ndim=1] constraints_tmp

        # 1) Initialize parallel environment (skip, only use serial here)

        # 2) Create sundials context object
        flag = SUNContext_Create(SUN_COMM_NULL, &self.ctx)
        if flag < 0:
            raise RuntimeError(f"SUNContext_Create failed with {flag=}.")

        # 3) Set problem dimensions
        
        # 4) Create vectors of initial values        
        self.NEQ = <sunindextype> y0.size
        self.aux = AuxData(self.NEQ, self._options)

        self.yy = N_VNew_Serial(self.NEQ, self.ctx)
        if self.yy is NULL:
            raise MemoryError("N_VNew_Serial returned a NULL pointer for yy.")
        
        # set y0 via shared-mem np array
        y0_tmp = svec2np(self.yy, writable=True)
        y0_tmp[:] = y0

        # 5) Create CVODES object
        if self._options["method"] == "adams":
            method = CV_ADAMS
        elif self._options["method"] == "bdf":
            method = CV_BDF

        self.mem = CVodeCreate(method, self.ctx)
        if self.mem is NULL:
            raise MemoryError("CVodeCreate returned a NULL pointer for 'mem'.")

        # Attach AuxData - usually done in step 12, but needs to occur here,
        # before attaching preconditioner.
        flag = CVodeSetUserData(self.mem, <void*> self.aux)
        if flag < 0:
            raise RuntimeError("CVodeSetUserData - " + CVMESSAGES[flag])

        # 6) Initialize CVODES solver
        flag = CVodeInit(self.mem, _rhsfn_wrapper, t0, self.yy)
        if flag < 0:
            raise RuntimeError("CVodeInit - " + CVMESSAGES[flag])

        # 7) Specify integration tolerances
        self._set_tolerances()

        # 8) and 9) Create matrix and linear solver - they must match
        self._create_linsolver()

        # 10) Set linear solver optional inputs (skip, set at end below)

        # 11) Attach the linear solver
        flag = CVodeSetLinearSolver(self.mem, self.LS, self.A)
        if flag < 0:
            raise RuntimeError("CVodeSetLinearSolver - " + LSMESSAGES[flag])

        # 12) Set optional inputs
        spjac = None
        if (self.aux.jacfn is None) and (self.aux.sparsity is not None):
            spjac = _cvLSSparseDQJac(self.aux)  # setup/store jacfn in AuxData
            self.aux.jacfn = spjac  # assign spjac as jacfn for use in wrapper

        if self.aux.jacfn:
            flag = CVodeSetJacFn(self.mem, _jacfn_wrapper)
            if flag < 0:
                raise RuntimeError("CVodeSetJacFn - " + LSMESSAGES[flag])

        cdef CVLsPrecSetupFn _psetup = NULL
        if self.aux.precond is not None:
            if self.aux.precond.setupfn is not None:
                _psetup = _psetup_wrapper
            
            flag = CVodeSetPreconditioner(self.mem, _psetup, _psolve_wrapper)
            if flag < 0:
                raise RuntimeError("CVodeSetPrecond - " + LSMESSAGES[flag])

        cdef CVLsJacTimesSetupFn _jvsetup = NULL
        if self.aux.jactimes is not None:
            if self.aux.jactimes.setupfn is not None:
                _jvsetup = _jvsetup_wrapper
            
            flag = CVodeSetJacTimes(self.mem, _jvsetup, _jvsolve_wrapper)
            if flag < 0:
                raise RuntimeError("CVodeSetJacTimes - " + LSMESSAGES[flag])

        # 13) Create nonlinear solver object (skip, use default Newton solver)

        # 14) Attach nonlinear solver module (skip, use default Newton solver)

        # 15) Set nonlinear solver optional inputs
        cdef int max_nonlin_iters = <int> self._options["max_nonlin_iters"]
        flag = CVodeSetMaxNonlinIters(self.mem, max_nonlin_iters)
        if flag < 0:
            raise RuntimeError("CVodeSetMaxNonlinIters - " + CVMESSAGES[flag])

        cdef int max_conv_fails = <int> self._options["max_conv_fails"]
        flag = CVodeSetMaxConvFails(self.mem, max_conv_fails)
        if flag < 0:
            raise RuntimeError("CVodeSetMaxConvFails - " + CVMESSAGES[flag])

        # 15a) Set vector of initial values for quadrature variables, sized by
        # 'q0'. See section 'Integration of pure quadrature equations' at
        # https://sundials.readthedocs.io/en/latest/cvodes/Usage/SIM.html
        self.NEQ_qq = 0
        if self.aux.quad is not None:
            self.NEQ_qq = <sunindextype> q0.size
            self.qq = N_VNew_Serial(self.NEQ_qq, self.ctx)
            if self.qq is NULL:
                raise MemoryError("N_VNew_Serial returned NULL pointer for qq.")

            qq_tmp = svec2np(self.qq, writable=True)
            qq_tmp[:] = q0

            # 15b) Initialize quadrature integration
            flag = CVodeQuadInit(self.mem, _quadfn_wrapper, self.qq)
            if flag < 0:
                raise RuntimeError("CVodeQuadInit - " + CVMESSAGES[flag])

        # 15c) Set quadrature optional inputs, i.e., error control. Not included
        # by default, which requires no tolerances.
        if self.aux.quad is not None and self.aux.quad.errcon:
            rtol = <sunrealtype> self.aux.quad.rtol
            atol = <sunrealtype> self.aux.quad.atol

            flag = CVodeQuadSStolerances(self.mem, rtol, atol)
            if flag < 0:
                raise RuntimeError("CVQuadSStolerances - " + CVMESSAGES[flag])

            flag = CVodeSetQuadErrCon(self.mem, 1)
            if flag < 0:
                raise RuntimeError("CVodeSetQuadErrCon - " + CVMESSAGES[flag])

        # 16) Specify rootfinding problem
        num_events = self._options["num_events"]
        if self.aux.eventsfn:
            flag = CVodeRootInit(self.mem, <int> num_events, _eventsfn_wrapper)
            if flag < 0:
                raise RuntimeError("CVodeRootInit - " + CVMESSAGES[flag])

            np_eventsdir = self.aux.events_dir

            flag = CVodeSetRootDirection(self.mem, <int*> np_eventsdir.data)
            if flag < 0:
                raise RuntimeError("CVSetRootDirection - " + CVMESSAGES[flag])

        # Set optional inputs (continued from 12, 15)
        SUNContext_ClearErrHandlers(self.ctx)
        SUNContext_PushErrHandler(self.ctx, _sunerr_handler, NULL)

        cdef sunrealtype first_step = <sunrealtype> self._options["first_step"] 
        flag = CVodeSetInitStep(self.mem, first_step)
        if flag < 0:
            raise RuntimeError("CVodeSetInitStep - " + CVMESSAGES[flag])

        cdef sunrealtype min_step = <sunrealtype> self._options["min_step"] 
        flag = CVodeSetMinStep(self.mem, min_step)
        if flag < 0:
            raise RuntimeError("CVodeSetMinStep - " + CVMESSAGES[flag])

        cdef sunrealtype max_step = <sunrealtype> self._options["max_step"] 
        flag = CVodeSetMaxStep(self.mem, max_step)
        if flag < 0:
            raise RuntimeError("CVodeSetMaxStep - " + CVMESSAGES[flag])

        cdef int max_order = <int> self._options["max_order"]
        flag = CVodeSetMaxOrd(self.mem, max_order)
        if flag < 0:
            raise RuntimeError("CVodeSetMaxOrd - " + CVMESSAGES[flag])

        cdef long int max_num_steps = <long int> self._options["max_num_steps"]
        flag = CVodeSetMaxNumSteps(self.mem, max_num_steps)
        if flag < 0:
            raise RuntimeError("CVodeSetMaxNumSteps - " + CVMESSAGES[flag])

        constraints_idx = self._options["constraints_idx"]
        constraints_type = self._options["constraints_type"]
        if constraints_idx is not None:

            # set constraints via shared-mem np array
            self.constraints = N_VNew_Serial(self.NEQ, self.ctx)
            constraints_tmp = svec2np(self.constraints, writable=True)

            for idx, val in zip(constraints_idx, constraints_type):
                constraints_tmp[idx] = val

            flag = CVodeSetConstraints(self.mem, self.constraints)
            if flag < 0:
                raise RuntimeError("CVodeSetConstraints - " + CVMESSAGES[flag])

        if spjac is not None:
            # share constraints N_Vector, if any (NULL otherwise, unused)
            spjac._setup_constraints(self.constraints)

        self._malloc = True
        self._size = (self.NEQ, self.NEQ_qq)
        
        return flag

    cdef _init_step(
        self,
        sunrealtype t0,
        np.ndarray[DTYPE_t, ndim=1] y0,
        object q0,
    ):
        cdef int flag
        cdef np.ndarray qq_tmp = None
        cdef np.ndarray[DTYPE_t, ndim=1] yy_tmp

        # Steps 1-16 handled in _setup()... only runs on first call, or if the
        # size of the system (states or quadratures) changes.
        size = (y0.size, 0 if q0 is None else q0.size)

        if not self._malloc:
            flag = self._setup(t0, y0, q0)

        elif self._size != size:
            self._free_memory()
            flag = self._setup(t0, y0, q0)

        else:
            yy_tmp = svec2np(self.yy, writable=True)
            yy_tmp[:] = y0
            
            flag = CVodeReInit(self.mem, t0, self.yy)
            if flag < 0:
                raise RuntimeError("CVodeReInit - " + CVMESSAGES[flag])

            # Reset initial quadrature values
            if self.qq is not NULL:
                qq_tmp = svec2np(self.qq, writable=True)
                qq_tmp[:] = q0

                flag = CVodeQuadReInit(self.mem, self.qq)
                if flag < 0:
                    raise RuntimeError("CVodeQuadReInit - " + CVMESSAGES[flag])

        self.aux.reset_events()  # events don't carry over between inits

        self._initialized = True

        # Construct result instance to return, 'qq' holds the initial values
        yy_tmp = svec2np(self.yy)
        qq_tmp = svec2np(self.qq).copy() if self.qq is not NULL else None

        nfev, njev = _collect_stats(self.mem)
        events = _collect_events(self.aux, self.NEQ, self.NEQ_qq)

        result = CVODEResult(
            message=CVMESSAGES[flag], success=flag >= 0, status=flag, t=t0,
            y=yy_tmp.copy(), q=qq_tmp, events=events, nfev=nfev, njev=njev,
        )

        return result

    cdef _step(self, sunrealtype tt, object method, object tstop):
        cdef int itask
        cdef sunrealtype tout
        cdef np.ndarray qq_tmp = None
        cdef np.ndarray[DTYPE_t, ndim=1] yy_tmp

        # Setup step type:
        if method == "normal":  # output solution at tt
            itask = CV_NORMAL
        elif method == "onestep":  # output after one internal step toward tt
            itask = CV_ONE_STEP

        if isinstance(tstop, Real):
            flag = CVodeSetStopTime(self.mem, <sunrealtype> tstop)
            if flag < 0:
                raise RuntimeError("CVodeSetStopTime - " + CVMESSAGES[flag])
        
        # 17) Advance solution in time
        flag = CVode(self.mem, tt, self.yy, &tout, itask)

        if PyErr_Occurred():
            _pyerr_handler()

        yy_tmp = svec2np(self.yy)

        if self.qq is not NULL:
            qq_tmp = self._get_quads().copy()

        if flag == CV_ROOT_RETURN:
            _ = _handle_events(self.mem, self.aux, tout, yy_tmp, qq_tmp)

        nfev, njev = _collect_stats(self.mem)
        events = _collect_events(self.aux, self.NEQ, self.NEQ_qq)

        result = CVODEResult(
            message=CVMESSAGES[flag], success=flag >= 0, status=flag, t=tout,
            y=yy_tmp.copy(), q=qq_tmp, events=events, nfev=nfev, njev=njev,
        )

        flag = CVodeClearStopTime(self.mem)
        if flag < 0:
            raise RuntimeError("CVodeClearStopTime - " + CVMESSAGES[flag])

        return result

    cdef _solve(
        self,
        np.ndarray[DTYPE_t, ndim=1] tspan,
        np.ndarray[DTYPE_t, ndim=1] y0,
        object q0,
    ):
        cdef int ind
        cdef int flag
        cdef int stop
        cdef int itask
        cdef sunrealtype tt
        cdef sunrealtype tend
        cdef np.ndarray[DTYPE_t, ndim=1] yy_tmp
        cdef np.ndarray[DTYPE_t, ndim=2] yy_out
        cdef bint with_quads
        cdef np.ndarray qq_tmp = None
        cdef np.ndarray qq_out = None

        _ = self._init_step(tspan[0], y0, q0)

        with_quads = self.qq is not NULL  # only allocated during setup

        # With more than two times, output is saved at each 'tspan' value
        # (normal). Otherwise, the integrator picks the output times (onestep)
        # and storage starts with 1000 rows, doubling in size whenever full.
        onestep = tspan.size == 2
        nrows = 1000 if onestep else tspan.size
        itask = CV_ONE_STEP if onestep else CV_NORMAL

        tt_out = np.empty(nrows, DTYPE)
        yy_out = np.empty((nrows, self.NEQ), DTYPE)

        tt_out[0] = tspan[0]
        yy_out[0, :] = svec2np(self.yy)

        # quadrature storage only exists when 'quad' was given
        if with_quads:
            qq_out = np.empty((nrows, self.NEQ_qq), DTYPE)
            qq_out[0, :] = svec2np(self.qq)

        flag = CVodeSetStopTime(self.mem, <sunrealtype> tspan[-1])
        if flag < 0:
            raise RuntimeError("CVodeSetStopTime - " + CVMESSAGES[flag])

        # 17) Advance solution in time
        ind = 1
        while True:
            tend = tspan[-1] if onestep else tspan[ind]
            flag = CVode(self.mem, tend, self.yy, &tt, itask)

            if PyErr_Occurred():
                _pyerr_handler()

            yy_tmp = svec2np(self.yy)

            if with_quads:
                qq_tmp = self._get_quads()

            if flag == CV_ROOT_RETURN:
                stop = _handle_events(self.mem, self.aux, tt, yy_tmp, qq_tmp)
            else:
                stop = (flag == CV_TSTOP_RETURN) or (flag < 0)

            # non-terminal events are only saved in the events output
            if flag == CV_ROOT_RETURN and not stop:
                continue

            if ind == tt_out.size:  # onestep storage is full, double it
                tt_out = np.resize(tt_out, 2*ind)
                yy_out = np.resize(yy_out, (2*ind, self.NEQ))

                if with_quads:
                    qq_out = np.resize(qq_out, (2*ind, self.NEQ_qq))

            tt_out[ind] = tt
            yy_out[ind, :] = yy_tmp

            if with_quads:
                qq_out[ind, :] = qq_tmp

            ind += 1

            if stop:
                break

        tt_out = tt_out[:ind]
        yy_out = yy_out[:ind]

        if with_quads:
            qq_out = qq_out[:ind].copy()

        nfev, njev = _collect_stats(self.mem)
        events = _collect_events(self.aux, self.NEQ, self.NEQ_qq)

        # copy outputs so any unused (over-allocated) storage can be freed
        result = CVODEResult(
            message=CVMESSAGES[flag], success=flag >= 0, status=flag,
            t=tt_out.copy(), y=yy_out.copy(), q=qq_out, events=events,
            nfev=nfev, njev=njev,
        )

        flag = CVodeClearStopTime(self.mem)
        if flag < 0:
            raise RuntimeError("CVodeClearStopTime - " + CVMESSAGES[flag])

        return result

    def init_step(self, DTYPE_t t0, object y0, object q0=None):
        
        y0 = np.asarray(y0, DTYPE)
        q0 = self._check_q0(q0)
        
        return self._init_step(t0, y0, q0)

    def step(self, DTYPE_t t, object method, object tstop):

        method = method.lower()
        valid = {"normal", "onestep"}
        if method not in valid:
            raise ValueError(f"'method' is invalid. Valid values are {valid}.")
        elif not self._initialized:
            raise ValueError("'init_step' must be run prior to 'step'.")

        if tstop is None:
            pass
        elif not isinstance(tstop, Real):
            raise TypeError("'tstop' must be type float, or None.")
        
        return self._step(t, method, tstop)

    def solve(self, object tspan, object y0, object q0=None):

        tspan = np.asarray(tspan, DTYPE)
        y0 = np.asarray(y0, DTYPE)
        q0 = self._check_q0(q0)

        if tspan.size < 2:
            raise ValueError("'tspan' length must be >= 2.")

        diff = np.diff(tspan)
        if not all(diff > 0) ^ all(diff < 0):
            raise ValueError("'tspan' must strictly increase or decrease.")

        soln = self._solve(tspan, y0, q0)

        self._initialized = False 

        return soln
    
    cdef _check_q0(self, object q0):
        """Return 'q0' as an array, or None. Required if and only if 'quad'."""
        if self._options["quad"] is None and q0 is None:
            return None
        elif self._options["quad"] is None:
            raise ValueError("'q0' requires the 'quad' option.")
        elif q0 is None:
            raise ValueError("'q0' is required when 'quad' is set.")

        q0 = np.asarray(q0, DTYPE)
        if q0.ndim != 1 or q0.size == 0:
            raise ValueError("'q0' must be a non-empty 1D array.")

        return q0

    cdef _get_quads(self):
        """Fill 'qq' with quadratures at the last output time, return a view."""
        cdef sunrealtype tt

        flag = CVodeGetQuad(self.mem, &tt, self.qq)
        if flag < 0:
            raise RuntimeError("CVodeGetQuad - " + CVMESSAGES[flag])

        return svec2np(self.qq)

    def __dealloc__(self):
        self._free_memory()


cdef _handle_events(void* mem, AuxData aux, sunrealtype tt, np.ndarray yy_tmp,
                    np.ndarray qq_tmp):

    cdef int flag
    cdef int stop
    cdef np.ndarray i_tmp = aux.events_info

    flag = CVodeGetRootInfo(mem, <int*> i_tmp.data)
    if flag < 0:
        raise RuntimeError("CVodeGetRootInfo - " + CVMESSAGES[flag])

    aux.events_i.append(i_tmp.copy())
    aux.events_t.append(tt)
    aux.events_y.append(yy_tmp.copy())

    if qq_tmp is not None:
        aux.events_q.append(qq_tmp.copy())

    aux.events_cnt[i_tmp != 0] += 1
    if any(aux.events_cnt >= aux.events_max):
        stop = 1
    else:
        stop = 0

    return stop


cdef _collect_events(AuxData aux, sunindextype NEQ, sunindextype NEQ_qq):
    """Return the events group, or None if 'eventsfn' was not given."""
    if aux.eventsfn is None:
        return None

    if aux.quad is None:
        q = None
    else:
        q = np.array(aux.events_q, DTYPE).reshape(-1, NEQ_qq)

    return CVODEEventsResult(
        t=np.array(aux.events_t, DTYPE),
        i=np.array(aux.events_i, INT_TYPE).reshape(-1, aux.num_events),
        y=np.array(aux.events_y, DTYPE).reshape(-1, NEQ),
        q=q
    )


cdef _collect_stats(void* mem):
    cdef long int nfev
    cdef long int njev

    flag = CVodeGetNumRhsEvals(mem, &nfev)
    if flag < 0:
        raise RuntimeError("CVodeGetNumRhsEvals - " + CVMESSAGES[flag])

    flag = CVodeGetNumJacEvals(mem, &njev)
    if flag < 0:
        raise RuntimeError("CVodeGetNumJacEvals - " + LSMESSAGES[flag])

    return nfev, njev


def _check_signature(name: str, func: Callable, expected: tuple[int]) -> int:
    """Check 'rhsfn', 'eventsfn', and 'jacfn' signatures."""

    signature = inspect.signature(func)
    parameters = signature.parameters.values()

    has_args = any([p.kind == inspect._VAR_POSITIONAL for p in parameters])
    has_kwargs = any([p.kind == inspect._VAR_KEYWORD for p in parameters])

    if has_args or has_kwargs:
        raise ValueError(f"'{name}' cannot include *args or **kwargs.")

    if name == "rhsfn" and len(parameters) not in expected:
        raise ValueError(f"'{name}' has an invalid signature. It must only"
                          " have 3 (w/o userdata) or 4 (w/ userdata) args.")
    elif len(parameters) not in expected:
        raise ValueError(f"'{name}' signature is inconsistent with 'rhsfn'."
                         " look for a missing or extraneous 'userdata' arg.")
    
    if name == "rhsfn" and len(parameters) == 3:
        with_userdata = 0
    elif name == "rhsfn" and len(parameters) == 4:
        with_userdata = 1
    else:
        with_userdata = None

    return with_userdata


def _check_options(options: dict) -> None:

    # rhsfn
    if not isinstance(options["rhsfn"], Callable):
        raise TypeError("'rhsfn' must be type Callable.")
    else:
        expected = (3, 4)
        with_userdata = _check_signature("rhsfn", options["rhsfn"], expected)

    # userdata    
    if with_userdata and options["userdata"] is None:
        raise ValueError("'userdata' cannot be None if 'rhsfn' has 4 args.")
    elif options["userdata"] and not with_userdata:
        warn("'userdata' will be ignored since 'rhsfn' only has 3 args.")

    # method
    method = _chk.check_str_choice(options, "method", {"adams", "bdf"})

    # first_step, min_step, max_step, rtol, atol
    _chk.check_time_steps(options)
    _chk.check_tolerances(options)

    # linsolver, lband, uband, sparsity, nthreads, krylov_dim
    _chk.check_linsolver(options)

    iterative, direct = _chk.ITERATIVE, _chk.DIRECT
    linsolver, sparsity = options["linsolver"], options["sparsity"]

    # max_order, max_num_steps, max_nonlin_iters, max_conv_fails
    max_allowed = 5 if method == "bdf" else 12
    _chk.check_int(options, "max_order", low=1, high=max_allowed)
    for name in ("max_num_steps", "max_nonlin_iters", "max_conv_fails"):
        _chk.check_int(options, name, low=1)

    # constraints_idx, constraints_type
    _chk.check_constraints(options)

    # eventsfn (w/ terminal, direction) and num_events
    _chk.check_event_attrs(options)

    eventsfn = options["eventsfn"]
    if eventsfn is None:
        pass
    elif not isinstance(eventsfn, Callable):
        raise TypeError("'eventsfn' must be type Callable.")
    else:
        expected = (3 + with_userdata,)
        _ = _check_signature("eventsfn", eventsfn, expected)

    # jacfn
    jacfn = options["jacfn"]
    if jacfn is None:
        pass
    elif not isinstance(jacfn, Callable):
        raise TypeError("'jacfn' must be type Callable.")
    else:
        expected = (4 + with_userdata,)
        _ = _check_signature("jacfn", jacfn, expected)

    if jacfn and linsolver in iterative:
        raise ValueError("'jacfn' is not compatible with iterative linear"
                         f" solvers: {iterative}.")
    
    # preference between sparsity and jacfn
    if (sparsity is not None) and (jacfn is not None):
        warn("Custom sparse Jacobian approximation will be ignored in favor of"
             " the user-defined 'jacfn'.")

    # quad
    quad = options["quad"]
    if quad is None:
        pass
    elif not isinstance(quad, CVODEQuad):
        raise TypeError("'quad' must be type CVODEQuad.")
    else:
        expected = (3 + with_userdata,)
        _ = _check_signature("quad.quadfn", quad.quadfn, expected)

    # precond
    precond = options["precond"]
    if precond is None:
        pass
    elif not isinstance(precond, CVODEPrecond):
        raise TypeError("'precond' must be type CVODEPrecond.")
    else:
        side = {
            "left": SUN_PREC_LEFT,
            "right": SUN_PREC_RIGHT,
            "both": SUN_PREC_BOTH,
        }
        precond._prectype = side[precond.side]

        if precond.setupfn:
            expected = (6 + with_userdata,)
            _ = _check_signature("precond.setupfn", precond.setupfn, expected)

        expected = (8 + with_userdata,)
        _ = _check_signature("precond.solvefn", precond.solvefn, expected)

    if precond and linsolver in direct:
        raise ValueError("'precond' is not compatible with direct linear"
                         f" solvers: {direct}.")

    # jactimes
    jactimes = options["jactimes"]
    if jactimes is None:
        pass
    elif not isinstance(jactimes, CVODEJacTimes):
        raise TypeError("'jactimes' must be type CVODEJacTimes.")
    else:

        if jactimes.setupfn:
            expected = (3 + with_userdata,)
            _ = _check_signature("jactimes.setupfn", jactimes.setupfn, expected)

        expected = (5 + with_userdata,)
        _ = _check_signature("jactimes.solvefn", jactimes.solvefn, expected)

    if jactimes and linsolver in direct:
        raise ValueError("'jactimes' is not compatible with direct linear"
                         f" solvers: {direct}.")
