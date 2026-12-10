# scikit-SUNDAE Changelog

## [Unreleased](https://github.com/NatLabRockies/scikit-sundae)

### New Features
- Add quadrature integration with `quad=IDAQuad/CVODEQuad` and `q0` input to solve methods ([#66](https://github.com/NatLabRockies/scikit-sundae/pull/66))
- Group events outputs (e.g., `i`, `t`, `y`, etc.) into `events` container in results ([#65](https://github.com/NatLabRockies/scikit-sundae/pull/65))
- Add build option that includes line tracing; setup with `codecov` ([#62](https://github.com/NatLabRockies/scikit-sundae/pull/62))

### Optimizations
- Combine `normal_solve` and `onestep_solve` into one method; use doubled buffer with onestep ([#65](https://github.com/NatLabRockies/scikit-sundae/pull/65))

### Bug Fixes
- Make sure events tracking reset when solvers re-initialize via `init_step` or `solve` ([#65](https://github.com/NatLabRockies/scikit-sundae/pull/65))
- Using `min_step` when using the default `max_step` no longer throws an error ([#63](https://github.com/NatLabRockies/scikit-sundae/pull/63)) 

### Breaking Changes
None.

### Chores
- Update solver docstrings to use automatic reference numbering instead of hard-coded ([#67](https://github.com/NatLabRockies/scikit-sundae/pull/67))
- Compile against IDAS/CVODES instead of base IDA/CVODE to prep for sensitivities ([#64](https://github.com/NatLabRockies/scikit-sundae/pull/64))
- Refactor `_check_options` functions to use new `_check` module with generalized error checks ([#63](https://github.com/NatLabRockies/scikit-sundae/pull/63))
- Update `switcher.json` (latest dev and stable docs) for new `v1.2.0` release ([#61](https://github.com/NatLabRockies/scikit-sundae/pull/61))

## [v1.2.0](https://github.com/NatLabRockies/scikit-sundae/tree/v1.2.0)

### New Features
- Allow builds against newest SUNDIALS v7.9, use in CI/RTD workflows ([#56](https://github.com/NatLabRockies/scikit-sundae/pull/56))
- Move to newest SUNDIALS v7.8 for CI builds/tests ([#54](https://github.com/NatLabRockies/scikit-sundae/pull/54))
- Add `Timer` and `Timeout` utils to profile and limit execution times ([#53](https://github.com/NatLabRockies/scikit-sundae/pull/53))
- Move to newest SUNDIALS v7.7 for CI builds/tests ([#52](https://github.com/NatLabRockies/scikit-sundae/pull/52))
- Move to newest SUNDIALS v7.6 for CI builds/tests ([#44](https://github.com/NatLabRockies/scikit-sundae/pull/44))
- Custom `__reduce__` methods, allowing solvers to be serialized ([#38](https://github.com/NatLabRockies/scikit-sundae/pull/38))

### Optimizations
- Remove numpy buffers in favor of no-copy shared-memory `svec2np` functionality ([#58](https://github.com/NatLabRockies/scikit-sundae/pull/58))

### Bug Fixes
- Normalize exceptions before raising in `_pyerr_handler` to resolve `cibuildwheel` test issues ([#60](https://github.com/NatLabRockies/scikit-sundae/pull/60))
- Namespace overlap for `TimeoutError` fixed by rename to `TimeoutExpiredError` ([#57](https://github.com/NatLabRockies/scikit-sundae/pull/57))
- Address memory leak with raised exceptions caused by persisting solver/data objects ([#51](https://github.com/NatLabRockies/scikit-sundae/pull/51))
- Fixes issue where `jacfn` is ignored when using `sparse` linear solver ([#48](https://github.com/NatLabRockies/scikit-sundae/pull/48))
- Ensures exception propagations work correctly with numpy 2.4 release ([#41](https://github.com/NatLabRockies/scikit-sundae/pull/41))

### Breaking Changes
- User defined callables take in read-only arrays, besides designated outputs ([#58](https://github.com/NatLabRockies/scikit-sundae/pull/58))
- Drop support for Python 3.10, reaches end of life in October 2026 ([#57](https://github.com/NatLabRockies/scikit-sundae/pull/57))

### Chores
- Update workflows to use Python 3.15 as newest to prep for v1.2.0 release ([#59](https://github.com/NatLabRockies/scikit-sundae/pull/59))
- Fix typos in solver docstrings, use global coverage ignores in `pyproject.toml` ([#55](https://github.com/NatLabRockies/scikit-sundae/pull/55))
- Move to using `ruff` for linting and start tracking `Cython` addition issue ([#45](https://github.com/NatLabRockies/scikit-sundae/pull/45))
- Make GitHub hyperlinks reference new org name `NREL` -> `NatLabRockies` ([#42](https://github.com/NatLabRockies/scikit-sundae/pull/42))
- Allow single backticks for sphinx inline code (`default_role = 'literal'`) ([#40](https://github.com/NatLabRockies/scikit-sundae/pull/40))
- Rebrand NREL to NLR, and include name change for Alliance as well ([#39](https://github.com/NatLabRockies/scikit-sundae/pull/39))

## [v1.1.0](https://github.com/NatLabRockies/scikit-sundae/tree/v1.1.0)

### New Features
- Enforce constraints when `**LSSparseDQJac` funcs are used ([#32](https://github.com/NatLabRockies/scikit-sundae/pull/32))
- Drop Python 3.9 and add support for 3.14 in tests/release ([#31](https://github.com/NatLabRockies/scikit-sundae/pull/31))
- Move to newest SUNDIALS v7.5 for CI builds/tests ([#30](https://github.com/NatLabRockies/scikit-sundae/pull/30))
- Add version warning banner to docs for dev and older releases ([#28](https://github.com/NatLabRockies/scikit-sundae/pull/28]))
- Move to newest SUNDIALS v7.4 for CI builds/tests ([#23](https://github.com/NatLabRockies/scikit-sundae/pull/23))
- Move to newest SUNDIALS v7.3 for CI builds/tests ([#16](https://github.com/NatLabRockies/scikit-sundae/pull/16))
- Add `reduce_bandwidth` function to help restructure sparse problems ([#15](https://github.com/NatLabRockies/scikit-sundae/pull/15))
- Implement interfaces for Jacobian-vector products ([#13](https://github.com/NatLabRockies/scikit-sundae/pull/13))
- Allow preconditioning for iterative solvers ([#12](https://github.com/NatLabRockies/scikit-sundae/pull/12))
- Enable OpenBLAS-linked LAPACK linear solvers ([#11](https://github.com/NatLabRockies/scikit-sundae/pull/11))
- Add iterative linear solvers to IDA and CVODE ([#10](https://github.com/NatLabRockies/scikit-sundae/pull/10))
- Allow `numpy` types in options checks for both `CVODE` and `IDA` ([#8](https://github.com/NatLabRockies/scikit-sundae/pull/8))
- Expose linear solver option that uses SuperLU_MT ([#6](https://github.com/NatLabRockies/scikit-sundae/pull/6))
- New `jacband` module for support finding sparsity/bandwidth ([#6](https://github.com/NatLabRockies/scikit-sundae/pull/6))
- Custom `sparseDQJac` routines available by supplying `sparsity` ([#6](https://github.com/NatLabRockies/scikit-sundae/pull/6))
- Changed signature inspections to support decorated `jit` functions ([#3](https://github.com/NatLabRockies/scikit-sundae/pull/3))

### Optimizations
- Use `np.testing` where possible in tests for more informative fail statements ([#14](https://github.com/NatLabRockies/scikit-sundae/pull/14))
- Updates to be compliant with Cython deprecations of `IF/ELIF/ELSE` and `DEF` ([#5](https://github.com/NatLabRockies/scikit-sundae/pull/5))
- Use single-line memory views and pointer addressing for `np2ptr` and `np2smat` ([#5](https://github.com/NatLabRockies/scikit-sundae/pull/5))
- Use `micromamba` instead of `miniconda` in CI ([#3](https://github.com/NatLabRockies/scikit-sundae/pull/3))

### Bug Fixes
- Move to `cibuildwheel` for releases due to segfaults on Linux ([#33](https://github.com/NatLabRockies/scikit-sundae/pull/33))
- Fixed import typo in docstring examples for `RichResult` ([#29](https://github.com/NatLabRockies/scikit-sundae/pull/29))
- Resolve exception propagation consistently for Cython v3.1 and up ([#20](https://github.com/NatLabRockies/scikit-sundae/pull/20))
- Fix memory leak when `init_step` is repeatedly called in `CVODE` and `IDA` ([#19](https://github.com/NatLabRockies/scikit-sundae/pull/19))
- Add `sign_y` terms and default to `np.float64` for floating type in `j_pattern` ([#7](https://github.com/NatLabRockies/scikit-sundae/pull/7))

### Breaking Changes
None.

## [v1.0.0](https://github.com/NatLabRockies/scikit-sundae/tree/v1.0.0)
This is the first official release of scikit-SUNDAE. Main features/capabilities are listed below.

### Features
- Python errors can be propagated through Cython wrappers
- Implicit differential algebraic (IDA) solver for differential algebraic equations (DAEs)
- C-based variable-coeffecients ordinary differential equations (CVODE) solver
- Events functions with scipy-like API, including "terminal" and "direction" options
- Dense and banded linear solver options in both IDA and CVODE
- Option for user-supplied Jacobian function in both IDA and CVODE
- scipy-like `RichResult` output containers

### Notes
- Tests check solutions against C programs
- Source/binary distributions available on [PyPI](https://pypi.org/project/scikit-sundae)
- Documentation available on [Read the Docs](https://scikit-sundae.readthedocs.io/)
