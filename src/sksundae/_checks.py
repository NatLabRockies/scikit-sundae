"""Option checks shared by the IDA and CVODE solvers."""

from __future__ import annotations

from typing import Iterable
from numbers import Integral, Real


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
