from __future__ import annotations

from typing import Self
from collections import defaultdict

import numpy as np


# RichResult and its formatters are modified copies from scipy._lib._util
class RichResult:
    """Output container with pretty printing."""

    _order_keys = []
    _group_types = {}

    def __init__(self, **kwargs) -> None:
        """
        A container class based off the `_RichResult` class in the `scipy`
        library. It combines a series of formatting functions to make the
        printed 'repr' easy to read. Use this class directly by passing in
        any number of keyword arguments, or use it as a base class to have
        custom classes for different result types.

        Inheriting classes should define the class attribute `_order_keys`
        which is a list of strings that defines how output fields are sorted
        when an instance is printed.

        Values can also be other `RichResult` instances to group related
        fields. Groups print as a one-line summary in their parent, and are
        flattened to dotted keys (e.g., 'group.k') by `to_dict`. Inheriting
        classes can map group names to their classes in `_group_types` so
        that `from_dict` rebuilds the correct type.

        Parameters
        ----------
        **kwargs : dict, optional
            User-specified keyword arguments. Any number of arguments can be
            given as input. The class simply stores the key/value pairs, makes
            them accessible as attributes, and provides pretty printing.

        Examples
        --------
        The example below demonstrates how to define the `_order_keys` class
        attribute for custom sorting. If arguments are not in the list, they
        are placed at the end based on the order they were given. Note that
        `_order_keys` only provides sorting support and that no errors are
        raised if an argument is not present, e.g., `third` below.

        .. code-block:: python

            class CustomGroup(RichResult):
                _order_keys = ['x', 'y']

            class CustomResult(RichResult):
                _order_keys = ['first', 'second', 'third', 'group']
                _group_types = {'group': CustomGroup}

            result = CustomResult(
                second=None,
                last=None,
                first=None,
                group=CustomGroup(y=None, x=None),
            )
            print(result)

        `RichResult` can also be used directly, without any custom sorting.
        Arguments will print based on the order they were input. Instances will
        still have a fully formatted 'repr', including formatted arrays.

        .. code-block:: python

            import numpy as np

            t = np.linspace(0, 1, 1000)
            y = np.random.rand(1000, 5)

            y[0] = np.inf
            y[-1] = np.nan

            result = RichResult(message='Example.', status=0, t=t, y=y)
            print(result)

        After initialization, all key/value pairs are accessible as instance
        attributes.

        .. code-block:: python

            result = RichResult(a=10, b=20, c=30)

            print(result.a*(result.b + result.c))

        """
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __repr__(self):
        order_keys = getattr(self, '_order_keys')

        def key(item):
            try:
                return order_keys.index(item[0].lower())
            except ValueError:  # item not in list, move to end
                return np.inf

        def sorter(d):
            return sorted(d.items(), key=key)

        if self.__dict__.keys():
            return '\n' + _format_dict(self.__dict__, sorter=sorter) + '\n'
        else:
            return type(self).__name__ + '()'

    def _summary(self) -> str:
        """One-line summary used when nested inside another result."""
        order_keys = getattr(self, '_order_keys')

        def key(item):
            try:
                return order_keys.index(item[0].lower())
            except ValueError:  # item not in list, move to end
                return np.inf

        def sorter(d):
            return sorted(d.items(), key=key)

        sorted_items = [k for k, _ in sorter(self.__dict__)]

        return type(self).__name__ + '(' + ', '.join(sorted_items) + ')'

    def to_dict(self) -> dict:
        """
        Flatten the result into a dictionary, e.g., to save with `np.savez`.
        Nested results use dotted keys (e.g., 'group.k'), and None values
        are converted to the string `'None'`. The flattening only goes one level
        deep for nested results.

        Returns
        -------
        flat : dict
            Flattened key/value pairs.

        """
        flat = {}
        for k, v in self.__dict__.items():
            if isinstance(v, RichResult):
                for kk, vv in v.to_dict().items():
                    flat[k + '.' + kk] = vv

            else:
                flat[k] = 'None' if v is None else v

        return flat

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """
        Rebuild a result from `to_dict` output, e.g., loaded with `np.load`.
        Keys in `_order_keys` that are missing from 'd' are set to None. Any
        string `'None'` is converted back to `None`.

        Parameters
        ----------
        d : dict or Mapping
            Flattened key/value pairs, with dotted keys for nested results. The
            nesting is expected to be only one level deep.

        Returns
        -------
        result : Self
            An instance of the calling class.

        """
        groups = defaultdict(dict)
        kwargs = dict.fromkeys(cls._order_keys)

        for k, v in dict(d).items():
            if isinstance(v, np.ndarray) and v.ndim == 0:
                v = v.item()  # np.load returns scalars as 0-d arrays

            name, _, subkey = k.partition('.')
            if subkey:
                groups[name][subkey] = v
            else:
                kwargs[k] = None if (isinstance(v, str) and v == 'None') else v

        for name, subdict in groups.items():
            group_type = cls._group_types.get(name, RichResult)
            kwargs[name] = group_type.from_dict(subdict)

        return cls(**kwargs)


def _indenter(s, n=0):
    """Ensures lines after the first are indented by the specified amount."""
    split = s.split('\n')
    return ('\n' + ' ' * n).join(split)


def _format_float_10(x):
    """Returns string representation of floats with exactly ten characters."""
    if np.isposinf(x):
        return '       inf'
    elif np.isneginf(x):
        return '      -inf'
    elif np.isnan(x):
        return '       nan'
    return np.format_float_scientific(x, precision=3, pad_left=2, unique=False)


def _format_dict(d, n=0, mplus=1, sorter=None):
    """Pretty printer for dictionaries."""
    if isinstance(d, dict):
        m = max(map(len, list(d.keys()))) + mplus  # width to print keys

        # indent and format each value... + 2 for ': '
        line_items = []
        for k, v in sorter(d):
            formatted_v = _indenter(
                _format_dict(v, m + n + 2, 0, sorter), m + 2
            )
            line_items.append(k.rjust(m) + ': ' + formatted_v)

        output_str = '\n'.join(line_items)

    elif isinstance(d, RichResult):
        output_str = d._summary()

    else:
        with np.printoptions(
            linewidth=76 - n,
            edgeitems=2,
            threshold=12,
            formatter={'float_kind': _format_float_10},
        ):
            output_str = str(d)

    return output_str
