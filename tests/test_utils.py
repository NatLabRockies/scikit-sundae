import time

import pytest
import numpy as np
import sksundae as sun


def test_expected_config():
    config = sun._cy_common.config

    assert config['SUNDIALS_INT_TYPE'] == 'int'
    assert config['SUNDIALS_FLOAT_TYPE'] == 'double'
    assert config['SUNDIALS_BLAS_LAPACK_ENABLED'] == 'True'
    assert config['SUNDIALS_SUPERLUMT_ENABLED'] == 'True'
    assert config['SUNDIALS_SUPERLUMT_THREAD_TYPE'] == 'OPENMP'


def test_rich_result():

    result = sun.utils.RichResult()
    assert result._order_keys == []
    assert repr(result) == 'RichResult()'

    class NewResult(sun.utils.RichResult):
        pass

    result = NewResult()
    assert repr(result) == 'NewResult()'

    class OrderedResult(sun.utils.RichResult):
        _order_keys = ['first', 'second']

    new = NewResult(second=None, first=None)
    ordered = OrderedResult(second=None, first=None)
    assert new.__dict__ == ordered.__dict__
    assert repr(new) != repr(ordered)


def test_rich_result_groups(tmp_path):

    class Group(sun.utils.RichResult):
        def _summary(self):
            return f"{self.t.size} found"

    class Result(sun.utils.RichResult):
        _order_keys = ['message', 't', 'group', 'missing']
        _group_types = {'group': Group}

    group = Group(t=np.array([1.0, 2.0]), i=np.array([[1], [-1]]))
    result = Result(
        message='Done.', t=np.linspace(0, 1, 5), group=group, missing=None
    )

    # groups print as a one-line summary
    assert 'group: 2 found' in repr(result)
    assert 'missing: None' in repr(result)

    # default summary lists the group's fields
    assert sun.utils.RichResult(a=1, b=2)._summary() == 'RichResult(a, b)'

    # flatten to dotted keys, keeping None values (stored as 'None')
    flat = result.to_dict()
    assert set(flat) == {'message', 't', 'group.t', 'group.i', 'missing'}

    # round trip through np.savez and np.load
    np.savez(tmp_path / 'result.npz', **flat)
    with np.load(tmp_path / 'result.npz') as data:
        loaded = Result.from_dict(data)

    assert loaded.message == 'Done.'
    assert loaded.missing is None
    assert isinstance(loaded.group, Group)
    np.testing.assert_array_equal(loaded.t, result.t)
    np.testing.assert_array_equal(loaded.group.t, group.t)
    np.testing.assert_array_equal(loaded.group.i, group.i)

    # groups without a registered type rebuild as RichResult
    loaded = sun.utils.RichResult.from_dict({'a': 1, 'b.c': 2})
    assert type(loaded.b) is sun.utils.RichResult
    assert loaded.a == 1 and loaded.b.c == 2


def test_format_float_10():
    from sksundae.utils._rich_result import _format_float_10

    assert _format_float_10(np.inf) == '       inf'
    assert _format_float_10(-np.inf) == '      -inf'
    assert _format_float_10(np.nan) == '       nan'

    assert _format_float_10(0.123456789) == ' 1.235e-01'
    assert _format_float_10(1.234567890) == ' 1.235e+00'
    assert _format_float_10(1234.567890) == ' 1.235e+03'


def test_timer():

    # invalid units
    with pytest.raises(ValueError):
        timer = sun.utils.Timer(units='fake')

    # basic
    def f():
        time.sleep(1e-3)
        return 0.0

    with sun.utils.Timer('success') as timer:
        _ = f()

    assert timer.name == 'success'
    assert timer.elapsed_time >= 0.0
    assert timer._converter['s'](3600.0) == 3600.0
    assert timer._converter['min'](3600.0) == 60.0
    assert timer._converter['h'](3600.0) == 1.0


def test_timeout():

    # initialization
    timeout = sun.utils.Timeout(1, name='TestTimeout', raise_exc=False)
    TimeoutExpiredError = type(timeout.exception)

    assert type(timeout.exception).__name__ == 'TimeoutExpiredError'
    assert str(timeout.exception) == 'TestTimeout exceeded 1.00 seconds.'

    # does not expire
    with sun.utils.Timeout(0.5, name='NoExpire') as timeout:
        time.sleep(0.01)

    assert timeout.expired is False

    # expires and raises exception
    with pytest.raises(TimeoutExpiredError, match='Timeout exceeded'):
        with sun.utils.Timeout(0.05):
            time.sleep(0.2)

    # expires but does not raise exception
    with sun.utils.Timeout(0.05, raise_exc=False) as timeout:
        time.sleep(0.2)

    assert timeout.expired is True

    # differentiate user interruptions
    with pytest.raises(KeyboardInterrupt):
        with sun.utils.Timeout(10.0, raise_exc=False) as timeout:
            raise KeyboardInterrupt

    assert timeout.expired is False
