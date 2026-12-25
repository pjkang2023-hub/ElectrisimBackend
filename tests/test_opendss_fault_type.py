"""
The fault type of the OpenDSS short circuit. Its window offers a three-, two- and single-phase fault, and the study
returned the three-phase current for all three.
"""
import json
import math

import pytest

from test_iec_neutral_resistor import RX, S_SC, _bus, _grid, _trafo
from test_line_z0_placeholder import _line

Z_GRID = 20 ** 2 / S_SC
Z1_GRID = complex(RX, 1) * Z_GRID / math.hypot(RX, 1)


def _run(client, quiet, rows, fault):
    params = {'typ': 'ShortCircuitOpenDss Parameters', 'fault': fault, 'frequency': 50, 'user_email': 't@t'}
    with quiet():
        out = json.loads(client.post('/', json={str(k): r for k, r in enumerate([params, *rows])}).get_data(as_text=True))
    assert not out.get('error'), out['error']
    return {r['name']: r for r in out['busbars']}, out


def _ka(client, quiet, rows, fault):
    return {n: r['ikss_ka'] for n, r in _run(client, quiet, rows, fault)[0].items()}


def _feeder(x0x='1', **line):
    # No capacitance: the hand calculation has none.
    return [_bus('a', 20), _bus('b', 20), _grid('a', x0x), {**_line(1, '0.3', '1.0'), 'c_nf_per_km': '0',
                                                           'c0_nf_per_km': '0.001', **line}]


@pytest.mark.parametrize('x0x', ['1', '3'])
def test_each_fault_type_is_the_hand_calculation(client, quiet, x0x):
    x0 = float(x0x) * Z1_GRID.imag
    z1 = {'a': Z1_GRID, 'b': Z1_GRID + 10 * complex(0.1, 0.35)}
    z0 = {'a': complex(0.1 * x0, x0), 'b': complex(0.1 * x0, x0) + 10 * complex(0.3, 1.0)}
    v = 20 / math.sqrt(3)
    want = {'3ph': lambda b: v / abs(z1[b]), '2ph': lambda b: 20 / abs(2 * z1[b]),
            '1ph': lambda b: 3 * v / abs(2 * z1[b] + z0[b])}
    for fault, formula in want.items():
        got = _ka(client, quiet, _feeder(x0x), fault)
        for bus in 'ab':
            assert got[bus] == pytest.approx(formula(bus), rel=2e-3), (fault, bus)


def test_peak_and_thermal_follow_the_fault_type(client, quiet):
    rows, out = _run(client, quiet, _feeder(), '1ph')
    for r in rows.values():
        assert r['ip_ka'] == pytest.approx(1.8 * math.sqrt(2) * r['ikss_ka'], rel=1e-4)
        assert r['ith_ka'] == pytest.approx(r['ikss_ka'], rel=1e-6)
    assert out['study_params']['fault_type'] == '1ph'


def test_behind_an_unearthed_winding_an_earth_fault_draws_next_to_nothing(client, quiet):
    rows = lambda group: [_bus('a', 20), _bus('b', 0.4), _grid('a'),                       # noqa: E731
                          _trafo('a', 'b', 20, 0.4, 1, 6, 1, group)]
    three, earth = _ka(client, quiet, rows('Dyn'), '3ph'), _ka(client, quiet, rows('Dyn'), '1ph')
    assert earth['b'] == pytest.approx(three['b'], rel=0.1)          # earthed star behind a delta
    floating = _ka(client, quiet, rows('YNd'), '1ph')
    assert floating['b'] < 0.01 * three['b']
    assert _ka(client, quiet, rows('YNd'), '2ph')['b'] == pytest.approx(math.sqrt(3) / 2 * three['b'], rel=0.01)


def test_a_second_grid_has_its_own_zero_sequence(client, quiet):
    second = {**_grid('b', '3'), 'name': 'grid2', 'id': 'cell-grid2', 'userFriendlyName': 'Grid 2'}
    far = {**_line(1, '0.3', '1.0'), 'length_km': '1000', 'c_nf_per_km': '0', 'c0_nf_per_km': '0.001'}
    got = _ka(client, quiet, [_bus('a', 20), _bus('b', 20), _grid('a', '1'), second, far], '1ph')
    x0 = 3 * Z1_GRID.imag
    assert got['b'] == pytest.approx(3 * 20 / math.sqrt(3) / abs(2 * Z1_GRID + complex(0.1 * x0, x0)), rel=0.02)
    assert got['a'] > 1.3 * got['b']


def test_the_placeholder_note_comes_with_an_earth_fault_only(client, quiet):
    rows = _feeder(r0_ohm_per_km='0.1', x0_ohm_per_km='0.1')
    note, = _run(client, quiet, rows, '1ph')[1]['warnings']
    assert '1 of 1 lines has (Feeder 1) no zero-sequence data' in note and 'too high' in note
    assert not _run(client, quiet, rows, '3ph')[1].get('warnings')
    assert not _run(client, quiet, _feeder(), '1ph')[1].get('warnings')
