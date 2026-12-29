"""
The start an AC OPF gets after the usual ones have failed (opf_wider_start.py).

The request is the Icelandic network with its series capacitor merged into the next line, captured for the ETAP
comparison (electrisim-bench). From the load flow and from the middle of the limits the solver stops short on it at
an upper voltage limit of 1.1 pu; at 1.099 it solves, so there is a solution.
"""
import gzip
import json
import os

import pytest

import opf_wider_start

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def starts(monkeypatch):
    """Which AC OPFs were given the wider start."""
    seen, original = [], opf_wider_start.wider_start

    def counted():
        seen.append(1)
        return original()
    monkeypatch.setattr(opf_wider_start, 'wider_start', counted)
    return seen


def _iceland():
    with gzip.open(os.path.join(HERE, 'reference', 'iceland_merged.opf_payload.json.gz'), 'rt', encoding='utf-8') as fh:
        return json.load(fh)


def _rows(p, typ):
    return [v for v in p.values() if isinstance(v, dict) and str(v.get('typ', '')).startswith(typ)]


def _post(client, quiet, p):
    with quiet():
        return json.loads(client.post('/', json=p).get_data(as_text=True))


def test_iceland_solves_inside_its_limits(client, quiet, starts):
    p = _iceland()
    out = _post(client, quiet, p)
    assert not out.get('error'), out
    assert starts == [1]
    assert out['total_cost'] == pytest.approx(7183.89, abs=0.01)
    limits = {v['name']: (float(v.get('min_vm_pu') or 0.9), float(v.get('max_vm_pu') or 1.1)) for v in _rows(p, 'Bus')}
    checked = 0
    for b in out['busbars']:
        name = b['name'] if b['name'] in limits else 'cell:' + str(b.get('id'))
        if name in limits:
            low, high = limits[name]
            assert low - 1e-4 <= b['vm_pu'] <= high + 1e-4, b
            checked += 1
    assert checked == len(limits)


def test_same_solution_as_a_neighbouring_limit(client, quiet, starts):
    """Where the usual starts do solve it, just below 1.1 pu, the cost is a little higher: the limits are tighter."""
    p = _iceland()
    for v in _rows(p, 'Bus'):
        v['max_vm_pu'] = '1.099'
    out = _post(client, quiet, p)
    assert not starts
    assert 7183.89 < out['total_cost'] < 7186


def test_no_solution_stays_none(client, quiet, starts):
    """More load than every source together: the last start finds nothing either, and it is an error."""
    p = _iceland()
    for v in _rows(p, 'Load'):
        v['p_mw'] = str(float(v['p_mw']) * 50)
    out = _post(client, quiet, p)
    assert starts == [1]
    assert out.get('error')


def test_only_the_start_differs():
    """The problem solved last is the one given; outside wider_start() the solver is pandapower's own."""
    import numpy as np
    calls = []

    def solver(f, x0, A, l, u, low, high, *rest):
        calls.append((list(x0), list(low), list(high)))
        return {'eflag': len(calls) != 2, 'x': np.array([9.0, 9.0])}
    pips = opf_wider_start._pips(solver)
    opf_wider_start._state.voltages = slice(1, 2)
    given = (None, np.zeros(2), None, None, None, np.array([0.0, 0.9]), np.array([5.0, 1.1]))
    pips(*given)
    assert calls == [([0, 0], [0, 0.9], [5, 1.1])]
    calls.clear()
    with opf_wider_start.wider_start():                        # the second solve fails: on to the next width
        assert pips(*given)['eflag']
    assert [c[1][1] for c in calls] == pytest.approx([0.89, 0.9, 0.85, 0.9])
    assert [c[2][1] for c in calls] == pytest.approx([1.11, 1.1, 1.15, 1.1])
    assert calls[-1] == ([9, 9], [0, 0.9], [5, 1.1])
