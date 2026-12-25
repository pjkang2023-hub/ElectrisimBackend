"""Contingency study: generator reactive limits are on by default, as ETAP's are."""
import json

import pandapower as pp

import pandapower_electrisim as pe


def _net():
    # Elements carry an id, as the diagram's do: the results are keyed by it.
    # A grid feeding a load over two parallel lines, and a generator at the
    # load holding 1.0 pu with only 5 Mvar to give: losing a line needs more.
    net = pp.create_empty_network()
    b0, b1 = pp.create_bus(net, 110, name='B0', id='B0'), pp.create_bus(net, 110, name='B1', id='B1')
    pp.create_ext_grid(net, b0, vm_pu=1.0, name='Grid', id='Grid')
    for n in ('L1', 'L2'):
        pp.create_line_from_parameters(net, b0, b1, 40, 0.12, 0.4, 9, 0.6, name=n, id=n)
    pp.create_load(net, b1, p_mw=60, q_mvar=30, name='Load', id='Load')
    pp.create_gen(net, b1, p_mw=20, vm_pu=1.0, min_q_mvar=-5, max_q_mvar=5, name='G', id='G')
    return net


def _bus1_vm(result, outage):
    case = next(c for c in result['contingency_results'] if outage in c['description'])
    return min(b['vm_pu'] for b in case['bus_results'] if b['vm_pu'] is not None)


def test_q_limits_on_by_default():
    on = json.loads(pe.contingency_analysis(_net(), {'element_type': 'line'}))
    off = json.loads(pe.contingency_analysis(_net(), {'element_type': 'line', 'q_limits': 'false'}))
    assert on['summary']['q_limits_enforced'] is True
    assert off['summary']['q_limits_enforced'] is False
    # Held at 5 Mvar the generator can't keep its bus at 1.0 pu after an outage.
    assert _bus1_vm(off, 'L1') > 0.999
    assert _bus1_vm(on, 'L1') < _bus1_vm(off, 'L1') - 0.005


def _unsupported(max_q):
    # 60 MW and 30 Mvar at the end of a long line: without the generator's Q there is no load flow.
    net = _net()
    net.line['length_km'] = 200.0
    net.gen['max_q_mvar'] = max_q
    net.gen['min_q_mvar'] = -max_q
    net.load['p_mw'], net.load['q_mvar'] = 90.0, 60.0
    return net


def test_a_base_case_beyond_its_limits_runs_without_them_and_says_so():
    """It stopped at "Power Flow nr did not converge", with no word of the limits."""
    result = json.loads(pe.contingency_analysis(_unsupported(5), {'element_type': 'line'}))
    assert 'error' not in result
    assert result['summary']['q_limits_enforced'] is False
    assert len(result['contingency_results']) == 2
    note, = [w for w in result['warnings'] if 'reactive limits' in w]
    assert '1 generator is outside: G at bus B1 (' in note and 'limit 5)' in note


def test_limits_the_generators_can_keep_are_enforced_without_a_warning():
    result = json.loads(pe.contingency_analysis(_net(), {'element_type': 'line'}))
    assert result['summary']['q_limits_enforced'] is True and 'warnings' not in result


def test_a_base_case_that_fails_without_limits_too_is_an_error():
    net = _unsupported(5)
    net.load['p_mw'] = 5000.0
    assert 'did not converge' in json.loads(pe.contingency_analysis(net, {'element_type': 'line'}))['error']


def test_the_request_sets_the_frequency(monkeypatch):
    """It ran at 50 Hz whatever the network: line charging a sixth low on a 60 Hz one."""
    import app
    seen = []
    monkeypatch.setattr(pe, 'contingency_analysis', lambda net, params: seen.append(net.f_hz) or json.dumps({}))
    monkeypatch.setattr(pe, 'create_busbars', lambda *a, **k: {})
    monkeypatch.setattr(pe, 'create_other_elements', lambda *a, **k: None)
    for extra in ({}, {'frequency': '60'}):
        app.app.test_client().post('/', json={'0': {'typ': 'ContingencyAnalysisPandaPower Parameters', **extra}})
    assert seen == [50.0, 60.0]
