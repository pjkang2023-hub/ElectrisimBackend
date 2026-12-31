"""An outage that leaves a part of the network on its own generator: cut off, or kept running (keep_islands)."""
import json

import pandapower as pp
import pytest

import pandapower_electrisim as pe


def _net(load_mw=4.0, second=False, load_at_c=True):
    """Grid - a = b - c, the generator and its load at c: losing line bc leaves c on its own."""
    net = pp.create_empty_network()
    a, b, c, d = (pp.create_bus(net, 20.0, name=n, id=n) for n in 'abcd')
    pp.create_ext_grid(net, a)
    for name, x, y in (('ab', a, b), ('bc', b, c), ('cd', c, d)):
        pp.create_line_from_parameters(net, x, y, 1.0, 0.1, 0.3, 10.0, 0.6, name=name)
    net.line['id'] = net.line['name']
    pp.create_load(net, b, 5.0, 1.0)
    if load_at_c:
        pp.create_load(net, d, load_mw, 1.0)
    pp.create_gen(net, c, 3.0, vm_pu=1.0, sn_mva=6.0, max_p_mw=6.0, min_p_mw=0.0, name='G1')
    if second:
        pp.create_gen(net, d, 1.0, vm_pu=1.0, sn_mva=2.0, max_p_mw=2.0, min_p_mw=0.0, name='G2')
    return net


def _case(net, name='Line_bc', **study):
    out = json.loads(pe.contingency_analysis(net, {'element_type': 'line', **study}))
    return next(c for c in out['contingency_results'] if c['name'] == name)


def _live(case):
    return {b['name'] for b in case['bus_results'] if b['vm_pu'] is not None and b['vm_pu'] == b['vm_pu']}


def test_cut_off_unless_asked_for():
    case = _case(_net())
    assert _live(case) == {'a', 'b'} and case['own_islands'] == []
    assert case['lost_load_mw'] == pytest.approx(4.0)


def test_runs_on_its_generator():
    case = _case(_net(), keep_islands='true')
    assert _live(case) == {'a', 'b', 'c', 'd'} and case['lost_load_mw'] == 0
    island, = case['own_islands']
    assert island['p_mw'] == pytest.approx(4.0, abs=0.05) and island['p_before_mw'] == pytest.approx(3.0)
    assert island['within_limits'] and island['generator'] == 'G1 at bus c'
    assert [v['severity'] for v in case['violations'] if v['type'] == 'island'] == ['medium']


def test_its_generators_share_the_load_by_rating():
    net = _net(second=True)
    case = _case(net, keep_islands='true')
    assert case['own_islands'][0]['p_mw'] == pytest.approx(4.0, abs=0.05)
    assert case['own_islands'][0]['generator'] == 'G1 at bus c and 1 more'
    flow = next(l for l in case['line_results'] if l['name'] == 'cd')
    assert flow['p_from_mw'] == pytest.approx(3.0, abs=0.02)        # G2 gives a quarter of the 4 MW drawn beside it


def test_more_than_it_can_carry_is_said():
    case = _case(_net(load_mw=9.0), keep_islands='true')
    assert not case['own_islands'][0]['within_limits']
    row = next(v for v in case['violations'] if v['type'] == 'island')
    assert row['severity'] == 'high' and 'beyond the 6 MW limit of G1' in row['description']


def test_the_grid_side_is_unchanged():
    off, on = _case(_net()), _case(_net(), keep_islands='true')
    volts = lambda c: {b['name']: b['vm_pu'] for b in c['bus_results'] if b['name'] in 'ab'}
    assert volts(on) == pytest.approx(volts(off), abs=1e-9)


def test_a_machine_at_no_power_carries_nothing():
    """A synchronous condenser: ETAP counts the 118-bus network's buses 73 and 112 as lost with theirs."""
    net = _net()
    net.gen['p_mw'] = 0.0
    case = _case(net, keep_islands='true')
    assert _live(case) == {'a', 'b'} and case['own_islands'] == [] and case['lost_load_mw'] == pytest.approx(4.0)
