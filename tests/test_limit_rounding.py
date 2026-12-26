"""A bus held exactly at a voltage limit is not past it, whichever way the last digit falls."""
import json

import numpy as np
import pandapower as pp
import pandas as pd
import pytest

import data_center_site_screening_electrisim as screening
import electrisim_sld as sld
import pandapower_electrisim as pe
from limit_check import above, below

A_DIGIT = 4e-16


def _net(upper=1.05, lower=0.95):
    """A grid over two parallel lines to a generator, each holding its bus's voltage."""
    net = pp.create_empty_network()
    b0, b1 = pp.create_bus(net, 110, name='B0', id='B0'), pp.create_bus(net, 110, name='B1', id='B1')
    pp.create_ext_grid(net, b0, vm_pu=lower, name='Grid', id='Grid')
    for n in ('L1', 'L2'):
        pp.create_line_from_parameters(net, b0, b1, 10, 0.12, 0.4, 9, 2.0, name=n, id=n)
    pp.create_load(net, b1, p_mw=20, q_mvar=5, name='Load', id='Load')
    pp.create_gen(net, b1, p_mw=10, vm_pu=upper, name='G', id='G')
    return net


def _voltage_violations(net):
    out = json.loads(pe.contingency_analysis(net, {'element_type': 'line', 'thermal_limits': 'false'}))
    return [(v['element'], v['severity']) for r in out['contingency_results'] for v in r['violations']]


@pytest.mark.parametrize('off', [-A_DIGIT, 0.0, A_DIGIT])
def test_a_contingency_study_does_not_flag_a_bus_at_the_limit(off):
    assert _voltage_violations(_net(1.05 + off, 0.95 + off)) == []


def test_it_still_flags_one_past_the_limit():
    assert _voltage_violations(_net(1.0501, 0.9499)) == [('Bus_B0', 'medium'), ('Bus_B1', 'medium')] * 2


@pytest.mark.parametrize('off', [-A_DIGIT, 0.0, A_DIGIT])
def test_nor_does_the_severity_turn_on_rounding(off):
    assert {s for _, s in _voltage_violations(_net(1.1 + off, 0.95))} == {'medium'}
    assert 'high' in {s for _, s in _voltage_violations(_net(1.101, 0.95))}


@pytest.mark.parametrize('off', [-A_DIGIT, 0.0, A_DIGIT])
def test_site_screening_does_not_flag_a_bus_at_the_limit(off):
    limits = dict(voltage_limits=True, thermal_limits=False, min_vm_pu=0.95, max_vm_pu=1.05, max_loading_percent=100.0)
    net = _net(1.05 + off, 0.95 + off)
    pp.runpp(net)
    assert screening._count_violations(net, **limits)[0] == 0
    net = _net(1.0501, 0.9499)
    pp.runpp(net)
    assert screening._count_violations(net, **limits)[0] == 2


@pytest.mark.parametrize('vm,issues', [(1.05 + A_DIGIT, []), (1.05, []), (1.0501, ['overvoltage']), (0.95 - A_DIGIT, []), (0.9499, ['undervoltage'])])
def test_the_network_check_does_not_flag_a_bus_at_the_limit(vm, issues):
    spec = {'buses': [{'id': 'A', 'vn_kv': 110}], 'external_grids': [{'id': 'G', 'bus': 'A', 'vm_pu': vm}]}
    net, _ = sld.build_network(spec)
    net.ext_grid['vm_pu'] = vm
    assert [v['issue'] for v in sld.solve(net)['summary']['voltage_issues']] == issues


def test_no_value_is_past_no_limit():
    v = pd.Series([np.nan, 1.05, 1.06, 0.94])
    assert above(v, 1.05).tolist() == [False, False, True, False]
    assert below(v, 0.95).tolist() == [False, False, False, True]
