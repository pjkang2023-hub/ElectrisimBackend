"""The reason an optimal power flow without a solution gives (opf_no_solution.py)."""
import pandapower as pp
import pytest
from pandapower.auxiliary import OPFNotConverged

import opf_no_solution


def _net(p_mw=20.0, vmax=1.05, loading=100.0):
    """A 110 kV grid, a line and a load."""
    net = pp.create_empty_network()
    a, b = (pp.create_bus(net, 110.0, name=n, min_vm_pu=0.95, max_vm_pu=vmax) for n in 'ab')
    pp.create_ext_grid(net, a, min_p_mw=-1e3, max_p_mw=1e3, min_q_mvar=-1e3, max_q_mvar=1e3)
    pp.create_line_from_parameters(net, a, b, 5.0, 0.06, 0.4, 9.0, 0.6, max_loading_percent=loading, name='L')
    pp.create_load(net, b, p_mw, 5.0)
    pp.create_poly_cost(net, 0, 'ext_grid', cp1_eur_per_mw=1.0)
    return net


def _solve(net):
    pp.runopp(net, verbose=False, suppress_warnings=True, init='flat')


def _label(table, i):
    return f'{table}-{i}'


def test_names_the_overloaded_line():
    net = _net(p_mw=80.0, loading=60.0)
    before = net.line.copy()
    with pytest.raises(OPFNotConverged):
        _solve(net)
    text = opf_no_solution.reason(net, _solve, _label)
    assert 'the loading limits of lines and transformers' in text and 'line line-0' in text
    assert 'the voltage limits' not in text
    assert net.line.equals(before)                      # looked for on copies


def test_names_the_buses_a_voltage_band_shuts_out():
    net = _net(p_mw=80.0)
    net.bus['min_vm_pu'], net.bus['max_vm_pu'] = 0.9999, 1.0
    with pytest.raises(OPFNotConverged):
        _solve(net)
    text = opf_no_solution.reason(net, _solve, _label)
    assert 'the voltage limits' in text and 'bus-' in text


def test_says_when_the_active_power_limits_are_the_reason():
    net = _net()
    net.ext_grid['max_p_mw'] = 15.0
    with pytest.raises(OPFNotConverged):
        _solve(net)
    assert opf_no_solution.reason(net, _solve, _label).startswith('The active power limits leave no solution')


def test_says_when_no_limit_is_the_reason():
    net = _net(p_mw=5000.0)                             # beyond what the line can carry at any voltage
    net.ext_grid[['min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar']] = [-1e6, 1e6, -1e6, 1e6]
    assert 'the limits are not the reason' in opf_no_solution.reason(net, _solve, _label)


def test_a_large_network_is_left_alone(monkeypatch):
    monkeypatch.setattr(opf_no_solution, 'MAX_BUSES', 1)
    assert opf_no_solution.reason(_net(), _solve, _label) == ''
