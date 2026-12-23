# -*- coding: utf-8 -*-
"""
Constant-impedance and constant-current loads sharing a bus: each its own, against the bus worked by hand
(V = E - Z conj(S(V) / V), iterated), and the sources' power against the network's balance.

pandapower took the plain mean of a bus's load percentages, by count, for the bus's whole demand, and gave a source
beside such a load the load's power at 1 pu for its own.
"""
import math

import pandapower as pp
import pytest

import pandapower_electrisim  # noqa: F401 - installs pf_zip_loads
import motor_starting_electrisim as ms

VN, R, X = 20.0, 1.0, 4.0        # kV, ohm
Z100 = dict(const_z_p_percent=100, const_z_q_percent=100)
I100 = dict(const_i_p_percent=100, const_i_q_percent=100)


def _net(e=1.0):
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, VN), pp.create_bus(net, VN)
    pp.create_ext_grid(net, a, vm_pu=e)
    pp.create_line_from_parameters(net, a, b, 1.0, R, X, 0, 10.0)
    return net, a, b


def _hand(s_p=0j, s_i=0j, s_z=0j, e=1.0):
    """|V| pu behind R + jX, of constant power, current and impedance parts, each its MVA at 1 pu."""
    v = complex(e * VN)
    for _ in range(500):
        u = abs(v) / VN
        v = e * VN - complex(R, X) * ((s_p + s_i * u + s_z * u * u) / v).conjugate()
    return abs(v) / VN


def _balance(net):
    """What the sources give less what the elements and branches take."""
    out = []
    for c in ('p_mw', 'q_mvar'):
        loss = net.res_line['pl_mw' if c == 'p_mw' else 'ql_mvar'].sum()
        gen = net.res_ext_grid[c].sum() + (net.res_gen[c].sum() if len(net.gen) else 0) \
            + (net.res_sgen[c].sum() if len(net.sgen) else 0)
        out.append(gen - net.res_load[c].sum() - loss)
    return out


CASES = {
    'z beside p': ([(3 + 1j, Z100), (9 + 3j, {})], 0j),
    'p split in two changes nothing': ([(3 + 1j, Z100), (4 + 1j, {}), (5 + 2j, {})], 0j),
    'i beside p': ([(6 + 2j, I100), (6 + 2j, {})], 0j),
    'z, i and p': ([(3 + 1j, Z100), (4 + 1j, I100), (5 + 2j, {})], 0j),
    'z beside a static generator': ([(12 + 4j, Z100)], 5 + 0j),
    'z beside generation equal to it': ([(12 + 4j, Z100)], 12 + 4j),
    'percentages of p and q apart': ([(8 + 4j, dict(const_z_p_percent=100, const_i_q_percent=50)), (4 + 0j, {})], 0j),
}


@pytest.mark.parametrize('algorithm', ['nr', 'bfsw'])
@pytest.mark.parametrize('case', CASES)
def test_each_load_is_its_own(case, algorithm):
    loads, s_gen = CASES[case]
    net, _, b = _net(1.04)
    s_p, s_i, s_z = -s_gen, 0j, 0j
    for s, dep in loads:
        pp.create_load(net, b, s.real, s.imag, **dep)
        z = complex(s.real * dep.get('const_z_p_percent', 0), s.imag * dep.get('const_z_q_percent', 0)) / 100
        i = complex(s.real * dep.get('const_i_p_percent', 0), s.imag * dep.get('const_i_q_percent', 0)) / 100
        s_p, s_i, s_z = s_p + s - z - i, s_i + i, s_z + z
    if s_gen:
        pp.create_sgen(net, b, s_gen.real, s_gen.imag)
    pp.runpp(net, algorithm=algorithm, max_iteration=100)
    assert net.res_bus.at[b, 'vm_pu'] == pytest.approx(_hand(s_p, s_i, s_z, 1.04), abs=1e-7)
    assert _balance(net) == pytest.approx([0, 0], abs=1e-5)


@pytest.mark.parametrize('numba', [True, False])
def test_a_source_supplies_the_load_beside_it_at_its_voltage(numba):
    """10 MW constant impedance on the grid's own bus at 1.05 pu: 11.025 MW, 10 reported before."""
    net, a, _ = _net(1.05)
    pp.create_load(net, a, 10.0, 5.0, **Z100)
    pp.runpp(net, numba=numba)
    assert net.res_ext_grid.loc[0].tolist() == pytest.approx([10 * 1.05 ** 2, 5 * 1.05 ** 2], abs=1e-6)


def test_a_generator_at_its_limit_beside_such_a_load():
    """The generator, wanting more than its 2 Mvar, is held there; its power is not part of the load's impedance."""
    net, _, b = _net()
    pp.create_load(net, b, 12.0, 8.0, **Z100)
    pp.create_gen(net, b, p_mw=5.0, vm_pu=1.0, min_q_mvar=-2.0, max_q_mvar=2.0)
    pp.runpp(net, enforce_q_lims=True, max_iteration=50)
    assert net.res_gen.at[0, 'q_mvar'] == pytest.approx(2.0)
    assert net.res_bus.at[b, 'vm_pu'] == pytest.approx(_hand(-(5 + 2j), 0j, 12 + 8j), abs=1e-7)
    assert _balance(net) == pytest.approx([0, 0], abs=1e-5)


def test_loads_on_buses_joined_by_a_switch_add_up():
    net, _, b = _net()
    c = pp.create_bus(net, VN)
    pp.create_switch(net, b, c, et='b', closed=True)
    pp.create_load(net, b, 6.0, 2.0, **Z100)
    pp.create_load(net, c, 5.0, 2.0)
    pp.create_load(net, c, 9.0, 9.0, in_service=False, **I100)
    pp.create_load(net, b, 4.0, 1.0, scaling=0.5, **I100)
    pp.runpp(net)
    assert net.res_bus.at[b, 'vm_pu'] == pytest.approx(_hand(5 + 2j, 2 + 0.5j, 6 + 2j), abs=1e-7)


def test_constant_power_alone_is_as_it_was():
    net, _, b = _net()
    pp.create_load(net, b, 12.0, 4.0)
    pp.runpp(net)
    assert net.res_bus.at[b, 'vm_pu'] == pytest.approx(_hand(12 + 4j), abs=1e-7)
    pp.runpp(net, voltage_depend_loads=False)
    assert net.res_bus.at[b, 'vm_pu'] == pytest.approx(_hand(12 + 4j), abs=1e-7)


def test_a_soft_start_beside_a_load_holds_its_current():
    """A soft starter's constant current beside a constant-power load came out half of each."""
    net, _, b = _net()
    pp.create_motor(net, b, pn_mech_mw=1.0, cos_phi=0.85, efficiency_percent=95.0, loading_percent=80.0, name='m',
                    lrc_pu=6.0, rx=0.2, vn_kv=VN, cos_phi_n=0.85, efficiency_n_percent=95.0)
    pp.create_load(net, b, 9.0, 3.0)
    out = ms._steady_state_start(net, {'starting_method': 'soft_start', 'i_limit_pu': 3.0, 'motor_ids': 'all',
                                       'source_model': 'fixed_voltage'}, {})
    assert not out.get('error'), out
    (m,) = out['motors']
    s_n = 3.0 * 1.0 / 0.95 / 0.85                                           # MVA at 3 x rated current
    s_i = s_n * complex(0.2, 1) / math.hypot(0.2, 1)
    v = _hand(9 + 3j, s_i)
    assert m['i_start_ka'] == pytest.approx(s_n / (math.sqrt(3) * VN), rel=1e-6)
    during = [r['vm_during'] for r in out['buses']]
    assert min(during) == pytest.approx(v, abs=1e-7)
