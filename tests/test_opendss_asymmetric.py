"""
Asymmetric loads and generators in the OpenDSS studies. The loads were left out without a word (the European low-voltage
network's 55 drew nothing), and a generator's phase A stood for its three phases. Each phase is an element of its own now,
checked against pandapower's unbalanced load flow, whose voltages are reached with a grid that has next to no impedance.
"""

import opendssdirect as dss
import pandapower as pp
import pytest

from test_opendss_switches_and_limits import HARMONIC, OPENDSS
from test_pcs import GRID, LINE, LOAD, _bus, _post

STIFF = {**GRID, 's_sc_max_mva': '5000', 's_sc_min_mva': '5000', 'r0x0_max': '0.1', 'r0x0_min': '0.1'}
P = {'a': 0.03, 'b': 0.01, 'c': 0.0}
Q = {'a': 0.01, 'b': -0.004, 'c': 0.0}


def _asym(kind, p=P, q=Q, name='as', **more):
    return {'typ': f'Asymmetric {kind}0', 'name': name, 'id': f'cell-{name}', 'userFriendlyName': f'My {kind}', 'bus': 'b',
            **{f'p_{ph}_mw': str(p[ph]) for ph in 'abc'}, **{f'q_{ph}_mvar': str(q[ph]) for ph in 'abc'},
            'sn_mva': '0', 'scaling': '1', 'type': 'Wye', 'in_service': 'true', **more}


def _network(*elements, study=OPENDSS):
    rows = [study, _bus('a', 0.4), _bus('b', 0.4), STIFF, {**LINE, 'length_km': '0.3', 'c_nf_per_km': '1', 'c0_nf_per_km': '1'}, *elements]
    return {str(i): dict(row) for i, row in enumerate(rows)}


def _phase_volts(bus):
    dss.Circuit.SetActiveBus(bus)
    return dss.Bus.puVmagAngle()[0:6:2]


def _pandapower(kind, p, q, conn, scaling):
    net = pp.create_empty_network(sn_mva=0.1)
    a, b = (pp.create_bus(net, 0.4) for _ in 'ab')
    pp.create_ext_grid(net, a, s_sc_max_mva=5000, rx_max=0.1, r0x0_max=0.1, x0x_max=1)
    pp.create_line_from_parameters(net, a, b, 0.3, 0.1, 0.08, 1, 2, r0_ohm_per_km=0.4, x0_ohm_per_km=0.3, c0_nf_per_km=1)
    make = pp.create_asymmetric_load if kind == 'Load' else pp.create_asymmetric_sgen
    make(net, b, **{f'p_{ph}_mw': p[ph] for ph in 'abc'}, **{f'q_{ph}_mvar': q[ph] for ph in 'abc'}, scaling=scaling, type=conn)
    pp.runpp_3ph(net, tolerance_mva=1e-9)
    return [float(net.res_bus_3ph.at[b, f'vm_{ph}_pu']) for ph in 'abc']


@pytest.mark.parametrize('kind', ['Load', 'Static Generator'])
@pytest.mark.parametrize('conn', ['wye', 'delta'])
@pytest.mark.parametrize('scaling', [1, 0.5])
def test_each_phase_is_pandapowers(client, quiet, kind, conn, scaling):
    result = _post(client, quiet, _network(_asym(kind, type=conn.capitalize(), scaling=str(scaling))))
    ours = _phase_volts('b')
    assert ours == pytest.approx(_pandapower(kind, P, Q, conn, scaling), abs=2e-5)
    assert max(ours) - min(ours) > 0.004
    (row,) = result['loads' if kind == 'Load' else 'generators']
    assert (row['name'], row['id']) == ('as', 'cell-as')
    assert row['p_mw'] == pytest.approx(0.04 * scaling, abs=1e-6)
    assert row['q_mvar'] == pytest.approx(0.006 * scaling, abs=1e-6)
    assert not result.get('warnings')
    if kind == 'Load':
        assert row['p_set_mw'] == pytest.approx(0.04 * scaling)
        assert [row[f'p_{ph}_mw'] for ph in 'abc'] == pytest.approx([P[ph] * scaling for ph in 'abc'], abs=1e-6)
        assert [row[f'q_{ph}_mvar'] for ph in 'abc'] == pytest.approx([Q[ph] * scaling for ph in 'abc'], abs=1e-6)


@pytest.mark.parametrize('kind', ['Load', 'Static Generator'])
def test_three_equal_phases_are_the_symmetric_element(client, quiet, kind):
    """In the load flow and in the harmonics."""
    same = {'p': dict.fromkeys('abc', 0.02), 'q': dict.fromkeys('abc', 0.005)}
    source = {**LOAD, 'name': 'six', 'id': 'cell-six', 'p_mw': '0.03', 'spectrum': 'defaultload'}
    whole = {**LOAD, 'typ': f'{kind}0', 'name': 'as', 'id': 'cell-as', 'p_mw': '0.06', 'q_mvar': '0.015',
             'spectrum': 'none' if kind == 'Load' else 'defaultgen'}

    def run(study, element):
        return _post(client, quiet, _network(element, source, study=study))

    for study, table, fields in ((OPENDSS, 'busbars', ('vm_pu', 'va_degree')), (HARMONIC, 'busbars', ('vm_pu', 'vthd_percent'))):
        ours, theirs = (run(study, e)[table] for e in (_asym(kind, **same), whole))
        for mine, other in zip(ours, theirs):
            for field in fields:
                assert mine.get(field) == pytest.approx(other.get(field), rel=1e-4, abs=1e-6), (field, other)


def test_a_load_out_of_service_draws_nothing(client, quiet):
    result = _post(client, quiet, _network(_asym('Load', in_service='false')))
    assert result['loads'][0]['p_mw'] == 0 and _phase_volts('b') == pytest.approx([1] * 3, abs=1e-4)
    assert not result.get('warnings')


def test_a_load_with_no_power_solves(client, quiet):
    zero = dict.fromkeys('abc', 0)
    for study in (OPENDSS, HARMONIC):
        result = _post(client, quiet, _network(_asym('Load', p=zero, q=zero), study=study))
        assert result['loads'][0]['p_mw'] == 0 and not result.get('warnings')


def test_what_is_left_out_is_named(client, quiet):
    ward = {'typ': 'Ward0', 'name': 'w', 'id': 'cell-w', 'userFriendlyName': 'Ward 7', 'bus': 'b', 'ps_mw': '0.1', 'in_service': 'true'}
    loose = _asym('Load', bus='nowhere')
    said = _post(client, quiet, _network({**LOAD, 'p_mw': '0.05'}, ward, loose))['warnings']
    assert any('Left out' in w and 'Ward 7' in w for w in said)
    assert any('Left out' in w and 'My Load' in w for w in said)
    assert not _post(client, quiet, _network({**LOAD, 'p_mw': '0.05'}, {**ward, 'in_service': 'false'})).get('warnings')
