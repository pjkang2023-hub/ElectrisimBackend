"""
The voltage beside a capacitor, PV system or generator in OpenDSS's results is its own bus's. Every capacitor and PV
system had that of whichever bus was read last; and where OpenDSS found no load flow of its own, a harmonic study kept
its failed iterate for them: 1e45 pu beside case145's capacitors, 1e161 Mvar on case300's (25 Dec 2026).
"""
import json
import os

import pytest

import opendss_electrisim as od
from test_harmonic_skin_effect import STUDY
from test_pcs import GRID, LINE, LOAD, _bus, _post

FLOW = {k: v for k, v in STUDY.items() if k not in ('analysisType', 'harmonics', 'neglectLoadY')}
CAPACITOR = {'typ': 'Capacitor0', 'name': 'c1', 'id': 'cell-c1', 'userFriendlyName': 'C1', 'bus': 'b', 'p_mw': '0', 'q_mvar': '0.05',
             'loss_factor': '0', 'vn_kv': '0.4', 'step': '1', 'max_step': '1', 'in_service': 'true'}
WIRE = {**LINE, 'c_nf_per_km': '1', 'c0_nf_per_km': '1'}
PV = {'typ': 'PVSystem', 'name': 'pv', 'id': 'cell-pv', 'bus': 'b', 'kv': '0.4', 'kva': '100', 'pmpp': '80', 'irradiance': 1, 'temperature': 25,
      'pf': 1, 'phases': 3, 'conn': 'wye', 'cutin': 0.1, 'cutout': 0.1, 'vminpu': '0.8', 'vmaxpu': '1.15', 'inv_control_mode': 'NONE', 'in_service': True}


def _request(study):
    return {'0': study, '1': _bus('a', 0.4), '2': _bus('b', 0.4), '3': _bus('c', 0.4), '4': WIRE,
            '5': {**WIRE, 'name': 'l2', 'id': 'cell-l2', 'busFrom': 'b', 'busTo': 'c'}, '6': {**GRID, 's_sc_max_mva': '10000', 's_sc_min_mva': '10000'},
            '7': {**LOAD, 'bus': 'c', 'p_mw': '0.2'},
            '8': CAPACITOR, '9': {**CAPACITOR, 'name': 'c2', 'id': 'cell-c2', 'bus': 'c'}, '10': PV}


@pytest.mark.parametrize('study', [FLOW, STUDY], ids=['load flow', 'harmonics'])
def test_each_element_has_its_own_buss_voltage(client, quiet, study):
    result = _post(client, quiet, _request(study))
    volts = {b['name']: b['vm_pu'] for b in result['busbars']}
    assert volts['b'] - volts['c'] > 0.005                     # apart, so the test means something
    caps = {c['name']: c['vm_pu'] for c in result['capacitors']}
    assert caps == pytest.approx({'c1': volts['b'], 'c2': volts['c']}, abs=1e-6)
    assert [p['vm_pu'] for p in result['pvsystems']] == pytest.approx([volts['b']], abs=1e-6)


def test_a_seeded_study_takes_the_load_flows_values_for_every_element():
    bad = {'p_mw': 1e144, 'q_mvar': -1e161, 'vm_pu': 1e79}
    drawn = {str(i): {'name': n, 'bus': b} for i, (n, b) in enumerate((('c', 'b'), ('sg', 'b'), ('st', 'a'), ('pv', 'a')))}
    result = {'busbars': [{'name': 'a', 'vm_pu': 9.0, 'va_degree': 1.0}, {'name': 'b', 'vm_pu': 9.0, 'va_degree': 1.0}],
              'capacitors': [{'name': 'c', 'id': 'c', **bad}], 'generators': [{'name': 'sg', 'id': 'sg', 'va_degree': 77.0, **bad}],
              'storages': [{'name': 'st', 'id': 'st', **bad}], 'pvsystems': [{'name': 'pv', 'id': 'pv', 'p_mw': 1.0, 'vm_pu': 1e79}],
              'transformers3w': [{'name': 't3', 'id': 't3', 'p_hv_mw': 1e144}]}
    flow = {'busbars': [{'name': 'a', 'vm_pu': 1.01, 'va_degree': 0.0}, {'name': 'b', 'vm_pu': 0.93, 'va_degree': -5.0}],
            'capacitors': [{'name': 'c', 'p_mw': 0.0, 'q_mvar': -28.0, 'vm_pu': 0.93}], 'staticgenerators': [{'name': 'sg', 'p_mw': 5.0, 'q_mvar': -5.0}],
            'storages': [{'name': 'st', 'p_mw': 2.0, 'q_mvar': 0.0}], 'transformers3W': [{'name': 't3', 'p_hv_mw': 12.0}]}
    od._opendss_take_seed_load_flow(result, flow, drawn, 'a note')
    assert result['capacitors'] == [{'name': 'c', 'id': 'c', 'p_mw': 0.0, 'q_mvar': -28.0, 'vm_pu': 0.93}]
    assert result['generators'] == [{'name': 'sg', 'id': 'sg', 'p_mw': 5.0, 'q_mvar': -5.0, 'vm_pu': 0.93, 'va_degree': -5.0}]
    assert result['storages'] == [{'name': 'st', 'id': 'st', 'p_mw': 2.0, 'q_mvar': 0.0, 'vm_pu': 1.01}]
    assert result['pvsystems'][0]['vm_pu'] == 1.01 and result['transformers3w'][0]['p_hv_mw'] == 12.0


def test_case24s_generators_are_at_their_buses(client, quiet):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference', 'case24_ieee_rts.harmonic_request.json')
    with open(path, encoding='utf-8') as f:
        request = json.load(f)
    result = _post(client, quiet, request)
    volts = {b['name']: b['vm_pu'] for b in result['busbars']}
    bus_of = {e.get('name'): e.get('bus') for e in request.values()}
    assert len(result['generators']) > 20
    for g in result['generators']:
        assert g['vm_pu'] == pytest.approx(volts[bus_of[g['name']]], abs=1e-3), g['name']
