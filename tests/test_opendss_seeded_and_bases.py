"""
OpenDSS's load flow where it finds none of its own (set to Electrisim's operating point), and the voltage base of a bus
that OpenDSS would give a neighbouring level's.
"""
import pytest

import opendss_electrisim as od
from test_pcs import GRID, LINE, LOAD, _bus, _post

STUDY = {'typ': 'PowerFlowOpenDss Parameters', 'frequency': '50', 'mode': 'Snapshot', 'algorithm': 'Normal', 'loadmodel': 'Powerflow',
         'maxIterations': '100', 'tolerance': '0.0001', 'controlmode': 'Static', 'user_email': 't@t'}
TRAFO = {'typ': 'Transformer0', 'name': 't', 'id': 'cell-t', 'userFriendlyName': 'T', 'hv_bus': 'h', 'lv_bus': 'a', 'busFrom': 'h',
         'busTo': 'a', 'sn_mva': '40', 'vn_hv_kv': '110', 'vn_lv_kv': '14', 'vk_percent': '10', 'vkr_percent': '0.5', 'pfe_kw': '0',
         'i0_percent': '0', 'shift_degree': '0', 'tap_side': 'hv', 'tap_neutral': '0', 'tap_min': '0', 'tap_max': '0',
         'tap_step_percent': '0', 'tap_step_degree': '0', 'tap_pos': '0', 'tap_phase_shifter': 'false', 'parallel': '1',
         'vector_group': 'Yyn', 'in_service': 'true'}
GEN = {'typ': 'Generator', 'name': 'm', 'id': 'cell-m', 'userFriendlyName': 'G', 'bus': 'b', 'p_mw': '5', 'vm_pu': '1.002', 'sn_mva': '10', 'vn_kv': '20',
       'xdss_pu': '0.2', 'rdss_ohm': '0.1', 'cos_phi': '0.85', 'pg_percent': '0', 'power_station_trafo': '0',
       'max_q_mvar': '50', 'min_q_mvar': '-50', 'in_service': 'true', 'scaling': '1'}


def test_a_bus_is_per_unit_of_the_voltage_it_is_drawn_at(client, quiet):
    """A 12 kV bus behind a 14 kV winding: OpenDSS's nearest level is 14 kV, and it read 0.86 pu too low."""
    result = _post(client, quiet, {
        '0': dict(STUDY), '1': _bus('h', 110), '2': _bus('a', 12), '3': _bus('c', 14), '4': {**LINE, 'c_nf_per_km': '1', 'c0_nf_per_km': '1', 'busFrom': 'a', 'busTo': 'a2'},
        '5': _bus('a2', 12), '6': {**GRID, 'bus': 'h', 's_sc_max_mva': '10000', 's_sc_min_mva': '10000'}, '7': dict(TRAFO),
        '8': {**TRAFO, 'name': 't2', 'id': 'cell-t2', 'lv_bus': 'c', 'busTo': 'c'}})
    vm = {b['name']: b['vm_pu'] for b in result['busbars']}
    assert vm['c'] == pytest.approx(1.0, abs=2e-3)
    assert vm['a'] == pytest.approx(14 / 12, abs=3e-3)


def _pv_net():
    return {'0': dict(STUDY), '1': _bus('a', 20), '2': _bus('b', 20), '3': {**LINE, 'length_km': '5', 'c_nf_per_km': '1', 'c0_nf_per_km': '1'},
            '4': {**LOAD, 'bus': 'b', 'p_mw': '8', 'q_mvar': '2'}, '5': {**GRID, 's_sc_max_mva': '1000', 's_sc_min_mva': '1000'}, '6': dict(GEN)}


def test_set_to_electrisims_operating_point_where_opendss_finds_none(client, quiet, monkeypatch):
    own = _post(client, quiet, _pv_net())
    assert not any('no load flow of its own' in w for w in own.get('warnings') or [])

    def lost(dss_mod, execute, plan, generators=None):
        plan['loop_lost'] = bool(plan.get('pv_q_loop'))
        plan['unheld'] = not plan.get('pv_q_loop')
        execute('solve')
        return False
    monkeypatch.setattr(od, '_opendss_solve_snapshot_plan', lost)
    seeded = _post(client, quiet, _pv_net())
    assert sum('no load flow of its own' in w for w in seeded['warnings']) == 1
    for table in ('busbars', 'generators', 'externalgrids'):
        for a, b in zip(own[table], seeded[table]):
            # Not Q: a generator's voltage is held within 0.002 pu, and across this line that is 2 Mvar.
            for key in ('vm_pu', 'p_mw'):
                if a.get(key) is not None:
                    assert b[key] == pytest.approx(a[key], abs=5e-3), (table, key)


def test_another_operating_point_is_not_taken(monkeypatch):
    monkeypatch.setattr(od, '_opendss_seed_generators_from_pandapower', lambda *a: (True, '', {}))
    monkeypatch.setattr(od, '_opendss_circuit_converged', lambda d: True)

    class Solved:
        class Solution:
            Converged = staticmethod(lambda: True)
    for apart, taken in ((0.001, True), (0.3, False)):
        monkeypatch.setattr(od, '_opendss_seed_mismatch', lambda *a, x=apart: (x, 'b', 1.0, 1.0 + x))
        assert (od._opendss_solve_seeded(Solved, lambda c: None, {}, 50, {}, 'Powerflow') is not None) == taken
