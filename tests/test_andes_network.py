"""
The ANDES studies' network is the load flow's: lines and transformers in parallel, shunts, wards and extended wards.
Each was ignored or changed in silence, and the multivoltage example started up to 0.005 pu off Electrisim's own load
flow (23 Dec 2026).
"""
import numpy as np
import pytest

import andes_electrisim
from test_andes_pcs import TDS
from test_andes_zip_start import GEN
from test_pcs import _bus, _post
from test_pcs import _two_buses as _bare_two_buses

STEADY = {**TDS, 'tf': '1', 'fault_enabled': 'false'}
REACTOR = {'typ': 'Shunt Reactor0', 'name': 'sh', 'id': 'cell-sh', 'userFriendlyName': 'SH', 'bus': 'b', 'p_mw': '0.02',
           'q_mvar': '0.3', 'vn_kv': '0.42', 'step': '1', 'max_step': '3', 'in_service': 'true'}
CAPACITOR = {'typ': 'Capacitor0', 'name': 'cp', 'id': 'cell-cp', 'userFriendlyName': 'CP', 'bus': 'b', 'q_mvar': '0.3',
             'loss_factor': '0.05', 'vn_kv': '0.42', 'step': '1', 'max_step': '3', 'in_service': 'true'}
WARD = {'typ': 'Ward0', 'name': 'w', 'id': 'cell-w', 'userFriendlyName': 'W', 'bus': 'b', 'ps_mw': 0.1, 'qs_mvar': 0.05,
        'pz_mw': 0.15, 'qz_mvar': -0.08, 'in_service': 'true'}
XWARD = {**WARD, 'typ': 'Extended Ward0', 'r_ohm': 0.02, 'x_ohm': 0.05, 'vm_pu': 1.01}
TRAFO = {'typ': 'Transformer0', 'name': 't', 'id': 'cell-t', 'userFriendlyName': 'T', 'hv_bus': 'h', 'lv_bus': 'a',
         'sn_mva': '1', 'vn_hv_kv': '20', 'vn_lv_kv': '0.4', 'vk_percent': '6', 'vkr_percent': '1', 'pfe_kw': '0',
         'i0_percent': '0', 'shift_degree': '0', 'tap_side': 'hv', 'tap_neutral': '0', 'tap_min': '0', 'tap_max': '0',
         'tap_step_percent': '0', 'tap_step_degree': '0', 'tap_pos': '0', 'tap_phase_shifter': 'false',
         'parallel': '1', 'vector_group': 'Dyn', 'in_service': 'true'}
TABLE = '[{"step": 1, "p_mw": 0.01, "q_mvar": 0.1}, {"step": 2, "p_mw": 0.03, "q_mvar": -0.25}]'


def _two_buses(*elements, **kw):
    """The two buses with a machine on A, which the study needs, at the grid's voltage: B is what the elements move."""
    return _bare_two_buses(dict(GEN), *elements, **kw)


def _start(quiet, request):
    """(the load flow's bus voltages, ANDES's at the start, its warnings), by bus name."""
    with quiet():
        flow, why = andes_electrisim._electrisim_flow(request, 50.0)
        assert flow is not None, why
        ss, meta = andes_electrisim.build_system(request, request['0'])
        assert ss.PFlow.run()
    v = dict(zip(ss.Bus.idx.v, ss.Bus.v.v))
    want = {str(n): float(flow.res_bus.at[i, 'vm_pu']) for i, n in flow.bus['name'].items()}
    return want, {n: float(v[meta['bus_map'][n]]) for n in want}, meta['warnings']


CASES = {
    'reactor': [REACTOR],
    'capacitive reactor row': [{**REACTOR, 'q_mvar': '-0.3'}],
    'reactor at step 2': [{**REACTOR, 'step': '2'}],
    'reactor by its step table': [{**REACTOR, 'step': '2', 'step_dependency_table': 'true',
                                   'shunt_characteristic_table_json': TABLE}],
    'capacitor': [CAPACITOR],
    'capacitor at step 2': [{**CAPACITOR, 'step': '2'}],
    'harmonic filter': [{**CAPACITOR, 'filter_order': '5', 'filter_type': 'high_pass', 'filter_q': '2'}],
    'ward': [WARD],
    'extended ward': [XWARD],
}


@pytest.mark.parametrize('sn_mva', ['100', '10'])
@pytest.mark.parametrize('case', CASES)
def test_starts_at_the_load_flows_voltages(quiet, case, sn_mva):
    params = {**STEADY, 'sn_mva': sn_mva}
    bare, _, _ = _start(quiet, _two_buses(params=params))
    want, got, _ = _start(quiet, _two_buses(*(dict(e) for e in CASES[case]), params=params))
    assert abs(want['b'] - bare['b']) > 1e-3                     # the element moves the bus, so the test means something
    assert got == pytest.approx(want, abs=1e-5)


def test_an_element_out_of_service_changes_nothing(quiet):
    bare, _, _ = _start(quiet, _two_buses(params=STEADY))
    off = [{**e, 'in_service': 'false'} for e in (REACTOR, CAPACITOR, WARD, {**XWARD, 'name': 'xw'})]
    _, got, _ = _start(quiet, _two_buses(*off, params=STEADY))
    assert got == pytest.approx(bare, abs=1e-5)


@pytest.mark.parametrize('n', [1, 3])
def test_parallel_lines_and_transformers(quiet, n):
    request = _two_buses(_bus('h', 20), dict(TRAFO, parallel=str(n)), params=STEADY)
    for el in request.values():
        if el.get('typ') == 'Line0':
            el.update(parallel=str(n), c_nf_per_km='300000')
        if str(el.get('typ')).startswith('External Grid'):
            el['bus'] = 'h'
    want, got, _ = _start(quiet, request)
    assert got == pytest.approx(want, abs=1e-5)


def test_an_extended_ward_holds_its_voltage_through_a_steady_run(client, quiet):
    result = _post(client, quiet, _two_buses(dict(XWARD), params=STEADY))
    assert result['converged'] is True
    names = [s['name'] for s in result['bus_voltage']]
    assert not any('internal bus' in n for n in names), names
    for series in result['bus_voltage']:
        assert np.ptp(np.asarray(series['values'], dtype=float)) < 1e-4, series['name']


def test_an_extended_ward_alone_energises_nothing(quiet):
    """A bus only an extended ward stands on is dead, as in the load flow: its source gives no real power."""
    request = _two_buses(_bus('lone', 0.4), {**XWARD, 'bus': 'lone'}, params=STEADY)
    with quiet():
        ss, meta = andes_electrisim.build_system(request, request['0'])
        assert ss.PFlow.run()
    assert str(meta['bus_map']['lone']) in meta['dead_at_start']


def test_what_it_cannot_model_is_said(quiet):
    row = {'typ': 'Asymmetric Load0', 'name': 'al', 'id': 'cell-al', 'userFriendlyName': 'Rail', 'bus': 'b', 'in_service': 'true'}
    request = _two_buses(row, {**row, 'name': 'al2', 'userFriendlyName': 'Off', 'in_service': 'false'},
                         {**REACTOR, 'discrete_shunt_control': 'true'}, params=STEADY)
    with quiet():
        _, meta = andes_electrisim.build_system(request, request['0'])
    said = next(w for w in meta['warnings'] if w.startswith('Not modelled'))
    assert "Asymmetric Load 'Rail'" in said and 'Off' not in said
    assert any("Shunt 'SH' stays at its drawn step" in w for w in meta['warnings'])
