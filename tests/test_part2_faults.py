"""
Faults an independent check found (24 December 2026): rectifiers on one AC bus
each drawing on the whole grid, OpenDER's battery ignoring its power and its
small reactive powers dropped, transformers with "null" fields lost by the
dispatch reversal, load left shed beside generators with room, and the tap
sweep's coarse reactive limits. The expected figures are from solvers that
share no code with Electrisim, or worked by hand.
"""
import json
import math
import pathlib

import pytest

import bess_preliminary_electrisim as bess
import dc_fault_electrisim as dcf
import microgrid_ts_electrisim as mg
from emt_solver import Circuit

REF = pathlib.Path(__file__).parent / 'reference'


def _payload(name):
    return json.loads((REF / name).read_text(encoding='utf-8'))


def _network(name):
    return {k: v for k, v in _payload(name).items() if 'Parameters' not in str(v.get('typ', ''))}


def _post(client, quiet, request):
    with quiet():
        response = client.post('/', json=request)
    return json.loads(response.get_data(as_text=True))


# --- Rectifiers sharing their AC bus's source --------------------------------------------------------

def _dc_fault(client, quiet, bus):
    request = _payload('reference_ai_factory_800vdc.diagram_payload.json')
    key = next(k for k, v in request.items() if 'Parameters' in str(v.get('typ', '')))
    request[key] = {'typ': 'DcFaultStudy Parameters', 'fault_resistance_mohm': '1', 'time_step_us': '1',
                    'duration_ms': '60', 'fault_angle_deg': '0', 'fault_bus': bus, 'frequency': '60', 'user_email': 't@t'}
    result = _post(client, quiet, request)
    assert not result.get('error'), result.get('message')
    return result


@pytest.mark.parametrize('bus, peak_ka, steady_ka', [('mxCell_245', 554.13, 69.14),     # lineup A: its four rectifiers
                                                     ('mxCell_252', 180.88, 130.99)])   # shelf A1: lineup A's and the catcher's
def test_rectifiers_on_one_ac_bus_share_its_source(client, quiet, bus, peak_ka, steady_ka):
    """Against an independent circuit of the drawing; each with the whole grid to itself gave 103 and 185 kA."""
    result = _dc_fault(client, quiet, bus)
    fault = result['dcfault']['faults'][0]
    assert fault['ip_ka'] == pytest.approx(peak_ka, rel=0.005)
    assert fault['ik_ka'] == pytest.approx(steady_ka, rel=0.005)
    assert any('several AC buses' in w for w in result['warnings'])


def test_shared_source_is_one_impedance_and_a_single_bridge_keeps_its_own():
    """Two bridges on a bus: its impedance once, their reactors each. One alone: both in its own branch, as before."""
    w = 2 * math.pi * 50
    for users, branches in (({7: 2}, 3 + 6), ({7: 1}, 3)):
        ckt = Circuit()
        source = dcf.SharedAcSource(ckt, users, w)
        for n in range(users[7]):
            source.bridge(f'B{n}', 7, ckt.node(f'B{n} DC+'), 0.001, 0.01, 0.002, 0.02, 400.0, 0.0)
        assert len(ckt.rl) == branches
        assert len(ckt.d) == 6 * users[7]
        fed = [b for b in ckt.rl if b[6] > 0]
        assert len(fed) == 3
        x = 0.01 if users[7] > 1 else 0.03
        assert fed[0][3] * w == pytest.approx(x)


# --- Dispatch reversal --------------------------------------------------------------------------------

def _reversal(client, quiet, engine='opender', p=0.45, edit=None, **storage):
    request = _network('reference_radial.diagram_payload.json')
    st = next(v for v in request.values() if str(v.get('typ', '')).startswith('Storage'))
    st.update({'sn_mva': '0.5', **storage})
    if edit:
        edit(request)
    bus = next(v for v in request.values() if v.get('name') == st['bus'])
    request['bess_dispatch_reversal_params'] = {
        'typ': 'BessDispatchReversalOpenDss', 'storage_id': st['id'], 'poc_bus_id': bus['id'], 'p_start_mw': p,
        'p_end_mw': -p, 'pre_hold_s': 20, 'ramp_s': 5, 'post_hold_s': 40, 'dt': 0.5, 'olrt_s': 2, 'frequency': 50,
        'engine': engine}
    return _post(client, quiet, request)


def _ends(result):
    """Q at the end of the first hold and of the run, and V there."""
    assert not result.get('error'), result.get('message')
    k = max(i for i, t in enumerate(result['time']) if t <= 20)
    q, v = result['q_mvar'][0]['values'], result['bus_voltage'][0]['values']
    return (q[k], v[k]), (q[-1], v[-1])


@pytest.mark.parametrize('engine', ['opender', 'opendss'])
@pytest.mark.parametrize('charge, discharge', [('lagging', 'leading'), ('leading', 'lagging'), ('lagging', 'lagging')])
def test_reversal_holds_the_power_factor_asked_for(client, quiet, engine, charge, discharge):
    """0.45 MW at 0.95: 0.1479 Mvar, absorbed (+) lagging, given (-) leading. OpenDER ran at full output: 0.156."""
    (q0, _), (q1, _) = _ends(_reversal(client, quiet, engine, inv_control_mode='FIXED_PF', pf='0.95', pf_q_mode=discharge,
                                       pf_charge='0.95', pf_charge_q_mode=charge))
    want = 0.45 * math.tan(math.acos(0.95))
    assert q0 == pytest.approx(want if charge == 'lagging' else -want, abs=5e-4)
    assert q1 == pytest.approx(want if discharge == 'lagging' else -want, abs=5e-4)


@pytest.mark.parametrize('q_mvar', [0.2, -0.2, 0.005])
def test_reversal_holds_a_fixed_q(client, quiet, q_mvar):
    """+ absorbs, - gives, in both directions of P. OpenDER counts them the other way round."""
    (q0, _), (q1, _) = _ends(_reversal(client, quiet, inv_control_mode='FIXED_Q', q_mvar=str(q_mvar)))
    assert q0 == pytest.approx(q_mvar, abs=5e-4) and q1 == pytest.approx(q_mvar, abs=5e-4)


def test_reversal_keeps_the_set_q_with_no_inverter_function(client, quiet):
    (q0, _), (q1, _) = _ends(_reversal(client, quiet, inv_control_mode='NONE', q_mvar='0.1'))
    assert q0 == pytest.approx(0.1, abs=5e-4) and q1 == pytest.approx(0.1, abs=5e-4)


def test_reversal_keeps_small_volt_var_answers(client, quiet):
    """The curve's answer near 1 pu is some kvar on 500 kVA, under 2 % of P: it was reported as none."""
    ends = _ends(_reversal(client, quiet, inv_control_mode='VOLTVAR', vv_curve_preset='CUSTOM',
                           vv_xarray='0.90 0.97 1.00 1.05', vv_yarray='0.44 0.2 0 -0.44'))
    for q, v in ends:
        assert q == pytest.approx((v - 1.0) / 0.05 * 0.44 * 0.5, abs=5e-4)
        assert q > 0.004


def test_reversal_reads_null_text_as_empty(client, quiet):
    """A transformer's fields holding the text "null" dropped it without a word, and the study with it."""
    def nulls(request):
        trafos = [v for v in request.values() if str(v.get('typ', '')).startswith('Transformer')]
        assert trafos
        for t in trafos:
            for field in ('tap_side', 'tap_pos', 'tap_neutral', 'tap_step_percent', 'tap_step_degree'):
                t[field] = 'null'

    def blanks(request):
        for t in [v for v in request.values() if str(v.get('typ', '')).startswith('Transformer')]:
            for field in ('tap_side', 'tap_pos', 'tap_neutral', 'tap_step_percent', 'tap_step_degree'):
                t.pop(field, None)
    assert _ends(_reversal(client, quiet, edit=nulls)) == _ends(_reversal(client, quiet, edit=blanks))


# --- Shedding beside generators ----------------------------------------------------------------------

def test_an_island_sheds_only_what_its_generators_cannot_carry(client, quiet):
    """
    The AI campus without its utility: while load is shed, both gas turbines
    are at their 25 MW. They stayed up to 0.1 MW under it, load shed for it.
    """
    request = _payload('reference_ai_campus.diagram_timeseries_payload.json')
    for v in request.values():
        if str(v.get('typ', '')).startswith('External Grid'):
            v['in_service'] = 'false'
        if 'Parameters' in str(v.get('typ', '')):
            v.update({'time_steps': '8', 'time_step_s': '3600', 'microgrid_dispatch': True})
    result = _post(client, quiet, request)
    assert not result.get('error'), result.get('message')
    unserved = [s['unserved_mw'] for s in result['microgrid']['steps']]
    assert sum(u > 1e-3 for u in unserved) >= 3
    machines = {v['name'] for v in request.values() if str(v.get('typ', '')).startswith('Generator')}
    labels = {v.get('userFriendlyName') for v in request.values() if str(v.get('typ', '')).startswith('Generator')}
    checked = 0
    for g in result['gens']:
        if (g['name'] in machines or g['name'] in labels) and unserved[g['time_step']] > 1e-3:
            assert g['p_mw'] == pytest.approx(25.0, abs=1e-4)
            checked += 1
    assert checked >= 6


def test_generator_room_counts_in_one_island_only():
    """An island's generator is no help to another's load."""
    import pandas as pd

    class Net:
        res_gen = pd.DataFrame({'p_mw': [3.0, 1.0]})
    cls = next(c for c in vars(mg).values() if isinstance(c, type) and hasattr(c, '_machine_room_mw'))
    study = cls.__new__(cls)
    study.net = Net()
    study.net.electrisim_island_gens = {0: [{'index': 0, 'p_max': 5.0}, {'index': 1, 'p_max': 0.5}]}
    assert study._machine_room_mw() == pytest.approx(2.0)
    study.net.electrisim_island_gens = {0: [{'index': 0, 'p_max': 5.0}], 1: []}
    assert study._machine_room_mw() == 0.0


# --- The tap sweep's reactive limits -------------------------------------------------------------------

@pytest.mark.parametrize('limit', [0.137, 4.44, 9.9])
def test_available_q_is_found_to_a_thousandth_of_the_rating(monkeypatch, limit):
    """The largest feasible Q of a trial feasible up to a known limit; at 6 halvings up to 1.6 % of the rating short."""
    monkeypatch.setattr(bess, '_snapshot_storage', lambda *a: [])
    monkeypatch.setattr(bess, '_restore_storage', lambda *a: None)
    monkeypatch.setattr(bess, '_dispatch_trial', lambda net, params, p, q: {
        'feasible': abs(q) <= limit, 'q_poc_mvar': q, 'limiting_element': None})
    for sign in (1, -1):
        got = bess._bisect_available_q(None, {'storageSnMva': 10.0}, 0.0, sign)
        assert 0 <= limit - abs(got['q_poc_mvar']) <= 0.01
        assert math.copysign(1, got['q_poc_mvar']) == sign
