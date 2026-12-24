"""
Four faults the CIGRE benchmark found in the OpenDSS studies (24 Dec 2026): open line switches ignored, 0 V on the first
run after a start or a change of frequency, a storage cut to its MVA rating without a word, and generators held to a
reactive power limit nobody entered. Then two more: the scaling factor ignored, and a storage with no state of charge taken as full. The open line's results are checked against pandapower's.
"""
import json

import opendssdirect as dss
import pytest

import opender_electrisim as oe
import opendss_electrisim as od
from test_pcs import GRID, LINE, LOAD, _bus, _post

OPENDSS = {'typ': 'PowerFlowOpenDss Parameters', 'frequency': '50', 'mode': 'Snapshot', 'algorithm': 'Normal',
           'loadmodel': 'Powerflow', 'maxIterations': '100', 'tolerance': '0.000001', 'controlmode': 'Static', 'user_email': 't@t'}
PANDAPOWER = {'typ': 'PowerFlowPandaPower Parameters', 'frequency': '50', 'algorithm': 'nr', 'calculate_voltage_angles': 'auto',
              'initialization': 'auto', 'user_email': 't@t'}
HARMONIC = {**OPENDSS, 'analysisType': 'harmonic', 'harmonics': '5,7', 'neglectLoadY': True}


def _line(name, a, b, **more):
    return {**LINE, 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name, 'busFrom': a, 'busTo': b, 'length_km': '10',
            'r_ohm_per_km': '0.5', 'x_ohm_per_km': '0.35', 'c_nf_per_km': '300', 'r0_ohm_per_km': '1', 'x0_ohm_per_km': '1',
            'c0_nf_per_km': '200', 'max_i_ka': '0.3', **more}


def _load(name, bus, p):
    return {**LOAD, 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name, 'bus': bus, 'p_mw': str(p), 'q_mvar': '0.3',
            'spectrum': 'defaultload'}


def _switch(name, bus, closed, element='tie', et='l'):
    return {'typ': 'Switch0', 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name, 'bus': bus, 'element': element,
            'et': et, 'closed': closed, 'type': 'LBS', 'z_ohm': '0', 'in_ka': '0'}


def _ring(study, *more, tie=None):
    """a feeds b and c; the tie joins b and c."""
    rows = [study, _bus('a', 20), _bus('b', 20), _bus('c', 20), {**GRID, 'bus': 'a', 's_sc_max_mva': '100000', 's_sc_min_mva': '100000'},
            _line('ab', 'a', 'b'), _line('ac', 'a', 'c'), _line('tie', 'b', 'c', **(tie or {})), _load('lb', 'b', 2), _load('lc', 'c', 1), *more]
    return {str(i): row for i, row in enumerate(rows)}


def _volts(client, quiet, network):
    result = _post(client, quiet, network)
    return {b['name']: b['vm_pu'] for b in result['busbars']}, result


@pytest.mark.parametrize('switches', [
    [('s1', 'b', 'false')], [('s1', 'c', 'false')], [('s1', 'b', False), ('s2', 'c', 'false')],
    [('s1', 'b', 'false'), ('s2', 'c', 'true')], [('s2', 'c', 'true'), ('s1', 'b', 'false')], [('s1', 'c', 'false'), ('s2', 'b', 'true')]])
def test_an_open_line_switch_opens_its_own_end(client, quiet, switches):
    drawn = [_switch(*s) for s in switches]
    closed, _ = _volts(client, quiet, _ring(OPENDSS))
    ours, _ = _volts(client, quiet, _ring(OPENDSS, *drawn))
    theirs, _ = _volts(client, quiet, _ring(PANDAPOWER, *drawn))
    assert max(abs(closed[b] - ours[b]) for b in 'bc') > 1e-3
    assert ours == pytest.approx(theirs, abs=2e-5)                  # the end matters: its charging moves the voltage by 1e-4


def test_a_closed_switch_changes_nothing(client, quiet):
    plain, _ = _volts(client, quiet, _ring(OPENDSS))
    assert _volts(client, quiet, _ring(OPENDSS, _switch('s1', 'b', 'true')))[0] == pytest.approx(plain, abs=1e-9)


def test_a_closed_switch_does_not_bring_back_what_is_out_of_service(client, quiet):
    out = {'in_service': 'false'}
    plain, _ = _volts(client, quiet, _ring(OPENDSS, tie=out))
    assert _volts(client, quiet, _ring(OPENDSS, _switch('s1', 'b', 'true'), tie=out))[0] == pytest.approx(plain, abs=1e-9)


@pytest.mark.parametrize('end', ['b', 'c'])
def test_harmonics_with_an_open_line_are_those_of_the_grid_without_it(client, quiet, end):
    """With no line charging an open tie carries nothing, at any order; its open end must not stand for the bus."""
    bare = {'c_nf_per_km': '0.001', 'c0_nf_per_km': '0.001'}
    def run(*switches, **more):
        result = _post(client, quiet, _ring(HARMONIC, *switches, tie={**bare, **more}))
        return {(b['name'], h): v for b in result['busbars'] for h, v in b['harmonic_voltages_kv'].items() if int(h) > 1}
    without, opened, closed = run(in_service='false'), run(_switch('s1', end, 'false')), run()
    assert opened == pytest.approx(without, rel=1e-3)
    assert any(abs(closed[k] / without[k] - 1) > 0.05 for k in without if without[k] > 1e-3)


def test_a_bus_cut_off_by_open_switches_is_dead_and_the_rest_solves(client, quiet):
    volts, _ = _volts(client, quiet, _ring(OPENDSS, _switch('s1', 'b', 'false'), _switch('s2', 'b', 'false', element='ab')))
    assert volts['b'] == pytest.approx(0, abs=1e-6) and volts['c'] > 0.9


def test_a_switch_that_cannot_be_set_is_named(client, quiet):
    result = _post(client, quiet, _ring(OPENDSS, _switch('Lost one', 'b', 'false', element='nothing')))
    assert [w for w in result['warnings'] if "Open switch 'Lost one' could not be set" in w]


@pytest.mark.parametrize('before, now', [('60', '50'), ('50', '60')])
def test_the_first_run_after_a_change_of_frequency_has_a_voltage(quiet, before, now):
    network = {k: v for k, v in _ring(OPENDSS).items() if k != '0'}
    dss.Basic.ClearAll()
    dss.Text.Command(f'set DefaultBaseFrequency={before}')
    with quiet():
        first, again = od._dg_build_and_solve(network, now, 'Static'), od._dg_build_and_solve(network, now, 'Static')
    assert first['converged'] and first['source_p_kw'] > 3000
    assert first['source_p_kw'] == pytest.approx(again['source_p_kw'], rel=1e-6)


def test_the_battery_reversal_takes_its_own_frequency(quiet):
    def run(before):
        network = {k: v for k, v in _ring(OPENDSS, _battery(sn_mva='1', scaling='0.5')).items() if k != '0'}
        dss.Basic.ClearAll()
        dss.Text.Command(f'set DefaultBaseFrequency={before}')
        with quiet():
            return json.loads(oe.bess_dispatch_reversal(network, {
                'storage_id': 'cell-bat', 'poc_bus_id': 'b', 'p_start_mw': 0.6, 'p_end_mw': -0.6, 'pre_hold_s': 1, 'ramp_s': 1,
                'post_hold_s': 1, 'dt': 0.5, 'frequency': 50, 'engine': 'opendss'}))
    after_60, after_50 = run('60'), run('50')
    assert after_60['bus_voltage'] == after_50['bus_voltage']
    assert after_50['p_mw'][0]['values'][0] == pytest.approx(0.6)       # as asked for, not scaled


def test_a_dead_circuit_is_not_a_solution():
    dss.Basic.ClearAll()
    for command in ('set DefaultBaseFrequency=60', 'New Circuit.c bus1=a basekv=20 Mvasc3=1000', 'set DefaultBaseFrequency=50',
                    'New Load.l bus1=a kV=20 kW=1000', 'set voltagebases=[20]', 'calcv', 'solve'):
        dss.Text.Command(command)
    assert dss.Solution.Converged() and not od._opendss_circuit_has_usable_solution(dss)
    dss.Basic.ClearAll()


def _battery(**more):
    return {'typ': 'Storage0', 'name': 'bat', 'id': 'cell-bat', 'userFriendlyName': 'Battery 1', 'bus': 'b', 'p_mw': '-0.6', 'q_mvar': '0',
            'sn_mva': '0.2', 'max_e_mwh': '2', 'min_e_mwh': '0', 'soc_percent': '50', 'in_service': 'true', **more}


@pytest.mark.parametrize('study', [OPENDSS, PANDAPOWER])
def test_a_storage_above_its_rating_is_named(client, quiet, study):
    said = lambda **more: [w for w in _post(client, quiet, _ring(study, _battery(**more))).get('warnings') or [] if 'MVA rating' in w]
    assert said() == ["Storage 'Battery 1': -0.6 MW and 0 Mvar are above its 0.2 MVA rating, so it runs at -0.2 MW and 0 Mvar."]
    assert not said(sn_mva='0.6') and not said(sn_mva='0') and not said(in_service='false')


def test_a_generator_holds_its_voltage_whatever_the_reactive_power(client, quiet):
    machine = {'typ': 'Generator0', 'name': 'gen1', 'id': 'cell-gen1', 'userFriendlyName': 'G', 'bus': 'b', 'p_mw': '5', 'q_mvar': '0',
               'vm_pu': '1.05', 'sn_mva': '6', 'cos_phi': '0.85', 'xdss_pu': '0.2', 'rdss_ohm': '0.01', 'in_service': 'true',
               'min_q_mvar': -5, 'max_q_mvar': 5}
    heavy = _load('big', 'b', 2) | {'q_mvar': '20'}
    ours, result = _volts(client, quiet, _ring(OPENDSS, machine, heavy))
    assert result['generators'][0]['q_mvar'] > 11                   # past the 10 Mvar it used to stop at
    assert ours['b'] == pytest.approx(1.05, abs=1e-3)


def _sgen(**more):
    return {'typ': 'Static Generator0', 'name': 'sg', 'id': 'cell-sg', 'userFriendlyName': 'SG', 'bus': 'c', 'p_mw': '4', 'q_mvar': '1',
            'sn_mva': '5', 'type': 'wye', 'rx': '0.1', 'k': '1.1', 'generator_type': 'current_source',
            'lrc_pu': '0', 'max_ik_ka': '0', 'current_source': 'true', 'in_service': 'true', **more}


def _gen(**more):
    return {'typ': 'Generator0', 'name': 'gen1', 'id': 'cell-gen1', 'userFriendlyName': 'G', 'bus': 'b', 'p_mw': '5', 'q_mvar': '0',
            'vm_pu': '1.01', 'sn_mva': '6', 'cos_phi': '0.85', 'xdss_pu': '0.2', 'rdss_ohm': '0.01', 'vn_kv': '20',
            'pg_percent': '0', 'power_station_trafo': '', 'in_service': 'true', **more}


@pytest.mark.parametrize('element', [
    lambda **k: {**_load('big', 'b', 6), **k}, _sgen, _gen, lambda **k: _battery(sn_mva='1', **k),
    lambda **k: _battery(p_mw='0.6', **k)], ids=['load', 'static generator', 'generator', 'storage', 'storage above its rating'])
def test_the_scaling_factor_counts_as_in_the_load_flow(client, quiet, element):
    def run(study, scaling):
        volts, result = _volts(client, quiet, _ring(study, element(scaling=scaling)))
        return volts, result['externalgrids'][0]['p_mw']
    (_, full), (ours, grid), (theirs, their_grid) = run(OPENDSS, '1'), run(OPENDSS, '0.3'), run(PANDAPOWER, '0.3')
    assert abs(full - grid) > 0.1
    assert ours == pytest.approx(theirs, abs=5e-5)
    assert grid == pytest.approx(their_grid, abs=0.01)


@pytest.mark.parametrize('empty', [None, '', 'None', float('nan')])
def test_a_storage_with_no_state_of_charge_runs(quiet, empty):
    with quiet():
        solved = lambda **more: od._dg_build_and_solve(
            {k: v for k, v in _ring(OPENDSS, _battery(p_mw='0.6', sn_mva='1', **more)).items() if k != '0'}, '50', 'Static')
        half, none = solved(), solved(soc_percent=empty)
        assert not od._opendss_warnings
        full = solved(soc_percent='100')
    assert none['source_p_kw'] == pytest.approx(half['source_p_kw'], rel=1e-6)
    assert full['source_p_kw'] < half['source_p_kw'] - 500
    assert [w for w in od._opendss_warnings if w.startswith("Storage 'Battery 1': Idling at")]


def test_the_screening_takes_the_size_asked_for_unscaled(client, quiet):
    def proposed(scaling):
        study = {'typ': 'DgInterconnectionOpenDss', 'der_id': 'cell-sg', 'der_type': 'Generator', 'proposed_kw': 1500, 'frequency': 50,
                 'run_hosting_capacity': False}
        network = {k: v for k, v in _ring(OPENDSS, _sgen(scaling=scaling)).items() if k != '0'}
        result = _post(client, quiet, {'0': study, **network})
        check = next(c for c in result['checks'] if c['id'] == 'reverse_power')
        return check['value'], check['as_drawn_kw']
    (whole, drawn), (half, drawn_half) = proposed('1'), proposed('0.5')
    assert half == pytest.approx(whole, abs=0.01)
    assert drawn_half - drawn == pytest.approx(2000, rel=0.1)
