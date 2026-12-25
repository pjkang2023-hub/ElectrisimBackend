"""
The reliability study (reliability_electrisim): contingency enumeration over the protection zones.

A small island worked by hand: two 33 kV boards joined by a breaker; on the first, a 5 MW grid-forming battery
station (0.254 MWh above its set-point) and a 10 MW SOFC group; on the second, a second 10 MW group and 15 MW of IT.
Each source behind its own transformer and breaker. Then the C003 rev C.2 reference through the app's route.
"""
import base64
import contextlib
import io
import json
import os

import openpyxl
import pytest

import reliability_electrisim as rel

REF = os.path.join(os.path.dirname(__file__), 'reference')
H_REST = 5 / 60


def _island():
    bus = lambda b, kv=33.0: {'id': b, 'v_nom_kv': kv}  # noqa: E731
    cb = lambda i, f, t: {'id': i, 'from_bus': f, 'to_bus': t, 'normally_closed': True}  # noqa: E731
    tx = lambda i, hv, lv: {'id': i, 'hv_bus': hv, 'lv_bus': lv}  # noqa: E731
    return {
        'id': 'TWO_BOARDS', 'buses': [bus('MV1'), bus('MV2'), bus('ST_HV'), bus('G1_HV'), bus('G2_HV'),
                                      bus('ST_LV', 0.69), bus('G1_LV', 0.69), bus('G2_LV', 0.69)],
        'branches': [], 'switches': [cb('CB_ST', 'ST_HV', 'MV1'), cb('CB_G1', 'G1_HV', 'MV1'),
                                     cb('CB_G2', 'G2_HV', 'MV2'), cb('CB_12', 'MV1', 'MV2')],
        'transformers': [tx('T_ST', 'ST_HV', 'ST_LV'), tx('T_G1', 'G1_HV', 'G1_LV'), tx('T_G2', 'G2_HV', 'G2_LV')],
        'converters': [{'id': 'PCS1', 'bus': 'ST_LV', 's_rated_mva': 5.0, 'control': 'grid_forming_vsm'},
                       {'id': 'G1', 'bus': 'G1_LV', 's_rated_mva': 10.0, 'control': 'grid_following'},
                       {'id': 'G2', 'bus': 'G2_LV', 's_rated_mva': 10.0, 'control': 'grid_following'}],
        'machines': [], 'loads': [{'id': 'IT', 'bus': 'MV2', 'p_mw': 15.0, 'critical': True}],
        'islands': [{'id': 'NORMAL', 'open_switches': [], 'grid_connected': False,
                     'energized_source_ids': ['PCS1', 'G1', 'G2']}],
    }


PARAMS = {'storage_mwh': 0.254, 'p_cold': 0.0, 'it_loads': ['IT']}


def _events(**kw):
    events, zones, p = rel.enumerate_events(_island(), {**PARAMS, **kw})
    return events, {z['id']: z for z in zones}, p


def test_zones_are_cut_by_the_breakers():
    _, zones, _ = _events()
    kinds = {tuple(z['buses']): (z['kind'], tuple(z['members'])) for z in zones.values()}
    assert kinds == {('MV1',): ('87B', ('CB_12', 'CB_G1', 'CB_ST')), ('MV2',): ('87B', ('CB_12', 'CB_G2')),
                     ('ST_HV',): ('87T', ('CB_ST',)), ('G1_HV',): ('87T', ('CB_G1',)), ('G2_HV',): ('87T', ('CB_G2',))}


def test_a_group_lost_the_station_bridges_until_its_storage_runs_out():
    """Group 1 lost: 10 MW sustains 15 MW of IT, 5 MW short - the station bridges it from 0.254 MWh for the 5 min
    of restoration (0.417 MWh needed: 0.163 MWh not served), then nothing bridges the 47.9 h to the repair."""
    events, _, p = _events()
    (e,) = [x for x in events if x['class'] == 'zone' and x['zone'] == 'G1_HV']
    assert e['freq'] == pytest.approx(p['lam_zone'] + p['lam_tx'])
    assert e['it_mw'] == pytest.approx(5.0)
    assert e['it_hot'] == pytest.approx(5 * H_REST - 0.254 + 5 * (48 - H_REST))


def test_an_island_with_no_forming_source_is_dead():
    """The station's zone lost: the two groups cannot form, so all the IT goes, for the repair."""
    events, _, _ = _events()
    (e,) = [x for x in events if x['class'] == 'zone' and x['zone'] == 'ST_HV']
    assert e['it_mw'] == pytest.approx(15.0)
    assert e['it_hot'] == pytest.approx(15.0 * 48)


def test_a_stuck_breaker_opens_the_zone_beyond_until_it_is_isolated():
    """Group 1's breaker sticks: breaker failure opens board 1 too, so the IT board is left with group 2 alone and
    no forming source - dead until restored; counted beyond the plain group fault."""
    events, _, p = _events()
    (e,) = [x for x in events if x['class'] == 'stuck' and x['zone'] == 'G1_HV' and x['detail'] == 'CB_G1']
    assert e['freq'] == pytest.approx((p['lam_zone'] + p['lam_tx']) * p['p_bf'])
    assert e['also'] == ['CB_12', 'CB_G1', 'CB_ST']
    assert e['it_hot'] == pytest.approx(15.0 * H_REST - (5 * H_REST - 0.254))


def test_maintenance_overlap_can_be_switched_off():
    on, _, _ = _events()
    off, _, _ = _events(include_maintenance=False)
    assert any(e['class'] == 'maint' for e in on)
    assert not any(e['class'] == 'maint' for e in off)


def test_two_group_faults_overlapping():
    """Both groups lost at once: each alone leaves 5 MW short once the storage is spent, both together 15 MW - the
    overlap adds 5 MW for the mean overlap of two 48 h repairs (24 h), at lam^2 (48 + 48) / 8760."""
    events, _, p = _events()
    (e,) = [x for x in events if x['class'] == 'overlap' and {x['zone'], x['detail']} == {'G1_HV', 'G2_HV'}]
    lam = p['lam_zone'] + p['lam_tx']
    assert e['freq'] == pytest.approx(lam * lam * 96 / 8760)
    assert e['it_mw'] == pytest.approx(5.0)
    assert e['it_hot'] == pytest.approx(5.0 * 24)
    assert not any(x['class'] == 'overlap' for x in _events(include_second_order=False)[0])


def _with_a_tie():
    """The island with a third board: a second 5 MW battery station on MV3, joined to the IT board by a
    normally-open tie."""
    site = _island()
    site['buses'] += [{'id': 'MV3', 'v_nom_kv': 33.0}, {'id': 'ST2_HV', 'v_nom_kv': 33.0}, {'id': 'ST2_LV', 'v_nom_kv': 0.69}]
    site['switches'] += [{'id': 'CB_ST2', 'from_bus': 'ST2_HV', 'to_bus': 'MV3', 'normally_closed': True},
                         {'id': 'CB_23', 'from_bus': 'MV2', 'to_bus': 'MV3', 'normally_closed': False}]
    site['transformers'].append({'id': 'T_ST2', 'hv_bus': 'ST2_HV', 'lv_bus': 'ST2_LV'})
    site['converters'].append({'id': 'PCS2', 'bus': 'ST2_LV', 's_rated_mva': 5.0, 'control': 'grid_forming_vsm'})
    site['islands'][0]['energized_source_ids'].append('PCS2')
    return site


def test_a_tie_that_fails_to_close():
    """Board 1 faults: the IT board is left with group 2 and no forming source. Closing the tie to station 2 brings
    it back short only 5 MW; if the tie fails to close, all 15 MW stay out to the repair - 10 MW more for 48 h less
    the restoration, at lam_zone x p_fc."""
    events, _, p = rel.enumerate_events(_with_a_tie(), PARAMS)
    (e,) = [x for x in events if x['class'] == 'close' and x['zone'] == 'MV1']
    assert e['freq'] == pytest.approx(p['lam_zone'] * p['p_fc'])
    assert e['also'] == ['CB_23']
    assert e['it_hot'] == pytest.approx(10.0 * (48 - H_REST))


def test_the_workbook_rebuilds_each_frequency_from_the_inputs():
    result = rel.evaluate(_island(), PARAMS)
    wb = openpyxl.load_workbook(io.BytesIO(rel.workbook(result, 'two boards')))
    assert wb.sheetnames == ['Inputs', 'Events', 'Summary']
    ev = wb['Events']
    rows = {ev.cell(row=r, column=1).value: ev.cell(row=r, column=9).value for r in range(2, ev.max_row + 1)
            if ev.cell(row=r, column=1).value}
    assert rows['zone'].startswith('=(D') and 'Inputs!$B$' in rows['zone'] and 'ISNUMBER(H' in rows['stuck']
    assert ev.cell(row=2, column=13).value.startswith('=I2*((1-Inputs!')


def _evaluate_with(data):
    events, _, p = rel.enumerate_events(_island(), {**PARAMS, 'element_data': data})
    return {(e['class'], e['zone'], e['detail']): e for e in events}, p


def test_an_elements_own_rate_and_repair_replace_the_defaults():
    """Group 1's transformer at 0.05 /yr and 200 h to repair: its zone fails at the default bus section plus that
    rate, and stays out 200 h; a bus with its own rate replaces the zone's default bus section."""
    ev, p = _evaluate_with({'T_G1': {'rate': 0.05, 'repair_h': 200}, 'MV2': {'rate': 0.004}})
    g1 = ev[('zone', 'G1_HV', '87T')]
    assert g1['freq'] == pytest.approx(p['lam_zone'] + 0.05)
    assert (g1['own_rate'], g1['bus_default'], g1['tx_default']) == (0.05, 1, 0)
    assert g1['it_hot'] == pytest.approx(5 * H_REST - 0.254 + 5 * (200 - H_REST))
    assert ev[('zone', 'MV2', '87B')]['freq'] == pytest.approx(0.004)


def test_a_breakers_own_failure_to_open():
    ev, p = _evaluate_with({'CB_G1': {'p_bf': 0.02}})
    lam = p['lam_zone'] + p['lam_tx']
    assert ev[('stuck', 'G1_HV', 'CB_G1')]['freq'] == pytest.approx(lam * 0.02)
    assert ev[('stuck', 'MV1', 'CB_ST')]['freq'] == pytest.approx(p['lam_zone'] * p['p_bf'])


def test_the_workbook_carries_the_own_rates():
    result = rel.evaluate(_island(), {**PARAMS, 'element_data': {'T_G1': {'rate': 0.05}, 'CB_G1': {'p_bf': 0.02}}})
    ev = openpyxl.load_workbook(io.BytesIO(rel.workbook(result)))['Events']
    rows = [[ev.cell(row=r, column=c).value for c in range(1, 9)] for r in range(2, ev.max_row + 1)]
    g1 = [r for r in rows if r[0] == 'zone' and r[1] == 'G1_HV']
    stuck = [r for r in rows if r[0] == 'stuck' and r[2] == 'CB_G1']
    assert g1 and g1[0][3:7] == [0.05, 1, 0, 0.0]
    assert stuck and stuck[0][7] == 0.02


def _c003_study(**params):
    pay = json.load(open(os.path.join(REF, 'reference_c003_revc2.diagram_payload.json'), encoding='utf-8'))
    site = json.load(open(os.path.join(REF, 'c003_revC2_site_corrected.json'), encoding='utf-8'))
    key = next(k for k, v in pay.items() if isinstance(v, dict) and 'Parameters' in str(v.get('typ', '')))
    pay[key] = {'typ': 'ReliabilityElectrisim Parameters', 'user_email': 't@t', **{k: str(v) for k, v in params.items()}}
    return pay, site


def test_c003_reference_through_the_route(client, quiet):
    """C003 rev C.2 in its NORMAL state: every event's cells are the drawing's own; the workbook comes back."""
    pay, site = _c003_study(transfer_groups='IT_cordA+IT_cordB')
    with quiet():
        out = json.loads(client.post('/', json={**pay, 'mgtwin_state': {'site': site, 'state_id': 'NORMAL'}})
                         .get_data(as_text=True))
    assert out['error'] is False and out['state'] == 'NORMAL'
    assert out['zones'] == 46
    assert out['by_class']['blackout']['it_mwh_yr'] == pytest.approx(0.05 * (1 - 0.98 ** 3) * 25.0 * 2.0)
    assert out['it_mwh_yr'] == pytest.approx(0.1532, abs=0.002)
    ids = {v.get('id') for v in pay.values() if isinstance(v, dict)}
    assert all(c in ids for e in out['events'] for c in e['cells'])
    assert any(e['cells'] for e in out['events'])
    wb = openpyxl.load_workbook(io.BytesIO(base64.b64decode(out['workbook_xlsx_b64'])))
    ev = wb['Events']
    classes = [ev.cell(row=r, column=1).value for r in range(2, ev.max_row + 1)]
    assert sum(c in ('zone', 'stuck', 'relay', 'maint', 'close', 'overlap', 'blackout') for c in classes) == len(out['events'])


def _two_designs(capex_b=1.0):
    """The island as drawn, and the same with twice the storage at a capex: B loses less."""
    return [{'name': 'A', 'site': _island(), 'state': 'NORMAL', 'capex_meur': 0.0, 'params': {}},
            {'name': 'B', 'site': _island(), 'state': 'NORMAL', 'capex_meur': capex_b, 'params': {'storage_mwh': 0.508}}]


def test_designs_on_one_table():
    out = rel.compare(_two_designs(), PARAMS, crf=0.08)
    a, b = out['designs']
    assert b['it_mwh_yr'] < a['it_mwh_yr']
    assert b['capex_keur_yr'] == pytest.approx(80.0)
    assert b['total_vs_base_keur_yr'] == pytest.approx(b['cost_keur_yr'] + 80.0 - a['cost_keur_yr'])
    assert b['break_even_capex_meur'] == pytest.approx((a['cost_keur_yr'] - b['cost_keur_yr']) / 80.0)
    assert out['ranking'] == ['A', 'B'] and (a['rank'], b['rank']) == (1, 2)


def test_a_sweep_finds_where_two_designs_tie():
    """Swept on the capital recovery factor - pricing only: B's saving pays its annualised capex at
    crf = saving / (capex x 1000), and the ranking turns there."""
    base = rel.compare(_two_designs(), PARAMS, crf=0.08)['designs']
    saving = base[0]['cost_keur_yr'] - base[1]['cost_keur_yr']
    out = rel.compare(_two_designs(), PARAMS, {'param': 'crf', 'values': [0.0, 0.08]}, crf=0.08)
    (tp,) = out['sweep']['tie_points']
    assert tp['value'] == pytest.approx(saving / 1000)
    assert (tp['below'], tp['above']) == ('B', 'A')
    assert [r['ranking'] for r in out['sweep']['rows']] == [['B', 'A'], ['A', 'B']]


def test_a_swept_input_holds_for_every_design():
    out = rel.compare(_two_designs(), PARAMS, {'param': 'storage_mwh', 'values': [0.1, 1.0]}, crf=0.08)
    for row in out['sweep']['rows']:
        assert row['designs']['A']['it_mwh_yr'] == pytest.approx(row['designs']['B']['it_mwh_yr'])


def test_sweep_values():
    assert rel.sweep_values('storage_mwh', '', 0.254) == pytest.approx([0.127, 0.254, 0.508])
    assert rel.sweep_values('lam_tx', '0.02, x0.5, 0.01', 0.01) == pytest.approx([0.005, 0.01, 0.02])
    assert rel.sweep_values('dup_87', 'anything', True) == [0.0, 1.0]


def test_c003_reference_compared_and_swept_through_the_route(client, quiet):
    """C003 rev C.2 beside a copy of itself at a capex, the storage swept: the copy loses what the base loses, its
    break-even capex is nil; the workbook gains its Comparison and Sweep sheets, the base's energy from Summary."""
    pay, site = _c003_study(transfer_groups='IT_cordA+IT_cordB', sweep_param='storage_mwh', sweep_values='x1, x4',
                            crf=0.1, capex_meur=0)
    copy = {k: v for k, v in pay.items() if 'Parameters' not in str(v.get('typ', '') if isinstance(v, dict) else '')}
    key = next(k for k, v in pay.items() if isinstance(v, dict) and 'Parameters' in str(v.get('typ', '')))
    pay[key]['designs'] = [{'name': 'Copy', 'capex_meur': 2.0, 'network': copy, 'own_inputs': 'black_start_steps=3; transfer_groups=IT_cordA+IT_cordB'}]
    with quiet():
        out = json.loads(client.post('/', json={**pay, 'mgtwin_state': {'site': site, 'state_id': 'NORMAL'}})
                         .get_data(as_text=True))
    assert out['error'] is False
    cmp_ = out['comparison']
    base, other = cmp_['designs']
    assert base['it_mwh_yr'] == pytest.approx(out['it_mwh_yr'])
    assert other['name'] == 'Copy' and other['capex_keur_yr'] == pytest.approx(200.0)
    assert other['it_mwh_yr'] == pytest.approx(base['it_mwh_yr']) and other['notes'] == base['notes'] == []
    assert other['break_even_capex_meur'] == pytest.approx(0.0, abs=1e-9)
    rows = cmp_['sweep']['rows']
    assert [r['value'] for r in rows] == pytest.approx([0.254, 1.016])
    assert rows[1]['designs']['Copy']['it_mwh_yr'] <= rows[0]['designs']['Copy']['it_mwh_yr']
    wb = openpyxl.load_workbook(io.BytesIO(base64.b64decode(out['workbook_xlsx_b64'])))
    assert wb.sheetnames == ['Inputs', 'Events', 'Summary', 'Comparison', 'Sweep']
    assert wb['Comparison']['C5'].value == '=Summary!$C$11'
    assert wb['Comparison']['J6'].value.startswith('=RANK(H6')


def test_a_design_whose_inputs_name_none_of_its_loads_is_flagged():
    site = _island()
    assert rel._design_notes(site, {'transfer_groups': [['X_A', 'X_B']], 'it_loads': ['X_A']}) == [
        'none of the IT loads named is on it',
        'its dual-cord pairs name none of its loads: no cord moves to its partner']
    assert rel._design_notes(site, {'it_loads': ['IT']}) == []


def test_monte_carlo_with_flat_profiles_is_the_enumeration():
    """No profile, fixed repairs, storage back at once: the expectation is the enumeration's, exactly, and the
    simulated mean falls within four standard errors of it; the same seed gives the same years."""
    a = rel.monte_carlo(_island(), PARAMS, years=20000, seed=7, repair='fixed')
    assert a['expected']['it_mwh_yr'] == pytest.approx(a['analytic']['it_mwh_yr'], rel=1e-9)
    assert a['expected']['aux_mwh_yr'] == pytest.approx(a['analytic']['aux_mwh_yr'], rel=1e-9, abs=1e-12)
    sim = a['simulated']
    assert abs(sim['it_mwh_yr'] - a['analytic']['it_mwh_yr']) < 4 * sim['it_se']
    assert rel.monte_carlo(_island(), PARAMS, years=2000, seed=7)['simulated'] == \
        rel.monte_carlo(_island(), PARAMS, years=2000, seed=7)['simulated']
    assert sum(b['years'] for b in sim['histogram']) == 20000


def test_monte_carlo_profiles_move_the_expectation():
    """The IT at half its drawn load every hour is the enumeration of a half-loaded island; the storage empty every
    hour is the enumeration without storage."""
    half = _island()
    half['loads'][0]['p_mw'] = 7.5
    mc = rel.monte_carlo(_island(), PARAMS, years=10, it_profile=[0.5] * 24)
    assert mc['expected']['it_mwh_yr'] == pytest.approx(rel.evaluate(half, PARAMS)['it_mwh_yr'], rel=1e-9)
    mc = rel.monte_carlo(_island(), PARAMS, years=10, storage_profile=[0.0])
    assert mc['expected']['it_mwh_yr'] == pytest.approx(rel.evaluate(_island(), {**PARAMS, 'storage_mwh': 0.0})['it_mwh_yr'],
                                                        rel=1e-9)


def test_monte_carlo_storage_spent_by_one_event_is_missing_for_the_next():
    """Faults often enough to follow one another, the same years drawn twice (one seed): with the storage never
    recharged, every event after the first meets it empty, so the years lose more than with it back at once - by
    what the storage is worth in the enumeration (without storage less with it), within a few per cent."""
    often = {**PARAMS, 'lam_tx': 2.0, 'lam_zone': 0.5, 'include_maintenance': False, 'include_second_order': False}
    worth = rel.evaluate(_island(), {**often, 'storage_mwh': 0.0})['it_mwh_yr'] - rel.evaluate(_island(), often)['it_mwh_yr']
    assert worth > 1.0
    never = rel.monte_carlo(_island(), often, years=3000, seed=3, repair='fixed', recharge_h=1e12)['simulated']
    at_once = rel.monte_carlo(_island(), often, years=3000, seed=3, repair='fixed', recharge_h=0)['simulated']
    assert never['it_mwh_yr'] - at_once['it_mwh_yr'] == pytest.approx(worth, rel=0.05)


def test_c003_reference_monte_carlo_through_the_route(client, quiet):
    """C003 rev C.2 with a year-long Monte Carlo, the IT on a daily profile pasted as numbers: the enumeration it
    reports is the study's own, the profile lowers the expectation (the IT below its drawn load at night), and the
    workbook gains its Monte Carlo sheet."""
    day = ' '.join(['0.8'] * 8 + ['1.0'] * 16)
    pay, site = _c003_study(transfer_groups='IT_cordA+IT_cordB', mc_years=2000, mc_seed=5, mc_it_profile=day,
                            mc_recharge_h=2)
    with quiet():
        out = json.loads(client.post('/', json={**pay, 'mgtwin_state': {'site': site, 'state_id': 'NORMAL'}})
                         .get_data(as_text=True))
    assert out['error'] is False
    mc = out['monte_carlo']
    assert mc['years'] == 2000 and mc['recharge_h'] == 2.0
    assert mc['analytic']['it_mwh_yr'] == pytest.approx(out['it_mwh_yr'], rel=1e-9)
    assert mc['expected']['it_mwh_yr'] < mc['analytic']['it_mwh_yr']
    wb = openpyxl.load_workbook(io.BytesIO(base64.b64decode(out['workbook_xlsx_b64'])))
    assert wb.sheetnames[-1] == 'Monte Carlo'


def test_monte_carlo_series_from_a_time_series_run():
    """Series in place of profiles: the IT load at 7.5 MW every hour is the half-loaded island's enumeration; the
    station's battery at its floor every hour is the enumeration without storage."""
    half = _island()
    half['loads'][0]['p_mw'] = 7.5
    mc = rel.monte_carlo(_island(), PARAMS, years=10, load_series={'IT': [7.5] * 24})
    assert mc['expected']['it_mwh_yr'] == pytest.approx(rel.evaluate(half, PARAMS)['it_mwh_yr'], rel=1e-9)
    mc = rel.monte_carlo(_island(), PARAMS, years=10, storage_series={'PCS1': [0.0] * 24})
    assert mc['expected']['it_mwh_yr'] == pytest.approx(rel.evaluate(_island(), {**PARAMS, 'storage_mwh': 0.0})['it_mwh_yr'],
                                                        rel=1e-9)
    assert mc['profiles']['from_time_series'] == ['PCS1']


def test_a_time_series_run_mapped_onto_the_drawing():
    """C003 rev C.2: each battery's charge above its floor lands on the grid-forming PCS it sits behind (635 kWh at
    65 % with a 10 % floor: 0.349 MWh), each load's MW on its own name; quarter-hour steps averaged to hours; what
    the drawing does not have is named."""
    pay, _ = _c003_study()
    bats = [v for v in pay.values() if isinstance(v, dict) and str(v.get('typ', '')).startswith('Battery')]
    ts = {'time_step_s': 900,
          'stores': {b['name']: {'id': b['id'], 'soc': [60.0, 70.0] * 2} for b in bats} | {'mxCell_X': {'soc': [50]}},
          'loads': {'mxCell_958': {'id': 'mxCell_958', 'p_mw': [10.0, 12.0, 14.0, 16.0]}}}
    loads, storage, notes = rel.time_series_inputs(ts, pay)
    assert sorted(storage) == ['PCS1', 'PCS2', 'PCS3', 'PCS4', 'PCS5', 'PCS6']
    assert storage['PCS1'] == pytest.approx([0.55 * 0.635])
    assert loads == {'IT_cordA': [13.0]}
    assert notes == ['store mxCell_X: no battery behind a PCS on this drawing']


def test_a_time_series_run_past_its_window_is_read_at_its_ceiling():
    """A run that pushed a battery past its 90 % ceiling (a surplus the plant could not absorb) gives the Monte Carlo
    no more than its window holds: 635 kWh from 10 to 90 %, 0.508 MWh."""
    pay, _ = _c003_study()
    bats = [v for v in pay.values() if isinstance(v, dict) and str(v.get('typ', '')).startswith('Battery')]
    ts = {'time_step_s': 3600, 'stores': {b['name']: {'id': b['id'], 'soc': [100.0]} for b in bats}, 'loads': {}}
    _, storage, _ = rel.time_series_inputs(ts, pay)
    assert storage['PCS1'] == pytest.approx([0.8 * 0.635])


def _feeder(plain=('SW1', 'SW2'), tie=False):
    """Grid - CB_1 - A (1 MW) - SW1 - B (2 MW) - SW2 - C (4 MW), each bus with a rate of its own; with tie, a second
    feeder from the grid, CB_2 - D, and an open switch TIE from D to C."""
    bus = lambda b: {'id': b, 'v_nom_kv': 20.0}  # noqa: E731
    sw = lambda i, f, t, closed=True: {'id': i, 'from_bus': f, 'to_bus': t, 'normally_closed': closed}  # noqa: E731
    more = [sw('CB_2', 'G', 'D'), sw('TIE', 'D', 'C', False)] if tie else []
    site = {'id': 'F', 'buses': [bus(b) for b in ('G', 'A', 'B', 'C') + (('D',) if tie else ())], 'branches': [],
            'transformers': [], 'converters': [], 'machines': [],
            'switches': [sw('CB_1', 'G', 'A'), sw('SW1', 'A', 'B'), sw('SW2', 'B', 'C')] + more,
            'loads': [{'id': f'L{b}', 'bus': b, 'p_mw': mw} for b, mw in (('A', 1.0), ('B', 2.0), ('C', 4.0))],
            'islands': [{'id': 'NORMAL', 'open_switches': [], 'grid_connected': True, 'energized_source_ids': []}]}
    params = {'grid_buses': ['G'], 'it_loads': [], 'plain_switches': list(plain) + (['TIE'] if tie else []),
              'element_data': {'A': {'rate': 0.1}, 'B': {'rate': 0.2}, 'C': {'rate': 0.4}}}
    return site, params


def _feeder_faults(tie=False, plain=('SW1', 'SW2'), **kw):
    site, params = _feeder(plain, tie)
    events, zones, _ = rel.enumerate_events(site, {**params, **kw})
    return events, {e['buses'][0]: e for e in events if e['class'] == 'zone' and e['buses'][0] in 'ABC'}, zones


def test_plain_switches_trip_with_their_zone_and_isolate_the_failed_section():
    """7 MW is out for the 5 min of switching whichever section fails, then what the failed one still cuts off."""
    _, by, zones = _feeder_faults()
    (z,) = [z for z in zones if 'A' in z['buses']]
    assert z['members'] == ['CB_1'] and [x['buses'] for x in z['sections']] == [['A'], ['B'], ['C']]
    assert [by[b]['freq'] for b in 'ABC'] == pytest.approx([0.1, 0.2, 0.4])
    after = 48 - H_REST
    assert [by[b]['aux'] for b in 'ABC'] == pytest.approx([7 * 48, 7 * H_REST + 6 * after, 7 * H_REST + 4 * after])
    assert [by[b]['also'] for b in 'ABC'] == [['SW1'], ['SW1', 'SW2'], ['SW2']]


def test_an_open_tie_picks_up_the_healthy_sections_beyond_the_failed_one():
    events, by, _ = _feeder_faults(tie=True)
    after = 48 - H_REST
    assert [by[b]['aux'] for b in 'ABC'] == pytest.approx([7 * H_REST + mw * after for mw in (1, 2, 4)])
    close = {e['buses'][0]: e['aux'] for e in events if e['class'] == 'close'}
    assert close == pytest.approx({'A': 6 * after, 'B': 4 * after})     # a tie that fails to close: until the repair


def test_a_switching_time_as_long_as_the_repair_gains_nothing():
    _, by, _ = _feeder_faults(restore_min=48 * 60)
    assert [by[b]['aux'] for b in 'ABC'] == pytest.approx([7 * 48] * 3)


def test_a_zone_counts_its_default_bus_section_once():
    site, params = _feeder()
    events, _, p = rel.enumerate_events(site, {**params, 'element_data': None})
    freq = {e['buses'][0]: e['freq'] for e in events if e['class'] == 'zone'}
    assert freq == pytest.approx({'A': p['lam_zone'], 'B': 0.0, 'C': 0.0, 'G': p['lam_zone']})


def test_maintenance_beyond_the_switching_counts_only_what_it_adds():
    """With CB_2 out for maintenance the tie feeds nothing, and nothing is lost that the fault does not lose alone."""
    events, _, _ = _feeder_faults(tie=True)
    assert not [e for e in events if e['class'] == 'maint' and e['zone'].startswith('A')]


def test_the_expected_energy_of_a_divided_zone_is_its_events_in_the_workbook_too():
    site, params = _feeder(tie=True)
    r = rel.evaluate(site, {**params, 'include_second_order': True})
    assert sum(e['freq'] * e['aux'] for e in r['events']) == pytest.approx(r['aux_mwh_yr'])
    assert openpyxl.load_workbook(io.BytesIO(rel.workbook(r)))['Events'].max_row > len(r['events'])


def _drawn_zones(payload):
    site, _, drawn, _, _ = rel._drawn(payload)
    return rel.zones(site, dict(rel.DEFAULTS, **drawn))


def _radial(kind):
    """The radial reference without its gas engine, a switch of a type at the head of cable LA2 (None: no switch)."""
    with open(os.path.join(REF, 'reference_radial.diagram_payload.json'), encoding='utf-8') as fh:
        d = json.load(fh)
    for k in [k for k, v in d.items() if isinstance(v, dict) and str(v.get('typ', '')).startswith('Generator')]:
        d.pop(k)
    of = lambda n: next(v['name'] for v in d.values() if isinstance(v, dict) and v.get('userFriendlyName') == n)  # noqa: E731
    if kind is not None:
        d['900'] = {'typ': 'Switch9', 'id': 'sw9', 'name': 'SW_LA2', 'userFriendlyName': 'SW_LA2', 'bus': of('A1'),
                    'element': of('LA2'), 'et': 'l', 'type': kind, 'closed': 'true', 'in_ka': '0', 'z_ohm': '0'}
    return d


@pytest.mark.parametrize('kind', ['LS', 'LBS', 'DS', ' lbs '])
def test_a_plain_switch_drawn_in_a_feeder_isolates_but_does_not_clear(kind):
    """A fault beyond it still trips the feeder's breaker: one zone in two sections (every switch was a breaker)."""
    (z,) = [z for z in _drawn_zones(_radial(kind)) if 'SW_LA2' in str(z['sections'])]
    assert 'SW_LA2' not in z['members'] and len(z['sections']) == 2


@pytest.mark.parametrize('kind', ['CB', '', 'fuse'])
def test_a_breaker_or_an_unknown_type_still_bounds_a_zone(kind):
    assert [z for z in _drawn_zones(_radial(kind)) if 'SW_LA2' in z['members']]
    assert all(len(z['sections']) == 1 for z in _drawn_zones(_radial(kind)))


@pytest.mark.parametrize('kind, restore_min, mwh', [('LBS', 5, 16.901), ('LBS', 48 * 60, 19.776), (None, 5, 19.776)])
def test_the_radial_feeder_agrees_with_etap(kind, restore_min, mwh):
    """ETAP 19.0.1's distribution reliability on the same feeder, switch and switching times: energy not supplied."""
    events = rel.study(_radial(kind), {'restore_min': restore_min})['events']
    assert sum(e['freq'] * e['aux'] for e in events if e['class'] == 'zone') == pytest.approx(mwh, rel=1e-3)


@pytest.mark.parametrize('tie', [False, True])
def test_the_monte_carlo_replays_a_divided_zone_as_the_enumeration_found_it(tie):
    events, _, _ = _feeder_faults(tie=tie, _recipes=True, include_second_order=True)
    site, params = _feeder(tie=tie)
    net = rel.Network(site, site['islands'][0], dict(rel.DEFAULTS, **params))
    for e in events:
        assert rel._replay(net, e['recipe'], 'hot', 1.0, 1.0, None, {}) == pytest.approx((e['it_hot'], e['aux']))


_ETAP_SWITCHES = {'SW_LA2': ('A1', 'LA2', 'l', 'true'), 'SW_LA1E': ('A1', 'LA1', 'l', 'true'),
                  'SW_LB2': ('B1', 'LB2', 'l', 'true'), 'TIE': ('A2', 'B2', 'b', 'false')}


@pytest.mark.parametrize('tie_type', ['LBS', 'CB'])
@pytest.mark.parametrize('names, mwh, village_h', [
    (('SW_LA2', 'TIE'), 15.918708, 2.547333), (('SW_LA1E', 'SW_LA2', 'SW_LB2'), 13.067667, 2.547333),
    (('SW_LA1E', 'SW_LA2', 'SW_LB2', 'TIE'), 9.210375, 0.630667)])
def test_several_switches_and_an_open_tie_agree_with_etap(names, mwh, village_h, tie_type):
    """ETAP 19.0.1 again. With the cable LA1 a section of its own, the bus section's default rate is still A1's,
    and an open breaker as the tie does not draw it to its own end."""
    d = _radial(None)
    of = lambda n: next(v['name'] for v in d.values() if isinstance(v, dict) and v.get('userFriendlyName') == n)  # noqa: E731
    for i, n in enumerate(names):
        bus, element, et, closed = _ETAP_SWITCHES[n]
        d[str(900 + i)] = {'typ': f'Switch{9 + i}', 'id': n, 'name': n, 'userFriendlyName': n, 'bus': of(bus),
                           'element': of(element), 'et': et, 'type': tie_type if n == 'TIE' else 'LBS',
                           'closed': closed, 'in_ka': '0', 'z_ohm': '0'}
    total = lambda: sum(e['freq'] * e['aux'] for e in rel.study(d)['events'] if e['class'] == 'zone')  # noqa: E731
    assert total() == pytest.approx(mwh, rel=1e-6)
    for v in d.values():
        if isinstance(v, dict) and str(v.get('typ', '')).startswith('Load') and v['userFriendlyName'] != 'Village A':
            v['p_mw'] = 0
    assert total() / 1.5 == pytest.approx(village_h, rel=1e-5)


@pytest.mark.parametrize('plain, hv_breaker, mwh, village', [
    (['CB_A'], False, 19.7895, (0.093, 4.464)),
    (['CB_A', 'CB_B', 'CB_T1', 'Wind feeder breaker'], True, 19.833333, (0.275, 4.479167)),
    (['CB_A', 'CB_B', 'CB_T1', 'Wind feeder breaker'], False, 19.833333, (0.275, 4.479167))])
def test_a_fault_with_no_breaker_of_its_own_trips_the_next_one_upstream(plain, hv_breaker, mwh, village):
    """Feeder breakers made plain switches: a fault trips the transformer's breaker, the one on its 110 kV side, or with
    none the whole network, and the switches then isolate it. It was left out. By hand: Village's own 0.093 a year for
    48 h, and the other 0.182 for the 5 min of switching."""
    d = _radial(None)
    of = lambda n: next(v for v in d.values() if isinstance(v, dict) and v.get('userFriendlyName') == n)  # noqa: E731
    for n in plain:
        of(n)['type'] = 'LBS'
    if hv_breaker:
        d['900'] = {'typ': 'Switch9', 'id': 'h', 'name': 'CB_HV', 'userFriendlyName': 'CB_HV', 'et': 't', 'type': 'CB',
                    'bus': of('110 kV supply')['name'], 'element': of('Main transformer')['name'], 'closed': 'true',
                    'in_ka': '0', 'z_ohm': '0'}
    for v in d.values():
        if isinstance(v, dict) and str(v.get('typ')).startswith('Bus'):
            v['rel_failure_rate'] = 0 if v['userFriendlyName'] in ('A2', 'B2', 'LV network A') else 0.001
    zone = lambda r: [e for e in r['events'] if e['class'] == 'zone' and e['aux'] > 0]  # noqa: E731
    out = rel.study(d)
    assert sum(e['freq'] * e['aux'] for e in zone(out)) == pytest.approx(mwh, rel=1e-6)
    assert bool(out['warnings']) == (len(plain) == 4 and not hv_breaker)
    for v in d.values():
        if isinstance(v, dict) and str(v.get('typ', '')).startswith('Load') and v['userFriendlyName'] != 'Village A':
            v['p_mw'] = 0
    mine = zone(rel.study(d))
    assert (sum(e['freq'] for e in mine), sum(e['freq'] * e['aux'] for e in mine) / 1.5) == pytest.approx(village, rel=1e-6)


def test_a_stub_between_a_breaker_and_its_transformer_is_no_bus_section():
    """CB_1 - T1 (110/20) - B, one zone with nothing to clear a fault at 20 kV: the transformer and one bus section."""
    site, params = _feeder()
    site['buses'] += [{'id': 'T1.hv', 'v_nom_kv': 110.0}]
    site['switches'] = [{'id': 'CB_1', 'from_bus': 'G', 'to_bus': 'T1.hv', 'normally_closed': True}]
    site['transformers'] = [{'id': 'T1', 'hv_bus': 'T1.hv', 'lv_bus': 'A'}]
    zones = {tuple(z['buses']): z for z in rel.zones(site, dict(rel.DEFAULTS, **params))}
    assert zones[('A', 'T1.hv')]['members'] == ['CB_1'] and zones[('A', 'T1.hv')]['bus_sections'] == [['A']]
    assert zones[('B',)]['members'] == []


def test_a_large_network_without_breakers_names_twenty_of_its_elements():
    buses = [{'id': f'B{i:02d}', 'v_nom_kv': 110.0} for i in range(26)]
    lines = [{'id': f'L{i:02d}', 'from_bus': f'B{i:02d}', 'to_bus': f'B{i + 1:02d}'} for i in range(25)]
    (note,) = rel.unprotected_zones({'buses': buses, 'branches': lines, 'transformers': [], 'switches': []}, dict(rel.DEFAULTS))
    assert 'L19 and 5 more: ' in note and 'L20' not in note
