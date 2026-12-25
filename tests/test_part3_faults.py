"""
The planning studies' faults found in Part 3 of the Electrisim-only check: site screening, economic analysis,
the reliability of a drawn network; and the load flow's warning of a generator beyond its reactive limits.
"""
import copy
import json
import os

import numpy as np
import pandapower as pp
import pytest

import data_center_site_screening_electrisim as scr
import pandapower_electrisim as pe
import reliability_electrisim as rel
from mgtwin_site_io import payload_to_site
from test_reliability import _island

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITS = dict(voltage_limits=True, thermal_limits=True, min_vm_pu=0.95, max_vm_pu=1.05, max_loading_percent=100.0)


def _payload(name):
    with open(os.path.join(HERE, 'reference', f'{name}.diagram_payload.json'), encoding='utf-8') as handle:
        return json.load(handle)


def _post(client, quiet, request):
    with quiet():
        text = client.post('/', json=request).get_data(as_text=True)
    return json.loads(text)


# --- Site screening -----------------------------------------------------------------------------------

def _screen(net, **params):
    out = json.loads(scr.site_screening_analysis(net, {'site_load_ids': 'Site', 'mw_sizes': '10', 'include_n11': 'false', **params}))
    assert not out.get('error'), out.get('error')
    return out


def _two_feeds(scaling=1.0, x_ohm=1.0):
    """A site at the end of two parallel 110 kV lines."""
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110.0, name='A'), pp.create_bus(net, 110.0, name='B')
    pp.create_ext_grid(net, a)
    for n in ('L1', 'L2'):
        pp.create_line_from_parameters(net, a, b, 10.0, 0.05, x_ohm, 0.0, 0.3, name=n)
    pp.create_load(net, b, p_mw=5.0, q_mvar=1.0, scaling=scaling, name='Site')
    return net


def test_site_size_is_what_the_site_draws_whatever_its_scaling():
    """A load drawn with scaling 0.6 had every size run at 0.6 of it, and its headroom read 1/0.6 too high."""
    (plain,), (scaled,) = (_screen(_two_feeds(s))['screening_results'] for s in (1.0, 0.6))
    assert scaled['headroom_mw'] == plain['headroom_mw']
    assert scaled == plain


def test_outages_with_the_same_name_keep_their_own_state_without_the_site():
    """Two lines both called "Line": the spur's outage leaves its bus dead with the site or without."""
    net = _two_feeds()
    spur = pp.create_bus(net, 110.0, name='Spur')
    pp.create_line_from_parameters(net, 0, spur, 1.0, 0.05, 0.4, 0.0, 0.3, name='L1')
    net.line['name'] = 'Line'
    net.line = net.line.reindex([2, 0, 1])        # the spur's first: the last one's result stood for all three
    (row,) = _screen(net)['screening_results']
    assert row['worst_n1_violations'] == 0
    assert row['upgrade_likely'] is False


def test_an_outage_only_the_site_makes_unsolvable_means_an_upgrade():
    """
    40 ohm a line at 110 kV: 150 MW solves over two, and over one it is past the nose (V^2 / 2X x (1 - sin phi) /
    cos phi is about 109 MW at 0.95). It was counted in n1_failed_cases, and the answer was still "within limits".
    """
    net = _two_feeds(x_ohm=4.0)
    (row,) = _screen(net, mw_sizes='150', min_vm_pu='0.5', thermal_limits='false')['screening_results']
    assert row['headroom_mw'] > 150
    assert row['worst_n1_violations'] == 0 and row['n1_failed_cases'] == 2
    assert row['upgrade_likely'] is True
    assert '2 outage(s) have no load flow solution' in row['notes'] and 'L1' in row['notes']


def test_an_outage_unsolvable_without_the_site_too_is_not_charged_to_it():
    assert scr._unsolved_note([], ['Gen_G1']) == \
        '1 outage(s) do not solve even without the site, so they are not judged: Gen G1.'
    net = _two_feeds()
    case = {'name': 'Line_L1', 'type': 'line', 'element_idx': 0}
    net.load.loc[0, 'p_mw'] = 1e5
    worst, _, failed, anyway, _, _ = scr._run_contingency_batch(net, [case], LIMITS, without_site=[None])
    assert (worst, failed, anyway) == (0, [], ['Line_L1'])


def _all_kinds():
    net = _two_feeds()
    c = pp.create_bus(net, 20.0, name='C')
    d = pp.create_bus(net, 10.0, name='D')
    for n in ('T1', 'T2'):
        pp.create_transformer_from_parameters(net, 0, c, 25.0, 110.0, 20.0, 0.4, 12.0, 14.0, 0.07, name=n)
    pp.create_transformer3w_from_parameters(net, 0, c, d, 110.0, 20.0, 10.0, 25.0, 25.0, 10.0, 11.0, 11.0, 11.0,
                                            0.3, 0.3, 0.3, 10.0, 0.05, name='T3')
    pp.create_gen(net, c, p_mw=5.0, vm_pu=1.0, name='G')
    return net


def test_double_outages_pair_every_kind_of_element():
    """Transformers with each other, three-winding ones and generators were never paired."""
    net = _all_kinds()
    cases, total = scr._build_n11_cases(net, 'all')
    assert total == len(cases) == 6 * 5 // 2      # 2 lines, 2 + 1 transformers, 1 generator
    kinds = {frozenset(t for t, _ in c['outages']) for c in cases}
    assert {frozenset(['trafo']), frozenset(['trafo', 'trafo3w']), frozenset(['trafo3w', 'gen'])} <= kinds
    assert scr._build_n11_cases(net, 'transformer')[1] == 3


def test_double_outages_beyond_the_cap_are_those_carrying_the_most(monkeypatch):
    monkeypatch.setattr(scr, 'N11_MAX_CASES', 1)
    net = _all_kinds()
    net.load.loc[0, 'p_mw'] = 60.0                # the two lines carry 30 MW each, the rest a few
    (case,), total = scr._build_n11_cases(net, 'all')
    assert total == 15 and case['name'] == 'N11_L1+L2'
    out = _screen(net, include_n11='true')
    assert out['summary']['n11_cases_possible'] == 15
    assert 'the 1 of 15 pairs carrying the most MVA' in out['screening_results'][0]['notes']


# --- Economic analysis --------------------------------------------------------------------------------

def test_yearly_losses_are_not_read_off_straight_lines():
    """A square law over eleven loads and eleven generations: straight lines read above it, the cubic is on it."""
    axes = np.linspace(0.1, 1.3, 11), np.linspace(0.0, 1.0, 11)
    law = lambda l, g: 0.02 + 0.3 * l * l - 0.2 * l * g + 0.1 * g * g        # noqa: E731
    grid = law(axes[0][:, None], axes[1][None, :])
    rng = np.random.default_rng(1)
    points = rng.uniform(0.1, 1.3, 500), rng.uniform(0.0, 1.0, 500)
    assert pe._economic_interpolate(axes, grid, points) == pytest.approx(law(*points), abs=1e-12)
    # one axis alone, and a value missing: the hours beside it are read off straight lines or not at all
    one = pe._economic_interpolate((axes[0], np.array([1.0])), grid[:, -1:], (points[0], np.ones(500)))
    assert one == pytest.approx(law(points[0], 1.0), abs=1e-12)
    grid[10, :] = np.nan
    out = pe._economic_interpolate(axes, grid, points)
    assert (np.isnan(out) == (points[0] > axes[0][9])).all()
    ok = np.isfinite(out)
    assert out[ok] == pytest.approx(law(points[0][ok], points[1][ok]), abs=2e-3)


def test_economic_analysis_of_a_network_with_a_dc_side(client, quiet):
    """The AI factory did not converge; its losses are what its sources give less what its loads take."""
    request = _payload('reference_ai_factory_800vdc')
    key = next(k for k, v in request.items() if 'Parameters' in str(v.get('typ')))
    flow = _post(client, quiet, request)
    request[key] = {'typ': 'EconomicAnalysisPandaPower Parameters', 'frequency': '60', 'currency': 'EUR',
                    'use_generation_profile': True, 'time_steps': 8760, 'load_profile': 'constant',
                    'generation_profile': 'constant', 'user_email': 't@t'}
    out = _post(client, quiet, request)
    assert not out.get('error'), out.get('error')
    given = sum(r['p_mw'] for k in ('externalgrids', 'generators', 'ders') for r in flow.get(k) or [])
    taken = sum(r['p_mw'] for k in ('loads', 'loadsdc', 'motors') for r in flow.get(k) or [])
    assert out['total_power_losses_mw'] == pytest.approx(given - taken, abs=2e-4)
    assert out['total_energy_losses_annual_mwh'] == pytest.approx(8760 * out['total_power_losses_mw'], rel=1e-4)
    assert {'Converter', 'DC Line', 'Transformer'} <= {r['element_type'] for r in out['power_losses_breakdown']}


# --- Reliability of a drawn network -------------------------------------------------------------------

def test_a_line_breaker_is_in_series_with_its_line():
    site = payload_to_site(_payload('reference_radial'))
    (br,) = [b for b in site['branches'] if b['id'] == 'LA1']
    (sw,) = [s for s in site['switches'] if s['id'] == 'CB_A']
    assert (br['from_bus'], br['to_bus']) == ('A1', 'LA1.to')
    assert (sw['from_bus'], sw['to_bus']) == ('20 kV substation', 'LA1.to')
    assert {'id': 'LA1.to', 'v_nom_kv': 20.0} in site['buses']


def _reliability(client, quiet, request):
    key = next(k for k, v in request.items() if 'Parameters' in str(v.get('typ')))
    request[key] = {'typ': 'ReliabilityElectrisim Parameters', 'user_email': 't@t'}
    return _post(client, quiet, request)


@pytest.mark.parametrize('scaling, factor', [('0.6', 0.6), (0, 0.0), ('1.5', 1.5), ('', 1.0), (None, 1.0)])
def test_reliability_counts_a_load_at_its_scaling(client, quiet, scaling, factor):
    """A load drawn at 0.6 was counted in full: the study read p_mw and left the scaling factor out."""
    scaled, written_out = _payload('reference_radial'), _payload('reference_radial')
    for request in (scaled, written_out):
        load = next(v for v in request.values() if v.get('userFriendlyName') == 'Village A')
        if request is scaled:
            load['scaling'] = scaling
        else:
            load.update(p_mw=str(float(load['p_mw']) * factor), q_mvar=str(float(load['q_mvar']) * factor), scaling='1')
    (a,), (b,) = ([x for x in payload_to_site(r)['loads'] if x['id'] == 'Village'] for r in (scaled, written_out))
    assert (a['p_mw'], a['q_mvar']) == pytest.approx((1.5 * factor, b['q_mvar']))
    got, want = _reliability(client, quiet, scaled), _reliability(client, quiet, written_out)
    assert got['error'] is False
    assert got['aux_mwh_yr'] == pytest.approx(want['aux_mwh_yr'], rel=1e-12)


def test_radial_reference_zones_and_energy_not_served(client, quiet):
    """
    Each feeder is a zone of its own and the main transformer has one; against an independent enumeration of the
    drawing. The feeders were one zone, the transformer never failed: 50.2 MWh and 30.4 kEUR a year.
    """
    request = _payload('reference_radial')
    key = next(k for k, v in request.items() if 'Parameters' in str(v.get('typ')))
    request[key] = {'typ': 'ReliabilityElectrisim Parameters', 'user_email': 't@t'}
    out = _post(client, quiet, request)
    assert out['error'] is False and out['zones'] == 5
    zones = {e['zone']: e for e in out['events'] if e['class'] == 'zone'}
    assert zones['110 kV supply+Main transformer.lv']['freq'] == pytest.approx(0.011)
    assert out['aux_mwh_yr'] == pytest.approx(18.7, abs=0.1)
    assert out['cost_keur_yr'] == pytest.approx(9.4, abs=0.1)
    assert out['it_mwh_yr'] == 0.0                # it has no IT load
    assert out['warnings'] == []


def test_a_long_shortfall_is_charged_to_it_only_up_to_the_it_load():
    """10 MW of IT and 10 MW of auxiliaries, 5 MW supplied for a 48 h repair: 10 and 5 MW short, not 15 of IT."""
    site = _island()
    site['loads'] = [{'id': 'IT', 'bus': 'MV2', 'p_mw': 10.0, 'critical': True}, {'id': 'AUX', 'bus': 'MV2', 'p_mw': 10.0}]
    for c in site['converters'][1:]:
        c['s_rated_mva'] = 2.5
    net = rel.Network(site, site['islands'][0], dict(rel.DEFAULTS, it_loads=['IT']))
    out = net.balance(net.islands(), 48.0, storage=False)
    assert (out['it_mw'], out['aux_mw']) == pytest.approx((10.0, 5.0))
    assert (out['it_mwh'], out['aux_mwh']) == pytest.approx((480.0, 240.0))


def test_a_cold_restart_falls_inside_the_repair():
    """The IT's own board faults: all 15 MW are out for the 48 h repair, cold restart or not. It read 57 h less the
    switching for a cold one; the year-long simulation's expectation follows the same events."""
    params = {'storage_mwh': 0.254, 'p_cold': 1.0, 'it_loads': ['IT']}
    events, _, _ = rel.enumerate_events(_island(), params)
    (e,) = [x for x in events if x['class'] == 'zone' and x['zone'] == 'MV2']
    assert e['it_hot'] == pytest.approx(15.0 * 48)
    assert e['it_cold'] == pytest.approx(15.0 * 48)
    mc = rel.monte_carlo(_island(), params, years=10, repair='fixed')
    assert mc['expected']['it_mwh_yr'] == pytest.approx(mc['analytic']['it_mwh_yr'], rel=1e-9)


def test_what_no_breaker_clears_is_said():
    site = _island()
    site['switches'] = [s for s in site['switches'] if s['id'] != 'CB_G2']
    site['buses'].append({'id': 'FAR', 'v_nom_kv': 33.0})
    site['transformers'].append({'id': 'T_FAR', 'hv_bus': 'FAR', 'lv_bus': 'G2_LV'})
    assert rel.unprotected_zones(site, dict(rel.DEFAULTS)) == \
        ['No breaker is drawn that clears a fault on T_FAR, T_G2: '
         'each is counted as an outage of all it is connected to.']


# --- Load flow: a generator beyond its reactive limits ------------------------------------------------

def _gen_net(**gen):
    net = _two_feeds()
    pp.create_gen(net, 1, p_mw=10.0, vm_pu=1.05, name='G1', **gen)
    pp.runpp(net)
    pe._electrisim_warn_generator_q(net)
    return float(net.res_gen.q_mvar.iloc[0]), list(getattr(net, 'warnings', []))


def test_a_generator_beyond_its_reactive_limits_is_named(quiet):
    with quiet():
        q, over = _gen_net(min_q_mvar=-5.0, max_q_mvar=5.0)
        _, inside = _gen_net(min_q_mvar=-5.0, max_q_mvar=q + 1.0)
        _, rated = _gen_net(sn_mva=20.0)
        _, nothing = _gen_net()
    assert q > 50
    assert len(over) == 1 and '1 generator(s) outside the reactive limits' in over[0]
    assert "'G1' at bus 'B' gives" in over[0] and '(-5 to 5 Mvar)' in over[0]
    assert len(rated) == 1 and '1 generator(s) past their rating' in rated[0] and '% of 20 MVA' in rated[0]
    assert inside == nothing == []


def test_a_generator_inside_its_limits_and_past_its_rating_is_named(quiet):
    with quiet():
        q, w = _gen_net(min_q_mvar=-500.0, max_q_mvar=500.0, sn_mva=20.0)
    assert len(w) == 1 and '1 generator(s) past their rating' in w[0]


def test_the_drawn_limits_never_reach_the_solver(quiet):
    """A static generator's capability curve has the load flow enforce limits: the drawn ones are for the warning."""
    request = _payload('reference_radial')
    for v in request.values():
        if str(v.get('typ', '')).startswith('Generator'):
            v.update(drawn_min_q_mvar='-0.1', drawn_max_q_mvar='0.1')
    nets = []
    with pytest.MonkeyPatch.context() as mp, quiet():
        import app as flask_app
        real = pe._electrisim_warn_generator_q
        mp.setattr(pe, '_electrisim_warn_generator_q', lambda net: (nets.append(net), real(net)))
        flask_app.app.test_client().post('/', json=request)
    gen = nets[0].gen
    assert gen.electrisim_drawn_max_q_mvar.iloc[0] == 0.1
    assert 'max_q_mvar' not in gen.columns or gen.max_q_mvar.isna().all()


def test_many_generators_make_one_warning_naming_the_worst(quiet):
    net = pp.create_empty_network()
    b = pp.create_bus(net, 110.0, name='B')
    pp.create_ext_grid(net, b)
    for k in range(7):
        n = pp.create_bus(net, 110.0, name=f'N{k}')
        pp.create_line_from_parameters(net, b, n, 10.0, 0.05, 1.0, 0.0, 0.3)
        pp.create_gen(net, n, p_mw=1.0, vm_pu=1.01 + 0.01 * k, name='Generator', sn_mva=2.0)
    with quiet():
        pp.runpp(net)
        pe._electrisim_warn_generator_q(net)
    (w,) = net.warnings
    assert w.startswith('7 generator(s) past their rating') and '; and 2 more.' in w
    assert w.index("'N6'") < w.index("'N2'") and "'N1'" not in w and "'N0'" not in w


def test_the_load_flow_carries_the_generator_warning(client, quiet):
    """And its results stay as they were."""
    request = _payload('reference_radial')
    before = _post(client, quiet, copy.deepcopy(request))
    gen = next(v for v in request.values() if str(v.get('typ', '')).startswith('Generator'))
    q = before['generators'][0]['q_mvar']
    gen.update(drawn_min_q_mvar=str(q - 2), drawn_max_q_mvar=str(q - 1))      # as the load flow screen sends them
    after = _post(client, quiet, request)
    assert any('outside the reactive limits' in w for w in after['warnings'])
    assert not any('reactive limits' in w for w in before.get('warnings') or [])
    for a, b in zip(after['busbars'], before['busbars']):
        assert (a['vm_pu'], a['va_degree']) == pytest.approx((b['vm_pu'], b['va_degree']), abs=1e-9)
    assert after['generators'][0]['q_mvar'] == pytest.approx(q, abs=1e-6)
