"""
The Electrisim <-> mgtwin Site interchange (mgtwin_site_io): a Site imported as a spec, a drawn diagram exported as
a Site, and a Site's operating state read onto the diagram - each checked round trip on the C003 references.
"""
import contextlib
import io
import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, 'reference')
SPECS = REF       # the corrected Sites, copied from the root repo's specs/
sys.path.insert(0, os.path.join(HERE, '..'))

from mgtwin_site_io import apply_state, payload_to_site, site_to_spec  # noqa: E402


def _json(*parts):
    with open(os.path.join(*parts), encoding='utf-8') as fh:
        return json.load(fh)


@pytest.mark.parametrize('design, site, p_group, bank', [
    ('ring', 'c003_site_v9.json', 1.91, 1), ('revc', 'c003_revC1_site.json', 1.91, 1),
    ('ring10', 'c003_site_v10_corrected.json', 1.936, 5), ('revc2', 'c003_revC2_site_corrected.json', 1.936, 1)])
def test_c003_profile_reproduces_the_reference_specs(design, site, p_group, bank):
    """
    The importer's c003 profile is the C003 mapping: each reference spec, as drawn, from its Site - the current
    designs' from their corrected Sites (reactances on their own ratings; every cable switched at both ends, the
    genset and the ring's taps behind breakers - Site Corrections item 9), the earlier ones from the owner's.
    """
    spec, notes = site_to_spec(_json(REF, site), 'c003', 'eol', p_group, bank)
    assert spec == _json(REF, f'reference_c003_{design}.spec.json')
    # the owner's Sites give reactances on the system base, the corrected ones on each unit's own rating
    rebased = next(int(n.split(', ')[1].split(' ')[0]) for n in notes if 'given on the 50 MVA system base' in n)
    assert (rebased == 0) == site.endswith('_corrected.json')


def test_generic_profile_builds_and_solves():
    """Any Site, no C003 assumptions: storage converters as grid-forming PCS behind batteries, the rest as static
    generators sharing the load; Electrisim builds the network and the load flow converges."""
    import electrisim_sld as sld
    spec, notes = site_to_spec(_json(SPECS, 'c003_revC2_site_corrected.json'))
    assert len(spec['static_generators']) == 19 and len(spec['pcs']) == len(spec['batteries']) == 6
    assert 'sofcs' not in spec and any('static generators' in n for n in notes)
    with contextlib.redirect_stdout(io.StringIO()):
        net, _ = sld.build_network(spec)
        res = sld.solve(net)
    assert res['converged'] and len(net.sgen) == 19


@pytest.mark.parametrize('design, site', [('ring10', 'c003_site_v10_corrected.json'),
                                          ('revc2', 'c003_revC2_site_corrected.json')])
def test_drawn_diagram_exports_as_its_site(design, site):
    """
    The drawn C003 diagram exported as a Site recovers the corrected Site element by element - buses, cables,
    transformers on their own rating, switches as drawn (normally open ones open), loads, converters, the genset,
    the earthing - and, the corrected Site lent as its template, every state and relay, each converter's class and
    the earthing a diagram does not draw (the ring's declared-ungrounded IT pockets).
    The one difference is drawn on purpose: the ring's TR_IT_A is the Site's 3.5 MVA unit drawn as a bank of five.
    """
    ref = _json(SPECS, site)
    got = payload_to_site(_json(REF, f'reference_c003_{design}.diagram_payload.json'), ref['id'],
                          ref['base']['s_base_mva'], template=ref)
    fields = {'buses': ('v_nom_kv',), 'branches': ('from_bus', 'to_bus', 'r_pu', 'x_pu', 'rating_mva'),
              'transformers': ('hv_bus', 'lv_bus', 's_rated_mva', 'x_pu', 'r_pu', 'hv_config', 'lv_config'),
              'switches': ('from_bus', 'to_bus', 'normally_closed'), 'loads': ('bus', 'p_mw', 'q_mvar'),
              'converters': ('bus', 's_rated_mva', 'control', 'energy_mwh'), 'machines': ('bus', 's_rated_mva'),
              'grounding': ('bus', 'z0_ohm')}
    diffs = []
    for key, keys in fields.items():
        a = {x['id']: x for x in ref[key]}      # grounding too: the drawn zig-zags, the IT pockets the template lends
        b = {x['id']: x for x in got[key]}
        assert set(a) == set(b), key
        for i in a:
            for f in keys:
                va, vb = a[i].get(f), b[i].get(f)
                same = (math.isclose(va, vb, rel_tol=2e-3, abs_tol=1e-6)
                        if isinstance(va, (int, float)) and not isinstance(va, bool) and vb is not None else va == vb)
                if not same:
                    diffs.append((i, f, va, vb))
    assert diffs == ([('TR_IT_A', 's_rated_mva', 3.5, 17.5)] if design == 'ring10' else [])
    assert [i['id'] for i in got['islands']] == [i['id'] for i in ref['islands']]
    assert len(got['relays']) == len(ref['relays'])
    mgtwin_repo = os.path.join(HERE, '..', '..', '..', 'mgtwin')
    if os.path.isdir(mgtwin_repo):
        sys.path.insert(0, mgtwin_repo)
        from mgtwin.ontology import Site
        Site.model_validate(got)


def test_a_diagram_without_a_template_is_its_drawn_state():
    """No template: the Site carries the drawn state alone (AS_DRAWN, the in-service sources), and reading that state
    back onto the diagram changes nothing."""
    payload = _json(REF, 'reference_c003_revc2.diagram_payload.json')
    site = payload_to_site(payload)
    (state,) = site['islands']
    assert state['id'] == 'AS_DRAWN' and not state['grid_connected'] and 'GEN_BS' not in state['energized_source_ids']
    assert {c['control'] for c in site['converters']} == {'grid_forming_droop', 'grid_following'}
    assert apply_state(payload, site, 'AS_DRAWN') == payload


def test_a_state_read_onto_the_diagram():
    """A state as mgtwin reads it: Rev C.2's fast transfer closes CB_SOFC01_2, opens CB_SOFC01_1, takes SOFC01 out;
    a load factor scales its load, and a load_scale given replaces it."""
    payload, site = _json(REF, 'reference_c003_revc2.diagram_payload.json'), _json(SPECS, 'c003_revC2_site_corrected.json')
    p = apply_state(payload, site, 'FAST_TRANSFER_WHOLE_SECTION')
    cell = {v.get('userFriendlyName'): v for v in p.values() if isinstance(v, dict)}
    assert cell['CB_SOFC01_2']['closed'] == 'true' and cell['CB_SOFC01_1']['closed'] == 'false'
    assert cell['SOFC01 inverter']['in_service'] == 'false' and cell['SOFC06 inverter']['in_service'] == 'true'
    p = apply_state(payload, site, 'MVA_BUS_FAULT')
    load = next(v for v in p.values() if isinstance(v, dict) and str(v.get('typ', '')).startswith('Load')
                and str(v.get('userFriendlyName', '')).startswith('IT_cordB'))
    assert float(load['p_mw']) == pytest.approx(25.0)
    p = apply_state(payload, site, 'MVA_BUS_FAULT', load_scale={'IT_cordB': 1.0})
    load = next(v for v in p.values() if isinstance(v, dict) and str(v.get('typ', '')).startswith('Load')
                and str(v.get('userFriendlyName', '')).startswith('IT_cordB'))
    assert float(load['p_mw']) == pytest.approx(12.5)


def test_sofc_minimum_and_hot_standby_from_the_site():
    """
    A C003 Site gives no fuel-cell minimum: the owner basis is taken, 40 % (register A20), and no hot standby until
    the vendor confirms it (A11). A Site whose converter gives p_min_pu and hot_standby is taken at its word, and a
    drawn diagram exports them back onto its converters.
    """
    site = _json(SPECS, 'c003_revC2_site_corrected.json')
    spec, _ = site_to_spec(site, 'c003', 'eol', 1.936, 1)
    assert {(f['min_load_percent'], f['hot_standby']) for f in spec['sofcs']} == {(40, 'no')}
    sofc = next(c for c in site['converters'] if c['id'] == 'SOFC01')
    sofc['params'].update(p_min_pu=0.35, hot_standby=True)
    spec, _ = site_to_spec(site, 'c003', 'eol', 1.936, 1)
    first = next(f for f in spec['sofcs'] if f['id'] == 'SOFC01_FC')
    assert (first['min_load_percent'], first['hot_standby']) == (35.0, 'yes')
    got = payload_to_site(_json(REF, 'reference_c003_revc2.diagram_payload.json'), site['id'], template=site)
    params = next(c for c in got['converters'] if c['id'] == 'SOFC02')['params']
    assert (params['p_min_pu'], params['hot_standby']) == (0.4, False)


def test_a_transformer_breaker_is_kept_through_a_node():
    """A breaker drawn at a transformer (et 't') joins its bus to a node at that winding (<transformer>.lv), the
    transformer moved onto the node: a Site's switch joins two buses, and dropping it would leave a state no way to
    open it."""
    site = payload_to_site(_json(REF, 'reference_radial.diagram_payload.json'))
    sw = {s['id']: s for s in site['switches']}
    assert sw['CB_T1'] == {'id': 'CB_T1', 'from_bus': '20 kV substation', 'to_bus': 'Main transformer.lv',
                           'normally_closed': True}
    tr = next(t for t in site['transformers'] if t['id'] == 'Main transformer')
    assert (tr['hv_bus'], tr['lv_bus']) == ('110 kV supply', 'Main transformer.lv')
    assert {'id': 'Main transformer.lv', 'v_nom_kv': 20.0} in site['buses']
    assert {'CB_A', 'CB_B', 'Wind feeder breaker'} <= set(sw)


def test_names_a_state_uses_that_the_drawing_lacks():
    """state_names_missing: the switches, sources and load transfers of a state the drawn payload does not have -
    none for the state's own drawing, each one for a state written for another network."""
    from mgtwin_site_io import state_names_missing
    payload, site = _json(REF, 'reference_c003_revc2.diagram_payload.json'), _json(SPECS, 'c003_revC2_site_corrected.json')
    assert all(state_names_missing(payload, site, i['id']) == [] for i in site['islands'])
    other = {'islands': [{'id': 'X', 'energized_source_ids': [], 'open_switches': ['CB_NOT_DRAWN'],
                          'closed_switches': ['CB_SOFC01_2'], 'load_factors': {'GHOST': 2.0}}],
             'machines': [{'id': 'GEN_ELSEWHERE'}]}
    assert state_names_missing(payload, other, 'X') == ['CB_NOT_DRAWN', 'GEN_ELSEWHERE', 'GHOST']


def test_an_iec_inverse_relay_is_carried_as_idmt():
    """A 51 on an IEC curve becomes Electrisim's IDMT relay on that curve (its time dial the TMS), IDTOC with a 50
    beside it; a curve Electrisim has no IDMT form of stays definite time, with a note."""
    from mgtwin_site_io import protection_settings
    site = {'relays': [
        {'id': 'R1', 'switch_id': 'CB1', 'pickup_a': 300, 'curve': 'IEC-SI', 'time_dial': 0.2},
        {'id': 'R2', 'switch_id': 'CB2', 'functions': [{'ansi': '51', 'pickup_a': 250, 'curve': 'IEC-VI', 'time_dial': 0.15},
                                                       {'ansi': '50', 'pickup_a': 2000}]},
        {'id': 'R3', 'switch_id': 'CB3', 'pickup_a': 100, 'curve': 'IEEE-MI', 'time_dial': 0.4}]}
    out, notes = protection_settings(site)
    assert out['CB1'] == {'protection_type': 'ocr', 'oc_relay_type': 'IDMT', 'pickup_mode': 'manual',
                          'curve_type': 'standard_inverse', 'I_s_a': '300', 'tms': '0.2'}
    assert out['CB2'] == {'protection_type': 'ocr', 'oc_relay_type': 'IDTOC', 'pickup_mode': 'manual',
                          'curve_type': 'very_inverse', 'I_s_a': '250', 'tms': '0.15', 'I_gg_a': '2000', 't_gg': '0.05'}
    assert out['CB3']['oc_relay_type'] == 'DTOC' and out['CB3']['t_g'] == '0.4'
    assert notes == ['R3: its 51 curve IEEE-MI is taken as definite time 0.4']


def test_elements_sharing_a_first_word_keep_their_whole_names():
    """CIGRE's loads are 'Load R1', 'Load CI3', ...: named by their first word they would all be 'Load'. Where the first
    word is shared within its group the Site id is the whole name, and a state's load factor reaches that load only."""
    def cell(name, kind, bus='b1', **kw):
        return {'name': name, 'typ': f'{kind}{len(name)}', 'userFriendlyName': name, 'bus': bus, **kw}
    payload = {'0': {'typ': 'PowerFlowPandaPower Parameters', 'frequency': '50'},
               'b1': {'name': 'b1', 'typ': 'Bus0', 'userFriendlyName': 'B1', 'vn_kv': '20'},
               'l1': cell('Load R1', 'Load', p_mw='1', q_mvar='0.1'), 'l2': cell('Load CI3', 'Load', p_mw='2', q_mvar='0.2'),
               'l3': cell('IT_cordB (critical)', 'Load', p_mw='3', q_mvar='0.3')}
    site = payload_to_site(payload)
    assert sorted(ld['id'] for ld in site['loads']) == ['IT_cordB', 'Load CI3', 'Load R1']
    site['islands'].append({'id': 'S', 'energized_source_ids': [], 'load_factors': {'Load R1': 2.0, 'IT_cordB': 0.5}})
    p = apply_state(payload, site, 'S')
    assert (p['l1']['p_mw'], p['l2']['p_mw'], p['l3']['p_mw']) == ('2.0', '2', '1.5')
