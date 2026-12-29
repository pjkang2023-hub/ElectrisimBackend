# -*- coding: utf-8 -*-
"""
Reference grids: two networks that between them use every part of the spec.

tests/reference/reference_transmission.spec.json has every element type - a
three-winding transformer, two-winding transformers with given and default
impedance, lines by default type, named type and explicit impedance, a
voltage-controlled generator, PV and wind, a reactor and a capacitor bank,
charging storage - a meshed 20 kV ring, and a switch of every kind, one of
them open. tests/reference/reference_radial.spec.json is the feeder single-line
the radial layout is for. Draw either through the MCP server to test the
diagram by eye.

Each grid is checked three ways:

1. `test_spec_matches_hand_built_network` builds the same network directly
   with pandapower, writing out every default the spec reference documents.
   It is an oracle independent of electrisim_sld, so it catches a default that
   has drifted from the documentation as well as a wrong answer.
2. `test_matches_golden` pins the results, so any change in the numbers shows.
3. `test_build_model_route` drives the real /build-model route and checks the
   model handed to the canvas carries every element, under its name.
4. `test_drawn_diagram_matches_spec` closes the loop through the canvas. Each
   tests/reference/<grid>.diagram_payload.json is the load-flow request the
   frontend sent for that grid after drawing it from the spec - so it is what
   the diagram holds, not what the spec says. Posted to the load-flow route, it
   must reproduce the spec's own results. The short-circuit tests do the same
   for a maximum three-phase fault at every bus, from
   tests/reference/<grid>.diagram_sc_payload.json.

Regenerate goldens with:  pytest --regen-golden

Recapture the diagram payloads after changing the frontend import or a payload
builder: draw the spec through the MCP server into an empty diagram, run Load
Flow, Short Circuit (three-phase, two-phase, single-phase, each in the maximum
and the minimum case), Harmonic Analysis and
Load Flow again on the OpenDSS engine tab, and save the body of each POST to
the backend's "/" from the browser's network panel over the old files
(<grid>.diagram_payload.json, .diagram_sc_payload.json,
.diagram_sc2ph_payload.json, .diagram_sc1ph_payload.json, the same with _min
before _payload, .diagram_harmonic_payload.json and
.diagram_opendss_payload.json). The tests say whether the
new drawing still computes the spec's answers.
"""

import copy
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandapower as pp
import pandapower.shortcircuit as sc
import pytest

import electrisim_sld as sld

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE_DIR = os.path.join(HERE, 'reference')
GOLDEN_DIR = os.path.join(HERE, 'golden')

GRIDS = ('reference_transmission', 'reference_radial')

# The two builds run the same solver on the same numbers, so they must agree to
# rounding. The goldens are "did the number change at all".
ORACLE_TOL = 1e-9
VM_TOL = 1e-8
VA_TOL = 1e-6
FLOW_TOL = 1e-6

# Every element type the spec accepts, and every kind of switch.
SPEC_TABLES = ('bus', 'ext_grid', 'trafo', 'trafo3w', 'line', 'load', 'gen', 'sgen',
               'shunt', 'storage', 'motor', 'switch')
SWITCH_KINDS = {'l', 't', 't3', 'b'}


def load_spec(grid):
    with open(os.path.join(REFERENCE_DIR, f'{grid}.spec.json'), encoding='utf-8') as handle:
        return json.load(handle)


def run(net):
    pp.runpp(net, algorithm='nr', calculate_voltage_angles='auto', init='auto')
    return net


def run_sc(net, fault='3ph', case='max', lv_tol_percent=10, topology='auto', inverse_y=True):
    """A fault at every bus, called as the backend calls it."""
    # Branch results need the state a power flow leaves; the backend's
    # pp.diagnostic() runs one before it calls calc_sc.
    run(net)
    sc.calc_sc(net, fault=fault, case=case, ip=True, ith=True, tk_s=1.0, kappa_method='C',
               r_fault_ohm=0.0, x_fault_ohm=0.0, check_connectivity=False, branch_results=True,
               lv_tol_percent=lv_tol_percent, topology=topology, inverse_y=inverse_y)
    if fault == '1ph' and len(net.sgen) and net.sgen['in_service'].any():
        # As the backend: a bus with no earth return path (a delta tertiary, say) has no earth-fault
        # current - without the current sources it has none (under 1 A); pandapower added theirs.
        bare = copy.deepcopy(net)
        bare.sgen['in_service'] = False
        # check_connectivity=True: with False pandapower keeps the element flags of the last power
        # flow, and the current sources taken out stayed in.
        sc.calc_sc(bare, fault=fault, case=case, kappa_method='C', r_fault_ohm=0.0, x_fault_ohm=0.0,
                   check_connectivity=True, branch_results=False, lv_tol_percent=lv_tol_percent,
                   topology=topology, inverse_y=inverse_y)
        no_path = bare.res_bus_sc.index[bare.res_bus_sc['ikss_ka'].fillna(0.0) < 1e-3]
        for col in ('ikss_ka', 'ip_ka', 'ith_ka'):
            if col in net.res_bus_sc.columns:
                net.res_bus_sc.loc[net.res_bus_sc.index.intersection(no_path), col] = 0.0
    return net


# --- the oracle: the same grids, built by hand -------------------------------

class _Builder:
    """Records pandapower indices under the spec's ids as elements are made."""

    def __init__(self, f_hz):
        self.net = pp.create_empty_network(f_hz=f_hz)
        self.ids = {table: {} for table in SPEC_TABLES}

    def bus(self, ident, vn_kv):
        self.ids['bus'][ident] = pp.create_bus(self.net, vn_kv=vn_kv)

    def b(self, ident):
        return self.ids['bus'][ident]

    def add(self, table, ident, idx):
        self.ids[table][ident] = idx


def _zero_sequence(net, trafos, trafo3w=None, lines=None, endtemps=None):
    """
    Zero-sequence data, as the spec reference documents it. trafos maps index
    -> vector group; vk0/vkr0 are the positive-sequence values, mag0 100 %,
    mag0_rx 0, si0_hv_partial 0.9. Lines not given explicitly get R0 = 4 R1,
    X0 = 3 X1, C0 = C1, and an end-of-fault temperature of 80 degC.
    """
    for idx, group in trafos.items():
        net.trafo.loc[idx, ['vector_group']] = group
        net.trafo.loc[idx, ['vk0_percent', 'vkr0_percent']] = (
            net.trafo.at[idx, 'vk_percent'], net.trafo.at[idx, 'vkr_percent'])
        net.trafo.loc[idx, ['mag0_percent', 'mag0_rx', 'si0_hv_partial']] = (100.0, 0.0, 0.9)
    for idx, group in (trafo3w or {}).items():
        net.trafo3w.loc[idx, ['vector_group']] = group
        for w in ('hv', 'mv', 'lv'):
            net.trafo3w.loc[idx, [f'vk0_{w}_percent', f'vkr0_{w}_percent']] = (
                net.trafo3w.at[idx, f'vk_{w}_percent'], net.trafo3w.at[idx, f'vkr_{w}_percent'])
    explicit = lines or {}
    for idx in net.line.index:
        r0, x0, c0 = explicit.get(idx, (round(4 * net.line.at[idx, 'r_ohm_per_km'], 6),
                                        round(3 * net.line.at[idx, 'x_ohm_per_km'], 6),
                                        round(net.line.at[idx, 'c_nf_per_km'], 6)))
        net.line.loc[idx, ['r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km']] = (r0, x0, c0)
        net.line.loc[idx, ['endtemp_degree']] = (endtemps or {}).get(idx, 80.0)


def _opf_data(net, prices):
    """
    What the spec reference documents for the optimal power flow, written out:
    buses held to 0.9-1.1 pu; the grid free to import or export; generators
    dispatchable from nothing to their rated active power (sn_mva x cos_phi),
    with the reactive power their rated power factor allows; priced static generators curtailable from their
    p_mw down, with reactive power up to power factor 0.9 at their rating;
    storage fixed. prices maps
    (table, index) -> cost per MWh.
    """
    import math
    net.bus['min_vm_pu'] = 0.9
    net.bus['max_vm_pu'] = 1.1
    net.ext_grid['min_p_mw'] = -1e6
    net.ext_grid['max_p_mw'] = 1e6
    for idx in net.gen.index:
        sn = float(net.gen.at[idx, 'sn_mva'])
        pf = float(net.gen.at[idx, 'cos_phi'])
        q = round(sn * math.sin(math.acos(pf)), 6)
        net.gen.loc[idx, ['controllable', 'min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar']] =             (True, 0.0, round(sn * pf, 6), -q, q)
    for idx in net.sgen.index:
        controllable = ('sgen', idx) in prices
        net.sgen.loc[idx, ['controllable']] = controllable
        if controllable:
            p = float(net.sgen.at[idx, 'p_mw'])
            q = round(float(net.sgen.at[idx, 'sn_mva']) * math.sin(math.acos(0.9)), 6)
            net.sgen.loc[idx, ['min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar']] = (0.0, p, -q, q)
    net.storage['controllable'] = False
    for (table, idx), cost in prices.items():
        pp.create_poly_cost(net, idx, table, cp1_eur_per_mw=cost)


def hand_built_transmission():
    """reference_transmission.spec.json, with the documented defaults written out."""
    h = _Builder(50.0)
    for ident, kv in (('HV', 110), ('HV2', 110), ('MV1', 20), ('MV2', 20), ('F1', 20),
                      ('F2', 20), ('F3', 20), ('TERT', 10), ('LV1', 0.4), ('LV2', 0.4),
                      ('WFC', 20)):
        h.bus(ident, kv)
    net, b = h.net, h.b

    # The minimum case defaults to the maximum; zero sequence given.
    h.add('ext_grid', 'Grid', pp.create_ext_grid(net, b('HV'), vm_pu=1.02, va_degree=0.0,
                                                 s_sc_max_mva=5000, rx_max=0.1,
                                                 s_sc_min_mva=5000, rx_min=0.1,
                                                 x0x_max=2.5, r0x0_max=0.2,
                                                 x0x_min=2.5, r0x0_min=0.2))
    # vk by the smaller rating of each pair: MV-LV and HV-LV pair with the
    # 15 MVA tertiary, which is in the "up to 40 MVA" class -> 12 %.
    # vkr = vk / 25, pfe = 0.6 kW per MVA of HV rating, i0 = 0.1 %.
    h.add('trafo3w', 'T3W', pp.create_transformer3w_from_parameters(
        net, b('HV'), b('MV1'), b('TERT'), vn_hv_kv=110, vn_mv_kv=20, vn_lv_kv=10,
        sn_hv_mva=40, sn_mv_mva=40, sn_lv_mva=15,
        vk_hv_percent=12.5, vk_mv_percent=12.0, vk_lv_percent=12.0,
        vkr_hv_percent=0.5, vkr_mv_percent=0.48, vkr_lv_percent=0.48,
        pfe_kw=24.0, i0_percent=0.1, shift_mv_degree=0.0))
    h.add('trafo', 'T2', pp.create_transformer_from_parameters(
        net, b('HV2'), b('MV2'), sn_mva=25, vn_hv_kv=110, vn_lv_kv=20,
        vk_percent=12, vkr_percent=0.41, pfe_kw=15.0, i0_percent=0.1, shift_degree=0.0))
    # 0.63 MVA is in the "up to 2.5 MVA" class -> 4 %.
    h.add('trafo', 'T_LV1', pp.create_transformer_from_parameters(
        net, b('F1'), b('LV1'), sn_mva=0.63, vn_hv_kv=20, vn_lv_kv=0.4,
        vk_percent=4.0, vkr_percent=0.16, pfe_kw=0.378, i0_percent=0.1, shift_degree=0.0))
    h.add('trafo', 'T_LV2', pp.create_transformer_from_parameters(
        net, b('F2'), b('LV2'), sn_mva=1.0, vn_hv_kv=20, vn_lv_kv=0.4,
        vk_percent=6, vkr_percent=0.24, pfe_kw=0.6, i0_percent=0.1, shift_degree=0.0))

    # Default line types by voltage: 110 kV overhead, 20 kV cable.
    h.add('line', 'L_HV', pp.create_line(net, b('HV'), b('HV2'), 12,
                                         std_type='149-AL1/24-ST1A 110.0'))
    h.add('line', 'L1', pp.create_line(net, b('MV1'), b('F1'), 3,
                                       std_type='NA2XS2Y 1x240 RM/25 12/20 kV'))
    h.add('line', 'L2', pp.create_line_from_parameters(
        net, b('MV2'), b('F2'), 2.5, r_ohm_per_km=0.125, x_ohm_per_km=0.112,
        c_nf_per_km=300, max_i_ka=0.42))
    h.add('line', 'L3', pp.create_line(net, b('F1'), b('F3'), 1.8,
                                       std_type='NA2XS2Y 1x185 RM/25 12/20 kV'))
    h.add('line', 'L4', pp.create_line(net, b('F2'), b('F3'), 2.2,
                                       std_type='NA2XS2Y 1x240 RM/25 12/20 kV'))
    # The wind farm's own connection, so grid-code studies have a plant PCC.
    h.add('line', 'L_WF', pp.create_line(net, b('F3'), b('WFC'), 1.5,
                                         std_type='NA2XS2Y 1x240 RM/25 12/20 kV'))

    for ident, bus, p, q in (('LD_MV1', 'MV1', 6.0, 2.0), ('LD_F3', 'F3', 3.0, 1.0),
                             ('LD_LV1', 'LV1', 0.4, 0.4 * 0.33),  # unstated q: 0.33 x p
                             ('LD_LV2', 'LV2', 0.6, 0.15), ('LD_AUX', 'TERT', 0.5, 0.2)):
        h.add('load', ident, pp.create_load(net, b(bus), p_mw=p, q_mvar=q))
    h.add('gen', 'G1', pp.create_gen(net, b('MV2'), p_mw=4.0, vm_pu=1.025, sn_mva=6.0,
                                     vn_kv=20, xdss_pu=0.18, rdss_ohm=0.02, cos_phi=0.8))
    # Unstated sgen rating: 1.1 x p_mw, at least 0.1 MVA; k defaults to 1.1.
    h.add('sgen', 'PV', pp.create_sgen(net, b('LV2'), p_mw=0.3, q_mvar=0.0, sn_mva=0.33, k=1.1))
    h.add('sgen', 'WF', pp.create_sgen(net, b('WFC'), p_mw=2.0, q_mvar=-0.2, sn_mva=2.5, k=1.2))
    h.add('shunt', 'SR', pp.create_shunt(net, b('TERT'), q_mvar=2.0, p_mw=0.0))
    h.add('shunt', 'CAP', pp.create_shunt(net, b('F1'), q_mvar=-1.5, p_mw=0.0))
    h.add('storage', 'BESS', pp.create_storage(net, b('LV1'), p_mw=0.1, max_e_mwh=0.5))
    # Rated values default to the operating ones; vn_kv to the bus.
    h.add('motor', 'M1', pp.create_motor(net, b('TERT'), pn_mech_mw=0.8, cos_phi=0.88,
                                         efficiency_percent=96, lrc_pu=6.5, rx=0.1, vn_kv=10,
                                         cos_phi_n=0.88, efficiency_n_percent=96))

    ids = h.ids
    # T2 is given as YNyn0 - it runs in parallel with the three-winding unit's
    # YNyn HV-MV path, so the phase shifts must match; the rest take Dyn, the
    # three-winding unit YNynd.
    _zero_sequence(net, {ids['trafo']['T2']: 'YNyn', ids['trafo']['T_LV1']: 'Dyn',
                         ids['trafo']['T_LV2']: 'Dyn'},
                   trafo3w={ids['trafo3w']['T3W']: 'YNynd'},
                   lines={ids['line']['L_HV']: (0.35, 1.25, 5.0)},
                   endtemps={ids['line']['L_HV']: 70.0})
    _opf_data(net, {('ext_grid', ids['ext_grid']['Grid']): 60.0, ('gen', ids['gen']['G1']): 45.0,
                    ('sgen', ids['sgen']['PV']): 0.0, ('sgen', ids['sgen']['WF']): 0.0})
    for ident, bus, element, et, closed in (
            ('CB_LHV', 'HV', ids['line']['L_HV'], 'l', True),
            ('CB_T3W', 'HV', ids['trafo3w']['T3W'], 't3', True),
            ('CB_T2', 'HV2', ids['trafo']['T2'], 't', True),
            ('CB_L1', 'MV1', ids['line']['L1'], 'l', True),
            ('CB_L4', 'F3', ids['line']['L4'], 'l', True),
            ('TIE', 'MV1', b('MV2'), 'b', False)):
        h.add('switch', ident, pp.create_switch(net, b(bus), element, et=et, closed=closed))
    return h


def hand_built_radial():
    """reference_radial.spec.json, with the documented defaults written out."""
    h = _Builder(50.0)
    for ident, kv in (('GRID', 110), ('SUB', 20), ('A1', 20), ('A2', 20), ('LVA', 0.4),
                      ('B1', 20), ('B2', 20), ('C1', 20)):
        h.bus(ident, kv)
    net, b = h.net, h.b

    # Zero sequence by default: X0/X 1.0, R0/X0 0.1.
    h.add('ext_grid', 'Grid', pp.create_ext_grid(net, b('GRID'), vm_pu=1.0, va_degree=0.0,
                                                 s_sc_max_mva=3000, rx_max=0.1,
                                                 s_sc_min_mva=3000, rx_min=0.1,
                                                 x0x_max=1.0, r0x0_max=0.1,
                                                 x0x_min=1.0, r0x0_min=0.1))
    # 40 MVA -> 12 %, 0.8 MVA -> 4 %.
    h.add('trafo', 'T1', pp.create_transformer_from_parameters(
        net, b('GRID'), b('SUB'), sn_mva=40, vn_hv_kv=110, vn_lv_kv=20,
        vk_percent=12.0, vkr_percent=0.48, pfe_kw=24.0, i0_percent=0.1, shift_degree=0.0))
    h.add('trafo', 'TA', pp.create_transformer_from_parameters(
        net, b('A2'), b('LVA'), sn_mva=0.8, vn_hv_kv=20, vn_lv_kv=0.4,
        vk_percent=4.0, vkr_percent=0.16, pfe_kw=0.48, i0_percent=0.1, shift_degree=0.0))

    cable = 'NA2XS2Y 1x240 RM/25 12/20 kV'
    for ident, a, z, km in (('LA1', 'SUB', 'A1', 2.0), ('LA2', 'A1', 'A2', 1.5),
                            ('LB1', 'SUB', 'B1', 3.0), ('LB2', 'B1', 'B2', 2.0)):
        h.add('line', ident, pp.create_line(net, b(a), b(z), km, std_type=cable))
    h.add('line', 'LC1', pp.create_line_from_parameters(
        net, b('SUB'), b('C1'), 4.0, r_ohm_per_km=0.08, x_ohm_per_km=0.1,
        c_nf_per_km=350, max_i_ka=0.5))

    h.add('load', 'LD_A1', pp.create_load(net, b('A1'), p_mw=1.5, q_mvar=1.5 * 0.33))
    h.add('load', 'LD_LVA', pp.create_load(net, b('LVA'), p_mw=0.5, q_mvar=0.12))
    h.add('load', 'LD_B1', pp.create_load(net, b('B1'), p_mw=2.0, q_mvar=0.8))
    # sn_mva defaults to 1.2 x p_mw, at least 1. Short-circuit data defaults:
    # the bus voltage, xdss 0.2 pu, rdss 0 ohm, cos phi 0.85.
    h.add('gen', 'GE', pp.create_gen(net, b('B2'), p_mw=1.5, vm_pu=1.0, sn_mva=1.8,
                                     vn_kv=20, xdss_pu=0.2, rdss_ohm=0.0, cos_phi=0.85))
    h.add('sgen', 'WF', pp.create_sgen(net, b('C1'), p_mw=3.0, q_mvar=0.0, sn_mva=3.3, k=1.3))
    h.add('sgen', 'PV', pp.create_sgen(net, b('LVA'), p_mw=0.1, q_mvar=0.0, sn_mva=0.11, k=1.1))
    h.add('shunt', 'CAP', pp.create_shunt(net, b('B1'), q_mvar=-0.6, p_mw=0.0))
    h.add('storage', 'BESS', pp.create_storage(net, b('C1'), p_mw=-0.5, max_e_mwh=2.0))
    # R/X 0.15 by default.
    h.add('motor', 'M1', pp.create_motor(net, b('LVA'), pn_mech_mw=0.075, cos_phi=0.85,
                                         efficiency_percent=93, lrc_pu=7.2, rx=0.15, vn_kv=0.4,
                                         cos_phi_n=0.85, efficiency_n_percent=93))

    ids = h.ids
    _zero_sequence(net, {ids['trafo']['T1']: 'Dyn', ids['trafo']['TA']: 'Dyn'})
    _opf_data(net, {('ext_grid', ids['ext_grid']['Grid']): 50.0, ('gen', ids['gen']['GE']): 80.0,
                    ('sgen', ids['sgen']['WF']): 0.0, ('sgen', ids['sgen']['PV']): 0.0})
    for ident, element, et in (('CB_T1', ids['trafo']['T1'], 't'),
                               ('CB_A', ids['line']['LA1'], 'l'),
                               ('CB_B', ids['line']['LB1'], 'l'),
                               ('CB_C', ids['line']['LC1'], 'l')):
        h.add('switch', ident, pp.create_switch(net, b('SUB'), element, et=et, closed=True))
    return h


HAND_BUILT = {
    'reference_transmission': hand_built_transmission,
    'reference_radial': hand_built_radial,
}

# Result columns compared per table.
RESULT_COLUMNS = {
    'bus': ('vm_pu', 'va_degree', 'p_mw', 'q_mvar'),
    'line': ('p_from_mw', 'q_from_mvar', 'p_to_mw', 'q_to_mvar', 'loading_percent'),
    'trafo': ('p_hv_mw', 'q_hv_mvar', 'p_lv_mw', 'q_lv_mvar', 'loading_percent'),
    'trafo3w': ('p_hv_mw', 'q_hv_mvar', 'p_mv_mw', 'p_lv_mw', 'loading_percent'),
    'ext_grid': ('p_mw', 'q_mvar'),
    'gen': ('p_mw', 'q_mvar', 'vm_pu'),
}


def results_by_id(net, ids):
    """{table: {spec id: {column: value}}} from a solved net and an id -> index map."""
    out = {}
    for table, columns in RESULT_COLUMNS.items():
        res = net[f'res_{table}']
        out[table] = {ident: {c: float(res.at[idx, c]) for c in columns}
                      for ident, idx in ids[table].items()}
    return out


SC_COLUMNS = ('ikss_ka', 'ip_ka', 'ith_ka')
# A single-phase fault has no peak or thermal current in pandapower; its
# zero-sequence impedance at the bus is what tests the zero-sequence data.
SC_1PH_COLUMNS = ('ikss_ka', 'rk0_ohm', 'xk0_ohm')


def sc_by_id(net, ids, columns=SC_COLUMNS):
    """{spec bus id: {column: value}} from a net after run_sc."""
    return {ident: {c: float(net.res_bus_sc.at[idx, c]) for c in columns}
            for ident, idx in ids['bus'].items()}


def spec_ids(net):
    """The spec-built net's index -> id registry, turned round."""
    return {table: {ident: idx for idx, ident in mapping.items()}
            for table, mapping in net['electrisim_ids'].items()}


# --- tests ---------------------------------------------------------------------

@pytest.mark.parametrize('grid', GRIDS)
def test_builds_cleanly(grid):
    """No warnings: a reference grid that needs excusing is not a reference."""
    _, report = sld.build_network(load_spec(grid))
    assert report['warnings'] == []
    assert report['layout'] == load_spec(grid)['layout']


def test_transmission_grid_uses_every_element_and_switch_kind():
    net, report = sld.build_network(load_spec('reference_transmission'))
    missing = [t for t in SPEC_TABLES if report['counts'][t] == 0]
    assert not missing, f'reference grid has no {missing}'
    assert set(net.switch['et']) == SWITCH_KINDS
    # One switch open, so an open switch is drawn and honoured too.
    assert sorted(net.switch['closed'].tolist()) == [False, True, True, True, True, True]
    # Each line form appears: default type, named type, explicit impedance.
    assert net.line['std_type'].isna().sum() == 1
    assert net.line['std_type'].nunique() == 3


@pytest.mark.parametrize('grid', GRIDS)
def test_spec_matches_hand_built_network(grid):
    """The spec route must build the network its documentation describes."""
    net, _ = sld.build_network(load_spec(grid))
    built = results_by_id(run(net), spec_ids(net))

    oracle = HAND_BUILT[grid]()
    expected = results_by_id(run(oracle.net), oracle.ids)

    for table in RESULT_COLUMNS:
        assert set(built[table]) == set(expected[table]), f'{table}: element set differs'
    worst = []
    for table, rows in expected.items():
        for ident, values in rows.items():
            for column, want in values.items():
                got = built[table][ident][column]
                if abs(got - want) > ORACLE_TOL:
                    worst.append(f'{table} {ident} {column}: {want!r} by hand, {got!r} by spec')
    assert not worst, f'{grid}: {len(worst)} value(s) differ\n  ' + '\n  '.join(worst[:20])


def _summarise(grid):
    net, _ = sld.build_network(load_spec(grid))
    results = results_by_id(run(net), spec_ids(net))
    results['bus_sc'] = sc_by_id(run_sc(net), spec_ids(net))
    results['bus_sc_2ph'] = sc_by_id(run_sc(net, '2ph'), spec_ids(net))
    results['bus_sc_1ph'] = sc_by_id(run_sc(net, '1ph'), spec_ids(net), SC_1PH_COLUMNS)
    results['bus_sc_min'] = sc_by_id(run_sc(net, '3ph', 'min'), spec_ids(net))
    results['bus_sc_2ph_min'] = sc_by_id(run_sc(net, '2ph', 'min'), spec_ids(net))
    results['bus_sc_1ph_min'] = sc_by_id(run_sc(net, '1ph', 'min'), spec_ids(net), SC_1PH_COLUMNS)
    return {table: {ident: {c: round(v, 10) for c, v in values.items()}
                    for ident, values in rows.items()}
            for table, rows in results.items()}


def _tolerance(column):
    if column == 'vm_pu':
        return VM_TOL
    if column == 'va_degree':
        return VA_TOL
    return FLOW_TOL


@pytest.mark.parametrize('case', ('max', 'min'))
@pytest.mark.parametrize('fault', ('3ph', '2ph'))
@pytest.mark.parametrize('grid', GRIDS)
def test_short_circuit_matches_hand_built_network(grid, fault, case):
    """Short-circuit data, given or defaulted, must reach the network as documented."""
    net, _ = sld.build_network(load_spec(grid))
    built = sc_by_id(run_sc(net, fault, case), spec_ids(net))
    oracle = HAND_BUILT[grid]()
    expected = sc_by_id(run_sc(oracle.net, fault, case), oracle.ids)
    worst = [f'bus {ident} {c}: {want[c]!r} by hand, {built[ident][c]!r} by spec'
             for ident, want in expected.items() for c in SC_COLUMNS
             if abs(built[ident][c] - want[c]) > ORACLE_TOL]
    assert not worst, f'{grid}: {len(worst)} value(s) differ\n  ' + '\n  '.join(worst[:20])


@pytest.mark.parametrize('case', ('max', 'min'))
@pytest.mark.parametrize('grid', GRIDS)
def test_single_phase_short_circuit_matches_hand_built_network(grid, case):
    """Zero-sequence data, given or defaulted, reaches the network as documented."""
    net, _ = sld.build_network(load_spec(grid))
    built = sc_by_id(run_sc(net, '1ph', case), spec_ids(net), SC_1PH_COLUMNS)
    oracle = HAND_BUILT[grid]()
    expected = sc_by_id(run_sc(oracle.net, '1ph', case), oracle.ids, SC_1PH_COLUMNS)
    worst = [f'bus {ident} {c}: {want[c]!r} by hand, {built[ident][c]!r} by spec'
             for ident, want in expected.items() for c in SC_1PH_COLUMNS
             if abs(built[ident][c] - want[c]) > ORACLE_TOL]
    assert not worst, f'{grid}: {len(worst)} value(s) differ\n  ' + '\n  '.join(worst[:20])


@pytest.mark.parametrize('grid', GRIDS)
def test_matches_golden(regen, grid):
    actual = _summarise(grid)
    path = os.path.join(GOLDEN_DIR, f'{grid}.json')

    if regen:
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(actual, handle, indent=2, sort_keys=True)
        pytest.skip(f'regenerated {os.path.basename(path)}')

    assert os.path.exists(path), f'missing golden {path} - create it with: pytest --regen-golden'
    with open(path, encoding='utf-8') as handle:
        expected = json.load(handle)

    drifted = []
    for table, rows in expected.items():
        assert set(actual[table]) == set(rows), f'{table}: element set changed'
        for ident, values in rows.items():
            for column, want in values.items():
                got = actual[table][ident][column]
                if abs(got - want) > _tolerance(column):
                    drifted.append(f'{table} {ident} {column}: {want} -> {got}')
    assert not drifted, f'{grid}: {len(drifted)} value(s) changed\n  ' + '\n  '.join(drifted[:20])


# Tables of the canvas model, keyed as /build-model names them, against the spec
# lists they come from. The name is the first field of every row but a shunt's,
# which follows pandapower's order (bus, name, ...) as the importer expects.
MODEL_TABLES = {
    'bus': 'buses', 'ext_grid': 'external_grids', 'trafo': 'transformers',
    'trafo3w': 'three_winding_transformers', 'line': 'lines', 'load': 'loads',
    'gen': 'generators', 'sgen': 'static_generators', 'shunt': 'shunts',
    'storage': 'storage', 'motor': 'motors', 'switch': 'switches',
}
NAME_FIELD = {'shunt': 1}


@pytest.mark.parametrize('grid', GRIDS)
def test_build_model_route(client, grid):
    """The model the canvas draws holds every element, labelled with its name."""
    spec = load_spec(grid)
    response = client.post('/build-model', json={'spec': spec, 'run_power_flow': True,
                                                 'include_model': True})
    assert response.status_code == 200, response.get_data(as_text=True)[:400]
    data = response.get_json()
    assert data['power_flow']['converged']
    assert data['report']['warnings'] == []

    model = data['model']
    model = json.loads(model) if isinstance(model, str) else model
    for table, key in MODEL_TABLES.items():
        rows = json.loads(model['_object'][table]['_object'])['data']
        want = [str(e.get('name') or e['id']) for e in spec.get(key, [])]
        at = NAME_FIELD.get(table, 0)
        assert [str(r[at]) for r in rows] == want, f'{table}: names drawn differ from the spec'


# --- the drawn diagram ------------------------------------------------------------

# Load-flow response sections, against the result tables they report.
DRAWN_SECTIONS = {
    'bus': ('busbars', ('vm_pu', 'va_degree')),
    'trafo': ('transformers', ('p_hv_mw', 'q_hv_mvar', 'loading_percent')),
    'trafo3w': ('transformers3W', ('p_hv_mw', 'p_mv_mw', 'p_lv_mw', 'loading_percent')),
    'ext_grid': ('externalgrids', ('p_mw', 'q_mvar')),
    'gen': ('generators', ('p_mw', 'q_mvar')),
}
SPEC_LISTS = {
    'bus': 'buses', 'line': 'lines', 'trafo': 'transformers',
    'trafo3w': 'three_winding_transformers', 'ext_grid': 'external_grids', 'gen': 'generators',
}
# The diagram carries every value as text and the backend rebuilds the network
# from it, so this allows for rounding and solver tolerance only: pandapower's
# load flow converges to a 1e-8 MVA mismatch, and a column the solver does not
# use - a generator's reactive limits - moves its last digits by about 5e-8.
DRAWN_TOL = 1e-6


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_matches_spec(client, quiet, grid):
    """What the canvas drew from a spec must compute the spec's answer."""
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_payload.json'), encoding='utf-8') as handle:
        payload = json.load(handle)
    with quiet():
        response = client.post('/', json=payload)
    assert response.status_code == 200, response.get_data(as_text=True)[:400]
    drawn = json.loads(response.get_data(as_text=True))
    assert not drawn.get('error'), drawn.get('message') or drawn.get('exception')

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    want = results_by_id(run(net), spec_ids(net))

    # Results come back under canvas cell names; the request maps each to the
    # label the diagram shows, which is the spec name.
    label_of_cell = {v['name']: v.get('userFriendlyName') for v in payload.values()
                     if isinstance(v, dict) and 'name' in v}

    def drawn_rows(section):
        return {label_of_cell.get(r['name'], r['name']): r for r in drawn.get(section, [])}

    def label(table, ident):
        row = next(e for e in spec.get(SPEC_LISTS[table], []) if e['id'] == ident)
        return str(row.get('name') or ident)

    differ = []
    for table, (section, columns) in DRAWN_SECTIONS.items():
        rows = drawn_rows(section)
        for ident, values in want[table].items():
            got = rows.get(label(table, ident))
            if got is None:
                differ.append(f'{table} {ident}: not in the drawn load flow')
                continue
            for column in columns:
                if abs(float(got[column]) - values[column]) > DRAWN_TOL:
                    differ.append(f'{table} {ident} {column}: spec {values[column]!r}, '
                                  f'drawn {got[column]!r}')

    # A line drawn from its other end reports from/to swapped - the same flow.
    rows = drawn_rows('lines')
    for ident, values in want['line'].items():
        got = rows.get(label('line', ident))
        if got is None:
            differ.append(f'line {ident}: not in the drawn load flow')
            continue
        flow = (float(got['p_from_mw']), float(got['q_from_mvar']))
        ends = [(values['p_from_mw'], values['q_from_mvar']), (values['p_to_mw'], values['q_to_mvar'])]
        if not any(abs(flow[0] - p) <= DRAWN_TOL and abs(flow[1] - q) <= DRAWN_TOL for p, q in ends):
            differ.append(f'line {ident}: spec flow {ends[0]} (or {ends[1]} from the other end), '
                          f'drawn {flow}')
        if abs(float(got['loading_percent']) - values['loading_percent']) > DRAWN_TOL:
            differ.append(f'line {ident} loading_percent: spec {values["loading_percent"]!r}, '
                          f'drawn {got["loading_percent"]!r}')

    assert not differ, f'{grid}: the drawn diagram differs from the spec\n  ' + '\n  '.join(differ[:20])


# Each fault type's request, as the frontend sent it with that fault selected.
SC_FIXTURE = {('3ph', 'max'): 'diagram_sc_payload', ('2ph', 'max'): 'diagram_sc2ph_payload',
              ('1ph', 'max'): 'diagram_sc1ph_payload',
              ('3ph', 'min'): 'diagram_sc_min_payload', ('2ph', 'min'): 'diagram_sc2ph_min_payload',
              ('1ph', 'min'): 'diagram_sc1ph_min_payload'}


def _sc_fixture(grid, fault, case):
    """The drawn request for this fault and case, checked to be for them."""
    with open(os.path.join(REFERENCE_DIR, f'{grid}.{SC_FIXTURE[(fault, case)]}.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    params = next(v for v in payload.values() if 'Parameters' in str(v.get('typ')))
    assert (params['fault_type'], params['fault_location']) == (fault, case)
    return payload


def _sc_lv_tol(payload):
    """The LV tolerance the dialog chose - sent as 'fault_impedance'."""
    params = next(v for v in payload.values() if 'Parameters' in str(v.get('typ')))
    return int(params['fault_impedance'])


@pytest.mark.parametrize('case', ('max', 'min'))
@pytest.mark.parametrize('fault', ('3ph', '2ph'))
@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_short_circuit_matches_spec(client, quiet, grid, fault, case):
    """
    A maximum three-phase or two-phase fault at every bus of the drawn diagram
    must give the spec's currents - initial, peak and thermal, all of which
    pandapower computes for these faults. This needs the external grid's fault
    level, the machines' short-circuit data and the inverter model to have
    survived the drawing - none of which the load flow notices.
    """
    payload = _sc_fixture(grid, fault, case)
    with quiet():
        response = client.post('/', json=payload)
    assert response.status_code == 200, response.get_data(as_text=True)[:400]
    drawn = json.loads(response.get_data(as_text=True))
    assert not drawn.get('error'), drawn.get('message') or drawn.get('exception')

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    # With the dialog's LV tolerance: the 6 % it sent ran as pandapower's 10 %.
    want = sc_by_id(run_sc(net, fault, case, _sc_lv_tol(payload)), spec_ids(net))

    label_of_cell = {v['name']: v.get('userFriendlyName') for v in payload.values()
                     if isinstance(v, dict) and 'name' in v}
    rows = {label_of_cell.get(r['name'], r['name']): r for r in drawn.get('busbars', [])}
    differ = []
    for bus in spec['buses']:
        got = rows.get(str(bus.get('name') or bus['id']))
        if got is None:
            differ.append(f"bus {bus['id']}: not in the drawn short circuit")
            continue
        for column in SC_COLUMNS:
            if abs(float(got[column]) - want[bus['id']][column]) > DRAWN_TOL:
                differ.append(f"bus {bus['id']} {column}: spec {want[bus['id']][column]!r}, "
                              f"drawn {got[column]!r}")
    assert not differ, f'{grid} {fault}: the drawn short circuit differs\n  ' + '\n  '.join(differ[:20])


@pytest.mark.parametrize('lv_tol, topology, inverse_y', ((6, 'auto', 'True'), (10, 'meshed', 'False'),
                                                       (10, 'radial', 'True')))
def test_short_circuit_takes_the_dialogs_iec_settings(client, quiet, lv_tol, topology, inverse_y):
    """
    The LV tolerance, topology and inverse-Y choice were read and dropped, so
    pandapower's defaults always ran: the dialog's default 6 % (c max 1.05)
    as 10 % (1.10) - LV1 23.726 kA for 23.690 - and Radial or Meshed did
    nothing. Each choice must give pandapower's own result for it.
    """
    grid = 'reference_transmission'
    payload = _sc_fixture(grid, '3ph', 'max')
    params = next(v for v in payload.values() if 'Parameters' in str(v.get('typ')))
    params.update(fault_impedance=str(lv_tol), topology=topology, inverse_y=inverse_y)
    drawn = _post_short_circuit(client, quiet, payload)
    assert not drawn.get('error'), drawn.get('message') or drawn.get('exception')
    assert (drawn['study_params']['lv_tol_percent'], drawn['study_params']['topology'],
            drawn['study_params']['inverse_y']) == (lv_tol, topology, inverse_y == 'True')

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    want = sc_by_id(run_sc(net, '3ph', 'max', lv_tol, topology, inverse_y == 'True'), spec_ids(net))
    label_of_cell = {v['name']: v.get('userFriendlyName') for v in payload.values()
                     if isinstance(v, dict) and 'name' in v}
    rows = {label_of_cell.get(r['name'], r['name']): r for r in drawn['busbars']}
    for bus in spec['buses']:
        got = rows[str(bus.get('name') or bus['id'])]
        for column in SC_COLUMNS:
            assert float(got[column]) == pytest.approx(want[bus['id']][column], abs=DRAWN_TOL), (bus['id'], column)

    # The tolerance matters at the LV buses: c max 1.05 against 1.10.
    lv1 = next(b['id'] for b in spec['buses'] if (b.get('name') or b['id']) == 'LV1')
    other = sc_by_id(run_sc(sld.build_network(spec)[0], '3ph', 'max', 16 - lv_tol, topology,
                            inverse_y == 'True'), spec_ids(net))
    assert abs(other[lv1]['ikss_ka'] - want[lv1]['ikss_ka']) > 0.02


def test_short_circuit_names_missing_machine_data(client, quiet):
    """
    A diagram whose machines lack short-circuit data - every generator placed
    before the spec carried it - gets told which element needs which field, not
    pandas' "'DataFrame' object has no attribute 'vn_kv'".
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_sc_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    for element in payload.values():
        if element.get('typ') == 'Generator':
            element.update(vn_kv='0', xdss_pu='0', rdss_ohm='0', cos_phi='0')
        if element.get('typ') in ('Static Generator', 'Wind Turbine'):
            element['sn_mva'] = 'null'
    with quiet():
        response = client.post('/', json=payload)
    # The frontend drops any other status without showing the message.
    assert response.status_code == 200
    message = json.loads(response.get_data(as_text=True)).get('message', '')
    assert "generator 'Gas engine' has no vn_kv" in message
    assert 'xdss_pu' in message and 'cos_phi' in message
    assert "static generator 'Wind farm C' has no sn_mva" in message
    assert "static generator 'Rooftop PV' has no sn_mva" in message
    assert 'DataFrame' not in message


@pytest.mark.parametrize('fault, case', sorted(SC_FIXTURE))
@pytest.mark.parametrize('grid', GRIDS)
def test_exported_short_circuit_script_reproduces_the_study(client, quiet, grid, fault, case):
    """
    "Export Pandapower Python Code" must give a script that runs and gets the
    study's own currents. Its create_motor had no cos_phi_n, so calc_sc refused
    any grid with a motor; behind that the generators' subtransient data, the
    sgens' k and kappa and the lines' end temperature and zero sequence were
    missing too, and calc_sc with check_connectivity=False only ran in the
    backend because pp.diagnostic had run first.
    """
    payload = _sc_fixture(grid, fault, case)
    params = next(v for v in payload.values() if 'Parameters' in str(v.get('typ')))
    params['exportPython'] = True
    drawn = _post_short_circuit(client, quiet, payload)
    assert not drawn.get('error'), drawn.get('message') or drawn.get('exception')
    code = drawn.get('pandapower_python')
    assert code, drawn.get('pandapower_python_error')
    assert 'pp.create_motor(' in code and 'cos_phi_n=' in code

    namespace = {}
    with quiet():
        exec(compile(code, f'{grid}_sc_export.py', 'exec'), namespace)
    net = namespace['net']
    got = dict(zip(net.bus.loc[net.res_bus_sc.index, 'name'], net.res_bus_sc['ikss_ka']))
    assert len(drawn['busbars']) == len(net.bus)
    for row in drawn['busbars']:
        assert got[row['name']] == pytest.approx(float(row['ikss_ka']), rel=1e-9, abs=1e-9), row['name']


ANSI_PARAMS = {'typ': 'ShortCircuitAnsi Parameters', 'fault_type': '3ph', 'fault_bus_mode': 'all',
               'frequency_hz': 50, 'prefault_v_pu': 1.0, 'contact_parting_cycles': 3,
               'r_fault_ohm': '0', 'x_fault_ohm': '0'}
POI_PARAMS = {'typ': 'PoiFaultStudy Parameters', 'frequency_hz': 50, 'slg_target_ground_i_a': 0,
              'contact_parting_cycles': 3, 'prefault_v_pu': 1.0}


def _sc_study_payload(grid, params, out_of_service=()):
    """The drawn diagram sent for another short-circuit study (ANSI, POI),
    with the elements labelled in out_of_service switched off."""
    payload = _sc_fixture(grid, '3ph', 'max')
    key = next(k for k, v in payload.items() if 'Parameters' in str(v.get('typ')))
    payload[key] = dict(params)
    for element in payload.values():
        if isinstance(element, dict) and element.get('userFriendlyName') in out_of_service:
            element['in_service'] = False
    return payload


@pytest.mark.parametrize('grid', GRIDS)
def test_poi_fault_study_coordination_matches_spec(client, quiet, grid):
    """
    The POI study's IEC coordination currents called calc_sc with
    check_connectivity=False and no pp.diagnostic before it, so every row was
    "'pandapowerNet' instance has no attribute '_is_elements_final'" and every
    grounding SLG current 0. Each row must be the spec's current at that bus -
    with each static generator's own k, which the study overrode with 1.1
    ('Wind farm' 1.2 on the transmission grid, 'Wind farm C' 1.3 on the radial).
    """
    study = _post_short_circuit(client, quiet, _sc_study_payload(grid, POI_PARAMS))
    assert not study.get('error'), study.get('message')
    assert study['coordination'], 'no coordination rows'
    assert not [r['error'] for r in study['coordination'] if r.get('error')][:1]

    spec = load_spec(grid)
    want = {}
    for fault in ('3ph', '1ph'):
        for case in ('max', 'min'):
            net, _ = sld.build_network(spec)
            want[fault, case] = sc_by_id(run_sc(net, fault, case), spec_ids(net), ('ikss_ka',))
    id_of_label = {str(b.get('name') or b['id']): b['id'] for b in spec['buses']}
    for row in study['coordination']:
        expected = want[row['fault_type'], row['case']][id_of_label[row['bus_name']]]['ikss_ka']
        assert row['ikss_ka'] == pytest.approx(expected, abs=DRAWN_TOL), \
            (row['bus_name'], row['fault_type'], row['case'])
    assert study['grounding'] and all(g['slg_i_ka_lv'] > 0 for g in study['grounding'])


@pytest.mark.parametrize('line, cut_off', (('LA1', ('A1', 'A2', 'LV network A')),
                                           ('LA2', ('A2', 'LV network A'))))
@pytest.mark.parametrize('params', (ANSI_PARAMS, POI_PARAMS), ids=('ansi', 'poi'))
def test_short_circuit_studies_refuse_isolated_buses(client, quiet, params, line, cut_off):
    """
    With a feeder cable out, the ANSI study failed with "singular matrix"
    (LA2: an island with no source) or solved the cut-off buses from their
    local machines alone (LA1); the POI study, built on it, failed without a
    message or gave transformer TA 0 kA to earth. Like the IEC study each
    must name the cut-off buses instead.
    """
    result = _post_short_circuit(client, quiet, _sc_study_payload('reference_radial', params, (line,)))
    message = result.get('message') or ''
    assert result.get('error') and message.startswith('Isolated buses found:'), message
    named = message[len('Isolated buses found:'):].split('. Check')[0]
    assert sorted(n.strip() for n in named.split(',')) == sorted(cut_off)


@pytest.mark.parametrize('line, cut_off', (('LA1', ('A1', 'A2', 'LV network A')),
                                           ('LA2', ('A2', 'LV network A'))))
def test_load_flow_names_isolated_buses(client, quiet, line, cut_off):
    """
    A grid with buses cut off: the load flow names them as the diagram does,
    leaves them unsolved and solves the rest. It refused the whole grid,
    and with it the study of a supply lost - a lineup's breaker open in the
    800 VDC AI factory (Phase 20a). The short-circuit studies still refuse.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    for element in payload.values():
        if isinstance(element, dict) and element.get('userFriendlyName') == line:
            element['in_service'] = False
    with quiet():
        response = client.post('/', json=payload)
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message')
    assert (f"Buses {', '.join(cut_off)} have no supply - no source reaches them - and what is on them is not served."
            in result['warnings']), result['warnings']
    names = {v['name']: v.get('userFriendlyName') for v in payload.values() if isinstance(v, dict) and 'name' in v}
    buses = {names[b['name']]: b for b in result['busbars']}
    for name, row in buses.items():
        assert (row['vm_pu'] is None) == (name in cut_off), name


@pytest.mark.parametrize('grid', GRIDS)
def test_ansi_short_circuit_runs_on_connected_grids(client, quiet, grid):
    """The isolated-bus refusal leaves a fully supplied grid alone."""
    result = _post_short_circuit(client, quiet, _sc_study_payload(grid, ANSI_PARAMS))
    assert not result.get('error'), result.get('message')
    assert len(result['busbars']) == len(load_spec(grid)['buses'])


@pytest.mark.parametrize('fault', ('3ph', '1ph'))
@pytest.mark.parametrize('grid', GRIDS)
def test_short_circuit_does_not_need_the_diagnostic(client, quiet, monkeypatch, grid, fault):
    """
    calc_sc ran with check_connectivity=False, which only worked because
    pp.diagnostic had run first and left net._is_elements_final behind -
    without it every study failed in pandapower's gen lookup. The study must
    give the same currents with the diagnostic doing nothing.
    """
    want = _post_short_circuit(client, quiet, _sc_fixture(grid, fault, 'max'))
    assert not want.get('error'), want.get('message') or want.get('exception')
    monkeypatch.setattr(pp, 'diagnostic', lambda *args, **kwargs: None)
    got = _post_short_circuit(client, quiet, _sc_fixture(grid, fault, 'max'))
    assert not got.get('error'), got.get('message') or got.get('exception')
    rows = {r['name']: r for r in got['busbars']}
    assert len(rows) == len(want['busbars'])
    for row in want['busbars']:
        for column in SC_COLUMNS:
            assert float(rows[row['name']][column]) == pytest.approx(float(row[column]), rel=1e-9, abs=1e-9), \
                (row['name'], column)


# --- harmonics (OpenDSS) -------------------------------------------------------------

# OpenDSS models the grid behind its short-circuit impedance where pandapower's
# external grid is ideal, so fundamental voltages agree to this, not to rounding.
OPENDSS_VM_TOL = 0.01


@pytest.fixture
def opendss_scratch(tmp_path):
    """
    Point OpenDSS at a scratch directory. It saves solved voltages to a file in
    its data path - the backend directory by default - and a backend running
    from there holds that file open, failing the run with "Error opening/
    creating file to save voltages".
    """
    import opendssdirect as dss
    before = dss.Basic.DataPath()
    dss.Basic.DataPath(str(tmp_path))
    yield
    dss.Basic.DataPath(before)


def _post_harmonics(client, quiet, payload):
    with quiet():
        response = client.post('/', json=payload)
    assert response.status_code == 200, response.get_data(as_text=True)[:400]
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('error')
    return result


def _harmonic_payload(grid):
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_harmonic_payload.json'),
              encoding='utf-8') as handle:
        return json.load(handle)


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_harmonics_reach_every_bus(client, quiet, opendss_scratch, grid):
    """
    A harmonic analysis of the drawn diagram energises every bus at the spec's
    voltage and reports distortion at every bus. Lines behind a breaker used
    to reach OpenDSS with no bus at that end, leaving everything beyond them at
    0 pu, and a bus fed only through a three-winding transformer read 0 % THD.
    """
    payload = _harmonic_payload(grid)
    result = _post_harmonics(client, quiet, payload)

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    want = results_by_id(run(net), spec_ids(net))['bus']
    label_of_cell = {v['name']: v.get('userFriendlyName') for v in payload.values()
                     if isinstance(v, dict) and 'name' in v}
    rows = {label_of_cell.get(r['name'], r['name']): r for r in result['busbars']}

    differ = []
    for bus in spec['buses']:
        got = rows.get(str(bus.get('name') or bus['id']))
        if got is None:
            differ.append(f"bus {bus['id']}: not in the harmonic results")
            continue
        if abs(float(got['vm_pu']) - want[bus['id']]['vm_pu']) > OPENDSS_VM_TOL:
            differ.append(f"bus {bus['id']}: {got['vm_pu']} pu in OpenDSS, "
                          f"{want[bus['id']]['vm_pu']:.4f} pu in the spec")
        if not float(got.get('vthd_percent') or 0) > 0:
            differ.append(f"bus {bus['id']}: no distortion reported")
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)


@pytest.mark.parametrize('grid', GRIDS)
def test_harmonic_spectrum_none_injects_nothing(client, quiet, opendss_scratch, grid):
    """
    "None" left spectrum= out, so OpenDSS gave every element its class
    default - a load defaultload, a 6-pulse rectifier - and nothing changed:
    8.38 % THD at the transmission grid's F1 either way. A motor, which has
    no spectrum of its own, took defaultload too. With every spectrum None
    there is no distortion, and each line's fundamental is its load-flow
    current.
    """
    payload = _harmonic_payload(grid)
    for element in payload.values():
        if isinstance(element, dict) and 'spectrum' in element:
            element['spectrum'] = 'none'
    assert any(str(e.get('typ', '')).startswith('Motor') and 'spectrum' not in e
               for e in payload.values() if isinstance(e, dict)), 'the motor draws no spectrum'
    result = _post_harmonics(client, quiet, payload)
    distorted = {b['name']: b['vthd_percent'] for b in result['busbars'] if b['vthd_percent'] > 1e-3}
    assert not distorted, distorted
    for line in result['lines']:
        assert float(line['fundamental_current_a']) == pytest.approx(
            float(line['i_from_ka']) * 1000, rel=1e-3, abs=0.05), line['name']


def test_opendss_takes_defaults_for_null_text(client, quiet, opendss_scratch):
    """
    Diagrams imported before the frontend stopped writing pandapower's empty
    cells hold them as the text "null". OpenDSS stopped on the first one with
    "could not convert string to float: 'null'"; it now uses its defaults and
    gives the same answer as for a clean diagram.
    """
    clean = _post_harmonics(client, quiet, _harmonic_payload('reference_radial'))

    stale = _harmonic_payload('reference_radial')
    for element in stale.values():
        typ = str(element.get('typ', ''))
        if typ.startswith('Transformer'):
            element.update(tap_pos='null', tap_step_percent='null', tap_side='null',
                           tap_neutral='null')
        elif typ.startswith('Storage'):
            element.update(sn_mva='null', soc_percent='null', type='null')
        elif typ.startswith('Load'):
            element['sn_mva'] = 'null'
    result = _post_harmonics(client, quiet, stale)

    got = {r['name']: float(r['vm_pu']) for r in result['busbars']}
    for row in clean['busbars']:
        assert got[row["name"]] == pytest.approx(float(row["vm_pu"]), abs=1e-3)


# The OpenDSS load flow feeds the grid through its short-circuit impedance where
# pandapower's external grid is ideal; voltages, and so flows, differ by that.
OPENDSS_LF_VM_TOL = 0.002   # pu
OPENDSS_LF_P_TOL = 0.05     # MW at the external grid
OPENDSS_STORAGE_TOL = 1e-3  # MW


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_opendss_load_flow_matches_spec(client, quiet, opendss_scratch, grid):
    """
    The OpenDSS load flow of the drawn diagram gives the spec's answer: every
    bus at the spec's voltage - generators at their own setpoint, which OpenDSS
    used to ignore - the grid supplying the spec's active power, each battery
    at its dispatch, which OpenDSS refused while the drawing gave it no state
    of charge, and every line at pandapower's current and loading. Line
    currents were read as sqrt(magnitude^2 + angle^2): 98 A for 8 A on the
    transmission grid's 110 kV line.
    """
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_opendss_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    result = _post_harmonics(client, quiet, payload)

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    want = results_by_id(run(net), spec_ids(net))
    label_of_cell = {v['name']: v.get('userFriendlyName') for v in payload.values()
                     if isinstance(v, dict) and 'name' in v}
    rows = {label_of_cell.get(r['name'], r['name']): r for r in result['busbars']}

    differ = []
    for bus in spec['buses']:
        got = rows.get(str(bus.get('name') or bus['id']))
        if got is None:
            differ.append(f"bus {bus['id']}: not in the OpenDSS results")
        elif abs(float(got['vm_pu']) - want['bus'][bus['id']]['vm_pu']) > OPENDSS_LF_VM_TOL:
            differ.append(f"bus {bus['id']}: {got['vm_pu']} pu in OpenDSS, "
                          f"{want['bus'][bus['id']]['vm_pu']:.4f} pu in the spec")
    grid_p = float(result['externalgrids'][0]['p_mw'])
    if abs(grid_p - want['ext_grid']['Grid']['p_mw']) > OPENDSS_LF_P_TOL:
        differ.append(f"external grid: {grid_p:.4f} MW in OpenDSS, "
                      f"{want['ext_grid']['Grid']['p_mw']:.4f} MW in the spec")
    drawn_storage = sorted(float(s['p_mw']) for s in result.get('storages', []))
    spec_storage = sorted(float(s['p_mw']) for s in spec.get('storage', []))
    if len(drawn_storage) != len(spec_storage) or any(
            abs(a - b) > OPENDSS_STORAGE_TOL for a, b in zip(drawn_storage, spec_storage)):
        differ.append(f'storage dispatch {drawn_storage} MW in OpenDSS, {spec_storage} in the spec')
    pp_lines = {name: (i * 1000, loading) for name, i, loading in zip(
        net.line.name, net.res_line.i_from_ka, net.res_line.loading_percent)}
    for line in result['lines']:
        name = label_of_cell.get(line['name'], line['name'])
        i_a, loading = float(line['i_from_ka']) * 1000, float(line['loading_percent'])
        want_i, want_loading = pp_lines[name]
        # Within 1 A or 3 %: OpenDSS and pandapower model line charging alike
        # but not identically.
        if abs(i_a - want_i) > max(1.0, 0.03 * want_i) or abs(loading - want_loading) > max(0.3, 0.03 * want_loading):
            differ.append(f'line {name}: {i_a:.1f} A ({loading:.1f} %) in OpenDSS, '
                          f'{want_i:.1f} A ({want_loading:.1f} %) in pandapower')
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)


def _monte_carlo_payload(number, grid='reference_transmission', mode='M1', random='Uniform', hour='0'):
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_opendss_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    payload['0'].update(mode=mode, monteCarloNumber=str(number), monteCarloRandom=random,
                        monteCarloHour=hour)
    return payload


# Run in a backend of its own: what OpenDSS keeps from one study to the next
# is what hid the failure.
_FRESH_MONTE_CARLO = """
import os, sys
import opendssdirect as dss
import app as flask_app
dss.Basic.DataPath(sys.argv[1])
with open(os.path.join(sys.argv[1], 'request.json'), encoding='utf-8') as handle:
    request = handle.read()
response = flask_app.app.test_client().post('/', data=request, content_type='application/json')
with open(os.path.join(sys.argv[1], 'response.json'), 'w', encoding='utf-8') as handle:
    handle.write(response.get_data(as_text=True))
"""


def test_monte_carlo_in_a_fresh_backend(tmp_path):
    """
    Monte Carlo sampling started from whatever voltages OpenDSS held, and
    nothing set them: in a fresh backend every sample failed to converge
    (the transmission grid needs Newton from a flat start, and Monte Carlo
    had no fallback), and after other studies the statistics moved with
    whatever those left - the 20 kV busbar's maximum from 1.017 to 1.024 pu
    against 1.0197 pu with no load at all. It now starts from a converged
    snapshot. The results also gave the study's mode as "NONE" - a storage's
    inverter-control mode overwrote it - named buses and lines by their cell
    ids, and warned that every load drew less than set "at a low voltage",
    which in Monte Carlo is just its random share.
    """
    number = 20
    (tmp_path / 'request.json').write_text(json.dumps(_monte_carlo_payload(number)), encoding='utf-8')
    run = subprocess.run(
        [sys.executable, '-c', _FRESH_MONTE_CARLO, str(tmp_path)], capture_output=True,
        text=True, encoding='utf-8', errors='replace', cwd=os.path.dirname(HERE), timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    result = json.loads((tmp_path / 'response.json').read_text(encoding='utf-8'))
    assert not result.get('error'), result.get('error')
    mc = result['monte_carlo']
    assert mc['mode'] == 'M1'
    assert mc['summary']['converged_count'] == number, mc['summary']
    spec = load_spec('reference_transmission')
    assert {b['name'] for b in mc['bus_stats']} == {str(b.get('name') or b['id']) for b in spec['buses']}
    assert {l['name'] for l in mc['line_stats']} == {str(l.get('name') or l['id']) for l in spec['lines']}
    # Loads only ever fall (multipliers 0..1), so no bus rises above its
    # no-load voltage: 1.0197 pu at the 20 kV busbar.
    busbar = next(b for b in mc['bus_stats'] if b['name'] == '20 kV busbar 1')
    assert busbar['vmax'] <= 1.0198, busbar
    assert not [w for w in result.get('warnings') or [] if 'kW set' in str(w)], result['warnings']


@pytest.mark.parametrize('mode', ('M1', 'M3'))
@pytest.mark.parametrize('grid', GRIDS)
def test_monte_carlo_samples_are_snapshots_with_the_same_loads(client, quiet, opendss_scratch, grid, mode):
    """
    Each Monte Carlo sample is the load flow of the circuit with its loads
    drawn: re-solved as an ordinary snapshot with each load's sampled power,
    every bus comes out at the sample's voltage. Samples that started from
    a stale solution missed it by up to 0.004 pu on the LV buses.

    Both are solved to 1e-8 pu. At the diagram's 1e-4 the two solutions,
    iterated from different starting voltages, stop anywhere within about a
    tolerance of the answer and differed by up to 1.9e-4 pu now and then:
    the check failed on solver precision, not on the sample.
    """
    import opendssdirect as dss
    import opendss_electrisim as ode

    capture = ode._capture_monte_carlo_sample
    samples = []

    def record(*args):
        # Only read the circuit here: changing a load between samples moves
        # the next one, so the snapshots are solved after the run.
        buses, lines = capture(*args)
        sampled = {}
        for name in dss.Loads.AllNames():
            dss.Circuit.SetActiveElement('Load.' + name)
            powers = dss.CktElement.Powers()
            sampled[name] = (sum(powers[0::2]), sum(powers[1::2]))
        samples.append((args, buses, sampled))
        return buses, lines

    payload = _monte_carlo_payload(10, grid, mode)
    payload['0']['tolerance'] = '1e-8'
    ode._capture_monte_carlo_sample = record
    try:
        result = _post_harmonics(client, quiet, payload)
    finally:
        ode._capture_monte_carlo_sample = capture
    assert result['monte_carlo']['summary']['converged_count'] == len(samples) == 10

    # M3 draws one factor for the circuit, as its load multiplier.
    dss.Text.Command('set Mode=Snapshot')
    dss.Text.Command('set LoadMult=1')
    dss.Text.Command('set Tolerance=1e-8')
    # 1e-8 solves agreed to 2.7e-8 pu over 60 runs; the stale start missed by 4e-3.
    differ = []
    for index, (args, buses, sampled) in enumerate(samples, 1):
        for name, (kw, kvar) in sampled.items():
            dss.Text.Command(f'Load.{name}.kW={kw} kvar={kvar}')
        dss.Text.Command('solve')
        assert dss.Solution.Converged(), f'sample {index}: the snapshot did not converge'
        snapshot = capture(*args)[0]
        for bus_id, bus in buses.items():
            if abs(bus['vm_pu'] - snapshot[bus_id]['vm_pu']) > 1e-6:
                differ.append(f"sample {index}, {bus['name']}: {bus['vm_pu']:.8f} pu in the sample, "
                              f"{snapshot[bus_id]['vm_pu']:.8f} pu as a snapshot")
    assert not differ, '\n  '.join(differ)


def _load_corners(grid):
    """
    pandapower's range for every bus voltage and line loading with each load
    and motor either off or at its full power: what independent Uniform 0-1
    factors can reach.
    """
    import copy
    import itertools

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    volts, loading = {}, {}
    for combo in itertools.product((0.0, 1.0), repeat=len(net.load) + len(net.motor)):
        case = copy.deepcopy(net)
        case.load['scaling'] = list(combo[:len(net.load)])
        case.motor['scaling'] = list(combo[len(net.load):])
        pp.runpp(case)
        for name, vm in zip(case.bus.name, case.res_bus.vm_pu):
            volts.setdefault(name, []).append(vm)
        for name, value in zip(case.line.name, case.res_line.loading_percent):
            loading.setdefault(name, []).append(value)
    return ({name: (min(v), max(v)) for name, v in volts.items()},
            {name: max(v) for name, v in loading.items()})


@pytest.mark.parametrize('grid', GRIDS)
def test_monte_carlo_stays_within_the_load_corners(client, quiet, opendss_scratch, grid):
    """
    M1 draws each load's factor from Uniform 0-1 on its own, so every bus
    voltage and line loading lies within pandapower's range over the
    combinations of each load off or at full power - on the radial grid,
    with reverse flow on feeder B, not simply between no load and full load
    - and the means sit at the half-load case.
    """
    result = _post_harmonics(client, quiet, _monte_carlo_payload(100, grid))
    mc = result['monte_carlo']
    assert mc['summary']['converged_count'] == 100
    assert mc['random_description'] == 'Uniform 0-1, drawn for each load separately'
    volts, loading = _load_corners(grid)
    differ = []
    for bus in mc['bus_stats']:
        low, high = volts[bus['name']]
        # Within 0.001 pu: OpenDSS feeds the grid through its short-circuit
        # impedance (0.0004 pu at the transmission grid's 110 kV busbar).
        if bus['vmin'] < low - 1e-3 or bus['vmax'] > high + 1e-3:
            differ.append(f"{bus['name']}: {bus['vmin']:.4f}..{bus['vmax']:.4f} pu, "
                          f"corners {low:.4f}..{high:.4f}")
    for line in mc['line_stats']:
        if line['loading_max'] > loading[line['name']] * 1.03 + 0.3:
            differ.append(f"{line['name']}: up to {line['loading_max']:.2f} %, "
                          f"corners up to {loading[line['name']]:.2f} %")
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)


def test_monte_carlo_m2_solves_every_hour_of_each_day(client, quiet, opendss_scratch):
    """
    A native M2 solve is a whole day, and only its last hour was recorded -
    with the radial grid's battery, discharging 0.5 MW from 80 % of 2 MWh,
    empty in every sample, its state carried from one day to the next. M2
    now records all 24 hours of each day, one load factor holding through the
    day, the battery starting each day as drawn: 0.5 MW for three hours, then
    idle. Hours with the battery at its dispatch are snapshots of the circuit
    at that day's factor. M3's hour does nothing - the loads carry no yearly
    profile - and the results say so; both draw one factor for all loads.
    """
    import opendssdirect as dss
    import opendss_electrisim as ode

    capture = ode._capture_monte_carlo_sample
    samples = []

    def record(*args):
        buses, lines = capture(*args)
        dss.Circuit.SetActiveElement('Storage.' + dss.Storages.AllNames()[0])
        storage_kw = sum(dss.CktElement.Powers()[0::2])
        samples.append((args, buses, dss.Solution.Hour(), dss.Solution.LoadMult(), storage_kw))
        return buses, lines

    ode._capture_monte_carlo_sample = record
    try:
        result = _post_harmonics(client, quiet, _monte_carlo_payload(2, 'reference_radial', 'M2'))
    finally:
        ode._capture_monte_carlo_sample = capture
    mc = result['monte_carlo']
    assert mc['summary'] == {'n_samples': 48, 'converged_count': 48, 'failed_count': 0}
    assert mc['random_description'] == 'Uniform 0-1, one factor for all loads together'
    assert any('2 days x 24 h' in note for note in mc['notes']), mc['notes']
    assert len(samples) == 48
    for day in (samples[:24], samples[24:]):
        assert [hour for _, _, hour, _, _ in day] == list(range(1, 25))
        assert len({factor for _, _, _, factor, _ in day}) == 1
        assert [round(kw) for _, _, _, _, kw in day[:3]] == [-500] * 3
        assert all(abs(kw) < 10 for _, _, _, _, kw in day[3:])

    battery = dss.Storages.AllNames()[0]
    dss.Text.Command('set Mode=Snapshot')
    differ = []
    for index, (args, buses, hour, factor, _) in enumerate(samples[:3] + samples[24:27], 1):
        dss.Text.Command(f'Storage.{battery}.%stored=80 State=Discharging kW=500')
        dss.Text.Command(f'set LoadMult={factor}')
        dss.Text.Command('solve')
        snapshot = capture(*args)[0]
        for bus_id, bus in buses.items():
            if abs(bus['vm_pu'] - snapshot[bus_id]['vm_pu']) > 1e-4:
                differ.append(f"hour {hour}, {bus['name']}: {bus['vm_pu']:.5f} pu in the sample, "
                              f"{snapshot[bus_id]['vm_pu']:.5f} pu as a snapshot")
    assert not differ, '\n  '.join(differ)

    m3 = _post_harmonics(client, quiet, _monte_carlo_payload(5, 'reference_radial', 'M3', 'Gaussian', '12'))
    m3 = m3['monte_carlo']
    assert m3['notes'] == ['The hour (12) has no effect: the loads carry no yearly profile.']
    assert m3['random_description'].startswith('Gaussian, mean 82.6 %')
    assert m3['random_description'].endswith('one factor for all loads together')


def test_opendss_warnings_name_elements_by_their_label(client, quiet, opendss_scratch):
    """
    OpenDSS warnings name the element the way the diagram does. The payload
    used to carry no label for most elements, so a warning read "Load
    'mxCell_214'" or "Storage 'mxCell_220'".
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_opendss_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    # An empty battery is held idle, and without LA2 the LV network is cut off:
    # each draws a warning.
    payload = {k: v for k, v in payload.items() if v.get('userFriendlyName') != 'LA2'}
    for element in payload.values():
        if str(element.get('typ', '')).startswith('Storage'):
            element['soc_percent'] = '0'
    with quiet():
        response = client.post('/', json=payload)
    result = json.loads(response.get_data(as_text=True))
    warnings = ' | '.join(str(w) for w in (result.get('warnings') or []))
    assert "Storage 'Battery'" in warnings, warnings
    assert "Load 'LD_LVA'" in warnings, warnings
    assert 'mxCell' not in warnings, warnings


def _post_short_circuit(client, quiet, payload):
    with quiet():
        response = client.post('/', json=payload)
    assert response.status_code == 200, response.get_data(as_text=True)[:400]
    return json.loads(response.get_data(as_text=True))


@pytest.mark.parametrize('case', ('max', 'min'))
@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_single_phase_short_circuit_matches_spec(client, quiet, grid, case):
    """
    An earth fault at every bus of the drawn diagram gives the spec's currents.
    The drawing used to carry no zero sequence - a zero-impedance grid (a NaN
    in the Ybus), 0.1 ohm/km placeholder lines, a YNyn0yn0 three-winding
    transformer pandapower cannot fault - so this checks it all arrived.
    """
    payload = _sc_fixture(grid, '1ph', case)
    drawn = _post_short_circuit(client, quiet, payload)
    assert not drawn.get('error'), drawn.get('message') or drawn.get('exception')

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    want = sc_by_id(run_sc(net, '1ph', case, _sc_lv_tol(payload)), spec_ids(net), SC_1PH_COLUMNS)
    label_of_cell = {v['name']: v.get('userFriendlyName') for v in payload.values()
                     if isinstance(v, dict) and 'name' in v}
    rows = {label_of_cell.get(r['name'], r['name']): r for r in drawn.get('busbars', [])}

    # IEC 60909-0 peak and thermal current for an earth fault, from
    # pandapower's own three-phase kappa and m at each bus:
    # ip1 = kappa sqrt(2) Ik1'', ith1 = Ik1'' sqrt(m + 1).
    kappa, m = iec_kappa_and_m(spec, case, _sc_lv_tol(payload))

    differ = []
    for bus in spec['buses']:
        got = rows.get(str(bus.get('name') or bus['id']))
        if got is None:
            differ.append(f"bus {bus['id']}: not in the drawn short circuit")
            continue
        ikss = want[bus['id']]['ikss_ka']
        for column, expected in (('ikss_ka', ikss),
                                 ('ip_ka', kappa[bus['id']] * np.sqrt(2) * ikss),
                                 ('ith_ka', ikss * np.sqrt(m[bus['id']] + 1))):
            if abs(float(got[column]) - expected) > DRAWN_TOL:
                differ.append(f"bus {bus['id']} {column}: expected {expected!r}, "
                              f"drawn {got[column]!r}")
    assert not differ, f'{grid}: the drawn earth fault differs\n  ' + '\n  '.join(differ)


def iec_kappa_and_m(spec, case='max', lv_tol_percent=10):
    """
    Each bus's peak factor kappa and thermal factor m for a maximum
    three-phase fault, read from pandapower's own result table - the backend
    computes m itself, and pandapower assumes 50 Hz, as these grids are.
    """
    from pandapower.pypower.idx_bus_sc import KAPPA, M
    net, _ = sld.build_network(spec)
    run_sc(net, '3ph', case, lv_tol_percent)
    rows = net['_pd2ppc_lookups']['bus']
    table = net['_ppc']['bus']
    ids = spec_ids(net)['bus']
    return ({ident: float(table[rows[idx], KAPPA]) for ident, idx in ids.items()},
            {ident: float(table[rows[idx], M]) for ident, idx in ids.items()})


def test_single_phase_short_circuit_names_missing_zero_sequence(client, quiet):
    """
    A grid without zero-sequence data, or a three-winding transformer in a
    vector group pandapower cannot fault, is named - where the run used to
    stop on "nan value detected in Ybus matrix" and blame s_sc_min_mva.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_transmission.diagram_sc1ph_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    for element in payload.values():
        typ = str(element.get('typ', ''))
        if typ.startswith('External Grid'):
            element.update(x0x_max='0', r0x0_max='0')
        if typ.startswith('Three Winding Transformer'):
            element['vector_group'] = 'YNyn0yn0'
    message = _post_short_circuit(client, quiet, payload).get('message', '')
    assert "external grid 'Utility 110 kV' has no x0x_max" in message, message
    assert "'Main transformer 110/20/10' has vector group 'YNynyn'" in message, message
    assert 'nan value' not in message.lower()


def test_minimum_case_names_missing_line_temperature(client, quiet):
    """
    A minimum-case study on lines without an end-of-fault temperature - the
    canvas stores 0 - is refused with the lines named. At 0 degC the lines came
    out 8 % less resistive than at 20 degC, so the "minimum" currents were too
    high, with no warning.
    """
    payload = _sc_fixture('reference_radial', '3ph', 'min')
    for element in payload.values():
        if str(element.get('typ', '')).startswith('Line'):
            element['endtemp_degree'] = '0'
        if str(element.get('typ', '')).startswith('External Grid'):
            element['s_sc_min_mva'] = '0'
    message = _post_short_circuit(client, quiet, payload).get('message', '')
    assert "line 'LA2' has no endtemp_degree" in message, message
    assert "external grid 'Grid' has no s_sc_min_mva" in message, message


# --- optimal power flow ----------------------------------------------------------

# The interior-point solver stops within its own tolerance; the backend and a
# plain runopp land this close on the same network.
OPF_P_TOL = 1e-3      # MW
OPF_COST_TOL = 1e-2   # per hour

# Spec lists whose elements the OPF request must carry, by the request's type.
OPF_ELEMENTS = {
    'lines': 'Line', 'transformers': 'Transformer',
    'three_winding_transformers': 'Three Winding Transformer', 'loads': 'Load',
    'generators': 'Generator', 'static_generators': 'Static Generator',
    'storage': 'Storage', 'switches': 'Switch', 'external_grids': 'External Grid',
    'motors': 'Motor',
}


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_optimal_power_flow(client, quiet, grid):
    """
    The minimum-cost OPF on the drawn network: the whole network is sent and
    every source is dispatched as pandapower dispatches the spec.

    Its builder read a line's buses from the line's own ends and sent no
    switches, so everything behind a breaker came back isolated and the OPF
    failed; it also left out wind turbines, shunt reactors and capacitor
    banks. And the spec's prices and limits had no way onto the drawing.

    A generator is dispatched up to its rated active power, sn_mva x
    cos_phi, so it stays within its MVA: up to sn_mva in MW, the 6 MVA,
    0.8 pf CHP plant ran at 6.09 MVA. The cost is per hour.
    """
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_opf_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    spec = load_spec(grid)
    sent = list(payload.values())

    def sent_of(*types):
        # Request types carry a running number: "Line0", "Shunt Reactor1".
        return [e for e in sent if str(e.get('typ', '')).rstrip('0123456789') in types]

    for key, typ in OPF_ELEMENTS.items():
        assert len(sent_of(typ)) == len(spec.get(key, [])), f'{key}: not all sent'
    assert len(sent_of('Shunt Reactor', 'Capacitor')) == len(spec.get('shunts', [])), \
        'shunts: not all sent'
    assert all(e.get('busFrom') and e.get('busTo') for e in sent_of('Line')), 'a line has no bus'

    with quiet():
        response = client.post('/', json=payload)
    assert response.status_code == 200, response.get_data(as_text=True)[:400]
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message') or result.get('error')
    assert result['opf_converged'] is True
    assert len(result['busbars']) == len(spec['buses'])
    assert all(0.9 < float(b['vm_pu']) < 1.1 for b in result['busbars']), 'a bus is not energised'
    reported = ' | '.join(str(r['name']) for key in ('generators', 'staticgenerators', 'externalgrids')
                          for r in result.get(key, []))
    for key in ('generators', 'static_generators', 'external_grids'):
        for element in spec.get(key, []):
            assert str(element.get('name') or element['id']) in reported, reported

    # The minimum-cost dispatch: the request carries the spec's prices, so each
    # source must be dispatched as pandapower dispatches the spec. Only active
    # power is priced, so reactive power has many equally cheap optima and is
    # not compared.
    params = next(v for v in sent if 'Parameters' in str(v.get('typ')))
    assert params['cost_function'] == 'polynomial'
    net, _ = sld.build_network(spec)
    pp.runopp(net, calculate_voltage_angles='auto', init='pf', delta=1e-16, trafo_model='t',
              trafo_loading='current', ac_line_model='pi')
    ids = spec_ids(net)
    drawn = {str(r['name']).rsplit(' (', 1)[0]: float(r['p_mw'])
             for key in ('generators', 'staticgenerators', 'externalgrids') for r in result.get(key, [])}
    differ = []
    for key, table in (('external_grids', 'ext_grid'), ('generators', 'gen'),
                       ('static_generators', 'sgen')):
        for element in spec.get(key, []):
            want = float(net[f'res_{table}'].at[ids[table][element['id']], 'p_mw'])
            got = drawn[str(element.get('name') or element['id'])]
            if abs(got - want) > OPF_P_TOL:
                differ.append(f"{key} {element['id']}: {got} MW drawn, {want} MW for the spec")
    if abs(float(result['total_cost']) - float(net.res_cost)) > OPF_COST_TOL:
        differ.append(f"total cost {result['total_cost']} drawn, {net.res_cost} for the spec")
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)
    assert result['cost_function'] == 'polynomial' and result['cost_per'] == 'h'
    for element in spec['generators']:
        row = next(r for r in result['generators'] if r['name'].startswith(str(element['name'])))
        rating = float(net.gen.at[ids['gen'][element['id']], 'sn_mva'])
        assert math.hypot(float(row['p_mw']), float(row['q_mvar'])) <= rating * 1.0001, row
    if grid == 'reference_transmission':
        # The CHP plant at its rated 4.8 MW, the grid the rest.
        assert float(result['total_cost']) == pytest.approx(4.8 * 45 + float(net.res_ext_grid.p_mw.sum()) * 60, abs=0.05)
        assert float(result['total_cost']) == pytest.approx(481.76, abs=0.05)


def test_optimal_power_flow_without_prices_reports_no_cost(client, quiet):
    """
    With no cost function pandapower minimises the total generation, and its
    objective - that total, in MW - was reported as the dispatch cost: "11.4985
    EUR" on the transmission grid. It is reported as what it is.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_transmission.diagram_opf_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    params = next(v for v in payload.values() if 'Parameters' in str(v.get('typ')))
    params['cost_function'] = 'none'
    with quiet():
        response = client.post('/', json=payload)
    result = json.loads(response.get_data(as_text=True))
    assert result['opf_converged'] is True
    assert result['cost_function'] == 'none'
    assert result['total_cost'] is None and result['objective'] == 'total_generation'
    generated = sum(float(r['p_mw']) for key in ('externalgrids', 'generators', 'staticgenerators')
                    for r in result[key])
    assert result['total_generation_mw'] == pytest.approx(generated, abs=1e-3)


@pytest.mark.parametrize('line, cut_off', (('LA1', ('A1', 'A2', 'LV network A')),
                                           ('LA2', ('A2', 'LV network A'))))
def test_optimal_power_flow_names_isolated_buses(client, quiet, monkeypatch, line, cut_off):
    """
    A drawn grid with buses already cut off: the diagnostic dialog listed
    them as pandapower's indices, "5, 6, 7", which a click could not find on
    the diagram, and the exception read "Isolated buses found: {np.int64(5),
    ...}". Both must name them as the diagram does, as the load flow does.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_opf_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    for element in payload.values():
        if isinstance(element, dict) and element.get('userFriendlyName') == line:
            element['in_service'] = False
    # The exception text is otherwise suppressed in the response.
    monkeypatch.setenv('ELECTRISIM_DEBUG_ERRORS', '1')
    with quiet():
        response = client.post('/', json=payload)
    result = json.loads(response.get_data(as_text=True))
    assert result.get('error') is True
    isolated = result['diagnostic']['isolated_buses']
    assert sorted(b['name'] for b in isolated) == sorted(cut_off)
    assert all(str(b['id']).startswith('mxCell_') for b in isolated), isolated
    assert result['exception'] == ('Isolated buses found: ' + ', '.join(b['name'] for b in isolated)
                                   + '. Check your network connectivity.')


# --- studies sent from the shared network builder ----------------------------
#
# Motor starting, the ANDES studies and DG screening are built by the same
# frontend code as the short circuit, so the drawn short-circuit request is
# their network too; each test swaps in its own study settings.

def _study_request(grid, params, key='0'):
    payload = _sc_fixture(grid, '3ph', 'max')
    network = {k: v for k, v in payload.items() if 'Parameters' not in str(v.get('typ'))}
    return {key: params, **network}


def _post_study(client, quiet, request):
    with quiet():
        response = client.post('/', json=request)
    assert response.status_code == 200, response.get_data(as_text=True)[:400]
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message') or result.get('error')
    return result


def _label_of_cell(request):
    return {v['name']: v.get('userFriendlyName') for v in request.values()
            if isinstance(v, dict) and 'name' in v}


def _bus_label(spec, ident):
    row = next(b for b in spec['buses'] if b['id'] == ident)
    return str(row.get('name') or ident)


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_motor_starting(client, quiet, grid):
    """
    Direct-on-line start of the drawn motor: before, during (the motor as its
    locked-rotor impedance) and the dip at every bus, as pandapower gives them
    for the spec, and the loading of every branch - three-winding transformers
    included.

    The study's settings row ("MotorStartingPandaPower Parameters") matched
    the backend's Motor branch and failed on its missing bus, so no motor
    start ever ran. The locked rotor was then a constant-power load, which
    overstated the dip (4.87 % for 4.63 % on the transmission grid), and the
    transformer feeding the motor there, a three-winding one, was not
    checked.
    """
    request = _study_request(grid, {
        'typ': 'MotorStartingPandaPower Parameters', 'mode': 'steady', 'motor_ids': 'all',
        'starting_method': 'dol', 'voltage_limit_percent': '15', 'thermal_limit_percent': '100',
        'frequency': '50', 'source_model': 'fixed_voltage'})   # the oracle is the load flow, holding the sources
    result = _post_study(client, quiet, request)

    spec = load_spec(grid)
    (motor,) = spec['motors']
    rx = motor.get('rx', 0.15)
    cos_n = motor.get('cos_phi_n', motor['cos_phi'])
    eff_n = motor.get('efficiency_n_percent', motor['efficiency_percent'])
    vn = next(b['vn_kv'] for b in spec['buses'] if b['id'] == motor['bus'])
    i_rated = motor['pn_mech_mw'] / (eff_n / 100) / cos_n / (np.sqrt(3) * vn)
    i_start = motor['lrc_pu'] * i_rated
    (started,) = result['motors']
    assert started['i_start_nominal_ka'] == pytest.approx(i_start, rel=1e-9)
    # Reported by the labels the diagram shows, not by cell id.
    assert started['name'] == motor['name']
    assert started['bus_name'] == _bus_label(spec, motor['bus'])

    # The oracle: the motor off, then its locked-rotor power at rated voltage.
    net, _ = sld.build_network(spec)
    ids = spec_ids(net)
    m = ids['motor'][motor['id']]
    net.motor.at[m, 'in_service'] = False
    before = run(net).res_bus['vm_pu'].copy()
    s_mva = np.sqrt(3) * vn * i_start
    # A shunt: a constant-impedance load would share pandapower's one voltage
    # dependence per bus with the constant-power load beside it.
    pp.create_shunt(net, ids['bus'][motor['bus']], p_mw=s_mva * rx / np.sqrt(1 + rx * rx),
                    q_mvar=s_mva / np.sqrt(1 + rx * rx))
    during = run(net).res_bus['vm_pu']
    # The current the stalled motor draws at its dipped voltage.
    v_motor = during[ids['bus'][motor['bus']]]
    assert started['i_start_ka'] == pytest.approx(i_start * v_motor, rel=1e-6)
    loading = {b['name']: b['loading_during_percent'] for b in result['branches']}
    for table in ('line', 'trafo', 'trafo3w'):
        for idx in net[table].index:
            name = net[table].at[idx, 'name']
            assert loading[name] == pytest.approx(net['res_' + table].at[idx, 'loading_percent'], abs=0.05), name

    drawn = {b['name']: b for b in result['buses']}
    differ = []
    for bus in spec['buses']:
        got = drawn[_bus_label(spec, bus['id'])]
        idx = ids['bus'][bus['id']]
        for column, want in (('vm_before', before[idx]), ('vm_during', during[idx])):
            if abs(float(got[column]) - want) > 1e-4:  # reported to 4 decimals
                differ.append(f"{bus['id']} {column}: {got[column]} drawn, {want:.6f} spec")
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)
    assert result['summary']['worst_dip_percent'] > 0.5, 'the start barely moved the voltage'


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_dynamic_motor_starting(client, quiet, grid):
    """
    The ANDES direct-on-line start of the drawn motor, from standstill: it
    draws about its locked-rotor current, dips the voltage at its bus about
    as far as the steady-state study's locked-rotor load does, and runs up to
    its running slip, every bus voltage recovering to where the steady-state
    study puts it with the motor running.

    It took the c3 = 1 load torque as 1 pu of the 100 MVA system base and
    toggled the motor in at synchronous speed from a 100 MVA current guess:
    the motor's bus fell to 0 V, the 20 kV buses dipped 5.5% and stayed
    there, and the slip sat at 0.5.
    """
    t_start, t_end = 0.1, 5.0
    settings = {'typ': 'MotorStartingPandaPower Parameters', 'motor_ids': 'all',
                'starting_method': 'dol', 'voltage_limit_percent': '15',
                'thermal_limit_percent': '100', 't_start': str(t_start), 't_end': str(t_end),
                **ANDES_PARAMS}
    # ANDES's slack holds its voltage, as the load flow does: the steady study held its sources too.
    steady = _post_study(client, quiet, _study_request(grid, dict(settings, mode='steady', source_model='fixed_voltage')))
    dynamic = _post_study(client, quiet, _study_request(grid, dict(settings, mode='dynamic')))

    spec = load_spec(grid)
    (motor,) = spec['motors']
    label = _bus_label(spec, motor['bus'])
    at_steady = {b['name']: b for b in steady['buses']}
    at_motor = {b['name']: b for b in dynamic['buses']}[label]
    assert at_motor['dip_percent'] == pytest.approx(at_steady[label]['dip_percent'], rel=0.2)

    (started,) = dynamic['motors']
    assert started['name'] == motor['name']
    assert started['i_start_pu'] == pytest.approx(motor['lrc_pu'], rel=0.15)
    assert started['start_time_s'] is not None, 'the motor never ran up'
    assert 0.1 < started['start_time_s'] < (t_end - t_start) / 2
    assert 0 < started['slip_final'] < 0.05
    slip = dynamic['timeseries']['motors'][started['id']]['slip']
    t = dynamic['timeseries']['t']
    first = next(i for i, ti in enumerate(t) if ti > t_start)
    assert slip[first] > 0.9, 'the motor did not start from standstill'

    differ = []
    for bus in dynamic['buses']:
        want = at_steady[bus['name']]
        for column in ('vm_before', 'vm_after'):
            if abs(bus[column] - want[column]) > 2e-3:
                differ.append(f"{bus['name']} {column}: {bus[column]:.5f} ANDES, "
                              f"{want[column]:.5f} steady state")
        if abs(bus['vm_after'] - bus['vm_before']) > 5e-3:
            differ.append(f"{bus['name']} did not recover: {bus['vm_before']:.5f} -> "
                          f"{bus['vm_after']:.5f}")
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)

    # The thermal check: dynamic mode returned no branches, so it could never
    # fail - with the radial grid's TA overloaded during the start. At the
    # moment of largest demand the motor draws about its locked-rotor power,
    # so the loadings come close to the steady-state study's.
    steady_loading = {b['name']: b['loading_during_percent'] for b in steady['branches']}
    assert {b['name'] for b in dynamic['branches']} == set(steady_loading)
    for branch in dynamic['branches']:
        assert branch['loading_during_percent'] == pytest.approx(
            steady_loading[branch['name']], rel=0.1, abs=1.0), branch['name']
    # Against the continuous rating the two modes agree; dynamic mode judges
    # the start by default against a short-time limit, which it passes.
    assert dynamic['summary']['n_over_continuous'] == steady['summary']['n_fail_thermal']
    assert dynamic['summary']['n_fail_thermal'] <= steady['summary']['n_fail_thermal']


ANDES_PARAMS = {'frequency': '50', 'sn_mva': '100'}


def _assert_steady_start(result):
    assert not any('could not be initialised' in w for w in result.get('warnings', [])), \
        result['warnings']


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_transient_stability_starts_in_steady_state(client, quiet, grid):
    """
    With no event the ANDES run must stay where the power flow put it, and
    that power flow must be pandapower's.

    It crashed reading results (ANDES 2 has no plotter under a server), then
    read the wrong variables; it dropped the three-winding transformer,
    static generators without a plant model and storage; and xq'' defaulting
    apart from xd'' kept every generator with short-circuit data from
    initialising.
    """
    request = _study_request(grid, {
        'typ': 'TransientStabilityAndes Parameters', **ANDES_PARAMS, 'tf': '5', 'tstep': '0',
        'fault_enabled': 'false', 'fault_bus': '', 'toggle_line': '', 'toggle_gen': ''})
    result = _post_study(client, quiet, request)
    _assert_steady_start(result)
    assert result['converged'] is True
    freq = np.asarray(result['frequency_hz'], dtype=float)
    assert np.abs(freq - 50.0).max() < 1e-4, f'frequency drifted to {freq.min()}..{freq.max()} Hz'

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    run(net)
    ids = spec_ids(net)
    drawn = {b['name']: b['values'][0] for b in result['bus_voltage']}
    assert len(drawn) == len(spec['buses']), sorted(drawn)
    differ = [f"{bus['id']}: {drawn[_bus_label(spec, bus['id'])]:.5f} in ANDES, "
              f"{net.res_bus.at[ids['bus'][bus['id']], 'vm_pu']:.5f} in pandapower"
              for bus in spec['buses']
              if abs(drawn[_bus_label(spec, bus['id'])]
                     - net.res_bus.at[ids['bus'][bus['id']], 'vm_pu']) > 1e-3]
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_eigenvalues(client, quiet, grid):
    """Small-signal analysis of the drawn network, linearised at a steady state."""
    request = _study_request(grid, {'typ': 'EigenvalueAndes Parameters', **ANDES_PARAMS,
                                    'n_modes': '10'})
    result = _post_study(client, quiet, request)
    _assert_steady_start(result)
    assert result['verdict'] == 'stable'
    assert result['n_positive'] == 0

    # Motors are static loads in ANDES; the study must say so, as it does
    # for plants without a dynamic model - and what the loads are in the run.
    motors = [m['name'] for m in load_spec(grid).get('motors', [])]
    assert motors
    for motor in motors:
        assert f"Motor '{motor}' has no ANDES dynamic model here: modelled as a static load, as the other loads are." \
            in result['warnings'], result['warnings']
    assert any(w.startswith('Loads are constant impedance through the run') for w in result['warnings'])

    # One row per complex pair: the conjugate is the same mode.
    modes = result['least_damped_modes']
    assert modes and all(m['imag'] > 0 for m in modes)
    # Participation was always empty (a numpy array in `or`, swallowed), and
    # read ANDES's matrix the wrong way round: the machine's rotor swing must
    # come out as its speed and rotor angle, under the machine's name.
    machine = load_spec(grid)['generators'][0]['name']
    swing = max(modes, key=lambda m: m['freq_hz'])
    part = next(p for p in result['participation'] if p['mode_index'] == swing['index'])
    top = [s['state'] for s in part['states'][:2]]
    assert sorted(top) == sorted([f'{machine} (GENROU): speed ω', f'{machine} (GENROU): rotor angle δ']), part
    for p in result['participation']:
        factors = [s['factor'] for s in p['states']]
        assert all(0 <= f <= 1 for f in factors) and sum(factors) <= 1 + 1e-9, p


@pytest.mark.parametrize('grid', GRIDS)
def test_classical_machine_swing_matches_hand_calculation(client, quiet, grid):
    """
    The classical machine against the rest of the network, reduced to its
    Thevenin equivalent at the machine bus: f = sqrt(w0 Ks / 2H) / 2 pi with
    Ks = E' V cos(delta) / (X'd + Xe). The classical model took the
    subtransient xdss_pu as its X'd, so the machine was too stiff (1.94 Hz
    against 1.53 Hz on the transmission grid).
    """
    request = _study_request(grid, {'typ': 'EigenvalueAndes Parameters', **ANDES_PARAMS,
                                    'n_modes': '10'})
    machine_el = next(v for v in request.values() if str(v.get('typ', '')).startswith('Generator'))
    machine_el['dyn_machine_model'] = 'GENCLS'
    result = _post_study(client, quiet, request)
    swing = max(result['least_damped_modes'], key=lambda m: m['freq_hz'])

    spec = load_spec(grid)
    gen = spec['generators'][0]
    net, _ = sld.build_network(spec)
    run(net)
    ids = spec_ids(net)
    g = ids['gen'][gen['id']]
    bus = int(net.gen.at[g, 'bus'])
    sn, vn = float(machine_el['sn_mva']), float(net.bus.at[bus, 'vn_kv'])  # as drawn
    v = float(net.res_bus.at[bus, 'vm_pu'])
    i = complex(net.res_gen.at[g, 'p_mw'], -net.res_gen.at[g, 'q_mvar']) / sn / v
    net.gen.loc[g, 'in_service'] = False
    sc.calc_sc(net, bus=bus, case='max', ip=False)
    xe = 1.1 * vn / (math.sqrt(3) * net.res_bus_sc.at[bus, 'ikss_ka']) / (vn ** 2 / sn)
    xd1, h = 0.3, 6.0  # the defaults applied
    e, v_inf = v + 1j * xd1 * i, v - 1j * xe * i
    ks = abs(e) * abs(v_inf) * math.cos(np.angle(e) - np.angle(v_inf)) / (xd1 + xe)
    f_hand = math.sqrt(2 * math.pi * 50 * ks / (2 * h)) / (2 * math.pi)
    assert swing['freq_hz'] == pytest.approx(f_hand, rel=0.05), (swing, f_hand)


def _tds_request(grid, fault_bus, clear_after_s, tf=4.0, **machine):
    """A bolted fault at fault_bus from 1.0 s, cleared clear_after_s later."""
    request = _study_request(grid, {'typ': 'TransientStabilityAndes Parameters', **ANDES_PARAMS})
    bus = {v.get('userFriendlyName') or v['name']: v['name'] for v in request.values()
           if isinstance(v, dict) and str(v.get('typ', '')).startswith('Bus')}
    generator = next(v for v in request.values() if str(v.get('typ', '')).startswith('Generator'))
    generator.update(machine)
    request['0'].update(fault_bus=bus[fault_bus], fault_enabled='true', fault_tf='1.0',
                        fault_tc=str(1.0 + clear_after_s), tf=str(tf), poi_bus=bus[fault_bus])
    return request


@pytest.mark.parametrize('grid, fault_bus', [
    ('reference_transmission', 'F1'),
    ('reference_transmission', '20 kV busbar 2'),  # the CHP plant's own bus
    ('reference_radial', 'A1'),
])
def test_transient_stability_fault_clears(client, quiet, grid, fault_bus):
    """
    ANDES restored the pre-fault voltages at clearance but not the bus angles,
    which drift while a bolted fault holds an area near 0 V. The post-fault
    solve fell back to 0 V and stayed there - the fault never cleared - or,
    for a fault at the generator's bus, stopped at the clearing time.
    """
    result = _post_study(client, quiet, _tds_request(grid, fault_bus, 0.1))
    assert result['converged'] is True
    t = np.asarray(result['time'])
    assert t[-1] == pytest.approx(4.0)
    v = np.asarray(next(s['values'] for s in result['bus_voltage'] if s['name'] == fault_bus))
    at = lambda x: v[np.searchsorted(t, x)]
    assert at(1.05) < 0.01, 'bolted fault'
    assert at(1.5) == pytest.approx(v[0], abs=0.01), 'recovered 0.4 s after clearing'
    assert v[-1] == pytest.approx(v[0], abs=0.005)
    # The POI is found from the bus's diagram name, as the dialog sends it.
    assert result['poi_metrics']['v_min_pu'] < 0.01


@pytest.mark.parametrize('grid, t_cr_hand', [
    ('reference_transmission', 0.463),  # the CHP plant
    ('reference_radial', 0.389),        # the gas engine
])
def test_transient_stability_critical_clearing_time_matches_equal_area(client, quiet, grid, t_cr_hand):
    """
    A classical machine (H 6 s, X'd 0.3) faulted at its terminals against the
    rest of the network reduced to a Thevenin source: the equal-area criterion
    gives the critical clearing time. Cleared 5 % sooner it must hold, 5 %
    later it must slip a pole, and say so.
    """
    spec = load_spec(grid)
    gen = spec['generators'][0]
    drawn = next(v for v in _study_request(grid, {}).values()
                 if str(v.get('typ', '')).startswith('Generator'))
    net, _ = sld.build_network(spec)
    run(net)
    g = spec_ids(net)['gen'][gen['id']]
    bus = int(net.gen.at[g, 'bus'])
    sn, vn = float(drawn['sn_mva']), float(net.bus.at[bus, 'vn_kv'])  # as drawn
    v = float(net.res_bus.at[bus, 'vm_pu'])
    pm = float(net.res_gen.at[g, 'p_mw']) / sn
    i = complex(pm, -net.res_gen.at[g, 'q_mvar'] / sn) / v
    net.gen.loc[g, 'in_service'] = False
    sc.calc_sc(net, bus=bus, case='max', ip=False)
    xe = 1.1 * vn / (math.sqrt(3) * net.res_bus_sc.at[bus, 'ikss_ka']) / (vn ** 2 / sn)
    xd1, h = 0.3, 6.0
    e, v_inf = v + 1j * xd1 * i, v - 1j * xe * i
    delta0 = float(np.angle(e) - np.angle(v_inf))
    # Same network before and after the fault, no output during it:
    # cos(delta_c) = (pi - 2 delta0) sin(delta0) - cos(delta0), and the rotor
    # accelerates as w0 Pm t^2 / 4H.
    delta_c = math.acos((math.pi - 2 * delta0) * math.sin(delta0) - math.cos(delta0))
    t_cr = math.sqrt(4 * h * (delta_c - delta0) / (2 * math.pi * 50 * pm))
    assert t_cr == pytest.approx(t_cr_hand, abs=0.005)

    classical = dict(dyn_machine_model='GENCLS', dyn_exciter_model='NONE', dyn_governor_model='NONE')
    for clear, holds in ((0.95 * t_cr, True), (1.05 * t_cr, False)):
        result = _post_study(client, quiet, _tds_request(
            grid, _bus_label(spec, gen['bus']), clear, **classical))
        lost = any('lost synchronism' in w for w in result['warnings'])
        assert lost is not holds, (clear, result['warnings'])


@pytest.mark.parametrize('event, value, cut_off, tripped', [
    ('toggle_gen', 'Gas engine', [], None),
    ('toggle_line', 'LA2', ['A2', 'LV network A'], None),          # loads cut off
    ('toggle_line', 'LB1', ['B1', 'B2'], 'Gas engine'),           # the generator cut off
])
def test_transient_stability_switching_settles_as_pandapower(client, quiet, event, value, cut_off, tripped):
    """
    A generator trip or a line outage at 2 s on the radial grid: the voltages
    it settles to are pandapower's for the same change. Every line outage
    there cuts part of the grid off, which ANDES could not simulate - the
    run stopped at the outage, blaming a loss of synchronism - and with the
    gas engine in the part cut off, failed outright. The part cut off is now
    de-energised, its generator tripped (loss of mains), its buses at 0 V,
    as pandapower has an island without an External Grid.
    """
    spec = load_spec('reference_radial')
    request = _study_request('reference_radial', {'typ': 'TransientStabilityAndes Parameters', **ANDES_PARAMS})
    name = {v.get('userFriendlyName') or v['name']: v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    request['0'].update({event: name[value], event.replace('toggle_gen', 'toggle_gen_t').replace(
        'toggle_line', 'toggle_t'): '2.0', 'tf': '6', 'fault_enabled': 'false', 'fault_bus': ''})
    result = _post_study(client, quiet, request)
    assert result['converged'] is True and result['time'][-1] == pytest.approx(6.0)

    net, _ = sld.build_network(spec)
    ids = spec_ids(net)
    if event == 'toggle_gen':
        net.gen['in_service'] = False
    else:
        net.line.loc[net.line.name == value, 'in_service'] = False
    run(net)
    t = np.asarray(result['time'])
    for series in result['bus_voltage']:
        bus = next(b for b in spec['buses'] if _bus_label(spec, b['id']) == series['name'])
        expected = net.res_bus.at[ids['bus'][bus['id']], 'vm_pu']
        v = np.asarray(series['values'])
        if series['name'] in cut_off:
            assert np.isnan(expected), series['name']
            assert (v[t >= 2.0] == 0).all() and v[0] > 0.9, series['name']
        else:
            # ANDES holds loads at constant impedance through the run.
            assert v[-1] == pytest.approx(expected, abs=1e-3), series['name']
    notes = ' '.join(result['warnings'])
    assert 'lost synchronism' not in notes and 'stopped' not in notes, notes
    if cut_off:
        assert all(b in notes for b in cut_off), notes
    if tripped:
        assert f'{tripped} tripped' in notes, notes


def test_transient_stability_fault_at_the_external_grid_says_it_does_nothing(client, quiet):
    """ANDES holds the External Grid's bus at its set voltage: a fault there changes nothing."""
    result = _post_study(client, quiet, _tds_request('reference_transmission', '110 kV busbar A', 0.1))
    assert any("holds the External Grid" in w for w in result['warnings']), result['warnings']


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_dg_screening(client, quiet, opendss_scratch, grid):
    """
    DG interconnection screening of the drawn rooftop PV raised to 500 kW: the
    grid's import must be pandapower's for the same change.

    The screening built its circuit from the raw External Grid element (no
    basekv) and failed; it never fell back from the solver that diverges here,
    and it read the grid's power from whichever element was active last, with
    the wrong sign - so every case showed reverse power.

    The thermal check is pandapower's worst line or transformer loading: it
    took lines only, each against OpenDSS's default 400 A rather than its own
    rating. The POC is the DER's own bus - the one chosen was only a label -
    and Volt-VAR, an inverter control, is not "compared" for a generator.
    """
    spec = load_spec(grid)
    pv = next(g for g in spec['static_generators'] if g['id'] == 'PV')
    request = _study_request(grid, {}, key='dg_interconnection_params')
    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    request['dg_interconnection_params'] = {
        'typ': 'DgInterconnectionOpenDss', 'poc_bus_id': cell[_bus_label(spec, pv['bus'])],
        'der_id': cell[pv['name']], 'der_type': 'Generator', 'proposed_kw': 500,
        'vmin_pu': 0.95, 'vmax_pu': 1.05, 'max_loading_percent': 100,
        'run_hosting_capacity': False, 'compare_invcontrol': False, 'frequency': 50}
    result = _post_study(client, quiet, request)
    assert result['summary']['converged'] is True
    assert result['summary']['der_label'] == pv['name']
    checks = {c['id']: c for c in result['checks']}
    labels = {b.get('name') or b['id'] for b in spec['buses']}
    assert {checks['voltage_min']['location'], checks['voltage_max']['location']} <= labels,         'voltage checks must name buses as the diagram labels them'
    assert all(np.isfinite(float(c['value'])) for c in checks.values()), checks

    assert result['summary']['poc_bus_label'] == _bus_label(spec, pv['bus'])
    assert result['invcontrol_compare'] is None or result['invcontrol_compare']['applicable'] is False

    pv['p_mw'] = 0.5
    net, _ = sld.build_network(spec)
    grid_p = float(run(net).res_ext_grid['p_mw'].sum())
    loadings = dict(zip(net.line.name, net.res_line.loading_percent))
    loadings.update(zip(net.trafo.name, net.res_trafo.loading_percent))
    loadings.update(zip(net.trafo3w.name, net.res_trafo3w.loading_percent))
    worst = max(loadings, key=loadings.get)
    assert checks['thermal']['location'] == worst, (checks['thermal'], worst)
    assert checks['thermal']['value'] == pytest.approx(loadings[worst], rel=0.03), worst
    drawn_p = checks['reverse_power']['value'] / 1000.0
    assert abs(drawn_p - grid_p) < OPENDSS_LF_P_TOL, \
        f'{grid}: grid supplies {drawn_p:.4f} MW in the screening, {grid_p:.4f} MW in pandapower'
    # Export is a warning, never what limits the screening.
    assert checks['reverse_power']['status'] == ('warning' if grid_p < -0.001 else 'pass')
    assert 'Reverse power' not in str(result['summary']['limiting_constraint'])


def test_dg_hosting_capacity_counts_transformers(client, quiet, opendss_scratch):
    """
    The transmission grid's rooftop PV, on the 0.4 kV LV2 bus behind the 1 MVA
    Substation LV2: its hosting capacity is where that transformer reaches
    100 % - 1602 kW in pandapower. With lines only checked it screened clear
    up to the 5 MW search limit (the transformer at 445 %), and a search that
    never failed reported its last midpoint, "4990 kW", for "at least 5000".
    """
    grid = 'reference_transmission'
    spec = load_spec(grid)
    request = _study_request(grid, {}, key='dg_interconnection_params')
    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    params = {'typ': 'DgInterconnectionOpenDss', 'proposed_kw': 500, 'vmin_pu': 0.95, 'vmax_pu': 1.05,
              'max_loading_percent': 100, 'run_hosting_capacity': True, 'hc_max_kw': 5000,
              'compare_invcontrol': True, 'frequency': 50}

    request['dg_interconnection_params'] = dict(params, poc_bus_id=cell['110 kV busbar A'],
                                                der_id=cell['Rooftop PV'], der_type='Generator')
    result = _post_study(client, quiet, request)
    hosting = result['hosting_capacity']
    assert hosting['at_least'] is False
    assert hosting['hosting_capacity_kw'] == pytest.approx(1602.2, abs=hosting['tolerance_kw'])
    assert 'Substation LV2' in hosting['limiting_constraint_at_upper']
    # Screened at its own bus, and told so.
    assert result['summary']['poc_bus_label'] == 'LV2'
    assert any('LV2' in w and '110 kV busbar A' in w for w in result['warnings'])

    request['dg_interconnection_params'] = dict(params, poc_bus_id=cell['20 kV busbar 2'],
                                                der_id=cell['CHP plant'], der_type='Generator')
    result = _post_study(client, quiet, request)
    hosting = result['hosting_capacity']
    assert hosting['at_least'] is True and hosting['hosting_capacity_kw'] == 5000
    assert hosting['limiting_constraint_at_upper'] is None
    assert not [w for w in result['warnings'] if 'POC' in w]


def test_dg_screening_radial_grid(client, quiet, opendss_scratch):
    """
    The radial grid's rooftop PV, behind transformer TA: hosting capacity where
    TA reaches 100 %, 1355 kW in pandapower. The grid already exports 980 kW as
    drawn, which the reverse-power check read as a failure and named as the
    limiting constraint of a screening that passed: it is a warning, with the
    export as drawn. The battery, a Storage element, gets a real Volt-VAR
    comparison.
    """
    grid = 'reference_radial'
    request = _study_request(grid, {}, key='dg_interconnection_params')
    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    params = {'typ': 'DgInterconnectionOpenDss', 'proposed_kw': 500, 'vmin_pu': 0.95, 'vmax_pu': 1.05,
              'max_loading_percent': 100, 'run_hosting_capacity': True, 'hc_max_kw': 5000,
              'compare_invcontrol': True, 'frequency': 50}

    request['dg_interconnection_params'] = dict(params, poc_bus_id='', der_id=cell['Rooftop PV'],
                                                der_type='Generator')
    result = _post_study(client, quiet, request)
    hosting = result['hosting_capacity']
    assert hosting['hosting_capacity_kw'] == pytest.approx(1355.0, abs=hosting['tolerance_kw'])
    assert 'TA' in hosting['limiting_constraint_at_upper']
    assert result['summary']['poc_bus_label'] == 'LV network A'
    reverse = next(c for c in result['checks'] if c['id'] == 'reverse_power')
    assert reverse['status'] == 'warning'
    assert reverse['as_drawn_kw'] == pytest.approx(-980.1, abs=1.0)
    assert '980' in reverse['note']
    assert result['summary']['overall'] == 'pass' and result['summary']['limiting_constraint'] is None

    request['dg_interconnection_params'] = dict(params, poc_bus_id='', der_id=cell['Battery'],
                                                der_type='Storage')
    result = _post_study(client, quiet, request)
    assert result['invcontrol_compare']['applicable'] is True
    assert {c['id'] for c in result['invcontrol_compare']['checks']} >= {'voltage_max', 'thermal'}
    assert result['hosting_capacity']['at_least'] is True


# --- protection coordination ---------------------------------------------------
#
# reference_radial.diagram_protection_payload.json is the request the frontend
# sent for the drawn radial grid with a definite-time overcurrent relay
# (automatic pickup) on every breaker: CB_T1 on the transformer's 20 kV side,
# CB_A, CB_B and the wind feeder breaker on the feeders. Faults are placed at
# the middle of every line.
#
# reference_transmission.diagram_protection_payload.json has definite-time
# relays with pickups set by hand on every closed breaker: CB_LHV (110 kV
# line), CB_T3W and CB_T2 (110 kV side of both transformers), CB_L1 and CB_L4
# on the 20 kV ring, which both transformers feed.

def _protection_request(settings=None, grid='reference_radial'):
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_protection_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    for element in payload.values():
        if str(element.get('typ', '')).startswith('Switch') and settings:
            element.update(settings(element.get('userFriendlyName')))
    return payload


@pytest.mark.parametrize('line, cut_off', (('LA1', ('A1', 'A2', 'LV network A')),
                                           ('LA2', ('A2', 'LV network A'))))
def test_protection_names_isolated_buses(client, quiet, line, cut_off):
    """
    A drawn grid with buses already cut off was refused with pandapower's
    indices: "Isolated buses found: [np.int64(5), np.int64(6), np.int64(7)]";
    then refused naming them. A part of the network no source reaches - a
    line out, a board lost, a black-start step - is now set aside as the short
    circuit sets it aside, named as the diagram names it in a warning, and the
    rest of the network studied.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_protection_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    for element in payload.values():
        if isinstance(element, dict) and element.get('userFriendlyName') == line:
            element['in_service'] = False
    with quiet():
        response = client.post('/', json=payload)
    # The frontend alerts the message.
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message')
    (warning,) = [w for w in result.get('warnings') or [] if 'no source energises' in w]
    named = warning.split(': ', 1)[1].rstrip('.').split(', ')
    assert sorted(named) == sorted(cut_off)
    assert result['scenarios']


def _fault_along_line_ka(spec, line_name, fraction_from_bus):
    """pandapower: the current at a line's from end for a fault part way along it."""
    net, _ = sld.build_network(spec)
    i = int(net.line.index[net.line.name == line_name][0])
    row = net.line.loc[i]
    fault = pp.create_bus(net, vn_kv=net.bus.vn_kv[row.from_bus])
    near = pp.create_line_from_parameters(net, row.from_bus, fault, row.length_km * fraction_from_bus,
                                          row.r_ohm_per_km, row.x_ohm_per_km, row.c_nf_per_km, row.max_i_ka)
    pp.create_line_from_parameters(net, fault, row.to_bus, row.length_km * (1 - fraction_from_bus),
                                   row.r_ohm_per_km, row.x_ohm_per_km, row.c_nf_per_km, row.max_i_ka)
    net.line.loc[i, 'in_service'] = False
    run(net)
    sc.calc_sc(net, bus=fault, case='max', branch_results=True)
    return float(net.res_line_sc.ikss_from_ka[near])


def test_protection_automatic_pickup_with_a_transformer_breaker(client, quiet):
    """
    pandapower's OCRelay sets and grades relays only when every closed switch
    sits on a line: with the radial grid's transformer breaker no relay set to
    automatic could be evaluated. Electrisim sets them by pandapower's rules,
    carried over to transformer breakers - I> the rating x overload x CT
    factor, I>> the current for a fault 95 % along the relay's line and none
    on a transformer's load side, t> one t_diff more for each relay nearer the
    grid - and the radial grid then grades: each feeder clears its own
    faults, the incomer backs it up.
    """
    with quiet():
        response = client.post('/', json=_protection_request())
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message')
    assert result['summary']['n_not_computed'] == 0
    settings = {a['user_friendly_name']: a['settings'] for a in result['attach_summaries']}
    assert all('Automatic settings by Electrisim' in a['reason'] for a in result['attach_summaries'])

    assert settings['CB_A']['I_g_a'] == pytest.approx(421 * 1.25 * 1.2)
    assert settings['Wind feeder breaker']['I_g_a'] == pytest.approx(500 * 1.25 * 1.2)
    # The 40 MVA transformer's 20 kV side, where CB_T1 sits.
    assert settings['CB_T1']['I_g_a'] == pytest.approx(40e3 / (math.sqrt(3) * 20) * 1.25 * 1.2)
    # The fault 95 % along LA1 from the substation, where CB_A sits.
    spec = load_spec('reference_radial')
    assert settings['CB_A']['I_gg_a'] == pytest.approx(_fault_along_line_ka(spec, 'LA1', 0.95) * 1000, rel=1e-3)
    assert settings['CB_T1']['I_gg_a'] is None          # the incomer: load side of T1
    for feeder in ('CB_A', 'CB_B', 'Wind feeder breaker'):
        assert settings[feeder]['t_g'] == pytest.approx(0.5), feeder   # deepest: their own t>
    assert settings['CB_T1']['t_g'] == pytest.approx(0.8 + 0.3)        # one relay nearer the grid

    lines = [v for v in _protection_request().values() if str(v.get('typ', '')).startswith('Line')]
    feeder_breaker = {'LA1': 'CB_A', 'LA2': 'CB_A', 'LB1': 'CB_B', 'LB2': 'CB_B',
                      'Wind farm cable': 'Wind feeder breaker'}
    for scenario in result['scenarios']:
        line = lines[int(scenario['sc_line_id'])]['userFriendlyName']
        own = feeder_breaker[line]
        tripped = {row['switch_name'] for row in scenario['trip'] if row['tripped']}
        assert own in tripped and tripped <= {own, 'CB_T1'}, (line, tripped)
        assert scenario['primary_switches'] == [own]
    assert result['summary']['n_miscoordination'] == 0
    assert result['unwanted_trips'] == []


def test_protection_automatic_pickup_on_transformer_feeds(client, quiet):
    """
    On the transmission grid, three of five breakers sit on transformers. A
    transformer breaker on the grid side has an instantaneous stage at 120 %
    of the worst through-fault, so only a fault inside the transformer trips
    it at once: Transformer B's at 1.2 x its 110 kV current for a 20 kV fault.
    """
    payload = _protection_request(lambda name: {'pickup_mode': 'auto'}, grid='reference_transmission')
    with quiet():
        response = client.post('/', json=payload)
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message')
    assert result['summary']['n_not_computed'] == 0
    settings = {a['user_friendly_name']: a['settings'] for a in result['attach_summaries']}

    net, _ = sld.build_network(load_spec('reference_transmission'))
    run(net)
    sc.calc_sc(net, bus=int(net.bus.index[net.bus.name == '20 kV busbar 2'][0]), case='max', branch_results=True)
    through = float(net.res_trafo_sc.ikss_hv_ka[net.trafo.name == 'Transformer B 110/20'].iloc[0])
    assert settings['CB_T2']['I_gg_a'] == pytest.approx(1.2 * through * 1000, rel=1e-3)
    assert settings['CB_T2']['I_g_a'] == pytest.approx(25e3 / (math.sqrt(3) * 110) * 1.25 * 1.2)


def test_protection_manual_settings_grade(client, quiet):
    """
    With pickups set by hand, a fault on a feeder trips that feeder's breaker
    instantaneously and the transformer breaker as time-graded backup; the
    other feeders stay in. The transformer breaker sits on the 20 kV side, so
    it sees the 20 kV fault current - it was read from the 110 kV side - and a
    fault on the first line, whose index a transformer switch shares, must be
    evaluated too (pandapower re-pointed that switch at a line half).
    """
    def settings(name):
        if name == 'CB_T1':
            return dict(pickup_mode='manual', I_g_a='1500', I_gg_a='12000', t_g='0.8', t_gg='0.3')
        return dict(pickup_mode='manual', I_g_a='400', I_gg_a='3000', t_g='0.5', t_gg='0.07')

    request = _protection_request(settings)
    with quiet():
        response = client.post('/', json=request)
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message')
    assert result['summary']['n_miscoordination'] == 0

    lines = [v for v in request.values() if str(v.get('typ', '')).startswith('Line')]
    feeder_breaker = {'LA1': 'CB_A', 'LA2': 'CB_A', 'LB1': 'CB_B', 'LB2': 'CB_B',
                      'Wind farm cable': 'Wind feeder breaker'}
    scenarios = result['scenarios']
    assert len(scenarios) == len(lines)
    for scenario in scenarios:
        assert not scenario.get('error'), scenario['error']
        line = lines[int(scenario['sc_line_id'])]['userFriendlyName']
        trips = {row['switch_name']: row for row in scenario['trip']}
        tripped = {name for name, row in trips.items() if row['tripped']}
        own = feeder_breaker[line]
        assert own in tripped and trips[own]['t_trip_s'] == pytest.approx(0.07), (line, trips)
        assert tripped <= {own, 'CB_T1'}, f'{line}: {sorted(tripped)} tripped'
        # The 20 kV-side breaker carries (nearly) the feeder's fault current.
        assert trips['CB_T1']['ikss_ka'] > 0.9 * trips[own]['ikss_ka'] - 0.3, (line, trips)
        if 'CB_T1' in tripped:
            assert trips['CB_T1']['t_trip_s'] == pytest.approx(0.8)
        # The feeder breaker clears its own fault; CB_T1 is its graded backup.
        assert scenario['fault_label'] == f'{line}, 50 %'
        assert scenario['primary_switches'] == [own]
        assert scenario['clearing_time_s'] == pytest.approx(0.07)
        # The gas engine on feeder B has no breaker of its own.
        assert scenario['unprotected_sources'] == (['Gas engine'] if own == 'CB_B' else [])
    assert result['unwanted_trips'] == []
    # Pickups set by hand need no note about pandapower's OCRelay.
    assert not any(a.get('reason') for a in result['attach_summaries'])


def test_protection_meshed_grading(client, quiet):
    """
    The 20 kV ring is fed by both transformers. Relays were graded by hop
    distance from the external grid, and a three-winding transformer was no
    path, so the two parallel transformer feeds (CB_T2, CB_T3W) were reported
    as primary and backup for five faults. Grading is by protection zone: the
    relays round the fault that lead to a source clear it, the next ones out
    back them up, and any other relay tripping before the fault is cleared is
    an unwanted trip - here the ring breakers for a 110 kV line fault.
    """
    with quiet():
        response = client.post('/', json=_protection_request(grid='reference_transmission'))
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('message')
    scenarios = {s['fault_label']: s for s in result['scenarios']}
    expected = {
        '110 kV overhead line, 50 %': ({'CB_LHV', 'CB_T2'}, 1.0, []),
        'L1, 50 %': ({'CB_L1', 'CB_L4'}, 0.7, []),
        'Cable with given impedance, 50 %': ({'CB_T2', 'CB_L4'}, 1.0, ['CHP plant']),
        'L3, 50 %': ({'CB_L1', 'CB_L4'}, 0.7, []),
        'L4, 50 %': ({'CB_L4', 'CB_T2'}, 1.0, ['CHP plant']),
        'Wind farm cable, 50 %': ({'CB_L1', 'CB_L4'}, 0.7, []),
    }
    assert set(scenarios) == set(expected)
    for label, (primaries, t_clear, unprotected) in expected.items():
        scenario = scenarios[label]
        assert set(scenario['primary_switches']) == primaries, label
        assert scenario['clearing_time_s'] == pytest.approx(t_clear), label
        assert scenario['unprotected_sources'] == unprotected, label

    # CB_L1 backs up CB_L4 from the far side of the ring, at the same 0.7 s.
    miscoord = {(m['fault_label'], m['primary_user_friendly_name'], m['backup_user_friendly_name'])
                for m in result['miscoordination']}
    assert miscoord == {('Cable with given impedance, 50 %', 'CB_L4', 'CB_L1'),
                        ('L4, 50 %', 'CB_L4', 'CB_L1')}
    unwanted = {(u['fault_label'], u['user_friendly_name']) for u in result['unwanted_trips']}
    assert unwanted == {('110 kV overhead line, 50 %', 'CB_L1'), ('110 kV overhead line, 50 %', 'CB_L4'),
                        ('Cable with given impedance, 50 %', 'CB_T3W'), ('L4, 50 %', 'CB_T3W')}
    assert result['summary']['n_miscoordination'] == 2
    assert result['summary']['n_unwanted_trips'] == 4


def test_site_screening_counts_lost_supply(client, quiet):
    """
    The radial grid hangs off one transformer, so N-1 can cut the data-centre
    site off. The islanded buses have no voltage (NaN), which no limit
    caught, so every site passed N-1; they must count as violations.
    """
    request = _study_request('reference_radial', {
        'typ': 'DataCenterSiteScreeningPandaPower Parameters', 'site_load_ids': 'Factory',
        'mw_sizes': '2', 'power_factor': '0.95', 'include_n11': 'false', 'element_type': 'all',
        'voltage_limits': 'true', 'thermal_limits': 'true', 'min_vm_pu': '0.95',
        'max_vm_pu': '1.05', 'max_loading_percent': '100'})
    with quiet():
        response = client.post('/', json=request)
    assert response.status_code == 200
    result = json.loads(response.get_data(as_text=True))
    (row,) = result['screening_results']
    assert row['base_violations'] == 0
    lost = {v['name'] for v in row['n1_violation_details'] if v['text'] == 'de-energised'}
    assert 'B1' in lost, row['n1_violation_details']  # the Factory's own bus
    assert row['upgrade_likely'] is True


@pytest.mark.parametrize('grid', GRIDS)
@pytest.mark.parametrize('engine', ('opender', 'opendss'))
def test_drawn_diagram_bess_dispatch_reversal(client, quiet, opendss_scratch, engine, grid):
    """
    The grid's battery ramped from charging to discharging its drawn power
    (0.1 MW on the transmission grid, 0.5 MW on the radial one): the
    voltage at its bus must rise as pandapower says it does, and the result
    names the bus as the diagram labels it. The radial battery is drawn
    discharging; the dialog ran it the other way round, unseen.
    """
    spec = load_spec(grid)
    (battery,) = spec['storage']
    size = abs(battery['p_mw'])
    request = _study_request(grid, {}, key='bess_dispatch_reversal_params')
    cell = {v.get('userFriendlyName'): v for v in request.values() if isinstance(v, dict) and 'name' in v}
    request['bess_dispatch_reversal_params'] = {
        'typ': 'BessDispatchReversalOpenDss', 'storage_id': cell[battery['name']]['id'],
        'poc_bus_id': cell[_bus_label(spec, battery['bus'])]['id'],
        'p_start_mw': size, 'p_end_mw': -size, 'pre_hold_s': 1, 'ramp_s': 5, 'post_hold_s': 2,
        'dt': 0.1, 'vmin_pu': 0.98, 'vmax_pu': 1.02, 'olrt_s': 5, 'engine': engine,
        'q_source': 'inverter', 'frequency': 50}
    result = _post_study(client, quiet, request)
    assert result['converged'] is True and result['within_limits'] is True
    assert result['poc_bus_label'] == _bus_label(spec, battery['bus'])
    assert result['bus_voltage'][0]['name'] == result['poc_bus_label']

    def vm(p_mw):
        net, _ = sld.build_network(spec)
        ids = spec_ids(net)
        net.storage.at[ids['storage'][battery['id']], 'p_mw'] = p_mw
        return run(net).res_bus.at[ids['bus'][battery['bus']], 'vm_pu']

    v = result['bus_voltage'][0]['values']
    assert abs(v[0] - vm(size)) < OPENDSS_LF_VM_TOL
    assert v[-1] > v[0], 'discharging must raise the voltage at the battery'
    assert abs((v[-1] - v[0]) - (vm(-size) - vm(size))) < 1e-4, 'the rise differs from pandapower'


@pytest.mark.parametrize('poc, cause', [
    ('110 kV busbar A', 'holds the External Grid'),
    ('110 kV busbar B', 'where the grid is strong'),
])
def test_bess_dispatch_reversal_says_why_the_voltage_did_not_move(client, quiet, opendss_scratch, poc, cause):
    """
    A 0.2 MW swing on the 0.4 kV battery hardly moves a 110 kV bus. The
    study put every such case down to the POC being the slack bus - also
    busbar B, which has no External Grid.
    """
    request = _study_request('reference_transmission', {}, key='bess_dispatch_reversal_params')
    cell = {v.get('userFriendlyName'): v for v in request.values() if isinstance(v, dict) and 'name' in v}
    request['bess_dispatch_reversal_params'] = {
        'typ': 'BessDispatchReversalOpenDss', 'storage_id': cell['Battery']['id'],
        'poc_bus_id': cell[poc]['id'], 'p_start_mw': 0.1, 'p_end_mw': -0.1, 'pre_hold_s': 1,
        'ramp_s': 5, 'post_hold_s': 2, 'dt': 0.1, 'vmin_pu': 0.98, 'vmax_pu': 1.02, 'olrt_s': 5,
        'engine': 'opendss', 'q_source': 'inverter', 'frequency': 50}
    result = _post_study(client, quiet, request)
    (warning,) = [w for w in result['warnings'] if 'voltage' in w.lower()]
    assert cause in warning and poc in warning, warning
    if 'External Grid' not in cause:
        assert 'External Grid' not in warning and 'slack' not in warning, warning


@pytest.mark.parametrize('q_mode', ('from_sgen_curve', 'from_rating'))
def test_grid_code_pq_holds_other_generators_to_their_limits(client, quiet, q_mode):
    """
    The P-Q sweep drives the grid to 0.9-1.1 pu. The radial grid's gas engine
    (outside the plant) held its bus at 1.0 pu with no reactive limit, taking
    some 23 Mvar on a 1.8 MVA machine: feeders overloaded to 160 %, the PCC
    exchanged 20 Mvar with the plant off, and 44 points were "unphysical".
    The drawing never sent the limits; and with the plant's Q taken from its
    rating, no curve turned limit enforcement on.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_grid_code_pq_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    request['0']['q_capability_mode'] = q_mode
    gas_engine = next(v for v in request.values() if v.get('typ') == 'Generator')
    assert float(gas_engine['max_q_mvar']) > float(gas_engine['min_q_mvar']), \
        "the drawn generator's reactive limits must reach the study"
    with quiet():
        response = client.post('/', json=request)
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]
    progress = [line['message'] for line in lines if line.get('type') == 'progress']
    result = next(line for line in lines if line.get('type') == 'result')['data']['grid_code_pq_results']

    assert not [m for m in progress if 'unphysical' in m], 'unphysical points'
    assert result['summary']['maxloading_cbl'] < 100, result['summary']
    units_off = next(m for m in progress if m.startswith('Units off'))
    q_off = float(units_off.split('Q=')[1].split()[0])
    assert abs(q_off) < 1.0, units_off


def test_grid_code_pq_holds_the_pcc_at_each_voltage_level(client, quiet):
    """
    Each voltage level is set at the external grid. With the PCC at the wind
    farm's own bus, behind the 20 kV substation and the wind farm cable, it
    sat up to 1 % off the level it was reported under; the grid setpoint is
    now corrected until the PCC is at the level.
    """
    import re
    from grid_code_pq_electrisim import _PQ_PCC_V_TOL

    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_grid_code_pq_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    request['0']['pcc_bus_name'] = cell['Wind connection']
    request['0']['generator_names'] = [cell['Wind farm C']]
    with quiet():
        response = client.post('/', json=request)
    lines = [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]
    level, off = None, []
    for message in (line['message'] for line in lines if line.get('type') == 'progress'):
        found = re.search(r'Voltage ([\d.]+) pu \(applied', message)
        if found:
            level = float(found.group(1))
        at_pcc = re.search(r'U_pcc=([\d.]+) pu', message)
        if at_pcc and abs(float(at_pcc.group(1)) - level) > _PQ_PCC_V_TOL + 1e-4:  # 4-decimal log
            off.append(f'{level} pu level: PCC at {at_pcc.group(1)} pu')
    assert level is not None
    assert not off, off[:5]


def test_grid_code_vq_wind_farm_at_its_own_connection(client, quiet):
    """
    The transmission grid's wind farm has its own connection bus, so the V-Q
    study can be run on the plant alone: at Pmax it must cover the ENTSO-E
    U-Q/Pmax range at every voltage level, with the PCC held at the level.
    (On the Ring node, the Industrial park's load shared its bus and shifted
    the whole range by 1 Mvar.)
    """
    from grid_code_pq_electrisim import _PQ_PCC_V_TOL

    with open(os.path.join(REFERENCE_DIR, 'reference_transmission.diagram_grid_code_vq_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    with quiet():
        response = client.post('/', json=request)
    lines = [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]
    result = next(line for line in lines if line.get('type') == 'result')['data']['grid_code_vq_results']
    curve, need = result['uq_curve'], result['uq_requirements']
    assert result['p_pcc_mw'] == pytest.approx(2.0, abs=0.05)
    # Sized for the 2.0 MW wind farm chosen, not the 2.3 MW of PV and wind the
    # dialog first ticks: ENTSO-E's 0.3287 Q/Pmax x 2.0 MW.
    assert max(need['q_req_max_mvar']) == pytest.approx(0.3287 * 2.0, abs=0.005)
    for u, q_max, q_min, need_max, need_min in zip(curve['u_pu'], curve['q_max_mvar'], curve['q_min_mvar'],
                                                    need['q_req_max_mvar'], need['q_req_min_mvar']):
        assert q_max >= need_max and q_min <= need_min, f'{u} pu: {q_min}..{q_max} Mvar'
    assert result['uq_compliance'] is True
    assert result['assessable'] is True and abs(result['pcc_units_off_p_mw']) < 0.01
    # The default full-converter turbine table, about 0.44 Sn of its 2.5 MVA,
    # caps Q at 2 MW below the 1.5 Mvar circle - at every voltage level.
    assert curve['q_max_mvar'] == pytest.approx([1.1] * 5, abs=0.01)
    assert curve['q_min_mvar'] == pytest.approx([-1.1] * 5, abs=0.01)
    at_pcc = [float(m.split('U_pcc=')[1].split()[0]) for m in
              (line['message'] for line in lines if line.get('type') == 'progress') if 'U_pcc=' in m]
    assert at_pcc and all(min(abs(v - u) for u in curve['u_pu']) <= _PQ_PCC_V_TOL + 1e-4 for v in at_pcc)


def test_grid_code_vq_at_a_pcc_carrying_load_is_not_assessable(client, quiet):
    """
    At the 110 kV busbar the V-Q measured the network's Q - +0.85 Mvar at
    0.9 pu, -8.6 Mvar at 1.1 - and judged the plant NON-COMPLIANT on it. The
    P-Q engine underneath knew the PCC was not the plant's, but the V-Q result
    dropped that and gave its verdict anyway.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_transmission.diagram_grid_code_vq_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    request['0']['pcc_bus_name'] = cell['110 kV busbar A']
    with quiet():
        text = client.post('/', json=request).get_data(as_text=True)
    last = [line for line in text.splitlines() if line.strip()][-1]
    result = json.loads(last)['data']['grid_code_vq_results']
    assert result['assessable'] is False
    assert result['uq_compliance'] is None
    # pandapower with the wind farm off at 0.9 pu, the CHP plant held to its
    # reactive limits as the study holds it.
    spec = load_spec('reference_transmission')
    wind = next(g for g in spec['static_generators'] if g['name'] == 'Wind farm')
    wind['p_mw'] = 0.0
    wind['q_mvar'] = 0.0
    net, _ = sld.build_network(spec)
    net.ext_grid['vm_pu'] = 0.9
    pp.runpp(net, enforce_q_lims=True)
    assert abs(result['pcc_units_off_p_mw']) == pytest.approx(float(net.res_ext_grid.p_mw.sum()), abs=0.01)
    assert any("not the plant's" in w for w in result['warnings'])


def test_grid_code_vq_counts_storage_at_the_plant_bus(client, quiet):
    """
    The radial grid's wind farm shares its bus with a battery discharging
    0.5 MW. The V-Q dialog offered no storage, so the battery stayed on with
    the units "off" and the default study was not assessable - telling the
    user to tick a battery the dialog did not list. The V-Q runs the P-Q
    engine, which takes storage: with the battery the plant is 3.5 MW, and at
    full power the wind farm's 1.374 Mvar covers the 0.3287 x 3.5 required.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_grid_code_pq_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    levels = [0.9, 0.95, 1.0, 1.05, 1.1]
    params = {k: v for k, v in request['0'].items() if k not in ('requirements', 'grid_code_template_key',
                                                                  'grid_code_template_name', 'p_start_pct',
                                                                  'p_step_pct', 'p_end_pct', 'i_show_pq0')}
    params.update(typ='GridCodeVqPandaPower Parameters', pcc_bus_name=cell['Wind connection'],
                  generator_names=[cell['Wind farm C']], p_max_pct=100, voltage_levels=levels,
                  uq_requirements={'u_pu': levels, 'q_req_max_mvar': [0.3287 * 3.5] * 5,
                                   'q_req_min_mvar': [-0.3287 * 3.5] * 5})
    request['0'] = params

    def vq():
        with quiet():
            text = client.post('/', json=request).get_data(as_text=True)
        last = [line for line in text.splitlines() if line.strip()][-1]
        return json.loads(last)['data']['grid_code_vq_results']

    result = vq()
    assert result['assessable'] is False and result['uq_compliance'] is None
    assert result['pcc_units_off_p_mw'] == pytest.approx(0.5, abs=0.01)
    assert any('Battery' in w for w in result['warnings'])

    request['0']['storage_names'] = [cell['Battery']]
    result = vq()
    assert result['assessable'] is True and abs(result['pcc_units_off_p_mw']) < 0.01
    assert result['pn_mw'] == pytest.approx(3.5)
    assert result['p_pcc_mw'] == pytest.approx(3.5, abs=0.01)
    # The wind farm at 3 MW within its 3.3 MVA circle; the battery at full
    # discharge has no Q left.
    q_wind = (3.3 ** 2 - 3.0 ** 2) ** 0.5
    assert result['uq_curve']['q_max_mvar'] == pytest.approx([q_wind] * 5, abs=0.005)
    assert result['uq_curve']['q_min_mvar'] == pytest.approx([-q_wind] * 5, abs=0.005)
    assert result['uq_compliance'] is True
    assert not [w for w in result['warnings'] if "not the plant's" in w]


def _grid_code_pq_result(client, quiet, request):
    with quiet():
        text = client.post('/', json=request).get_data(as_text=True)
    last = [line for line in text.splitlines() if line.strip()][-1]
    return json.loads(last)['data']['grid_code_pq_results']


def test_grid_code_pq_at_a_pcc_carrying_load_is_not_assessable(client, quiet):
    """
    The dialog's default PCC was the first bus: on the transmission grid the
    110 kV busbar, which with the plant's units off still imports 7.55 MW for
    the town and the rest. The P-Q measured that load, the plant's curve sat
    at imports, the required envelope at exports, and the verdict was
    "NON-COMPLIANT". Such a PCC is reported as not assessable. At the wind
    farm's own bus the PCC carries nothing with the units off, and the
    plant's Pmax there is its 2 MW.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_transmission.diagram_grid_code_pq_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    request['0'].update(voltage_levels=[0.9], p_step_pct=25)
    result = _grid_code_pq_result(client, quiet, request)
    assert result['assessable'] is False
    # pandapower with PV and wind off at 0.9 pu, the CHP plant held to its
    # reactive limits as the study holds it.
    spec = load_spec('reference_transmission')
    for gen in spec['static_generators']:
        gen['p_mw'] = 0.0
        gen['q_mvar'] = 0.0
    net, _ = sld.build_network(spec)
    net.ext_grid['vm_pu'] = 0.9
    pp.runpp(net, enforce_q_lims=True)
    assert abs(result['pcc_units_off_p_mw']) == pytest.approx(float(net.res_ext_grid.p_mw.sum()), abs=0.01)
    assert any('7.55 MW' in w and 'not the plant' in w for w in result['warnings'])

    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    request['0'].update(pcc_bus_name=cell['Wind farm connection'], generator_names=[cell['Wind farm']])
    result = _grid_code_pq_result(client, quiet, request)
    assert result['assessable'] is True
    assert abs(result['pcc_units_off_p_mw']) < 0.01
    assert result['pmax_pcc_mw'] == pytest.approx(2.0, abs=0.01)
    assert not [w for w in result['warnings'] if 'not the plant' in w]


def test_grid_code_pq_counts_storage_at_the_plant_bus(client, quiet):
    """
    The radial grid's wind farm shares its bus with a battery discharging
    0.5 MW. The dialog offered static generators and wind turbines only, so
    the battery stayed on with the units "off" and the default study was not
    assessable - with nothing to say which source was in the way. As a plant
    unit it is switched off with the rest, and with no rating on the diagram
    it is rated at its diagram P: it was rated 0 and held at 0 all sweep.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_grid_code_pq_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    cell = {v.get('userFriendlyName'): v['name'] for v in request.values()
            if isinstance(v, dict) and 'name' in v}
    request['0'].update(voltage_levels=[0.9], p_step_pct=25, pcc_bus_name=cell['Wind connection'],
                        generator_names=[cell['Wind farm C']])
    request['0'].pop('requirements', None)
    result = _grid_code_pq_result(client, quiet, request)
    assert result['assessable'] is False
    # pandapower with the wind farm off at 0.9 pu, the gas engine held to its
    # reactive limits: what leaves the wind connection bus is the battery's.
    spec = load_spec('reference_radial')
    wind = next(g for g in spec['static_generators'] if g['name'] == 'Wind farm C')
    wind['p_mw'] = 0.0
    net, _ = sld.build_network(spec)
    net.ext_grid['vm_pu'] = 0.9
    pp.runpp(net, enforce_q_lims=True)
    bus = int(net.bus.index[net.bus.name == 'Wind connection'][0])
    assert abs(result['pcc_units_off_p_mw']) == pytest.approx(abs(float(net.res_bus.p_mw.at[bus])), abs=0.01)
    assert any('0.50 MW' in w and 'Battery' in w for w in result['warnings'])

    request['0']['storage_names'] = [cell['Battery']]
    result = _grid_code_pq_result(client, quiet, request)
    assert result['assessable'] is True
    assert abs(result['pcc_units_off_p_mw']) < 0.01
    assert result['pn_mw'] == pytest.approx(3.5)
    assert result['pmax_pcc_mw'] == pytest.approx(3.5, abs=0.01)
    assert not [w for w in result['warnings'] if 'not the plant' in w]
    # At full discharge a battery rated at its P has no Q left: the Q at
    # Pmax is the wind farm's, within its 3.3 MVA circle at 3 MW. The flat
    # 0.5 Sn added 0.25 Mvar.
    curve = result['curves']['0.9000']
    assert curve['p_mw'][-1] == pytest.approx(3.5, abs=0.01)
    assert curve['q_max_mvar'][-1] <= (3.3 ** 2 - 3.0 ** 2) ** 0.5 + 0.005


def test_grid_code_pmax_at_the_pcc_counts_export_only():
    """
    "Pmax at the PCC" sizes the grid-code requirement. It was the largest |P|,
    so a PCC that only imports - the transmission grid's 110 kV busbar, where
    the plant sits behind the town's load - reported its 7.5 MW import as the
    plant's Pmax and scaled the requirement to three times the plant.
    """
    from grid_code_pq_electrisim import _pq_pmax_pcc_for_req

    imports_only = {'p_mw': [-7.54, -6.39, -5.24]}
    assert _pq_pmax_pcc_for_req(imports_only) is None          # held at Pn instead
    mixed = {'p_max_mw': [-2.1, 0.4, 0.98], 'p_min_mw': [-2.1, 0.4, 0.97]}
    assert _pq_pmax_pcc_for_req(mixed) == pytest.approx(0.97)
    # Load orientation plots export as negative P.
    assert _pq_pmax_pcc_for_req({'p_mw': [0.0, -1.0, -2.0]}, sign_out=-1.0) == pytest.approx(2.0)


# Each battery's power hour by hour in a 24 h time series (+ charging), by
# hand: the radial grid's discharges 0.5 MW from 80 % of 2 MWh - 1.6 MWh,
# empty after 3.2 h; the transmission grid's charges 0.1 MW from 50 % of
# 0.5 MWh - full after 2.5 h.
TS_BATTERY_MW = {
    'reference_radial': [-0.5, -0.5, -0.5, -0.1] + [0.0] * 20,
    'reference_transmission': [0.1, 0.1, 0.05] + [0.0] * 21,
}
TS_BATTERY_SOC = {
    'reference_radial': [55.0, 30.0, 5.0] + [0.0] * 21,
    'reference_transmission': [70.0, 90.0] + [100.0] * 22,
}


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_time_series_matches_spec(client, quiet, grid):
    """
    The time series on the drawn grid - 24 hours of the dialog's default
    profiles, in MW - must give each hour the power flow pandapower gives the
    spec with the same P, Q kept at each element's power factor. Every load and
    generator gets a profile: the dialog left out the radial grid's wind farm,
    drawn as a Wind Turbine, so it ran at its drawn 3 MW all day. Generators,
    transformers and the external grid are reported each hour too: they were
    not, though the transmission grid's most loaded element is a transformer.
    A battery holds its power only while it has energy, or room, for it: it
    held it all day, 12 MWh out of the radial grid's 1.6 MWh battery.
    """
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_timeseries_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    with quiet():
        response = client.post('/', json=request)
    assert response.status_code == 200
    result = json.loads(response.get_data(as_text=True))
    assert result['timeseries_converged'] is True
    steps = int(result['time_steps'])
    profiles = {p['display_name']: p['values'] for p in result['profiles_used'].values()}
    spec = load_spec(grid)
    expected = {str(e.get('name') or e['id'])
                for key in ('loads', 'generators', 'static_generators') for e in spec[key]}
    assert set(profiles) == expected
    assert all(len(v) == steps for v in profiles.values())

    vm = {(b['time_step'], b['name']): b['vm_pu'] for b in result['busbars']}
    loading = {(l['time_step'], l['name']): l['loading_percent'] for l in result['lines']}
    gens = {(g['time_step'], g['name']): g for g in result['gens']}
    trafos = {(g['time_step'], g['name']): g for g in result['transformers']}
    grid_p = {g['time_step']: g['p_mw'] for g in result['externalgrids']}
    net, _ = sld.build_network(spec)
    assert len(grid_p) == steps and len(gens) == steps * len(net.gen)
    assert len(trafos) == steps * (len(net.trafo) + len(net.trafo3w))
    base = {table: net[table].copy() for table in ('load', 'sgen', 'gen')}
    differ = []
    for t in range(steps):
        for table in ('load', 'sgen', 'gen'):
            for idx in net[table].index:
                name = net[table].at[idx, 'name']
                if name not in profiles:
                    continue
                p0, p = base[table].at[idx, 'p_mw'], profiles[name][t]
                net[table].at[idx, 'p_mw'] = p
                if 'q_mvar' in net[table] and p0:
                    net[table].at[idx, 'q_mvar'] = base[table].at[idx, 'q_mvar'] * p / p0
        net.storage['p_mw'] = TS_BATTERY_MW[grid][t]
        pp.runpp(net, algorithm='nr', calculate_voltage_angles='auto')
        for idx in net.bus.index:
            name = net.bus.at[idx, 'name']
            if abs(vm[(t, name)] - net.res_bus.at[idx, 'vm_pu']) > DRAWN_TOL:
                differ.append(f'hour {t} bus {name}: {vm[(t, name)]} drawn, '
                              f'{net.res_bus.at[idx, "vm_pu"]} spec')
        for idx in net.line.index:
            name = net.line.at[idx, 'name']
            if abs(loading[(t, name)] - net.res_line.at[idx, 'loading_percent']) > 1e-4:
                differ.append(f'hour {t} line {name}: {loading[(t, name)]} % drawn')
        for idx in net.gen.index:
            got = gens[(t, net.gen.at[idx, 'name'])]
            if abs(got['p_mw'] - net.res_gen.at[idx, 'p_mw']) > 1e-6 or abs(got['q_mvar'] - net.res_gen.at[idx, 'q_mvar']) > 1e-4:
                differ.append(f"hour {t} generator {net.gen.at[idx, 'name']}: {got['p_mw']} MW, {got['q_mvar']} Mvar drawn")
        for table in ('trafo', 'trafo3w'):
            for idx in net[table].index:
                got = trafos[(t, net[table].at[idx, 'name'])]['loading_percent']
                if abs(got - net['res_' + table].at[idx, 'loading_percent']) > 1e-4:
                    differ.append(f"hour {t} transformer {net[table].at[idx, 'name']}: {got} % drawn")
        if abs(grid_p[t] - net.res_ext_grid.p_mw.sum()) > 1e-4:
            differ.append(f'hour {t} external grid: {grid_p[t]} MW drawn')
    assert not differ, '\n  '.join(differ[:10])
    for name, stats in result['transformer_loading_statistics'].items():
        values = [trafos[(t, name)]['loading_percent'] for t in range(steps)]
        assert stats['max_loading_percent'] == pytest.approx(max(values))
        assert stats['avg_loading_percent'] == pytest.approx(sum(values) / steps)

    battery = sorted(result['storages'], key=lambda row: row['time_step'])
    assert [row['p_mw'] for row in battery] == pytest.approx(TS_BATTERY_MW[grid], abs=1e-9)
    assert [row['soc_percent'] for row in battery] == pytest.approx(TS_BATTERY_SOC[grid], abs=1e-9)
    hour = TS_BATTERY_MW[grid].index(0.0) - 1
    assert result['notes'] == [
        f"Battery: {'charging 0.1' if grid == 'reference_transmission' else 'discharging 0.5'} MW, it runs "
        f"{'full' if grid == 'reference_transmission' else 'empty'} in hour {hour} "
        f"({abs(TS_BATTERY_MW[grid][hour]):.3g} MW that hour) and is idle after."]


@pytest.mark.parametrize('grid', GRIDS)
def test_time_series_scale_factors_stay_scale_factors(client, quiet, grid):
    """
    A scale factor profile multiplies the element's base P - and Q - whatever
    its size. Factors peaking between 20 % and 105 % of an element's base P
    were taken for MW: the dialog's Constant preset (1.0) ran the 3 MW
    Industrial park at 1 MW, the 4 MW CHP plant and the 2 MW wind farm at
    1 MW. Constant 1.0 is the load flow as drawn.
    """
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_timeseries_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    params = next(v for v in request.values() if isinstance(v, dict) and 'element_profiles' in v)
    factors = [1.0, 0.5, 0.25]
    params['time_steps'] = str(len(factors))
    for profile in params['element_profiles'].values():
        profile['mode'] = 'scale'
        profile['values'] = factors
    with quiet():
        response = client.post('/', json=request)
    result = json.loads(response.get_data(as_text=True))
    assert result['timeseries_converged'] is True
    assert {p['mode'] for p in result['profiles_used'].values()} == {'scale'}
    assert result['load_profile'] is None and result['generation_profile'] is None

    spec = load_spec(grid)
    net, _ = sld.build_network(spec)
    differ = []
    for key, table in (('loads', 'load'), ('sgens', 'sgen'), ('gens', 'gen')):
        base = {name: (p, q) for name, p, q in zip(
            net[table].name, net[table].p_mw, net[table]['q_mvar'] if 'q_mvar' in net[table] else [0] * len(net[table]))}
        for row in result[key]:
            p0, q0 = base[row['name']]
            factor = factors[row['time_step']]
            if abs(row['p_mw'] - p0 * factor) > 1e-6 or (table != 'gen' and abs(row['q_mvar'] - q0 * factor) > 1e-6):
                differ.append(f"hour {row['time_step']} {row['name']}: {row['p_mw']:.4f} MW, "
                              f"{p0 * factor:.4f} MW wanted")
    assert not differ, f'{grid}:\n  ' + '\n  '.join(differ)

    # Hour 0, every factor 1.0: the drawn grid's load flow.
    want = results_by_id(run(net), spec_ids(net))
    vm = {b['name']: b['vm_pu'] for b in result['busbars'] if b['time_step'] == 0}
    for bus in spec['buses']:
        assert vm[str(bus.get('name') or bus['id'])] == pytest.approx(want['bus'][bus['id']]['vm_pu'], abs=DRAWN_TOL)


@pytest.mark.parametrize('study, fail', (
    ('TimeSeriesSimulationPandaPower Parameters', 'pandapower_electrisim._ts_build_load_preset'),
    ('ControllerSimulationPandaPower Parameters', 'pandapower.control.run_control')))
def test_failed_study_diagnostic_names_isolated_buses(client, quiet, monkeypatch, study, fail):
    """
    When the time series or controller simulation failed on a grid with buses
    cut off, the diagnostic carried them as numpy indices, which the response
    could not serialise: "Server error: Object of type int64 is not JSON
    serializable" in place of the diagnostic dialog. They must come as the
    load flow sends them, {index, id, name}. An island alone does not fail
    either study, so the failure is forced.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_timeseries_payload.json'),
              encoding='utf-8') as handle:
        payload = json.load(handle)
    params = next(v for v in payload.values() if 'Parameters' in str(v.get('typ')))
    params['typ'] = study
    for element in payload.values():
        if isinstance(element, dict) and element.get('userFriendlyName') == 'LA1':
            element['in_service'] = False

    def failing(*args, **kwargs):
        raise RuntimeError('forced failure')

    monkeypatch.setattr(fail, failing)
    with quiet():
        response = client.post('/', json=payload)
    result = json.loads(response.get_data(as_text=True))
    assert result.get('error') is True, result
    isolated = result['diagnostic']['isolated_buses']
    assert sorted(b['name'] for b in isolated) == ['A1', 'A2', 'LV network A']
    assert all(str(b['id']).startswith('mxCell_') for b in isolated), isolated


@pytest.mark.parametrize('line, cut_off', (('LA1', ('A1', 'A2', 'LV network A')),
                                           ('LA2', ('A2', 'LV network A'))))
def test_contingency_analysis_names_isolated_buses(client, quiet, line, cut_off):
    """
    A drawn grid with buses already cut off was refused with pandapower's
    indices: "Isolated buses found: {np.int64(5), np.int64(6), np.int64(7)}".
    It must name them as the diagram does, like the short-circuit studies.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_contingency_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    for element in request.values():
        if isinstance(element, dict) and element.get('userFriendlyName') == line:
            element['in_service'] = False
    with quiet():
        response = client.post('/', json=request)
    # The frontend alerts the 'error' text.
    error = json.loads(response.get_data(as_text=True)).get('error') or ''
    assert 'Isolated buses found:' in error, error
    named = error.split('Isolated buses found:')[1].split('. Check')[0]
    assert sorted(n.strip() for n in named.split(',')) == sorted(cut_off)


@pytest.mark.parametrize('grid', GRIDS)
def test_drawn_diagram_contingency_analysis_matches_spec(client, quiet, grid):
    """
    N-1 on the drawn grid, every element: each outage must give pandapower's
    voltages for the spec with that element out, a bus it cuts off must count
    as lost supply - an islanded bus has no voltage, which no limit caught -
    and the transmission grid's three-winding main transformer is an outage
    too, as are static generators. On the radial grid nearly every outage
    cuts something off.

    Each cut-off bus carries the load and generation it loses, so the worst
    case is the one cutting off most load among those with most violations:
    by count alone, the first of four tied cases won - the Wind farm cable,
    cutting off no load. And each element's worst over all the outages, with
    the outage causing it, is pandapower's: the diagram showed one case,
    with L3 at 16.9 % where the main transformer's outage takes it to 52 %.
    """
    import math

    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_contingency_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    with quiet():
        response = client.post('/', json=request)
    result = json.loads(response.get_data(as_text=True))
    spec = load_spec(grid)
    out_of = {'line': ('line',), 'transformer': ('trafo', 'trafo3w'), 'generator': ('gen', 'sgen')}

    base, _ = sld.build_network(spec)
    pp.runpp(base, algorithm='nr', calculate_voltage_angles=True)
    load_at, gen_at = {}, {}
    for table, target in (('load', load_at), ('motor', load_at), ('gen', gen_at), ('sgen', gen_at)):
        for bus, p in zip(base[table].bus, base['res_' + table].p_mw):
            target[bus] = target.get(bus, 0.0) + p
    for bus, p in zip(base.storage.bus, base.res_storage.p_mw):
        load_at[bus] = load_at.get(bus, 0.0) + max(p, 0.0)
        gen_at[bus] = gen_at.get(bus, 0.0) + max(-p, 0.0)

    worst_loading, worst_vm = {}, {}
    outages = []
    for case in result['contingency_results']:
        assert case['converged'], case['description']
        kind, name = case['description'].replace('Outage of ', '').split(' ', 1)
        net, _ = sld.build_network(spec)
        (table, idx), = [(t, i) for t in out_of[kind] for i in net[t].index if net[t].at[i, 'name'] == name]
        outages.append((table, name))
        net[table].at[idx, 'in_service'] = False
        pp.runpp(net, algorithm='nr', calculate_voltage_angles=True)
        drawn = {b['name']: b['vm_pu'] for b in case['bus_results']}
        cut_off = set()
        for i in net.bus.index:
            bus, want = net.bus.at[i, 'name'], net.res_bus.at[i, 'vm_pu']
            if math.isnan(want):
                cut_off.add(f'Bus_{bus}')
            else:
                assert drawn[bus] == pytest.approx(want, abs=DRAWN_TOL), (name, bus)
        flagged = {v['element'] for v in case['violations'] if v['type'] == 'supply'}
        assert flagged == cut_off, (name, flagged, cut_off)
        dead = [i for i in net.bus.index if math.isnan(net.res_bus.at[i, 'vm_pu'])]
        assert case['lost_load_mw'] == pytest.approx(sum(load_at.get(i, 0.0) for i in dead), abs=1e-6), name
        assert case['lost_generation_mw'] == pytest.approx(sum(gen_at.get(i, 0.0) for i in dead), abs=1e-6), name
        for kind in ('line', 'trafo', 'trafo3w'):
            for i in net[kind].index:
                value = net['res_' + kind].at[i, 'loading_percent']
                element = net[kind].at[i, 'name']
                if not math.isnan(value) and value > worst_loading.get(element, (-1, ''))[0]:
                    worst_loading[element] = (value, name)
        for i in net.bus.index:
            value = net.res_bus.at[i, 'vm_pu']
            if not math.isnan(value):
                low, high = worst_vm.get(net.bus.at[i, 'name'], (9.0, 0.0))
                worst_vm[net.bus.at[i, 'name']] = (min(low, value), max(high, value))

    expected = ([('line', str(l.get('name') or l['id'])) for l in spec['lines']]
                + [('trafo', str(t.get('name') or t['id'])) for t in spec['transformers']]
                + [('trafo3w', str(t.get('name') or t['id'])) for t in spec.get('three_winding_transformers', [])]
                + [('gen', str(g.get('name') or g['id'])) for g in spec['generators']]
                + [('sgen', str(g.get('name') or g['id'])) for g in spec['static_generators']])
    assert sorted(outages) == sorted(expected)

    severity = lambda c: (len(c['violations']), c['lost_load_mw'], c['max_loading_percent'])
    worst = max(result['contingency_results'], key=severity)
    assert result['worst_case'] == worst['name']
    if grid == 'reference_transmission':
        assert worst['description'] == 'Outage of transformer Main transformer 110/20/10'
        # The station auxiliaries and the pump's input at 96 % efficiency.
        assert worst['lost_load_mw'] == pytest.approx(0.5 + 0.8 / 0.96)

    by_element = result['worst_by_element']
    for row in by_element['line'] + by_element['transformer']:
        value, outage = worst_loading[row['name']]
        assert row['loading_percent'] == pytest.approx(value, abs=1e-6), row['name']
        assert row['worst_outage'] == outage, row['name']
    for row in by_element['bus']:
        low, high = worst_vm[row['name']]
        assert (row['vm_pu'], row['vm_max_pu']) == pytest.approx((low, high), abs=DRAWN_TOL), row['name']
    assert any(cut for case in result['contingency_results']
               for cut in case['violations'] if cut['type'] == 'supply'), 'no outage cut a bus off'


def test_site_screening_charges_the_site_only_what_it_adds(client, quiet):
    """
    The transmission grid's Industrial park as a data-centre site at 2, 5 and
    10 MW. Losing the wind farm cable cuts off the wind farm's bus whatever
    the site - that flagged every candidate as needing an upgrade. Only what
    the site adds counts now (and its own loss of supply). The three-winding
    main transformer is an N-1 outage too: at 10 MW losing it overloads two
    ring cables, as pandapower gives.
    """
    import math

    with open(os.path.join(REFERENCE_DIR, 'reference_transmission.diagram_site_screening_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    with quiet():
        response = client.post('/', json=request)
    lines = [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]
    result = next(line for line in lines if line.get('type') == 'result')['data']
    spec = load_spec('reference_transmission')
    n_elements = sum(len(spec[k]) for k in ('lines', 'transformers', 'three_winding_transformers', 'generators'))
    assert result['summary']['n1_cases'] == n_elements

    rows = {r['requested_mw']: r for r in result['screening_results']}
    for mw in (2.0, 5.0):
        assert rows[mw]['worst_n1_violations'] == 0, rows[mw]['n1_violation_details']
    big = rows[10.0]
    assert big['n1_worst_case'] == 'Trafo_Main transformer 110/20/10'
    drawn = {v['name']: float(v['text'].split('%')[0]) for v in big['n1_violation_details']}

    net, _ = sld.build_network(spec)
    site = net.load.index[net.load.name == 'Industrial park'][0]
    net.load.at[site, 'p_mw'] = 10.0
    net.load.at[site, 'q_mvar'] = 10.0 * math.tan(math.acos(0.95))
    net.trafo3w['in_service'] = False
    pp.runpp(net, algorithm='nr', calculate_voltage_angles=True)
    over = {net.line.at[i, 'name']: net.res_line.at[i, 'loading_percent']
            for i in net.line.index if net.res_line.at[i, 'loading_percent'] > 100}
    assert set(drawn) == set(over) and over
    for name, pct in over.items():
        assert drawn[name] == pytest.approx(pct, abs=0.05)


# --- arc flash -------------------------------------------------------------------

def _arc_flash(client, quiet, mode, grid, **params):
    request = _study_request(grid, {
        'typ': 'ArcFlashPandaPower Parameters', 'electrode_config': 'VCB', 'equipment_mode': mode,
        'working_distance_mm': '455', 'conductor_gap_mm': '25', 'enclosure_height_mm': '508',
        'enclosure_width_mm': '508', 'enclosure_depth_mm': '508',
        'clearing_time_s': '0.2', 'clearing_time_min_s': '0.2', **params})
    result = _post_study(client, quiet, request)
    rows = {row['name']: row for row in result['arc_flash']}
    with open(os.path.join(REFERENCE_DIR, f'{grid}.spec.json'), encoding='utf-8') as handle:
        spec = json.load(handle)
    assert set(rows) == {_bus_label(spec, b['id']) for b in spec['buses']}, 'every bus is studied'
    return rows


def _lee(row, distance_mm, t_s=0.2):
    """IEEE 1584-2002 eq. 8, E in J/cm²; boundary at 5.0 J/cm²."""
    k = 2.142e6 * row['vn_kv'] * row['ikss_ka'] * t_s
    return k / distance_mm ** 2 / 4.184, math.sqrt(k / 5.0)


def _ieee1584(row, gap, distance, enclosure, t_s=0.2, c_max=1.05):
    """The open-circuit voltage is c max x Un up to 1 kV, as the bolted current's, and Un above."""
    from arcflash.ieee_1584.calculation import Calculation
    from arcflash.ieee_1584.cubicle import Cubicle
    from arcflash.ieee_1584.units import kA, kV, mm, ms, cal_per_sq_cm
    voc = row['vn_kv'] * (c_max if row['vn_kv'] <= 1 else 1)
    cubicle = Cubicle(V_oc=voc * kV, EC='VCB', G=gap * mm, D=distance * mm,
                      height=enclosure[0] * mm, width=enclosure[1] * mm, depth=enclosure[2] * mm)
    energies = []
    for variation in ('full', 'reduced'):
        calc = Calculation(cubicle, row['ikss_ka'] * kA, variation)
        calc.calculate_I_arc()
        calc.calculate_E_AFB(t_s * 1000 * ms)
        energies.append(float(calc.E.to(cal_per_sq_cm).magnitude))
    return max(energies)


@pytest.mark.parametrize('grid', GRIDS)
def test_arc_flash_by_voltage_class(client, quiet, grid):
    """
    Every bus was studied as an LV panel (25 mm gap at 455 mm), 10 kV
    switchgear included, and Ralph Lee's J/cm² was reported as cal/cm² with
    its boundary solved for 1.2 J/cm²: 548 cal/cm² and 9.7 m on the 20 kV
    busbar instead of 33 cal/cm² and 4.8 m. Each bus now gets the typical
    equipment of its voltage class (IEEE 1584-2018 Table 8).
    """
    rows = _arc_flash(client, quiet, 'by_voltage', grid)
    assert {r['method'] for n, r in rows.items() if r['vn_kv'] > 15} == {'RalphLee'}
    for name, row in rows.items():
        if row['vn_kv'] > 15:
            energy, boundary = _lee(row, 910)
            assert row['working_distance_mm'] == 910 and row['conductor_gap_mm'] is None, name
        else:
            gap, distance, enclosure, equipment = (
                (32, 610, (508, 508, 508), 'LV switchgear') if row['vn_kv'] <= 0.6
                else (152, 910, (1143, 762, 762), '15 kV switchgear'))
            assert row['equipment_class'] == equipment, name
            assert (row['conductor_gap_mm'], row['working_distance_mm']) == (gap, distance), name
            energy, boundary = _ieee1584(row, gap, distance, enclosure), None
            assert row['method'] == 'IEEE1584-2018', name
        assert row['incident_energy_cal_cm2'] == pytest.approx(energy, rel=1e-6), name
        if boundary is not None:
            assert row['arc_flash_boundary_mm'] == pytest.approx(boundary, rel=1e-6), name
    if grid == 'reference_transmission':
        assert rows['20 kV busbar 1']['incident_energy_cal_cm2'] == pytest.approx(32.7, abs=0.1)
        assert rows['20 kV busbar 1']['ppe_category'] == '4'
        assert rows['10 kV station supply']['equipment_class'] == '15 kV switchgear'
    else:
        assert rows['20 kV substation']['incident_energy_cal_cm2'] == pytest.approx(24.93, abs=0.01)
        assert rows['20 kV substation']['ppe_category'] == '3'
        # 30.21 kA bolted at the 6 % LV tolerance, 0.42 kV (6.48 at 0.4 kV).
        assert rows['LV network A']['incident_energy_cal_cm2'] == pytest.approx(6.65, abs=0.01)
        assert rows['110 kV supply']['ppe_category'] == 'Dangerous'


@pytest.mark.parametrize('lv_tol', (None, 6, 10))
@pytest.mark.parametrize('grid', GRIDS)
def test_arc_flash_bolted_currents_take_the_lv_tolerance(client, quiet, grid, lv_tol):
    """
    The bolted fault currents came from pandapower's default 10 % LV
    tolerance (c max 1.10) while the short-circuit study defaults to 6 %
    (1.05): the radial grid's LV network A 30.346 kA here, 30.208 kA there.
    They follow the tolerance chosen, 6 % unless 10 % is.
    """
    params = {} if lv_tol is None else {'lv_tol_percent': str(lv_tol)}
    rows = _arc_flash(client, quiet, 'by_voltage', grid, **params)
    net, _ = sld.build_network(load_spec(grid))
    run(net)
    sc.calc_sc(net, fault='3ph', case='max', lv_tol_percent=lv_tol or 6)
    spec = load_spec(grid)
    want = {_bus_label(spec, b['id']): float(net.res_bus_sc.ikss_ka.iloc[i])
            for i, b in enumerate(spec['buses'])}
    for name, row in rows.items():
        assert row['ikss_ka'] == pytest.approx(want[name], rel=1e-9), name


@pytest.mark.parametrize('kv, tol, voc', [(0.4, 6, 0.42), (0.4, 10, 0.44), (1.0, 6, 1.05), (1.001, 6, 1.001), (10.0, 10, 10.0)])
def test_arc_flash_open_circuit_voltage(quiet, kv, tol, voc):
    """
    Up to 1 kV the arc's voltage is c max x Un, as the bolted current's and
    ETAP's: with Un ETAP's incident energy was 2.5 to 2.9 % higher at 0.4 kV
    (benchmark, 23 Dec 2026). The equipment and the method go by Un.
    """
    import arcflash_electrisim
    net = pp.create_empty_network()
    pp.create_ext_grid(net, pp.create_bus(net, kv, name='B'), s_sc_max_mva=30 * kv * 1.7, rx_max=0.1)
    with quiet():
        result = json.loads(arcflash_electrisim.arcflash(net, {'lv_tol_percent': tol}))
    row, = result['arc_flash']
    assert row['voc_kv'] == pytest.approx(voc, rel=1e-12) and row['vn_kv'] == kv
    enclosure = tuple(row[f'enclosure_{d}_mm'] for d in ('height', 'width', 'depth'))
    assert row['incident_energy_cal_cm2'] == pytest.approx(
        _ieee1584(row, row['conductor_gap_mm'], row['working_distance_mm'], enclosure, c_max=1.05 if tol == 6 else 1.1), rel=1e-6)


def test_arc_flash_equipment_goes_by_the_nominal_voltage(quiet):
    """0.6 kV gear at 0.63 kV is LV switchgear still; a 0.2 kV bus stays below the standard's range."""
    import arcflash_electrisim
    net = pp.create_empty_network()
    for kv in (0.6, 0.2):
        pp.create_ext_grid(net, pp.create_bus(net, kv, name=f'{kv}'), s_sc_max_mva=20, rx_max=0.1)
    with quiet():
        rows = {r['name']: r for r in json.loads(arcflash_electrisim.arcflash(net, {}))['arc_flash']}
    assert rows['0.6']['equipment_class'] == 'LV switchgear' and rows['0.6']['voc_kv'] == pytest.approx(0.63)
    assert rows['0.2']['method'] == 'skipped'


def test_arc_flash_takes_the_short_circuit_studys_sgen_k(quiet):
    """
    Arc flash filled only a missing k with 1.1, so a k of 0 dropped the sgen
    from the bolted-fault current the short-circuit study counts it in.
    """
    import arcflash_electrisim
    params = {'electrode_config': 'VCB', 'equipment_mode': 'by_voltage'}

    def ikss(k):
        net, _ = sld.build_network(load_spec('reference_transmission'))
        if k is not None:
            net.sgen['k'] = k
        with quiet():
            result = json.loads(arcflash_electrisim.arcflash(net, dict(params)))
        assert not result.get('error'), result.get('exception')
        return {row['name']: row['ikss_ka'] for row in result['arc_flash']}

    want = ikss(1.1)
    for k in (0.0, -1.0, float('nan')):
        got = ikss(k)
        for name, value in want.items():
            assert got[name] == pytest.approx(value, rel=1e-9), (k, name)


@pytest.mark.parametrize('grid', GRIDS)
def test_arc_flash_uniform_equipment(client, quiet, grid):
    """The values entered apply to every bus when asked for; Lee in cal/cm² still."""
    rows = _arc_flash(client, quiet, 'uniform', grid)
    for name, row in rows.items():
        assert row['working_distance_mm'] == 455, name
        if row['vn_kv'] > 15:
            energy, boundary = _lee(row, 455)
            assert row['incident_energy_cal_cm2'] == pytest.approx(energy, rel=1e-6), name
            assert row['arc_flash_boundary_mm'] == pytest.approx(boundary, rel=1e-6), name
        else:
            assert row['incident_energy_cal_cm2'] == pytest.approx(
                _ieee1584(row, 25, 455, (508, 508, 508)), rel=1e-6), name
    if grid == 'reference_transmission':
        assert rows['20 kV busbar 1']['incident_energy_cal_cm2'] == pytest.approx(130.9, abs=0.1)


def test_arc_flash_cleared_by_the_relays(client, quiet):
    """
    Clearing by the drawn relays (definite time, automatic pickups): a feeder
    bus's arc lasts until its feeder breaker parts it from every voltage source,
    0.5 s plus the breaker's 0.05 s - the rooftop PV behind it, an inverter,
    does not hold it. The machine on B2 feeds the substation's and B1's arcs
    whatever the relays do, and the LV network has no relay: IEEE 1584's 2 s.
    The entered time is left alone by default.
    """
    with open(os.path.join(REFERENCE_DIR, 'reference_radial.diagram_protection_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    request['0'] = {'typ': 'ArcFlashPandaPower Parameters', 'electrode_config': 'VCB', 'equipment_mode': 'by_voltage',
                    'clearing_time_s': '0.2', 'clearing_time_mode': 'relays', 'frequency': '50'}
    result = _post_study(client, quiet, request)
    rows = {row['name']: row for row in result['arc_flash']}
    assert result['parameters']['clearing_time_mode'] == 'relays'
    for bus, breaker in (('A1', 'CB_A'), ('A2', 'CB_A'), ('Wind connection', 'Wind feeder breaker')):
        assert rows[bus]['clearing_relays'] == [breaker], bus
        assert rows[bus]['relay_time_s'] == pytest.approx(0.5), bus
        assert rows[bus]['clearing_time_used_s'] == pytest.approx(0.55), bus
        energy, _ = _lee(rows[bus], rows[bus]['working_distance_mm'], 0.55)
        assert rows[bus]['incident_energy_cal_cm2'] == pytest.approx(energy, rel=1e-6), bus
    assert 'Rooftop PV' not in str(rows['A2'].get('inverter_sources'))
    for bus in ('20 kV substation', 'B1', 'LV network A'):
        assert rows[bus]['relay_time_s'] is None and rows[bus]['clearing_time_used_s'] == 2.0, bus
    assert rows['B2']['grid_on_bus'] and rows['B2']['clearing_time_used_s'] == 2.0
    assert any(w.startswith('Bus LV network A: no relay clears its arc') for w in result['warnings'])
    request['0']['clearing_time_mode'] = 'fixed'
    rows = {row['name']: row for row in _post_study(client, quiet, request)['arc_flash']}
    assert all(row['clearing_time_used_s'] == 0.2 for row in rows.values())
    assert 'clearing_relays' not in rows['A1']


# --- economic analysis -------------------------------------------------------------

def _economic(client, quiet, grid='reference_transmission', **params):
    request = _study_request(grid, {
        'typ': 'EconomicAnalysisPandaPower Parameters', 'frequency': '50', 'currency': 'EUR',
        'use_generation_profile': True, 'time_steps': 8760, 'lifetime_years': 30,
        'calculation_mode': 'lookup_table', 'load_profile': 'constant',
        'generation_profile': 'constant', 'energy_price_per_mwh': 100,
        'energy_price_currency': 'EUR', **params})
    return _post_study(client, quiet, request)


def _losses_mw(net):
    return float(sum(net[t].pl_mw.sum() for t in ('res_line', 'res_trafo', 'res_trafo3w')
                     if 'pl_mw' in net[t]))


@pytest.mark.parametrize('grid', GRIDS)
def test_economic_losses_constant_profiles(client, quiet, grid):
    """A year at the drawn operating point: pandapower's losses, × 8760 h, × 30 years."""
    result = _economic(client, quiet, grid)
    net, _ = sld.build_network(load_spec(grid))
    loss = _losses_mw(run(net))
    assert result['total_power_losses_mw'] == pytest.approx(loss, abs=1e-6)
    assert result['total_energy_losses_annual_mwh'] == pytest.approx(loss * 8760, rel=1e-6)
    assert result['total_energy_losses_mwh'] == pytest.approx(loss * 8760 * 30, rel=1e-6)
    assert result['energy_loss_cost'] == pytest.approx(loss * 8760 * 30 * 100, rel=1e-6)
    assert not result.get('warnings')


def test_economic_losses_follow_the_profiles_hour_by_hour(client, quiet):
    """
    The lookup table stopped at load 1.2 and generation 1.0 and read 0 MW
    beyond, though the residential profile reaches 1.3 and the wind one
    1.15 - the heaviest hours of the year counted no losses (7.6 % short
    over a year here). The lifetime multiplied the period, not a year, by
    the years: a week was "30 years" of 30 weeks.

    The generation profile drives static generators and wind turbines only:
    it made the 4 MW CHP plant follow the onshore wind, averaging 1.7 MW over
    a year, and the year's losses came out 12 % low. It holds its drawn P.
    """
    import pandapower_electrisim as pe
    hours = 168  # the first week of January, beyond the old table in both
    result = _economic(client, quiet, time_steps=hours, load_profile='daily',
                       generation_profile='onshore_wind')
    load_scale = np.asarray(result['load_profile_values'])
    gen_scale = np.asarray(result['generation_profile_values'])
    assert load_scale.max() > 1.2 and gen_scale.max() > 1.0

    net, _ = sld.build_network(load_spec('reference_transmission'))
    run(net)
    base = {(t, c): net[t][c].copy() for t, c in (('load', 'p_mw'), ('load', 'q_mvar'),
                                              ('sgen', 'p_mw'), ('sgen', 'q_mvar'))}
    energy = 0.0
    for h in range(hours):
        for t, c in base:
            net[t][c] = base[(t, c)] * (load_scale[h] if t == 'load' else gen_scale[h])
        pp.runpp(net, init='results', **pe._electrisim_enforce_q_lims_kw(net))
        energy += _losses_mw(net)
    assert result['total_energy_losses_period_mwh'] == pytest.approx(energy, rel=0.01)
    # Rebuilt from the period total, which is rounded to 0.1 kWh: x 8760 / 168
    # puts that rounding at up to 5 kWh a year.
    annual = result['total_energy_losses_period_mwh'] * 8760 / hours
    assert result['total_energy_losses_annual_mwh'] == pytest.approx(annual, rel=1e-5)
    assert result['total_energy_losses_mwh'] == pytest.approx(annual * 30, rel=1e-5)
    assert any('scaled to a full year' in w for w in result['warnings']), result.get('warnings')


# --- BESS preliminary design -------------------------------------------------------
#
# reference_transmission.diagram_bess_preliminary_payload.json is the request the
# wizard sent after generating its default plant (50 MW, 4 PCS, 33 kV collection,
# POC at 110 kV) on the drawn transmission grid; reference_radial's is a 5 MW
# plant of 2 PCS connected straight at 20 kV (no HV/MV transformer, so no tap
# changer) beside the drawn radial grid. Each plant has its own External Grid,
# so the page holds two networks.

@pytest.mark.parametrize('grid', GRIDS)
def test_bess_preliminary_studies_the_plant_only(client, quiet, grid):
    """
    The study took every network on the page: the transmission grid's 0.094 MW
    of losses counted as the plant's, its lines and buses filled the rating
    table and voltage profile, and its limits judged every case.
    """
    with open(os.path.join(REFERENCE_DIR, f'{grid}.diagram_bess_preliminary_payload.json'),
              encoding='utf-8') as handle:
        request = json.load(handle)
    result = _post_study(client, quiet, request)['bess_preliminary_results']
    spec = load_spec(grid)
    units = len(request['bess_preliminary_params']['storageNames'])
    hv_trafo = any(isinstance(v, dict) and v.get('userFriendlyName') == 'POC_Transformer'
                   for v in request.values())

    assert result['params']['buses_not_connected'] == len(spec['buses'])
    assert result['summary']['passed_cases'] == result['summary']['total_cases'] == 18
    assert result['summary']['target_met_cases'] == result['summary']['target_cases'] == 12

    grid_names = ({_bus_label(spec, b['id']) for b in spec['buses']}
                  | {e.get('name') or e['id'] for t in ('lines', 'transformers', 'three_winding_transformers')
                     for e in spec.get(t, [])})
    assert not grid_names & {row['name'] for row in result['rating_table']}
    assert not grid_names & {bus['name'] for bus in result['voltage_profile']}
    # A string and an LV bus per unit, the MV collection bus, and the HV POC
    # when there is a POC transformer.
    assert len(result['voltage_profile']) == 2 * units + 1 + hv_trafo

    # Power balance at the POC: PCS output less losses and auxiliaries.
    aux = next(float(v['p_mw']) for v in request.values()
               if isinstance(v, dict) and v.get('userFriendlyName') == 'Aux_Load')
    for case in result['named_cases']:
        if 'pcs_p_each_mw' not in case:
            continue
        delivered = -units * case['pcs_p_each_mw'] - case['p_loss_mw'] - aux
        assert delivered == pytest.approx(case['p_poc_mw'], abs=1e-4), case['name']

    # One warning per voltage and side, not one per P point (84 here).
    warnings = result['pq_envelope']['warnings']
    assert 0 < len(warnings) <= 6, warnings
    assert all(' at ' in w for w in warnings), warnings


# --- BESS sizing -------------------------------------------------------------------

@pytest.mark.parametrize('grid, target, overloaded', [
    # 10 MW / 5 Mvar exported at the radial grid's 110 kV supply.
    ('reference_radial', (10.0, 5.0), 'Wind farm cable'),
    # The transmission grid's own import (5.23 MW / 2.32 Mvar with the
    # battery as drawn) less 0.3 MW / 0.1 Mvar.
    ('reference_transmission', (-4.93, -2.22), None),
])
def test_bess_sizing_finds_the_size_and_the_limits(client, quiet, grid, target, overloaded):
    """
    A battery drawn without an MVA rating took its 2 MWh as one, and the
    sizing controller capped P and Q at that rating - the rating it is meant
    to find - reporting 2 MW / 2 Mvar (2.8 MVA) as "required" on the radial
    grid while the target needs 21.1 MVA, at which the wind farm cable
    feeding the battery is overloaded, unsaid.

    The solve then started from minus the whole POC target: on the
    transmission grid 4.9 MW of charge on a 0.4 kV battery behind a
    0.63 MVA transformer, whose load flow failed before any point had
    solved, and the study crashed. It needs 0.32 MVA.
    """
    spec = load_spec(grid)
    request = _study_request(grid, {}, key='bess_sizing_params')
    cell = {v.get('userFriendlyName'): v['id'] for v in request.values()
            if isinstance(v, dict) and 'id' in v}
    request['bess_sizing_params'] = {
        'typ': 'BessSizingPandaPower', 'calculationMode': 'single',
        'storageId': cell[spec['storage'][0]['name']],
        'pocBusbarId': cell[_bus_label(spec, spec['external_grids'][0]['bus'])],
        'targetP': target[0], 'targetQ': target[1], 'tolerance': 0.001, 'maxIterations': 50,
        'frequency': 50, 'algorithm': 'nr'}
    result = _post_study(client, quiet, request)
    assert result['converged'] is True

    # The same target solved directly on the spec's network.
    net, _ = sld.build_network(spec)
    st = net.storage.index[0]

    def exchange(x):
        net.storage.loc[st, ['p_mw', 'q_mvar']] = x
        pp.runpp(net, calculate_voltage_angles=True)
        return -np.array([net.res_ext_grid.p_mw.iloc[0], net.res_ext_grid.q_mvar.iloc[0]])

    target = np.array(target)
    x = np.array([float(net.storage.at[st, 'p_mw']), 0.0])
    for _ in range(20):
        y = exchange(x)
        if np.abs(y - target).max() < 1e-7:
            break
        jac = np.column_stack([(exchange(x + 1e-4 * e) - y) / 1e-4 for e in np.eye(2)])
        x = x - np.linalg.solve(jac, y - target)
    assert result['bess_p_mw'] == pytest.approx(x[0], abs=2e-3)
    assert result['bess_q_mvar'] == pytest.approx(x[1], abs=2e-3)
    assert result['bess_s_mva'] == pytest.approx(math.hypot(*x), abs=2e-3)

    assert result['storage_rating_mva'] is None and result['within_rating'] is None
    if overloaded is None:
        assert result['violations'] == []
    else:
        loading = net.res_line.loading_percent[net.line.name == overloaded].iloc[0]
        assert loading > 100
        assert {'kind': 'Line', 'name': overloaded, 'value': round(float(loading), 1), 'unit': '%',
                'limit': 100.0} in result['violations'], result['violations']
