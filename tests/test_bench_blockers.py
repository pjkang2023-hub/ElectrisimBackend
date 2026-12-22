"""
Fixes found while preparing the PSCAD / ETAP benchmark (21 Dec 2026):

1. OpenDSS slack kV: a slack on the LV side of a step-down transformer (CIGRE HV: 22 kV under 220/22 kV)
   kept being raised to the highest transformer HV rating anywhere (380 kV).
2. OpenDSS's voltage-controlled generator (Model=3) does not converge on meshed transmission grids
   (IEEE 9-bus): the last fallback holds every set point with an outer loop on the generators' kvar and
   the source's EMF, and must reproduce the PV/slack solution.
3. PV curve: the lower branch put a second generator on a bus whose voltage a generator already set
   (pandapower: "Voltage controlling elements ... different setpoints", HTTP 500 on case145).
"""
import math

import numpy as np
import pandapower as pp
import pytest

import opendss_electrisim as od
import voltage_stability_electrisim as vs


# --- 1. slack kV ---------------------------------------------------------------------------------

def _trafo(hv_bus, lv_bus, hv_kv, lv_kv):
    return {'typ': 'Transformer', 'busFrom': hv_bus, 'busTo': lv_bus, 'vn_hv_kv': str(hv_kv), 'vn_lv_kv': str(lv_kv)}


def test_slack_on_lv_side_keeps_its_kv():
    data = {'1': _trafo('b380', 'b220', 380, 220), '2': _trafo('b220', 'b22', 220, 22)}
    assert od._resolve_external_grid_basekv(data, 22, slack_bus='b22') == 22.0


def test_slack_on_transformer_hv_terminal_takes_hv_rating():
    # The case the rule was written for: the slack bus imported at the LV level of the transformer it feeds.
    data = {'1': _trafo('slack', 'b10', 110, 10)}
    assert od._resolve_external_grid_basekv(data, 10, slack_bus='slack') == 110.0


def test_slack_kv_without_bus_keeps_old_rule():
    data = {'1': _trafo('b380', 'b220', 380, 220)}
    assert od._resolve_external_grid_basekv(data, 22) == 380.0


# --- 2. PV generators by an outer loop -----------------------------------------------------------

# IEEE 9-bus (WSCC) at 345 kV, 50 Hz, as Electrisim builds it for OpenDSS: OpenDSS's own Model=3 does
# not converge on it with any algorithm.
CASE9 = """clear
set DefaultBaseFrequency=50
New Circuit.c9 bus1=b1 basekv=345 pu=1.0 phases=3 angle=0 Mvasc3=25000 Mvasc1=15000
set Mode=Snapshot
set Algorithm=Normal
set MaxIterations=200
set Tolerance=0.0001
Edit Vsource.source Bus1=b1 basekv=345 pu=1.0 Phases=3 angle=0 Mvasc3=25000 Mvasc1=15000 x1r1=10 R1=0.473737 X1=4.737372 R0=0.789562 X0=7.895620
New Line.l14 phases=3 Bus1=b1 Bus2=b4 R1=0 X1=68.5584 Length=1 units=km R0=0.1 X0=0.1 C1=0 C0=0.1
New Line.l45 phases=3 Bus1=b4 Bus2=b5 R1=20.23425 X1=109.503 Length=1 units=km R0=0.1 X0=0.1 C1=352.1176 C0=0.1
New Line.l56 phases=3 Bus1=b5 Bus2=b6 R1=46.41975 X1=202.3425 Length=1 units=km R0=0.1 X0=0.1 C1=797.8362 C0=0.1
New Line.l36 phases=3 Bus1=b3 Bus2=b6 R1=0 X1=69.74865 Length=1 units=km R0=0.1 X0=0.1 C1=0 C0=0.1
New Line.l67 phases=3 Bus1=b6 Bus2=b7 R1=14.163975 X1=119.9772 Length=1 units=km R0=0.1 X0=0.1 C1=465.7759 C0=0.1
New Line.l78 phases=3 Bus1=b7 Bus2=b8 R1=10.117125 X1=85.698 Length=1 units=km R0=0.1 X0=0.1 C1=332.0603 C0=0.1
New Line.l82 phases=3 Bus1=b8 Bus2=b2 R1=0 X1=74.390625 Length=1 units=km R0=0.1 X0=0.1 C1=0 C0=0.1
New Line.l89 phases=3 Bus1=b8 Bus2=b9 R1=38.088 X1=191.63025 Length=1 units=km R0=0.1 X0=0.1 C1=681.9493 C0=0.1
New Line.l94 phases=3 Bus1=b9 Bus2=b4 R1=11.9025 X1=101.17125 Length=1 units=km R0=0.1 X0=0.1 C1=392.2323 C0=0.1
New Generator.g2 Bus1=b2 kV=345 kW=163000 kvar=101018.3 Model=3 Vpu=1.0 PF=0.85 conn=delta Vminpu=0.5 Vmaxpu=2.0 Maxkvar=202036.7 Minkvar=-202036.7 kva=192000
New Generator.g3 Bus1=b3 kV=345 kW=85000 kvar=52678.3 Model=3 Vpu=1.0 PF=0.85 conn=delta Vminpu=0.5 Vmaxpu=2.0 Maxkvar=105356.5 Minkvar=-105356.5 kva=100000
New Load.ld5 Bus1=b5 kV=345 kW=90000 kvar=30000 conn=wye
New Load.ld7 Bus1=b7 kV=345 kW=100000 kvar=35000 conn=wye
New Load.ld9 Bus1=b9 kV=345 kW=125000 kvar=50000 conn=wye
set voltagebases=[345]
calcv"""

# pandapower's answer for the same data (slack at b1 held at 1.0 pu, G2 and G3 at 1.0 pu): bus -> vm_pu.
CASE9_PANDAPOWER = {'b1': 1.0, 'b2': 1.0, 'b3': 1.0, 'b4': 0.982, 'b5': 0.9677, 'b6': 0.9987,
                    'b7': 0.9795, 'b8': 0.9915, 'b9': 0.9501}


def _build_case9():
    import opendssdirect as dss
    for cmd in CASE9.splitlines():
        dss.Text.Command(cmd)
    return dss


def test_model3_alone_fails_on_case9():
    dss = _build_case9()
    dss.Text.Command('solve')
    assert not dss.Solution.Converged()


def test_pv_loop_holds_case9_like_pandapower():
    dss = _build_case9()
    ok = od._opendss_pv_q_loop(dss, dss.Text.Command, {'g2': 'g2', 'g3': 'g3'})
    assert ok
    assert dss.Solution.Converged()
    for bus, vm in CASE9_PANDAPOWER.items():
        assert od._opendss_bus_v1_pu(dss, bus) == pytest.approx(vm, abs=1e-3), bus
    assert float(dss.Solution.LoadMult()) == pytest.approx(1.0)


def test_pv_loop_is_the_last_fallback_plan():
    plans = od._opendss_snapshot_solve_plans('Normal', 100)
    assert plans[-1].get('pv_q_loop') is True
    assert not any(p.get('pv_q_loop') for p in plans[:-1])


# --- 3. PV curve lower branch --------------------------------------------------------------------

def _radial_with_gen_at_end():
    """Grid - a - b (generator with a tight Q limit, and the load): at the nose b is the weakest bus
    and its generator at its Q limit, so the lower branch must be traced at a."""
    net = pp.create_empty_network(f_hz=50)
    g, a, b = (pp.create_bus(net, 33, name=n) for n in ('g', 'a', 'b'))
    pp.create_ext_grid(net, g, vm_pu=1.0)
    for f, t in ((g, a), (a, b)):
        pp.create_line_from_parameters(net, f, t, 1, r_ohm_per_km=0.01, x_ohm_per_km=5, c_nf_per_km=0, max_i_ka=5)
    pp.create_load(net, b, p_mw=20, q_mvar=5)
    pp.create_gen(net, b, p_mw=0, vm_pu=1.0, min_q_mvar=-2, max_q_mvar=2)
    return net


def test_voltage_controlled_buses_follow_closed_bus_ties():
    net = _radial_with_gen_at_end()
    c = pp.create_bus(net, 33, name='c')
    pp.create_switch(net, 2, c, et='b', closed=True)
    held = vs._voltage_controlled_buses(net)
    assert {0, 2, c} <= held and 1 not in held


def test_pv_curve_lower_branch_avoids_a_held_bus():
    net = _radial_with_gen_at_end()
    out = vs.pv_curve(net, {'step': '0.1', 'q_limits': 'true', 'lower_branch': 'true'})
    assert out['error'] is False, out
    assert out['nose'] is not None
    assert out['lower_branch']['held_bus'] == 'a'


# --- 4. harmonic fundamental from Electrisim's load flow (case24, 39, 145, 300, GB, Italian) --------

import json
import os

import opendssdirect as dss_direct

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference')


def _dss(commands):
    for cmd in commands:
        dss_direct.Text.Command(cmd)
    return dss_direct


def test_opendss_frame_lv_of_a_delta_wye_lags_30_degrees():
    base = ['clear', 'set DefaultBaseFrequency=50', 'New Circuit.f bus1=h basekv=230 pu=1 Mvasc3=10000',
            'New Line.l Bus1=h Bus2=h2 R1=1 X1=5 Length=1 units=km']
    dss = _dss(base + ['New Transformer.t Phases=3 Windings=2 Buses=(h2 l) Conns=(delta wye) kVs=(230 138) '
                       'kVAs=(100000 100000) XHL=10'])
    assert od._opendss_angle_frame(dss) == {'h': 0.0, 'h2': 0.0, 'l': -30.0}
    dss = _dss(base + ['New Transformer.t Phases=3 Windings=2 Buses=(h2 l) Conns=(wye delta) kVs=(230 138) '
                       'kVAs=(100000 100000) XHL=10 LeadLag=Lead'])
    assert od._opendss_angle_frame(dss)['l'] == 30.0


def test_pandapower_frame_follows_shift_degree():
    net = pp.create_empty_network()
    h, m, lv = (pp.create_bus(net, kv, name=n) for kv, n in ((110, 'h'), (110, 'm'), (20, 'l')))
    pp.create_ext_grid(net, h)
    pp.create_line_from_parameters(net, h, m, 1, 0.1, 0.4, 0, 1)
    pp.create_transformer_from_parameters(net, m, lv, 40, 110, 20, 0.3, 12, 0, 0, shift_degree=150)
    frame = od._pandapower_angle_frame(net, {str(net.bus.at[b, 'name']).lower(): b for b in net.bus.index})
    assert frame == {'h': 0.0, 'm': 0.0, 'l': -150.0}


def test_capacitor_losses_and_rating_reach_opendss():
    # IEEE 145-bus: MATPOWER's shunt conductance comes over as a capacitor's loss_factor.
    import opendss_electrisim as mod
    data = {'1': {'typ': 'Bus', 'name': 'b', 'id': 'b', 'vn_kv': '230'},
            '2': {'typ': 'Capacitor', 'name': 'c', 'id': 'c', 'bus': 'b', 'q_mvar': '10', 'loss_factor': '0.5',
                  'vn_kv': '100'}}
    _dss(['clear', 'set DefaultBaseFrequency=50', 'New Circuit.c bus1=b basekv=230 pu=1 Mvasc3=100000'])
    commands = []
    voltages, names = mod.create_busbars(data, dss_direct, True, commands)
    mod.create_other_elements(data, dss_direct, voltages, names, True, commands, lambda c: dss_direct.Text.Command(c))
    dss_direct.Text.Command('set voltagebases=[230]')
    dss_direct.Text.Command('calcv')
    dss_direct.Text.Command('solve')
    dss_direct.Circuit.SetActiveElement('Capacitor.c')
    q = -dss_direct.CktElement.TotalPowers()[1]
    dss_direct.Circuit.SetActiveElement('Reactor.c_loss')
    p = dss_direct.CktElement.TotalPowers()[0]
    scale = (230 / 100) ** 2          # rated at 100 kV, on a 230 kV bus
    assert q == pytest.approx(10000 * scale, rel=1e-3)
    assert p == pytest.approx(5000 * scale, rel=1e-3)


def test_case24_harmonics_run_at_electrisims_load_flow(client, quiet):
    """IEEE 24-bus (RTS): OpenDSS's own load flow finds no solution; the harmonic study now runs from
    Electrisim's, and its fundamental is that load flow."""
    with open(os.path.join(REFERENCE, 'case24_ieee_rts.harmonic_request.json'), encoding='utf-8') as f:
        request = json.load(f)
    with quiet():
        response = client.post('/', json=request)
    result = json.loads(response.get_data(as_text=True))
    assert not result.get('error'), result.get('error')
    assert any("Electrisim's load flow" in w for w in result['warnings'])
    assert not any(w.startswith('The load flow did not converge') for w in result['warnings'])
    for bus in result['busbars']:
        fundamental_pu = bus['fundamental_voltage_kv'] / (bus['vm_kv'] / bus['vm_pu'])
        assert fundamental_pu == pytest.approx(bus['vm_pu'], abs=1e-3), bus['name']
        assert bus['vthd_percent'] > 0


def test_a_load_supplying_reactive_power_keeps_its_sign():
    # IEEE 39-bus: buses 12 and 20 hold loads with q_mvar < 0; abs() made them draw it.
    import opendss_electrisim as mod
    data = {'1': {'typ': 'Bus', 'name': 'b', 'id': 'b', 'vn_kv': '230'},
            '2': {'typ': 'Load', 'name': 'ld', 'id': 'ld', 'bus': 'b', 'p_mw': '10', 'q_mvar': '-5'}}
    _dss(['clear', 'set DefaultBaseFrequency=50', 'New Circuit.c bus1=b basekv=230 pu=1 Mvasc3=100000'])
    commands = []
    voltages, names = mod.create_busbars(data, dss_direct, True, commands)
    mod.create_other_elements(data, dss_direct, voltages, names, True, commands, lambda c: dss_direct.Text.Command(c))
    dss_direct.Text.Command('set voltagebases=[230]')
    dss_direct.Text.Command('calcv')
    dss_direct.Text.Command('solve')
    dss_direct.Circuit.SetActiveElement('Load.ld')
    p, q = dss_direct.CktElement.TotalPowers()[:2]
    assert p == pytest.approx(10000, rel=1e-3)
    assert q == pytest.approx(-5000, rel=1e-3)


def _dss_from_request(data, kv_bases):
    import opendss_electrisim as mod
    commands = []
    voltages, names = mod.create_busbars(data, dss_direct, True, commands)
    mod.create_other_elements(data, dss_direct, voltages, names, True, commands, lambda c: dss_direct.Text.Command(c))
    dss_direct.Text.Command(f'set voltagebases=[{" ".join(str(k) for k in kv_bases)}]')
    dss_direct.Text.Command('calcv')
    dss_direct.Text.Command('solve')


def test_negative_i0_is_the_same_magnetising_current_as_in_pandapower():
    # IEEE 300-bus: MATPOWER's transformer charging comes over as a negative i0_percent, and
    # pandapower takes |i0| as an inductive magnetising branch. OpenDSS must draw the same Q.
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 345), pp.create_bus(net, 138)
    pp.create_ext_grid(net, a)
    pp.create_transformer_from_parameters(net, a, b, sn_mva=9900, vn_hv_kv=345, vn_lv_kv=138, vkr_percent=0,
                                          vk_percent=68.3, pfe_kw=0, i0_percent=-1.378)
    pp.runpp(net)
    q_pp = net.res_ext_grid.q_mvar[0]
    assert q_pp > 100                      # inductive: the grid supplies it

    data = {'1': {'typ': 'Bus', 'name': 'a', 'id': 'a', 'vn_kv': '345'},
            '2': {'typ': 'Bus', 'name': 'b', 'id': 'b', 'vn_kv': '138'},
            '3': {'typ': 'Transformer', 'name': 't', 'id': 't', 'busFrom': 'a', 'busTo': 'b',
                  'sn_mva': '9900', 'vn_hv_kv': '345', 'vn_lv_kv': '138', 'vk_percent': '68.3',
                  'vkr_percent': '0', 'pfe_kw': '0', 'i0_percent': '-1.378', 'vector_group': 'YNyn',
                  'tap_pos': '0', 'tap_step_percent': '0', 'shift_degree': '0'}}
    _dss(['clear', 'set DefaultBaseFrequency=50', 'New Circuit.c bus1=a basekv=345 pu=1 Mvasc3=1e9'])
    _dss_from_request(data, [345, 138])
    dss_direct.Circuit.SetActiveElement('Vsource.source')
    q_dss = -dss_direct.CktElement.TotalPowers()[1] / 1000
    assert q_dss == pytest.approx(q_pp, rel=0.02)


def test_a_resistive_only_shunt_still_draws_its_power():
    # IEEE 300-bus: 0.6 kV buses carry shunts with p_mw > 0 and q_mvar = 0; they were skipped.
    data = {'1': {'typ': 'Bus', 'name': 'b', 'id': 'b', 'vn_kv': '0.6'},
            '2': {'typ': 'Shunt Reactor', 'name': 's', 'id': 's', 'bus': 'b', 'q_mvar': '0', 'p_mw': '0.08',
                  'vn_kv': '0.6', 'step': '1', 'max_step': '1'}}
    _dss(['clear', 'set DefaultBaseFrequency=50', 'New Circuit.c bus1=b basekv=0.6 pu=1 Mvasc3=1000'])
    _dss_from_request(data, [0.6])
    dss_direct.Circuit.SetActiveElement('Reactor.ShuntReactor_s')
    p, q = dss_direct.CktElement.TotalPowers()[:2]
    assert p == pytest.approx(80, rel=1e-3)
    assert abs(q) < 1e-3
