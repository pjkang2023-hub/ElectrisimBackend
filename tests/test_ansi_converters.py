# -*- coding: utf-8 -*-
"""
ANSI with full converters (PV, wind, battery): each a current source at its
limit, max_ik_ka or else k x its rated current (k 1.1, the IEC study's default),
added as IEC 60909 adds current sources - |sum_j Z_fj I_j| / |Z_ff| - and with
no DC offset, so no asymmetry multiplier on its share. Without a limit set they
used to give nothing.
"""
import json
import math

import numpy as np
import pandapower as pp
import pytest

import ansi_shortcircuit_electrisim as ansi

S_SC = 1000.0          # MVA, the grid
SN = 10.0              # MVA, the inverter


def _net(max_ik_ka=None, **sgen):
    """110 kV grid - 20 km line - a bus with a 10 MVA PV inverter."""
    net = pp.create_empty_network(f_hz=60)
    a = pp.create_bus(net, 110.0, name='grid')
    b = pp.create_bus(net, 110.0, name='pv')
    pp.create_ext_grid(net, a, s_sc_max_mva=S_SC, s_sc_min_mva=S_SC, rx_max=0.1, rx_min=0.1)
    pp.create_line_from_parameters(net, a, b, length_km=20, r_ohm_per_km=0.06, x_ohm_per_km=0.4,
                                   c_nf_per_km=0, max_i_ka=1)
    pp.create_sgen(net, b, p_mw=8, sn_mva=SN, name='PV 1', generator_type='current_source', **sgen)
    if max_ik_ka is not None:
        net.sgen['max_ik_ka'] = max_ik_ka        # create_sgen drops it; the diagram sets the column
    return net


def _run(net, fault='3ph'):
    r = json.loads(ansi.shortcircuit_ansi(net, {'fault_type': fault, 'frequency_hz': 60, 'prefault_v_pu': 1.0,
                                                'contact_parting_cycles': 3}))
    return {x['name']: x for x in r['busbars']}, r


def _hand():
    """The grid's impedance and the line's, ohm, and the inverter's current, kA."""
    z_grid = 110.0 ** 2 / S_SC
    x_g = z_grid / math.sqrt(1 + 0.1 ** 2)
    zg = complex(0.1 * x_g, x_g)
    zl = complex(20 * 0.06, 20 * 0.4)
    i_cs = 1.1 * SN / (math.sqrt(3) * 110.0)
    return zg, zl, i_cs


def test_a_converter_with_no_limit_gives_k_times_its_rated_current():
    zg, zl, i_cs = _hand()
    no_pv, _ = _run(_net(in_service=False))
    bus, result = _run(_net())
    e = 110.0 / math.sqrt(3)
    # At its own bus: Z_fj = Z_ff, all of it.
    assert bus['pv']['i_first_converter_ka'] == pytest.approx(i_cs, rel=1e-6)
    assert bus['pv']['i_first_sym_ka'] == pytest.approx(e / abs(zg + zl) + i_cs, rel=1e-6)
    # At the grid bus, through the line: Z_fj / Z_ff = 1 (only the grid's impedance to ground).
    assert bus['grid']['i_first_converter_ka'] == pytest.approx(i_cs, rel=1e-6)
    assert bus['pv']['i_first_sym_ka'] - no_pv['pv']['i_first_sym_ka'] == pytest.approx(i_cs, rel=1e-6)
    # It says it used the default.
    assert result['warnings'] and 'PV 1' in result['warnings'][0] and 'max_ik_ka' in result['warnings'][0]


def test_its_share_takes_no_dc_multiplier():
    _, _, i_cs = _hand()
    no_pv, _ = _run(_net(in_service=False))
    bus, _ = _run(_net())
    # Crest: the converter's share at sqrt(2), the rest with the X/R multiplier as before.
    assert bus['pv']['i_first_peak_ka'] - no_pv['pv']['i_first_peak_ka'] == pytest.approx(math.sqrt(2) * i_cs, rel=1e-4)
    assert bus['pv']['i_interrupting_ka'] - no_pv['pv']['i_interrupting_ka'] == pytest.approx(i_cs, rel=1e-4)
    # The 30-cycle (smallest) current leaves it out, as before.
    assert bus['pv']['i_steady_ka'] == pytest.approx(no_pv['pv']['i_steady_ka'], rel=1e-9)


def test_a_limit_set_on_the_element_is_used_and_no_warning():
    bus, result = _run(_net(max_ik_ka=0.08))
    assert bus['pv']['i_first_converter_ka'] == pytest.approx(0.08, rel=1e-6)
    assert not result['warnings']


def test_line_to_line_and_induction_machines():
    _, _, i_cs = _hand()
    bus, _ = _run(_net(), fault='2ph')
    assert bus['pv']['i_first_converter_ka'] == pytest.approx(math.sqrt(3) / 2 * i_cs, rel=1e-6)
    # An induction generator stays a machine (its locked-rotor impedance), not a current source.
    net = _net(in_service=False)
    pp.create_sgen(net, 1, p_mw=5, sn_mva=6, name='WTG', generator_type='async', lrc_pu=5, rx=0.1)
    bus, result = _run(net)
    assert bus['pv']['i_first_converter_ka'] == 0 and not result['warnings']


def test_branch_currents_carry_the_converter_share():
    _, _, i_cs = _hand()

    def line_ka(net):
        sol = ansi._solve_network(net, ansi.NETWORK_FIRST, '3ph', 1.0, 0.0, 0.0, {}, fault_pp_buses=[0])
        return sol['line'][0]

    # A fault at the grid bus: the line carries nothing but the inverter's current.
    assert line_ka(_net(in_service=False))[0] == pytest.approx(0.0, abs=1e-9)
    assert line_ka(_net())[0] == pytest.approx(i_cs, rel=1e-6)
