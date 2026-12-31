"""
C003 off-grid microgrid on the owner's data of 20 October 2026: IT 25 MW at PF 0.95 with PUE 1.2 - 30.0 MW and
9.86 Mvar, 31.58 MVA - nineteen SOFC groups (18 + 1) at 40 000 h, PCST5500 grid-forming storage, 33 kV, 50 Hz.

Two designs from the owner's mgtwin Sites (specs/make_c003_spec.py --p-group 1.936):
  ring10 - recommended design v1.4, Site v10 (design report v2.0): closed ring, five PCS (three on half A, two on
           half B, on the ring itself), two zig-zags with 38 ohm NERs, load breakers, black-start steps BS1-BS5;
  revc2  - Rev C.2, Site revC2: six-board dual-radial, six PCS (2 + 2 + 1 + 1), four zig-zags with 76 ohm NERs.
Each SOFC group gives 1.936 MW at its inverter at 40 000 h - 0.44 x 5 x (1 - 0.003 x 40); the owner's 1.907 MW is
after its 98.5 % transformer - and is dispatched at the load plus 1 % over nineteen groups (1.5947 MW each).

Site v10 draws IT cord A behind TR_IT_A, one 3.5 MVA unit of the cord's bank, with x 0.08 on its own rating (every
other transformer's r/x are on the 50 MVA base): drawn as a bank of five (4 + 1, 17.5 MVA, ASSUMED) at 8 %.
"""
import math

import pytest

from test_reference_c003 import _payload, _post, _spec

GROUPS = 19
P_GROUP = 30.0 * 1.01 / GROUPS          # 1.5947 MW
LOAD_MW, LOAD_MVAR = 30.0, 9.86


@pytest.mark.parametrize('design, n_pcs', [('ring10', 5), ('revc2', 6)])
def test_spec_solves_off_grid(quiet, design, n_pcs):
    """
    Built from its spec: no external grid, the PCS form the island at 50 Hz; the nineteen groups carry the load at
    1.5947 MW each and the PCS share the rest equally - absorbing the 1 % dispatched for losses less the network's.
    """
    import electrisim_sld as sld
    with quiet():
        net, _ = sld.build_network(_spec(design))
        res = sld.solve(net)
    assert res['converged'], res.get('hint')
    gfm = [p for p in res['pcs'] if not str(p['id']).startswith('SOFC')]
    gfl = [p for p in res['pcs'] if str(p['id']).startswith('SOFC')]
    assert len(gfm) == n_pcs and len(gfl) == GROUPS
    assert sum(p['p_mw'] for p in gfl) == pytest.approx(GROUPS * P_GROUP, abs=2e-3)
    p = [g['p_mw'] for g in gfm]
    assert max(p) - min(p) < 1e-3 and all(x < 0 for x in p)
    assert 0 < GROUPS * P_GROUP - LOAD_MW + sum(p) < 0.2          # the ring 0.15 MW: its IT bank's losses
    assert all(abs(g['frequency_hz'] - 50.0) < 0.05 for g in gfm)


@pytest.mark.parametrize('design, n_pcs, v_min, q_pcs', [('ring10', 5, 0.9227, 2.46), ('revc2', 6, 0.9620, 1.869)])
def test_drawn_load_flow(client, design, n_pcs, v_min, q_pcs):
    """
    The drawn network as the app sends it: 30.0 MW and 9.86 Mvar served without a warning, each SOFC inverter at
    1.5947 MW (72.5 % of its 2.2 MVA), the PCS sharing the reactive power equally. The ring's lowest bus is IT cord
    A's 400 V behind its bank (0.923 pu: 8 % at 0.95 power factor - the bank needs its taps); Rev C.2's 0.962 pu.
    """
    out = _post(client, _payload(design))
    assert not out.get('warnings'), out.get('warnings')
    assert sum(ld['p_mw'] for ld in out['loads']) == pytest.approx(LOAD_MW, abs=1e-6)
    assert sum(ld['q_mvar'] for ld in out['loads']) == pytest.approx(LOAD_MVAR, abs=0.01)
    inv = [p for p in out['pcs'] if p['source_kind'] == 'SOFC']
    gfm = [p for p in out['pcs'] if p['source_kind'] == 'Battery']
    assert len(inv) == GROUPS and len(gfm) == n_pcs
    assert all(p['p_mw'] == pytest.approx(P_GROUP, abs=1e-4) and p['loading_percent'] == pytest.approx(72.49, abs=0.05)
               for p in inv)
    assert all(g['q_mvar'] == pytest.approx(q_pcs, abs=0.01) for g in gfm)
    assert min(b['vm_pu'] for b in out['busbars'] if b['vm_pu']) == pytest.approx(v_min, abs=5e-4)


@pytest.mark.parametrize('design, n_gt, r_n, i_hand', [('ring10', 2, 38, 501.4), ('revc2', 4, 76, 250.7)])
def test_grounding_unchanged(client, design, n_gt, r_n, i_hand):
    """The grounding is as before: 501.4 A per 38 ohm NER on the ring, 250.7 A per 76 ohm on Rev C.2 (a little less
    through the zig-zags' own impedance)."""
    assert 33e3 / math.sqrt(3) / r_n == pytest.approx(i_hand, abs=0.1)
    gts = _post(client, _payload(design))['groundingtransformers']
    assert len(gts) == n_gt and all(g['r_n_ohm'] == r_n for g in gts)
    assert all(0.99 * i_hand < g['i_ground_alone_a'] < i_hand for g in gts)


# --- Phase 2: margins, states and the owner's new operating points -----------------------------------------------
from test_reference_c003 import OPF, _margin, _state      # noqa: E402

IDLE = {'IT_cordA': 11.05 / 30, 'IT_cordB': 11.05 / 30, 'OTHER_A': 11.05 / 30, 'OTHER_B': 11.05 / 30}


def _edit(p, open_sw=(), sofc_kw=None, pcs_inlet=None, bank_mva=None):
    for v in p.values():
        if not isinstance(v, dict):
            continue
        n, t = str(v.get('userFriendlyName', '')), str(v.get('typ', ''))
        if t.startswith('Switch') and n in open_sw:
            v['closed'] = 'false'
        if sofc_kw is not None and n.endswith(' SOFC'):
            v['p_set_kw'] = str(sofc_kw)
        if pcs_inlet is not None and 'PCST5500' in n:
            v['inlet_c'] = str(pcs_inlet)
        if bank_mva is not None and n.startswith('TR_IT_A'):
            v['sn_mva'] = str(bank_mva)
    return p


@pytest.mark.parametrize('design, n, n1, n2', [('ring10', 6.64, 4.705, 2.768), ('revc2', 6.711, 4.786, 2.849)])
def test_sofc_margins_at_40000_h(client, design, n, n1, n2):
    """
    Nineteen groups at 1.936 MW against 30.0 MW and the network's losses: +6.6 MW, N-1 +4.7, N-2 +2.8 - nothing shed,
    no battery. The owner's N-1 +2.27 MW reads 31.58 MVA as MW and adds 1.5 % losses; on real power, as here, the
    nineteenth group is spare twice over (18 groups: N-1 +2.8 MW).
    """
    for state, also_off, want in (('NORMAL', (), n), ('N1_SOFC', (), n1), ('N1_SOFC', ('SOFC11',), n2)):
        out = _post(client, _state(design, state, 'AcDcOpfPandaPower Parameters', OPF, also_off=also_off))
        assert out['solved'] and out['shed_mw'] == 0
        margin, battery = _margin(out)
        assert margin == pytest.approx(want, abs=0.03) and battery < 0.01


def test_ring_split_holds_on_either_half(client):
    """The ring split with a group out of either half: nothing shed and no battery - half B's -0.5 MW in the
    workbook is the MVA-as-MW reading; on real power its eight groups carry its 15 MW."""
    for g in ('SOFC01', 'SOFC11'):
        out = _post(client, _state('ring10', 'RING_SPLIT', 'AcDcOpfPandaPower Parameters', OPF, also_off=(g,)))
        assert out['solved'] and out['shed_mw'] == 0 and _margin(out)[1] < 0.01


@pytest.mark.parametrize('units, loading, shed', [(5, 171.6, 7.39), (8, 103.2, 0.0)])
def test_ring_cord_bank_must_carry_the_whole_it_load(client, units, loading, shed):
    """
    Board MVB lost, the halls dual-corded: all 25 MW of IT moves to cord A, through its 400 V bank. Drawn as five
    3.5 MVA units (17.5 MVA) it is loaded to 172 %, its bus at 0.88 pu, and 7.4 MW must be shed; eight (28 MVA) are
    still 103 %. Each cord's bank must carry the whole IT load, 26.3 MVA - nine units, not the 12.5 MW of one cord.
    """
    lf = _post(client, _edit(_state('ring10', 'BUS_MVB_FAULT', load_scale={'IT_cordA': 2.0}), bank_mva=3.5 * units))
    (tr,) = [w for w in lf['warnings'] if "'TR_IT_A' is loaded" in w]
    assert float(tr.split('loaded to ')[1].split(' %')[0]) == pytest.approx(loading, abs=0.5)
    out = _post(client, _edit(_state('ring10', 'BUS_MVB_FAULT', 'AcDcOpfPandaPower Parameters', OPF,
                                     load_scale={'IT_cordA': 2.0}), bank_mva=3.5 * units))
    assert out['solved'] and out['shed_mw'] == pytest.approx(shed, abs=0.05)


@pytest.mark.parametrize('design, extra_open, gen_mw', [('ring10', ('CB_L_IT_cordA', 'CB_L_IT_cordB', 'CB_L_OTHER_B'), 2.55),
                                                       ('revc2', ('CB_L_IT_cordA',), 2.50)])
def test_genset_black_start_as_declared_and_corrected(client, design, extra_open, gen_mw):
    """
    BLACKSTART_GEN as both Sites declare it leaves IT feeders closed: the ring's opens only CB-B-MVB, and with its
    tie closed MVB stays on MVA - its load flow does not solve (17.5 MW with cord A opened: TR_GEN 894 %); Rev C.2's
    puts 15 MW on the 3 MVA genset (TR_GEN 657 %, 0.80 pu) - as in Rev C.1. With the IT feeders open (the ring's
    BS1 set, Rev C.2's cord A) the genset carries Other-A alone: 2.5 MW and the ring's charging, within its rating.
    """
    lf = _post(client, _edit(_state(design, 'BLACKSTART_GEN'), open_sw=extra_open))
    (gen,) = [g for g in lf['generators'] if g['p_mw']]
    assert gen['p_mw'] == pytest.approx(gen_mw, abs=0.02) and math.hypot(gen['p_mw'], gen['q_mvar']) < 3.0
    assert not any('TR_GEN' in w for w in lf.get('warnings') or [])
    if design == 'revc2':
        lf = _post(client, _state(design, 'BLACKSTART_GEN'))
        assert any("'TR_GEN' is loaded to 65" in w for w in lf['warnings'])


@pytest.mark.parametrize('design', ['ring10', 'revc2'])
def test_idle_below_the_sofc_minimum_load(client, design):
    """
    Idle, 11.05 MW: nineteen groups dispatched to it would run at 587 kW, 30 % of their 1936 kW - under the 40 %
    minimum load of the owner basis (register A20, the vendor guide; 30 % before) - so each is held at its 774 kW
    minimum and Electrisim says so for each. Fourteen groups would hold 41 %.
    """
    lf = _post(client, _edit(_state(design, 'NORMAL', load_scale=IDLE), sofc_kw=round(11.05 * 1.01 / 19 * 1e3, 1)))
    low = [w for w in lf['warnings'] if 'below its minimum load' in w]
    assert len(low) == GROUPS and all('774.4 kW' in w for w in low)
    assert 11.05 * 1.01 / 15 / 1.936 < 0.40 < 11.05 * 1.01 / 14 / 1.936


# The owner's step, 20.54 MW at 0.82 MW/s, against this fleet's ramp-down: 0.806 %/s of nineteen groups at 1936 kW. (The
# owner's 12.55 MW is the same step against 0.319 MW/s, an older fleet of 18 x 2.2 MW.)
FLEET_RAMP_DOWN = 19 * 0.00806 * 1.936
CHARGE = round(20.54 / 0.82 * (0.82 - FLEET_RAMP_DOWN), 2)     # 13.11 MW


@pytest.mark.parametrize('design, n_pcs, each, loading', [('ring10', 4, 3.257, 69.8), ('revc2', 5, 2.608, 55.6)])
def test_ramp_down_charge_peak_at_45c_with_a_pcs_out(client, design, n_pcs, each, loading):
    """
    The workload falls 0.82 MW/s, the SOFC 0.296 MW/s: at the end of the ramp-down the PCS absorb 13.11 MW. At 45 C
    with one PCS out they take it within rating - the ring's four at 70 %, Rev C.2's five at 56 % - each battery at
    about 4-5 C.
    """
    lf = _post(client, _edit(_state(design, 'N1_PCS', load_scale=IDLE), sofc_kw=round((11.05 + CHARGE) / 19 * 1e3, 1),
                             pcs_inlet=45))
    gfm = [x for x in lf['pcs'] if x['source_kind'] == 'Battery' and x['in_service']]
    assert len(gfm) == n_pcs and all(x['p_mw'] == pytest.approx(-each, abs=0.01) for x in gfm)
    assert all(x['loading_percent'] == pytest.approx(loading, abs=0.5) for x in gfm) and not lf.get('warnings')


def test_revc2_section_fault_and_bess_board_fault(client):
    """
    Rev C.2: section 1A isolated before the transfer - fourteen groups give 27.1 MW, the PCS carry 2.95 MW from
    their batteries (0.15 MWh over a 3 min slow transfer). BESS board 1 lost and PCS3 out at 45 C: the three left
    carry the halls' reactive power at 77 % each.
    """
    out = _post(client, _state('revc2', 'SOFC1A_SECTION_FAULT_PRE', 'AcDcOpfPandaPower Parameters', OPF))
    assert out['solved'] and out['shed_mw'] == 0 and _margin(out)[1] == pytest.approx(2.95, abs=0.03)
    lf = _post(client, _edit(_state('revc2', 'BESS1_BUS_FAULT', also_off=('PCS3',)), pcs_inlet=45))
    gfm = [x for x in lf['pcs'] if x['source_kind'] == 'Battery' and x['in_service']]
    assert len(gfm) == 3 and all(x['loading_percent'] == pytest.approx(77.4, abs=0.5) for x in gfm)


# --- Phase 3: fault levels ------------------------------------------------------------------------------------------
from test_reference_c003 import SC, _bridging, _bus_ka, _emt, _feeder_ka, _feeder_load_a, _ka      # noqa: E402


@pytest.mark.parametrize('design, n_pcs, with_gen', [('ring10', 5, 1.692), ('revc2', 6, 1.798)])
def test_iec_fault_levels(client, design, n_pcs, with_gen):
    """
    IEC 60909 maximum, three-phase: nineteen inverters x 2.2 MVA x 1.2 and the PCS x 5.5 MVA x 1.1 - 1.405 kA on the
    ring, 1.511 kA on Rev C.2, by hand to the ampere (two groups fewer than Rev C.1: -0.09 kA); with the genset 1.69
    and 1.80 kA - the design report's 'about 1 kA' is the converters at 1.1 pu alone, 0.53 kA, plus the genset.
    """
    p = _state(design, 'NORMAL', 'ShortCircuitPandaPower Parameters', {**SC, 'fault_type': '3ph', 'fault_location': 'max'})
    assert _bus_ka(design, _post(client, p))['MVA'] == pytest.approx(_ka(GROUPS * 2.2 * 1.2 + n_pcs * 5.5 * 1.1), abs=2e-3)
    for v in p.values():
        if isinstance(v, dict) and str(v.get('userFriendlyName', '')).startswith('GEN_BS'):
            v['in_service'] = 'true'
    assert _bus_ka(design, _post(client, p))['MVA'] == pytest.approx(with_gen, abs=5e-3)


@pytest.mark.parametrize('design, state, bus, i_ka', [('ring10', 'BS2_PCS_SOFT_ENERGISE', 'MVA', 0.391),
                                                     ('revc2', 'BLACKSTART_BESS1', 'BESS1', 0.210)])
def test_black_start_fault_levels(client, design, state, bus, i_ka):
    """The ring's black start from the genset with PCS1 synchronised (BS2): 0.39 kA; Rev C.2's from PCS 1-2 alone:
    0.21 kA - a 4-7 : 1 range under the normal maximum that phase overcurrent alone cannot span."""
    out = _post(client, _state(design, state, 'ShortCircuitPandaPower Parameters', {**SC, 'fault_type': '3ph', 'fault_location': 'max'}))
    assert _bus_ka(design, out)[bus] == pytest.approx(i_ka, abs=3e-3)


@pytest.mark.parametrize('design, i3, iag0', [('ring10', 1.055, 0.826), ('revc2', 1.095, 0.897)])
def test_emt_faults_ridden_through(client, design, i3, iag0):
    """
    EMT on MVA, 80 ms: three-phase bolted 1.06 kA (ring) and 1.10 kA (Rev C.2) in phase a; phase a to earth through
    50 ohm 0.15 kA; bolted to earth 0.83 / 0.90 kA, the NERs' 1.0 kA less the converters' and zig-zags' impedance.
    Nothing blocks - the batteries at 1,300 V (Q1).
    """
    for params, want in ((dict(ac_fault_type='abcg', ac_fault_resistance_ohm='0.001'), i3),
                         (dict(ac_fault_type='ag', ac_fault_resistance_ohm='50'), 0.152),
                         (dict(ac_fault_type='ag', ac_fault_resistance_ohm='0.001'), iag0)):
        emt = _emt(client, design, ac_fault_bus='MVA', **params)
        assert not emt['converters_blocked']
        assert emt['ac']['fault']['phases'][0]['i_sym_ka'] == pytest.approx(want, abs=0.02)


# --- Phase 4: protection setting windows ----------------------------------------------------------------------------
def test_revc2_feeder_windows(client):
    """
    Rev C.2: a SOFC feeder carries 420 A into a fault on MVA (F-S1A) and up to 291 A of load when MVA is lost and
    the halls move to cord B (F-S1B) - a pickup at 1.25 x load (364 A) sits 13 % under the fault: overcurrent is
    still no protection for these feeders (87L). The BESS feeders: 294 A against 77 A of load, but 105 A for a
    fault on a SOFC board - direction (67) still needed.
    """
    fault = _feeder_ka(client, 'revc2', 'NORMAL', 'MVA')
    remote = _feeder_ka(client, 'revc2', 'NORMAL', 'SOFC1A')
    load = _feeder_load_a(client, 'revc2', 'MVA_BUS_FAULT', load_scale={'IT_cordB': 2.0})
    assert fault['F_S1A'] == pytest.approx(420, abs=5) and load['F_S1B'] == pytest.approx(291, abs=5)
    assert fault['F_S1A'] / (1.25 * load['F_S1B']) < 1.2
    assert fault['F_E1A'] == pytest.approx(294, abs=5) and load['F_E1B'] == pytest.approx(77, abs=2)
    assert remote['F_E1A'] > 1.25 * load['F_E1B']


def test_ring_feeders_through_fault_both_ways(client):
    """The ring: 897 A through LN-A-MVA for a fault on MVA, 574 A of load when MVB is lost (ratio 1.56); the tie
    508 A one way, 546 A the other - unit protection and direction on the ring circuits, as designed."""
    a = _feeder_ka(client, 'ring10', 'NORMAL', 'MVA')
    b = _feeder_ka(client, 'ring10', 'NORMAL', 'MVB')
    load = _feeder_load_a(client, 'ring10', 'BUS_MVB_FAULT', load_scale={'IT_cordA': 2.0})
    assert a['LN_A_MVA'] == pytest.approx(897, abs=10) and load['LN_A_MVA'] == pytest.approx(574, abs=10)
    assert a['TIE_AB'] == pytest.approx(508, abs=10) and b['TIE_AB'] == pytest.approx(546, abs=10)


# --- Phase 5: the bridging peak at 45 C -----------------------------------------------------------------------------
# The owner's step, 20.54 MW at 1.64 MW/s, against this fleet's ramp: 1 %/s of nineteen groups at 1936 kW. (The owner's
# 15.58 MW is the same step against 0.396 MW/s, an older fleet of 18 x 2.2 MW.)
FLEET_RAMP = 19 * 0.01936
GAP = round(20.54 * (1 - FLEET_RAMP / 1.64), 2)     # 15.93 MW


@pytest.mark.parametrize('design, state, pf, loading, f_hz', [
    ('ring10', 'N1_PCS', None, 98.8, 48.46), ('ring10', 'N1_PCS', 0.96, 86.2, 48.46),
    ('revc2', 'N1_PCS', None, 75.5, 48.77), ('revc2', 'BESS1_BUS_FAULT', None, 95.0, 48.46)])
def test_bridging_peak_at_45c(client, design, state, pf, loading, f_hz):
    """
    15.93 MW of bridging at 45 C (5.0 MVA each) would leave the 19 SOFCs at 740 kW, 38.2 %: below their 40 % minimum
    (A20) they are held at 774.4 kW, and the gap is 15.29 MW. The ring with one PCS out: four carry 3.86 MW and, the
    SOFC at unity power factor, 3.08 Mvar each - over their rating, 101.9 % at their bus's 0.969 pu (at 30 %, 103 %);
    at 0.96 on the SOFC, 86 %.
    Rev C.2 with one out: 76 %; with a BESS board lost, its four at 95 %. The droop's frequency: 48.46 Hz on four PCS.
    """
    out, gfm = _bridging(client, design, state, 45, sofc_pf=pf, gap=GAP)
    assert all(g['loading_percent'] == pytest.approx(loading, abs=0.6) for g in gfm)
    assert gfm[0]['frequency_hz'] == pytest.approx(f_hz, abs=0.03)
    assert any('loaded to 101.9' in w for w in out.get('warnings') or []) == (design == 'ring10' and pf is None)
    assert sum('held to 774.4 kW' in w for w in out.get('warnings') or []) == 19


def test_revc2_mva_lost_halls_on_cord_b(client):
    """Rev C.2, board MVA lost, the dual-corded halls on cord B: Other-A alone is lost, 27.5 MW served, +9.2 MW."""
    out = _post(client, _state('revc2', 'MVA_BUS_FAULT', 'AcDcOpfPandaPower Parameters', OPF, load_scale={'IT_cordB': 2.0}))
    assert out['solved'] and out['shed_mw'] == 0 and _margin(out)[0] == pytest.approx(9.21, abs=0.05)


# --- Phase 6: EMT - a bolted board fault and the recovery after it ------------------------------------------------
from test_reference_c003 import _emt_with      # noqa: E402


@pytest.mark.parametrize('design, bus, limit, recovers', [('revc2', 'SOFC1A', 1.1, False), ('revc2', 'SOFC1A', 1.2, True),
                                                         ('ring10', 'MVA', 1.5, False), ('ring10', 'MVA', 1.6, True)])
def test_emt_board_fault_recovery(client, design, bus, limit, recovers):
    """
    A bolted three-phase fault for 100 ms on a board: every board goes to zero, as before. Rev C.2 needs
    1.2 pu: the PCS leave current limit 10 ms after the fault and MVA returns to 0.961 pu, balanced. At the workbook's
    1.1 pu they stay in limit, still after 1 s. The ring needs 1.6 pu (0.949 pu); at 1.5 pu its PCS stay in limit, MVA
    at 0.88 pu and unbalanced, and within 1 s SOFC inverters block. A control step of 20 us gives the same. (Until the
    converters took their voltages at their sample's middle, Rev C.2 seemed to recover at 1.1 pu and the ring at 1.5:
    the grid-following inverters drew reactive power they did not report.) Model-dependent (averaged grid-forming
    PCS, generic grid-following inverters): the PCST5500's short-time current and recovery are vendor questions.
    """
    emt, bus_res, conv = _emt_with(client, design, pcs_limit=limit, ac_fault_bus=bus, ac_fault_type='abcg',
                                   ac_fault_resistance_ohm='0.001', ac_fault_duration_ms='100', duration_ms='500')
    assert not emt['converters_blocked']
    assert all(bus_res[b]['v_rms_min_pu'] < 0.01 for b in ('MVA', 'MVB'))
    pcs = conv['PCS1 PCST5500']
    if recovers:
        assert pcs['limited_ms'] < 120 and bus_res['MVA']['vuf_end_percent'] < 0.1 and bus_res['MVA']['v_rms_final_pu'] > 0.945
    else:
        assert pcs['limited_ms'] > 400 and bus_res['MVA']['vuf_end_percent'] > 1.0 and bus_res['MVA']['v_rms_final_pu'] < 0.94


def test_emt_ring_recovers_with_the_sofc_carrying_reactive_power(client, monkeypatch):
    """
    The ring with its SOFC inverters at 0.96 power factor (R1): its PCS carry less of the IT's reactive power and
    recover from the same board fault even at 1.1 pu - out of current limit 7 ms after the fault, MVA at 0.99 pu and
    balanced. R1 settles the ring's bridging overload and its fault recovery together.
    """
    import test_reference_c003 as base
    payload = base._payload

    def with_pf(design):
        p = payload(design)
        for v in p.values():
            if isinstance(v, dict) and str(v.get('userFriendlyName', '')).endswith(' inverter'):
                v['q_mode'], v['pf'] = 'pf', '0.96'
        return p

    monkeypatch.setattr(base, '_payload', with_pf)
    emt, bus_res, conv = base._emt_with(client, 'ring10', pcs_limit=1.1, ac_fault_bus='MVA', ac_fault_type='abcg',
                                        ac_fault_resistance_ohm='0.001', ac_fault_duration_ms='100', duration_ms='500')
    assert not emt['converters_blocked'] and conv['PCS1 PCST5500']['limited_ms'] < 120
    assert bus_res['MVA']['v_rms_final_pu'] == pytest.approx(0.99, abs=0.01) and bus_res['MVA']['vuf_end_percent'] < 0.1


# --- Phase 5b: the bridging ramp in ANDES, the PCS holding their Q-V droop ----------------------------------------
from test_reference_c003 import _site      # noqa: E402


def _ramp(client, design, load_model, tf=20.0, gap=None):
    """The bridging ramp in ANDES: one PCS out at 45 C, the SOFC at 0.96 pf and at their 40 % minimum, the IT ramping
    1.272 MW/s net of the SOFC from there to full load. The 15.93 MW gap would start the IT below that minimum: the
    stations would start charging, and a run takes its first moment as 50 Hz, so the droop would start lower for no
    more power at the peak."""
    import numpy as np
    rate, dt = 1.64 - FLEET_RAMP, 0.25
    p = _state(design, 'N1_PCS', 'TransientStabilityAndes Parameters', {
        'sn_mva': '100', 'tf': str(tf), 'tstep': '0', 'fault_enabled': 'false', 'load_model': load_model})
    n_on = len([x for x in next(st for st in _site(design)['islands'] if st['id'] == 'N1_PCS')['energized_source_ids']
                if x.startswith('SOFC')])
    gap = gap or min(GAP, LOAD_MW - n_on * 0.4 * 1.936)
    f0 = (LOAD_MW - gap) / LOAD_MW
    p['0']['load_profiles'] = {'ramp': {'name': 'ramp', 'kind': 'power', 'dt': dt, 't0': 0,
                                        'p': [min(f0 + (1 - f0) * k * dt / (gap / rate), 1.0) for k in range(int(tf / dt) + 2)]}}
    for v in p.values():
        if not isinstance(v, dict):
            continue
        name, t = str(v.get('userFriendlyName', '')), str(v.get('typ', ''))
        if 'PCST5500' in name:
            v['inlet_c'] = '45'
        if name.endswith(' SOFC'):
            v['p_set_kw'] = str(round((LOAD_MW - gap) / n_on * 1e3, 3))
        if name.endswith(' inverter'):
            v['q_mode'], v['pf'] = 'pf', '0.96'
        if t.startswith('Load') and not t.startswith('Load DC'):
            v['load_profile_id'], v['load_profile_q_mode'] = 'ramp', 'pf'
    out = _post(client, p)
    gfm = [x for x in out['pcs'] if x['control'] == 'grid_forming']
    sofc = sum(np.asarray(x['p_mw'], dtype=float) for x in out['pcs'] if x['control'] != 'grid_forming')
    return out, np.asarray(gfm[0]['frequency_hz'], dtype=float), sofc


@pytest.mark.parametrize('design, f_min, sofc_lost', [('ring10', 48.36, 1.02), ('revc2', 48.78, 0.0)])
def test_andes_bridging_ramp_reaches_the_sofc_under_frequency_trip(client, design, f_min, sofc_lost):
    """
    The bridging ramp in ANDES, the IT at constant power, each PCS holding its Q-V droop: the island's frequency is
    the droop's, 48.4 Hz at the ring's peak with four PCS - past the SOFC inverters' under-frequency trip (48.75 Hz,
    IEEE 1547 Category III at 50 Hz, ASSUMED): 1.0 MW of SOFC trips and the ring settles at 48.36 Hz. Rev C.2's five
    PCS stop at 48.78 Hz, just above the trip point, as the load flow's droop does. Without secondary control acting
    within the ramp (R2) the SOFC's frequency ride-through must reach below the droop's excursion. (The SOFCs start at
    their 40 % minimum, 774.4 kW, not the 740 kW the 15.93 MW gap would put them at.)
    """
    _, f, sofc = _ramp(client, design, 'power')
    assert f.min() == pytest.approx(f_min, abs=0.03)
    assert sofc[0] - sofc[-1] == pytest.approx(sofc_lost, abs=0.1)


def test_andes_warns_of_a_run_that_starts_charging(client):
    """
    A run's first moment reads 50 Hz whatever the PCS are doing, so a start that has them charging lowers the droop for
    the whole run: the warning says so. The 15.93 MW gap starts the IT below the SOFC minimum, the stations at -0.62 MW
    and 0.05 Hz; the same ramp from the minimum starts them at zero, and says nothing.
    """
    says = lambda out: [w for w in out['warnings'] if 'start this run charging' in w]
    out, _, _ = _ramp(client, 'revc2', 'power', tf=2.0, gap=GAP)
    (w,) = says(out)
    assert 'charging at 0.6' in w and 'reads 0.05 Hz below' in w
    out, _, _ = _ramp(client, 'revc2', 'power', tf=2.0)
    assert not says(out)


def _step(client, design, state, tf=10.0, dt=0.05):
    """The owner's 65 % step at t = 1 s: the IT from idle (11.05 MW) to 30 MW at constant power, the SOFC held at their
    idle dispatch (0.96 pf), the PCS at 45 C holding their Q-V droop."""
    import numpy as np
    p = _state(design, state, 'TransientStabilityAndes Parameters', {
        'sn_mva': '100', 'tf': str(tf), 'tstep': '0', 'fault_enabled': 'false', 'load_model': 'power'})
    n_on = len([x for x in next(st for st in _site(design)['islands'] if st['id'] == state)['energized_source_ids']
                if x.startswith('SOFC')])
    p['0']['load_profiles'] = {'step': {'name': 'step', 'kind': 'power', 'dt': dt, 't0': 0,
                                        'p': [11.05 / LOAD_MW if k * dt < 1.0 else 1.0 for k in range(int(tf / dt) + 2)]}}
    for v in p.values():
        if not isinstance(v, dict):
            continue
        name, t = str(v.get('userFriendlyName', '')), str(v.get('typ', ''))
        if 'PCST5500' in name:
            v['inlet_c'] = '45'
        if name.endswith(' SOFC'):
            v['p_set_kw'] = str(round(11.05 * 1.01 / n_on * 1e3, 1))
        if name.endswith(' inverter'):
            v['q_mode'], v['pf'] = 'pf', '0.96'
        if t.startswith('Load') and not t.startswith('Load DC'):
            v['load_profile_id'], v['load_profile_q_mode'] = 'step', 'pf'
    out = _post(client, p)
    gfm = [x for x in out['pcs'] if x['control'] == 'grid_forming']
    f = np.asarray(gfm[0]['frequency_hz'], dtype=float)
    sofc = sum(np.asarray(x['p_mw'], dtype=float) for x in out['pcs'] if x['control'] != 'grid_forming')
    cur = np.max([np.asarray(x['current_pu'], dtype=float) for x in gfm], axis=0)
    return out, f, sofc, cur


@pytest.mark.parametrize('design, state, f_end, i_peak', [('ring10', 'NORMAL', 48.45, 0.75), ('revc2', 'NORMAL', 48.74, 0.58),
                                                         ('revc2', 'N1_PCS', 48.46, 0.71)])
def test_andes_65_percent_step_carried(client, design, state, f_end, i_peak):
    """
    The owner's 65 % step taken at once - 18.95 MW on the PCS, the SOFC still at idle: the ring with its five PCS and
    Rev C.2 with five or six carry it at 45 C, the frequency on their droop (48.46, 48.74 and 48.47 Hz), the PCS's
    current at most 0.75 pu. (The workload's own ramp, 8 %/s, is the bridging case.) At idle the 19 SOFCs would run at
    30.3 %, below their 40 % minimum (A20): they are held at 774.4 kW, 14.71 MW against the idle's 11.05 MW, so the
    PCS charge their batteries by 3.7 MW before the step and take 15.3 MW of it rather than 19 MW (at 30 %: 0.92 pu).
    Idle with all 19 on is not a state the island can hold without hot standby (A11): see the idle test.
    """
    out, f, sofc, cur = _step(client, design, state)
    assert out['time'][-1] == pytest.approx(10.0)
    assert f[-1] == pytest.approx(f_end, abs=0.03) and cur.max() == pytest.approx(i_peak, abs=0.03)
    assert sofc[-1] > 0.96 * sofc[0]       # none trips (one is 5 %): their output follows the voltage, 2-3 %


def test_andes_stations_share_from_their_set_points_not_the_load_flows_split(client):
    """
    The ring with a PCS out and nine SOFC groups on: at its drawn 30 MW the load flow caps three of the four stations
    at their 5 MW and leaves the holder over its own. The run starts at idle: the four share what is left equally -
    that split, kept, had the holder 3 MW above the others from the start, and at its current limit alone in a step.
    """
    import numpy as np
    p = _state('ring10', 'N1_PCS', 'TransientStabilityAndes Parameters', {
        'sn_mva': '100', 'tf': '0.5', 'tstep': '0', 'fault_enabled': 'false', 'load_model': 'power'})
    p['0']['load_profiles'] = {'idle': {'name': 'idle', 'kind': 'power', 'dt': 0.25, 't0': 0, 'p': [7.5 / LOAD_MW] * 4}}
    groups = 0
    for v in p.values():
        if not isinstance(v, dict):
            continue
        name, t = str(v.get('userFriendlyName', '')), str(v.get('typ', ''))
        if 'PCST5500' in name:
            v['inlet_c'] = '45'
        if name.endswith(' inverter'):
            groups += 1
            v['in_service'] = 'true' if groups <= 9 else 'false'
        if name.endswith(' SOFC'):
            v['p_set_kw'] = '774.4'
        if t.startswith('Load') and not t.startswith('Load DC'):
            v['load_profile_id'], v['load_profile_q_mode'] = 'idle', 'pf'
    gfm = [x for x in _post(client, p)['pcs'] if x['control'] == 'grid_forming']
    assert len(gfm) == 4
    start = [float(np.asarray(x['p_mw'], dtype=float)[0]) for x in gfm]
    assert max(start) - min(start) < 0.05


def test_andes_65_percent_step_ring_with_a_pcs_out_collapses(client):
    """
    The ring with a PCS out at 45 C: four PCS take the 19 MW step through their virtual machines' 0.2 pu, and the
    switchboards dip below 0.88 pu within 10 ms - where the SOFC inverters cease (IEEE 1547 momentary cessation,
    ASSUMED). The PCS then carry the SOFC's 11 MW too, pass their limit and the island collapses within 50 ms - at
    1.5 pu as at 1.1. Some 16 MW at once is the edge. Model-dependent: a real PCS's voltage loop acts within
    milliseconds; the requirement is that the SOFC ride through such a dip (R5) and the workload step no faster
    than its 8 %/s ramp.
    """
    out, f, sofc, cur = _step(client, 'ring10', 'N1_PCS', tf=4.0)
    assert out['time'][-1] < 1.1
    assert sofc[-1] < 0.5 * sofc[0] and cur[-1] > 1.1


def test_a_state_closes_its_transfer_legs(client, monkeypatch):
    """
    Switch states as mgtwin v0.6.5 reads them: a normally open switch stays open unless the state lists it in
    closed_switches. Rev C.2's fast transfer re-closes groups 1-5's transformers onto SOFC-2A through their second
    legs: with CB_SOFC01_2-05_2 closed only the faulted section SOFC1A is left without supply; as the owner's Site
    declares it (no closed_switches) the five groups' buses are dead too - the state energises nothing, as
    mgtwin's energisation gate says.
    """
    import copy
    import test_reference_c003 as t3
    legs = [f'CB_SOFC0{k}_2' for k in range(1, 6)]
    unsupplied = {}
    for closes in ([], legs):
        site = copy.deepcopy(t3._site('revc2'))
        next(s for s in site['islands'] if s['id'] == 'FAST_TRANSFER_WHOLE_SECTION')['closed_switches'] = closes
        monkeypatch.setattr(t3, '_site', lambda design, site=site: site)
        out = _post(client, _state('revc2', 'FAST_TRANSFER_WHOLE_SECTION'))
        monkeypatch.undo()
        unsupplied[len(closes)] = ' '.join(w for w in out.get('warnings') or [] if 'no supply' in w)
    assert 'SOFC01_HV' in unsupplied[0] and 'SOFC05_LV' in unsupplied[0]
    assert 'SOFC1A' in unsupplied[5] and 'SOFC01' not in unsupplied[5]


def test_short_circuit_on_a_de_energised_bus(client):
    """
    Rev C.2's BLACKSTART_GEN: the genset alone at MVA, MVB dead (its tie normally open). A fault selected on MVB
    has no fault current: the study says so instead of pandapower failing on an empty array ("attempt to get argmax
    of an empty sequence"); selected with MVA, MVB is left out with a warning and MVA's 0.29 kA is computed.
    """
    import contextlib
    import io as _io
    import json
    p = _payload('revc2')
    cell = {v.get('userFriendlyName'): v['name'] for v in p.values() if isinstance(v, dict) and 'name' in v}

    def sc(buses):
        payload = _state('revc2', 'BLACKSTART_GEN', 'ShortCircuitPandaPower Parameters',
                         {**SC, 'fault_type': '3ph', 'fault_location': 'max', 'fault_bus_mode': 'selected',
                          'fault_bus_ids': [cell[b] for b in buses], 'fault_bus_names': buses})
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            r = client.post('/', json=payload)
        return json.loads(r.get_data(as_text=True))
    alone = sc(['MVB'])
    assert alone['error'] and 'MVB is de-energised in this state' in alone['message'] and 'argmax' not in alone['message']
    both = sc(['MVB', 'MVA'])
    assert not both.get('error') and any('Fault bus MVB is de-energised' in w for w in both.get('warnings') or [])
    assert [b['ikss_ka'] for b in both['busbars']] == [pytest.approx(0.285, abs=0.005)]


def test_a_state_moves_the_halls_to_the_other_cord(client, monkeypatch):
    """
    A state's load_factors (mgtwin v0.6.10) are the load transfer a Site's fixed loads cannot express: the ring's
    BUS_MVB_FAULT with IT_cordA x 2 - the halls on cord A when MVB is lost - puts Section 9's 574 A on LN_A_MVA,
    as the load_scale the study gave by hand.
    """
    import copy
    import test_reference_c003 as t3
    site = copy.deepcopy(t3._site('ring10'))
    next(s for s in site['islands'] if s['id'] == 'BUS_MVB_FAULT')['load_factors'] = {'IT_cordA': 2.0}
    monkeypatch.setattr(t3, '_site', lambda design: site)
    declared = _feeder_load_a(client, 'ring10', 'BUS_MVB_FAULT')
    by_hand = _feeder_load_a(client, 'ring10', 'BUS_MVB_FAULT', load_scale={'IT_cordA': 2.0})
    assert declared['LN_A_MVA'] == pytest.approx(574, abs=10) and declared == by_hand
