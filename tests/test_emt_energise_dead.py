"""
Energising what the load flow left dead: a line, cable or feeder behind a bus coupler or line switch that is open at the
start and closed by a timed event (params "events"). Found benchmarking a 275 kV cable's energising against PSCAD: the
buses behind the open coupler have no load-flow voltage, so they and the switch were left out of the EMT network, and the
run warned "no converter, load or switch 'cb'", as if the name were wrong. Now a passive dead section starts at zero
voltage and the close event energises it; one that cannot be modelled is named, with why.

The reference is the energised line's own differential equations - the grid's R and L, the line's pi sections - solved
exactly by the matrix exponential, phase by phase: closed at one instant on a balanced source, no zero sequence flows.
"""
import json
import math

import numpy as np
import pytest
from scipy.linalg import expm

F, W = 50.0, 2.0 * math.pi * 50.0
KV, S_SC, RX = 110.0, 2000.0, 0.1
KM, R1, X1, C1 = 40.0, 0.06, 0.4, 9.0          # ohm, ohm and nF per km
T_ON = 0.012                                     # not at a voltage zero of any phase
V_PK = KV * math.sqrt(2.0 / 3.0)


def _bus(name, kv=KV, **kw):
    return {'typ': 'Bus0', 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name.upper(), 'vn_kv': str(kv), **kw}


def _line(name, a, b, km=KM):
    return {'typ': 'Line0', 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name.upper(), 'busFrom': a, 'busTo': b,
            'length_km': str(km), 'parallel': '1', 'df': '1', 'in_service': 'true', 'r_ohm_per_km': str(R1), 'x_ohm_per_km': str(X1),
            'c_nf_per_km': str(C1), 'g_us_per_km': '0', 'max_i_ka': '1', 'type': 'ol', 'r0_ohm_per_km': '0.2',
            'x0_ohm_per_km': '1.2', 'c0_nf_per_km': '5', 'endtemp_degree': '80'}


def _switch(name, bus, element, et='b', closed='false'):
    return {'typ': 'Switch0', 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name.upper(), 'bus': bus, 'element': element,
            'et': et, 'closed': closed, 'type': 'CB'}


def _load(name, bus, p=20, q=5):
    return {'typ': 'Load0', 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name.upper(), 'bus': bus, 'p_mw': str(p),
            'q_mvar': str(q), 'const_z_percent': '100', 'const_i_percent': '0', 'sn_mva': '0', 'scaling': '1', 'type': 'wye',
            'in_service': 'true'}


def _sgen(name, bus):
    return {'typ': 'Static Generator0', 'name': name, 'id': f'cell-{name}', 'userFriendlyName': name.upper(), 'bus': bus,
            'p_mw': '10', 'q_mvar': '0', 'sn_mva': '12', 'scaling': '1', 'type': 'wye', 'k': '1.1',
            'rx': '0.1', 'generator_type': 'async', 'lrc_pu': '1', 'max_ik_ka': '0.1', 'kappa': '1.2', 'current_source': 'true', 'in_service': 'true'}


GRID = {'typ': 'External Grid0', 'name': 'g', 'id': 'cell-g', 'userFriendlyName': 'G', 'bus': 'a', 'vm_pu': '1', 'va_degree': '0',
        's_sc_max_mva': str(S_SC), 's_sc_min_mva': str(S_SC), 'rx_max': str(RX), 'rx_min': str(RX), 'r0x0_max': '0.1', 'x0x_max': '1',
        'r0x0_min': '0.1', 'x0x_min': '1', 'in_service': 'true'}


def _close(name='cb', t=T_ON):
    return {'t': t, 'action': 'close', 'element': name}


def _emt(client, quiet, rows, events, **params):
    study = {'typ': 'EmtStudy Parameters', 'user_email': 't@t', 'frequency': str(F), 'time_step_us': '10', 'duration_ms': '40',
             'events': json.dumps(events), **params}
    request = {'0': study, **{str(k + 1): r for k, r in enumerate([GRID] + rows)}}
    with quiet():
        out = json.loads(client.post('/', json=request).get_data(as_text=True))
    assert 'emt' in out, out.get('message')
    return out['emt'], out.get('warnings') or []


def _wave(emt, bus):
    w = next(b for b in emt['ac']['buses'] if b['name'] == bus)['waveform']
    return np.array(w['t_ms']) * 1e-3, np.array([w[f'v_{p}_kv'] for p in 'abc'])


def _exact(t, sections, phase):
    """The open line's far-end voltage (kV) at times ``t``: x = [i_1 .. i_n, i_source, v_0 .. v_n], x' = A x + b e, with the
    source e = V cos(w t + phase) written as two states of its own, from rest at T_ON."""
    n = sections
    x_s = KV ** 2 / S_SC / math.sqrt(1 + RX ** 2)
    r_s, l_s = RX * x_s, x_s / W
    r, l, c = R1 * KM / n, X1 * KM / n / W, C1 * 1e-9 * KM / n
    size = 2 * n + 2
    a = np.zeros((size + 2, size + 2))
    v = lambda k: n + 1 + k
    cap = lambda k: c / 2 if k in (0, n) else c
    for k in range(n):
        a[k, v(k)], a[k, v(k + 1)], a[k, k] = 1 / l, -1 / l, -r / l
        a[v(k), k] -= 1 / cap(k)
        a[v(k + 1), k] += 1 / cap(k + 1)
    a[n, v(0)], a[n, n], a[n, size] = -1 / l_s, -r_s / l_s, 1 / l_s
    a[v(0), n] += 1 / cap(0)
    a[size, size + 1], a[size + 1, size] = -W, W
    x0 = np.zeros(size + 2)
    x0[size], x0[size + 1] = V_PK * math.cos(W * T_ON + phase), V_PK * math.sin(W * T_ON + phase)
    return np.array([(expm(a * (x - T_ON)) @ x0)[v(n)] if x >= T_ON else 0.0 for x in t])


FEEDS = {
    'coupler': [_bus('a'), _bus('b'), _bus('c'), _line('l1', 'b', 'c'), _switch('cb', 'a', 'b')],
    # The line's own switches, both open: the sending end's closed by the event, the far end's left open.
    'line switch': [_bus('a'), _bus('c'), _line('l1', 'a', 'c'), _switch('cb', 'a', 'l1', 'l')],
}


def _against_exact(client, quiet, feed, sections, dt_us):
    """The study at one time step: its result, its warnings, the open end's voltage, and its largest error (pu of the phase
    peak) against the exact solution over the 5 ms from the closing."""
    emt, warnings = _emt(client, quiet, FEEDS[feed], [_close()], ac_max_section_km=str(KM / sections), time_step_us=str(dt_us),
                         duration_ms='17')
    t, v = _wave(emt, 'c')
    pick = t > T_ON + 2e-5
    exact = np.array([_exact(t[pick], sections, -k * 2 * math.pi / 3) for k in range(3)])
    assert pick.sum() > 50 and np.max(np.abs(exact)) > 1.9 * V_PK                      # it does overshoot
    return emt, warnings, t, v, float(np.max(np.abs(v[:, pick] - exact))) / V_PK


@pytest.mark.parametrize('feed, sections, dt_us, within', [('coupler', 1, 2.5, 0.005), ('coupler', 4, 1.25, 0.015), ('line switch', 1, 2.5, 0.005)])
def test_an_energised_line_follows_its_differential_equations(client, quiet, feed, sections, dt_us, within):
    emt, warnings, t, v, error = _against_exact(client, quiet, feed, sections, dt_us)
    assert not [w for w in warnings if 'not applied' in w or 'stays open' in w]
    assert any('Without voltage at the start' in w for w in warnings)
    before = t < T_ON - 1e-9
    assert before.sum() > 5 and np.max(np.abs(v[:, before])) < 1e-4 * V_PK
    assert error < within
    (op,) = emt['ac_breakers'][0]['operations']
    assert op['action'] == 'close' and op['poles_ms'] == [pytest.approx(T_ON * 1e3)] * 3
    peak = next(b for b in emt['energised_sections']['buses'] if b['name'] == 'c')
    assert peak['v_peak_pu'] == pytest.approx(np.max(np.abs(v)) / V_PK, rel=0.02)


def test_the_error_falls_with_the_square_of_the_time_step(client, quiet):
    """What is left is the trapezoidal rule's own: the study converges on the exact solution."""
    coarse, fine = (_against_exact(client, quiet, 'coupler', 1, dt)[-1] for dt in (10, 5))
    assert coarse / fine == pytest.approx(4.0, rel=0.15)


def test_a_far_end_switch_left_open_is_an_open_end(client, quiet):
    """Both of a line's switches open, one closed by the run: the line is charged to its open end, the bus beyond stays out."""
    rows = [_bus('a'), _bus('c'), _line('l1', 'a', 'c'), _switch('cb', 'a', 'l1', 'l'), _switch('far', 'c', 'l1', 'l')]
    emt, _ = _emt(client, quiet, rows, [_close()])
    ref, _ = _emt(client, quiet, FEEDS['coupler'], [_close()])
    assert {b['name'] for b in emt['ac']['buses']} == {'a'}
    end = next(e for e in emt['energised_sections']['line_ends'] if e['end'] == 'to')
    want = next(b for b in ref['energised_sections']['buses'] if b['name'] == 'c')
    assert end['v_peak_pu'] == pytest.approx(want['v_peak_pu'], rel=1e-3)


def test_a_dead_feeder_with_its_load_settles_where_a_live_one_runs(client, quiet):
    """Two couplers closed in turn, a line and a load behind them: at the end, the voltages and the grid's current of the
    same network closed from the start - per unit of the grid bus's, which the live one's load flow holds at 1.0 under the
    load, and the other's before it."""
    def rows(closed):
        return [_bus('a'), _bus('b'), _bus('c'), _bus('d'), _line('l1', 'b', 'c'), _load('ld', 'd'),
                _switch('cb', 'a', 'b', closed=closed), _switch('cb2', 'c', 'd', closed=closed)]
    run = {'duration_ms': '200', 'time_step_us': '50'}
    emt, warnings = _emt(client, quiet, rows('false'), [_close(), _close('cb2', 0.03)], **run)
    live, _ = _emt(client, quiet, rows('true'), [], **run)
    assert any('nominal power' in w for w in warnings)
    got, want = ({b['name']: b['v_rms_final_pu'] for b in e['ac']['buses']} for e in (emt, live))
    assert got['a'] == pytest.approx(1.0, rel=0.01)
    for b in 'bcd':
        assert got[b] / got['a'] == pytest.approx(want[b] / want['a'], rel=1e-3)
    i_got, i_want = (next(b for b in e['ac']['branches'] if b['kind'] == 'External grid')['i_end_ka'] for e in (emt, live))
    assert i_got / got['a'] == pytest.approx(i_want / want['a'], rel=0.005)
    t, v = _wave(emt, 'd')
    assert np.max(np.abs(v[:, t < 0.0299])) < 2e-3 * V_PK


def test_a_dead_transformer_starts_at_zero_and_takes_its_voltage(client, quiet):
    """No capacitance and no earthed winding on the dead side: nothing but the study's own hold keeps it at zero."""
    trafo = {'typ': 'Transformer0', 'name': 't1', 'id': 'cell-t1', 'userFriendlyName': 'T1', 'hv_bus': 'b', 'lv_bus': 'c', 'sn_mva': '40',
             'vn_hv_kv': str(KV), 'vn_lv_kv': '20', 'vk_percent': '12', 'vkr_percent': '0.5', 'pfe_kw': '30', 'i0_percent': '0.1',
             'vector_group': 'Dyn11', 'shift_degree': '-30', 'parallel': '1', 'in_service': 'true', 'tap_pos': '0', 'tap_neutral': '0',
             'tap_step_percent': '0', 'tap_side': 'hv'}
    rows = [_bus('a'), _bus('b'), _bus('c', 20), trafo, _switch('cb', 'a', 'b')]
    emt, warnings = _emt(client, quiet, rows, [_close()], duration_ms='60', time_step_us='50')
    assert any('no inrush' in w for w in warnings)
    for bus, pk in (('b', V_PK), ('c', 20 * math.sqrt(2 / 3))):
        t, v = _wave(emt, bus)
        assert np.max(np.abs(v[:, t < T_ON - 1e-6])) < 2e-3 * pk
        assert np.max(np.abs(v[:, t > 0.04])) == pytest.approx(pk, rel=0.03)


@pytest.mark.parametrize('extra, events, says', [
    ([_sgen('pv', 'c')], [_close()], ['static generator PV', 'without sources or converters']),
    ([], [_close('cb2')], ['CB2', 'no event of this run brings it one']),
    ([], [{'t': T_ON, 'action': 'trip', 'element': 'cb'}], ['CB', 'no event closes it']),
])
def test_what_cannot_be_energised_is_named_with_why(client, quiet, extra, events, says):
    rows = [_bus('a'), _bus('b'), _bus('c'), _bus('d'), _line('l1', 'b', 'c'), _switch('cb', 'a', 'b'), _switch('cb2', 'c', 'd')] + extra
    emt, warnings = _emt(client, quiet, rows, events, duration_ms='20', time_step_us='50')
    text = ' '.join(warnings)
    assert all(s in text for s in says), text
    assert 'no converter, load or switch' not in text
    assert {b['name'] for b in emt['ac']['buses']} == {'a'}
    assert 'energised_sections' not in emt


def test_a_wrong_name_is_still_called_one_and_a_lines_name_is_not(client, quiet):
    _, warnings = _emt(client, quiet, FEEDS['coupler'], [_close('nosuch'), _close('l1')], duration_ms='20', time_step_us='50')
    assert any("no converter, load or switch 'nosuch'" in w for w in warnings)
    assert any("'l1' is a line" in w for w in warnings)


def test_a_line_live_from_its_other_end_is_left_as_it_was(client, quiet):
    """Not dead: its load flow has it charged from A. The switch at B is not modelled, and says so."""
    rows = [_bus('a'), _bus('b'), _line('l1', 'a', 'b'), _line('l2', 'a', 'b'), _switch('cb', 'b', 'l1', 'l')]
    emt, warnings = _emt(client, quiet, rows, [_close()], duration_ms='20', time_step_us='50')
    assert any('live from its other end' in w for w in warnings)
    assert 'ac_breakers' not in emt and 'energised_sections' not in emt
