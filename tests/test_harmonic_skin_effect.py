"""
The harmonic study's skin effect option: line and transformer resistance rising with frequency, off by default. On the
benchmark's radial grid it brings the total distortion from up to 15.7 % off ETAP's to 4.9 % at most (24 Dec 2026).
"""
import math

import pytest

import opendss_electrisim as od
from test_pcs import GRID, LINE, LOAD, _bus, _post

ORDERS = (5, 7, 11, 13)
STUDY = {'typ': 'PowerFlowOpenDss Parameters', 'analysisType': 'harmonic', 'frequency': '50', 'mode': 'Snapshot', 'algorithm': 'Normal',
         'loadmodel': 'Powerflow', 'harmonics': ','.join(map(str, ORDERS)), 'neglectLoadY': True, 'maxIterations': '100',
         'tolerance': '0.000001', 'controlmode': 'Static', 'user_email': 't@t'}
TRAFO = {'typ': 'Transformer0', 'name': 't', 'id': 'cell-t', 'userFriendlyName': 'T', 'hv_bus': 'h', 'lv_bus': 'a', 'busFrom': 'h',
         'busTo': 'a', 'sn_mva': '1', 'vn_hv_kv': '20', 'vn_lv_kv': '0.4', 'vk_percent': '6', 'vkr_percent': '1', 'pfe_kw': '0',
         'i0_percent': '0', 'shift_degree': '0', 'tap_side': 'hv', 'tap_neutral': '0', 'tap_min': '0', 'tap_max': '0',
         'tap_step_percent': '0', 'tap_step_degree': '0', 'tap_pos': '0', 'tap_phase_shifter': 'false', 'parallel': '1',
         'vector_group': 'Yyn', 'in_service': 'true'}


def _volts(client, quiet, trafo=None, line=None, **study):
    """The harmonic voltage (kV) at the load's bus, by order: its current through the transformer, the line and a stiff grid."""
    result = _post(client, quiet, {
        '0': {**STUDY, **study}, '1': _bus('h', 20), '2': _bus('a', 0.4), '3': _bus('b', 0.4), '4': {**LINE, 'c_nf_per_km': '1', 'c0_nf_per_km': '1', **(line or {})},
        '5': {**LOAD, 'spectrum': 'defaultload'}, '6': {**GRID, 'bus': 'h', 's_sc_max_mva': '100000', 's_sc_min_mva': '100000'},
        '7': {**TRAFO, **(trafo or {})}})
    row = next(b for b in result['busbars'] if b['name'] == 'b')
    return {int(h): v for h, v in row['harmonic_voltages_kv'].items() if int(h) > 1}, result['harmonic_analysis']


def _z(h, eddy, cable=True, skin=True, xrconst=False):
    zb = 0.4 ** 2
    r_t, x_t = 0.01 * zb, math.sqrt(0.06 ** 2 - 0.01 ** 2) * zb
    k_t = (h if xrconst else 1 - eddy + eddy * h * h if skin else 1)
    k_l = (max(1.0, 0.187 + 0.532 * math.sqrt(h)) if cable
           else (1 + 0.646 * h * h / (192 + 0.518 * h * h)) / (1 + 0.646 / 192.518)) if skin else 1
    return abs(complex(r_t * k_t + 0.01 * k_l, h * (x_t + 0.008)))


@pytest.mark.parametrize('kind, study, eddy', [
    ('cs', {}, 0.2), ('ol', {}, 0.2), ('cs', {'transformerEddyPercent': '5'}, 0.05), ('ol', {'transformerEddyPercent': 0}, 0.0)])
def test_the_voltage_rises_with_the_impedance(client, quiet, kind, study, eddy):
    off, _ = _volts(client, quiet, line={'type': kind})
    on, meta = _volts(client, quiet, line={'type': kind}, skinEffect=True, **study)
    assert meta['skinEffect'] is True and meta['transformerEddyPercent'] == pytest.approx(100 * eddy)
    for h in ORDERS:
        want = _z(h, eddy, kind == 'cs') / _z(h, eddy, skin=False)
        assert on[h] / off[h] == pytest.approx(want, rel=2e-3), h
    assert on[13] / off[13] > 1.0005                                # it moves the result, so the test means something


def test_a_transformer_drawn_with_xrconst_keeps_opendss_own_rule(client, quiet):
    off, _ = _volts(client, quiet)
    on, _ = _volts(client, quiet, trafo={'XRConst': 'Yes'}, skinEffect='true')
    for h in ORDERS:
        assert on[h] / off[h] == pytest.approx(_z(h, 0.2, xrconst=True) / _z(h, 0.2, skin=False), rel=2e-3), h


def test_it_is_off_unless_asked_for(client, quiet):
    plain, meta = _volts(client, quiet)
    off, _ = _volts(client, quiet, skinEffect='false', transformerEddyPercent='20')
    assert meta['skinEffect'] is False and 'transformerEddyPercent' not in meta
    assert off == plain


def test_solving_each_order_on_its_own_changes_nothing_by_itself(client, quiet, monkeypatch):
    plain, _ = _volts(client, quiet)
    monkeypatch.setattr(od, '_harmonic_line_r', lambda h, cable: 1.0)
    monkeypatch.setattr(od, '_harmonic_transformer_r', lambda h, eddy: 1.0)
    alone, _ = _volts(client, quiet, skinEffect=True)
    assert alone == pytest.approx(plain, rel=1e-6)


@pytest.mark.parametrize('h, cable', [(1, True), (1, False)])
def test_the_rules_are_one_at_the_fundamental(h, cable):
    assert od._harmonic_line_r(h, cable) == pytest.approx(1.0) and od._harmonic_transformer_r(h, 20.0) == pytest.approx(1.0)


@pytest.mark.parametrize('share', ['-1', '101', 'x', 'nan'])
def test_a_share_outside_0_to_100_is_refused(client, quiet, share):
    with pytest.raises(AssertionError, match='eddy-loss share'):
        _volts(client, quiet, skinEffect=True, transformerEddyPercent=share)


def test_a_resonance_is_named_and_nothing_else(client, quiet):
    """The capacitor bank resonates with the transformer and grid near one of the orders; without it nothing is said."""
    def study(q_mvar):
        net = {'0': {**STUDY, 'neglectLoadY': False}, '1': _bus('h', 20), '2': _bus('a', 0.4), '3': _bus('b', 0.4),
               '4': {**LINE, 'c_nf_per_km': '1', 'c0_nf_per_km': '1'}, '5': {**LOAD, 'p_mw': '0.05', 'q_mvar': '0', 'spectrum': 'defaultload'},
               '6': {**GRID, 'bus': 'h', 's_sc_max_mva': '100000', 's_sc_min_mva': '100000'}, '7': dict(TRAFO)}
        if q_mvar:
            net['8'] = {'typ': 'Capacitor0', 'name': 'c', 'id': 'cell-c', 'userFriendlyName': 'C', 'bus': 'a', 'q_mvar': str(q_mvar),
                        'loss_factor': '0', 'vn_kv': '0.4', 'step': '1', 'max_step': '1', 'in_service': 'true'}
        return _post(client, quiet, net)
    plain = study(0)
    assert plain['harmonic_analysis']['resonances'] == [] and not any('resonance' in w for w in plain.get('warnings') or [])
    # Its order is sqrt(S_sc / Q): the transformer gives 1 / 0.06 = 16.7 MVA at 0.4 kV.
    near = study(16.7 / 7.3 ** 2)
    assert [r['order'] for r in near['harmonic_analysis']['resonances']] == [7]
    assert sum('Near a resonance: order 7' in w for w in near['warnings']) == 1
