"""
The IEC earth fault through a YNyn transformer with no zero-sequence magnetizing data. A new transformer has 0 for its
magnetizing impedance and for the HV side's share of its leakage; pandapower divides by both, and the study failed on
every network with one: 18 of the templates. 0 is no magnetizing branch, as the ANSI study reads it.
"""
import json
import math

import pytest

from test_iec_neutral_resistor import C_MAX, RX, S_SC, _bus, _grid, _k_t, _params, _trafo, _z
from test_line_z0_placeholder import ANSI

VN, SN, VK, VKR = 20.0, 40.0, 12.0, 0.5


def _run(client, quiet, study='iec', group='YNyn', **trafo):
    row = {**_trafo('hv', 'lv', 110, VN, SN, VK, VKR, group), **trafo}
    params = {**(_params() if study == 'iec' else ANSI), 'fault_type': '1ph'}
    rows = [params, _bus('hv', 110), _bus('lv', VN), _grid('hv', '3'), {k: v for k, v in row.items() if v is not None}]
    with quiet():
        out = json.loads(client.post('/', json={str(k): r for k, r in enumerate(rows)}).get_data(as_text=True))
    assert not out.get('error'), out.get('message')
    return {r['name']: float(r['ikss_ka' if study == 'iec' else 'i_first_sym_ka']) for r in out['busbars']}


NONE_ENTERED = [{'mag0_percent': '0', 'si0_hv_partial': '0'}, {'mag0_percent': None, 'si0_hv_partial': None},
                {'mag0_percent': '0', 'si0_hv_partial': '0', 'mag0_rx': '0'}, {'mag0_percent': '0', 'si0_hv_partial': '1'}]


@pytest.mark.parametrize('data', NONE_ENTERED)
def test_with_no_magnetizing_data_it_is_the_hand_calculation(client, quiet, data):
    x_grid = C_MAX * VN ** 2 / S_SC / math.hypot(1, RX)                        # referred to the LV side
    z1 = complex(RX, 1) * x_grid + _k_t(VK, VKR, C_MAX) * _z(VK, VKR, VN, SN)
    z0 = complex(0.1, 1) * 3 * x_grid + _k_t(VK, VKR, C_MAX) * _z(VK, VKR, VN, SN)
    want = math.sqrt(3) * C_MAX * VN / abs(2 * z1 + z0)
    assert _run(client, quiet, **data)['lv'] == pytest.approx(want, rel=1e-3)


def test_a_leakage_all_on_one_side_runs_with_a_magnetizing_impedance(client, quiet):
    middle = _run(client, quiet, mag0_percent='100', si0_hv_partial='0.5')
    for share in ('0', '1'):
        got = _run(client, quiet, mag0_percent='100', si0_hv_partial=share)
        assert got['lv'] == pytest.approx(middle['lv'], rel=0.02)


def test_entered_data_still_count(client, quiet):
    none, low = _run(client, quiet, mag0_percent='0'), _run(client, quiet, mag0_percent='1', si0_hv_partial='0.5')
    assert low['lv'] > 1.02 * none['lv']      # a low magnetizing impedance is another earth path


def test_ansi_is_the_same_with_nothing_entered_and_with_a_very_large_impedance(client, quiet):
    a = _run(client, quiet, 'ansi', mag0_percent='0', si0_hv_partial='0')
    b = _run(client, quiet, 'ansi', mag0_percent='1e10', si0_hv_partial='0.5')
    assert a['lv'] == pytest.approx(b['lv'], rel=1e-6)


def test_other_vector_groups_keep_their_data(client, quiet):
    from pandapower_electrisim import _electrisim_ynyn_magnetizing
    for group in ('Dyn', 'YNd', 'Yyn', 'YNy', None):
        row = {'vector_group': group, 'mag0_percent': 0.0, 'si0_hv_partial': 0.0}
        _electrisim_ynyn_magnetizing(row)
        assert row == {'vector_group': group, 'mag0_percent': 0.0, 'si0_hv_partial': 0.0}
