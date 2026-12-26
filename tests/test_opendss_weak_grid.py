"""
An external grid below about 150 MVA in the OpenDSS studies. The circuit was made with the grid's three-phase power alone;
OpenDSS put its own 2,100 MVA single-phase power beside it, found no real R0 and refused the study: 'cannot calculate a
real-valued R0; check the Vsource/Circuit definitions' (26 Dec 2026).
"""
import json
import math

import pytest

import opendss_electrisim as od
from test_harmonic_skin_effect import STUDY
from test_opendss_fault_type import _ka
from test_pcs import GRID, LOAD, _bus, _post

FLOW = {k: v for k, v in STUDY.items() if k not in ('analysisType', 'harmonics', 'neglectLoadY')}
STRENGTHS = [1, 10, 100, 150, 300, 10000]


def _grid(s_max, s_min=None, **fields):
    return {**GRID, 's_sc_max_mva': str(s_max), 's_sc_min_mva': str(s_max if s_min is None else s_min), **fields}


def _loaded(grid, study=FLOW, **load):
    return {'0': study, '1': _bus('a', 20), '2': grid, '3': {**LOAD, 'bus': 'a', **load}}


def _drop(s_sc, rx, s_load):
    """The bus voltage (pu) of a load (MVA) behind a grid's impedance."""
    z = complex(rx, 1) / math.hypot(rx, 1) / s_sc
    v = 1.0
    for _ in range(200):
        v = 1 - z * (s_load / v).conjugate()
    return abs(v)


@pytest.mark.parametrize('rx', [0.1, 0])
@pytest.mark.parametrize('s_sc', STRENGTHS)
def test_a_load_behind_a_weak_grid(client, quiet, s_sc, rx):
    load = complex(0.05, 0.02) * s_sc
    result = _post(client, quiet, _loaded(_grid(s_sc, rx_max=str(rx)), p_mw=str(load.real), q_mvar=str(load.imag)))
    # Without R/X, OpenDSS's own X1/R1 = 4.
    assert result['busbars'][0]['vm_pu'] == pytest.approx(_drop(s_sc, rx or 0.25, load), abs=2e-4)


@pytest.mark.parametrize('s_min', ['0', '', '5', '20'])
def test_the_minimum_power_may_be_missing_or_above_the_maximum(client, quiet, s_min):
    for rx in ('0.1', '0'):
        result = _post(client, quiet, _loaded(_grid(10, s_min, rx_max=rx), p_mw='0.5', q_mvar='0.2'))
        assert result['busbars'][0]['vm_pu'] == pytest.approx(_drop(10, float(rx) or 0.25, 0.5 + 0.2j), abs=2e-4)


@pytest.mark.parametrize('s_sc', [1, 10, 100])
def test_faults_on_a_weak_grid(client, quiet, s_sc):
    rows = [_bus('a', 20), _grid(s_sc)]
    z1 = complex(0.1, 1) / math.hypot(0.1, 1) * 400 / s_sc
    z0 = complex(0.1, 1) * z1.imag
    v = 20 / math.sqrt(3)
    for fault, want in (('3ph', v / abs(z1)), ('2ph', 20 / abs(2 * z1)), ('1ph', 3 * v / abs(2 * z1 + z0))):
        assert _ka(client, quiet, rows, fault)['a'] == pytest.approx(want, rel=2e-3), fault


def test_harmonic_voltages_follow_the_grids_strength(client, quiet):
    def volts(s_sc):
        result = _post(client, quiet, _loaded(_grid(s_sc), STUDY, p_mw='0.05', q_mvar='0', spectrum='defaultload'))
        return {h: v for h, v in result['busbars'][0]['harmonic_voltages_kv'].items() if int(h) > 1}
    weak, strong = volts(50), volts(500)
    assert weak and all(weak[h] == pytest.approx(10 * strong[h], rel=0.01) for h in weak)


@pytest.mark.parametrize('s_max, s_min, mvasc1', [('100', '80', '80'), ('100', '0', '100'), ('100', '250', '100')])
def test_the_single_phase_power_is_always_given_and_no_larger(s_max, s_min, mvasc1):
    suffix = od._ext_grid_vsource_impedance({'s_sc_max_mva': s_max, 's_sc_min_mva': s_min}, 20)[1]
    assert suffix.split() == ['Mvasc3=100', f'Mvasc1={mvasc1}']


def test_a_weak_single_phase_source(client, quiet):
    source = {**_grid(10), 'typ': 'Source 1ph0', 'phase': 'A', 'conn': 'LN'}
    request = {'0': FLOW, '1': _bus('a', 20), '2': source}
    with quiet():
        result = json.loads(client.post('/', json=request).get_data(as_text=True))
    assert 'real-valued R0' not in str(result.get('error')) and not result.get('error'), result.get('error')
