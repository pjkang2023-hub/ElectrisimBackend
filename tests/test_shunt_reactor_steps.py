"""
A shunt reactor's step without its characteristic table: 0 off, s times q_mvar at step s, in pandapower, OpenDSS and
ANDES alike. The dialog saves a step 0 row in both tables even when they are off, and each step was then taken one
higher: the offshore wind template's 130 Mvar reactor drew 260 (25 Dec 2026).
"""
import json

import pytest

import andes_electrisim
from test_opendss_switches_and_limits import OPENDSS, PANDAPOWER, _ring
from test_pcs import _post

SAVED = {'step_dependency_table': 'false', 'shunt_characteristic_table_json': '[{"step":0,"p_mw":0,"q_mvar":0}]',
         'line_flow_step_control': 'false', 'line_flow_step_table_json': '[{"p_mw_min":0,"p_mw_max":100,"step":0}]'}
REACTOR = {'typ': 'Shunt Reactor0', 'name': 'sh', 'id': 'cell-sh', 'userFriendlyName': 'SH', 'bus': 'b', 'p_mw': '0',
           'q_mvar': '2', 'vn_kv': '20', 'step': '1', 'max_step': '3', 'in_service': 'true'}
STUDIES = {'pandapower': {**PANDAPOWER, 'run_control_shunt': 'true'}, 'opendss': OPENDSS}
# Any P on the line a-b, both ways: step 2. b draws 2 MW, under 100.
BANDS = {**SAVED, 'line_flow_step_control': 'true', 'line_flow_reference_line_id': 'cell-ab',
         'line_flow_step_table_json': '[{"p_mw_min":0,"p_mw_max":100,"step":2},{"p_mw_min":100,"p_mw_max":200,"step":0}]'}


def _shunt(client, quiet, study, **more):
    """The reactor's Mvar at 1 pu, and its bus's voltage."""
    out = _post(client, quiet, _ring(STUDIES[study], {**REACTOR, **more}))
    row = out['shunts'][0]
    v = next(b['vm_pu'] for b in out['busbars'] if b['name'] == 'b')
    return float(row['q_mvar']) / v ** 2, v


@pytest.mark.parametrize('tables', [{}, SAVED], ids=['no rows', 'the rows the dialog saves'])
@pytest.mark.parametrize('step, want', [('0', 0.0), ('1', 2.0), ('2', 4.0), ('', 2.0), (None, 2.0)])
@pytest.mark.parametrize('study', STUDIES)
def test_it_draws_its_rating_times_its_step(client, quiet, study, step, want, tables):
    assert _shunt(client, quiet, study, step=step, **tables)[0] == pytest.approx(want, abs=2e-3)


@pytest.mark.parametrize('step', ['0', '1', '3'])
def test_andes_draws_the_same(step):
    assert andes_electrisim._shunt_draw({**REACTOR, **SAVED, 'step': step}, 'Shunt Reactor0', 20.0) == (0.0, 2.0 * int(step), 20.0)


@pytest.mark.parametrize('study', STUDIES)
def test_on_its_table_it_draws_its_steps_row(client, quiet, study):
    table = {'step_dependency_table': 'true', 'shunt_characteristic_table_json': json.dumps(
        [{'step': 0, 'p_mw': 0, 'q_mvar': 0.5}, {'step': 1, 'p_mw': 0, 'q_mvar': 1.5}, {'step': 2, 'p_mw': 0, 'q_mvar': 3.5}])}
    for step, want in (('0', 0.5), ('1', 1.5), ('2', 3.5)):
        assert _shunt(client, quiet, study, **table, step=step)[0] == pytest.approx(want, abs=2e-3)


@pytest.mark.parametrize('step', ['0', '1'])
@pytest.mark.parametrize('study', STUDIES)
def test_the_line_flow_control_sets_the_bands_step(client, quiet, study, step):
    assert _shunt(client, quiet, study, **{**BANDS, 'step': step})[0] == pytest.approx(4.0, abs=2e-3)


@pytest.mark.parametrize('q', ['2', '-2'])
@pytest.mark.parametrize('study', STUDIES)
def test_the_voltage_control_steps_from_off_and_to_off(client, quiet, study, q):
    control = {**SAVED, 'q_mvar': q, 'discrete_shunt_control': 'true', 'shunt_control_tol': '0.001'}
    low, high = ('0.5', '1.5') if q == '2' else ('1.5', '0.5')           # a reactor on lowers the voltage, a capacitor raises it
    assert _shunt(client, quiet, study, **control, step='0', vm_set_pu=low)[0] == pytest.approx(3 * float(q), abs=5e-3)
    assert _shunt(client, quiet, study, **control, step='2', vm_set_pu=high)[0] == pytest.approx(0.0, abs=2e-3)
