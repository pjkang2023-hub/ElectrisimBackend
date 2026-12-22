"""
The OPF of a network that exports to the grid.

The PV 100MW template (templates/renewables), as the frontend sends it once its PV systems go to
pandapower as static generators: seven sgens give more than the load, so the external grid takes
power back. The drawing leaves the grid's P and Q limits at 0/0. Those used to become
[0, 1e6] MW, which held the slack at P >= 0 and the OPF did not converge. A degenerate range now
opens both ways, as the Q range always did, and the OPF settles at the load-flow point.
"""
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _payload(**ext_grid):
    with open(os.path.join(HERE, 'reference', 'pv_100mw.diagram_opf_payload.json'), encoding='utf-8') as fh:
        p = json.load(fh)
    for v in p.values():
        if isinstance(v, dict) and str(v.get('typ', '')).startswith('External Grid'):
            v.update(ext_grid)
    return p


def _run(client, quiet, p):
    with quiet():
        return json.loads(client.post('/', json=p).get_data(as_text=True))


def test_payload_has_the_seven_pv_sgens():
    p = _payload()
    assert sum(1 for v in p.values() if isinstance(v, dict) and v.get('typ') == 'Static Generator') == 7


@pytest.mark.parametrize('limits', [
    {},                                                    # as drawn: 0/0
    {'min_p_mw': '', 'max_p_mw': ''},                      # empty
    {'min_p_mw': 'nan', 'max_p_mw': 'nan'},                # NaN
    {'min_p_mw': '5', 'max_p_mw': '-5'},                   # inverted
])
def test_exporting_network_converges_at_the_load_flow_point(client, quiet, limits):
    out = _run(client, quiet, _payload(**limits))
    assert not out.get('error'), out
    eg = out['externalgrids']
    assert len(eg) == 1
    assert eg[0]['p_mw'] == pytest.approx(-2.2754, abs=2e-3)


def test_a_valid_user_range_is_kept(client, quiet):
    """An explicit range that forbids export is the user's to set: the OPF cannot meet it and says so."""
    out = _run(client, quiet, _payload(min_p_mw='0', max_p_mw='500'))
    assert out.get('error')


def test_a_valid_user_range_that_allows_export_converges(client, quiet):
    out = _run(client, quiet, _payload(min_p_mw='-10', max_p_mw='10'))
    assert not out.get('error'), out
    assert out['externalgrids'][0]['p_mw'] == pytest.approx(-2.2754, abs=2e-3)
