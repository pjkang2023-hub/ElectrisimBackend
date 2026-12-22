"""
Static generators the request marks ``controllable: false`` stay fixed in the OPF.

PV 100MW sends its seven PV systems as sgens with ``controllable: false`` and no cost. The backend
used to give every sgen without a cost a default 20 EUR/MWh, and then made every sgen with a cost
controllable with its Q limits widened. The PV units then supplied reactive power the request
never offered: ext grid Q -2.634 instead of the load flow's -2.4595 Mvar, voltages up to 1.031 pu,
and 7 x 7.04 EUR/h of PV cost in the total. With nothing else to dispatch, the OPF must land on the
load flow (plain pandapower, electrisim-bench/work/opf_pv100).

A unit marked not controllable is fixed whatever its cost (the owner's rule, 21 Dec 2026); a unit marked
controllable keeps its (default) cost and is dispatched. The requests are the PV 100MW OPF golden payload
captured at frontend 8ea57dac and case5's step0 OPF payload (ids normalised to saved cell ids).
"""
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _payload():
    with open(os.path.join(HERE, 'reference', 'pv_100mw.opf_payload_8ea57dac.json'), encoding='utf-8') as fh:
        return json.load(fh)


def _rows(p, typ):
    return [v for v in p.values() if isinstance(v, dict) and v.get('typ') == typ]


def _params(p):
    return next(v for v in p.values() if isinstance(v, dict) and 'Parameters' in str(v.get('typ', '')))


def _run(client, quiet, p):
    with quiet():
        out = json.loads(client.post('/', json=p).get_data(as_text=True))
    assert not out.get('error'), out
    return out


def test_fixed_pv_units_stay_fixed(client, quiet):
    p = _payload()
    assert {s['controllable'] for s in _rows(p, 'Static Generator')} == {'false'}
    assert not _params(p).get('sgen_cost_cp1')
    out = _run(client, quiet, p)
    eg = out['externalgrids'][0]
    # The load-flow point, as plain pandapower's runopp and runpp both give it.
    assert eg['p_mw'] == pytest.approx(-2.275418, abs=1e-5)
    assert eg['q_mvar'] == pytest.approx(-2.459476, abs=1e-4)
    sg = out['staticgenerators']
    assert len(sg) == 7
    assert all(s['q_mvar'] == pytest.approx(0.0, abs=1e-6) for s in sg)
    assert all(s['p_mw'] == pytest.approx(0.352, abs=1e-6) for s in sg)
    assert sum(s['gen_cost'] for s in sg) == pytest.approx(0.0, abs=1e-9)
    assert out['total_cost'] == pytest.approx(eg['gen_cost'], abs=1e-6)
    assert max(b['vm_pu'] for b in out['busbars']) == pytest.approx(1.02548, abs=1e-4)


def test_a_unit_with_its_own_cost_stays_fixed(client, quiet):
    """Owner's rule (21 Dec 2026): not controllable means fixed, whatever its cost."""
    p = _payload()
    first = _rows(p, 'Static Generator')[0]
    _params(p)['sgen_cost_cp1'] = {first['id']: 20}
    out = _run(client, quiet, p)
    by_id = {s['id']: s for s in out['staticgenerators']}
    assert by_id[first['id']]['p_mw'] == pytest.approx(0.352, abs=1e-6)
    assert all(s['q_mvar'] == pytest.approx(0.0, abs=1e-6) for s in by_id.values())
    assert out['externalgrids'][0]['q_mvar'] == pytest.approx(-2.459476, abs=1e-4)


def _case5():
    with open(os.path.join(HERE, 'reference', 'case5.opf_payload_step0.json'), encoding='utf-8') as fh:
        return json.load(fh)


def test_case5_costed_fixed_sgen_keeps_its_setpoint(client, quiet):
    """case5's static generator: controllable false, 15 EUR/MWh, setpoint 170 MW / 0 Mvar."""
    p = _case5()
    sg = _rows(p, 'Static Generator')
    assert len(sg) == 1 and sg[0]['controllable'] == 'false' and _params(p)['sgen_cost_cp1'].get(sg[0]['id']) == 15
    out = _run(client, quiet, p)
    s = out['staticgenerators'][0]
    assert s['p_mw'] == pytest.approx(170, abs=1e-6)
    assert s['q_mvar'] == pytest.approx(0.0, abs=1e-6)


def test_case5_generator_marked_not_controllable_keeps_its_setpoint(client, quiet):
    """The same rule for a generator: its P stays at the setpoint although it has a cost (10 EUR/MWh)."""
    p = _case5()
    gens = [v for v in p.values() if isinstance(v, dict) and v.get('typ') == 'Generator']
    cheap = next(g for g in gens if _params(p)['generator_cost_cp1'][g['id']] == 10)    # 466.51 MW, max 600
    free = _run(client, quiet, p)
    free_p = {g['id']: g['p_mw'] for g in free['generators']}[cheap['id']]
    assert abs(free_p - 466.51) > 1                                       # dispatched when controllable
    cheap['controllable'] = 'false'
    out = _run(client, quiet, p)
    assert {g['id']: g['p_mw'] for g in out['generators']}[cheap['id']] == pytest.approx(466.51, abs=1e-6)


def test_a_controllable_unit_without_a_cost_gets_the_default_cost(client, quiet):
    p = _payload()
    for s in _rows(p, 'Static Generator'):
        s['controllable'] = 'true'
    out = _run(client, quiet, p)
    assert {s['marginal_cost'] for s in out['staticgenerators']} == {20.0}


def test_a_unit_with_no_flag_is_fixed(client, quiet):
    """pandapower stores a missing flag as False, so no flag reads as 'not controllable'."""
    p = _payload()
    for s in _rows(p, 'Static Generator'):
        del s['controllable']
    out = _run(client, quiet, p)
    assert all(s['q_mvar'] == pytest.approx(0.0, abs=1e-6) for s in out['staticgenerators'])
    assert out['externalgrids'][0]['q_mvar'] == pytest.approx(-2.459476, abs=1e-4)
