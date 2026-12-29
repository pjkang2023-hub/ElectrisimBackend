"""
Which of a generator's reactive limits are limits (gen_q_limits): equal ones are, and 0 / 0 is where another generator
on its bus has limits. Every equal pair was dropped, so the machine gave whatever its bus lacked (28 Dec 2026).
"""
import json

import pandapower as pp
import pytest

import gen_q_limits
import pandapower_electrisim as pe
import voltage_stability_electrisim as vs

STUDY = {'typ': 'ContingencyAnalysisPandaPower Parameters'}
ZERO = dict(id='', sn_mva='0', vn_kv='0', xdss_pu='0', rdss_ohm='0', cos_phi='0', pg_percent='0', power_station_trafo='0',
            scaling='1', controllable='true')


def _bus(n):
    return {'typ': f'Bus{n}', 'name': f'cell:b{n}', 'id': f'b{n}', 'userFriendlyName': f'Bus {n}', 'vn_kv': '110'}


def _gen(n, bus, low, high, **more):
    return {**ZERO, 'typ': 'Generator', 'name': f'cell:g{n}', 'id': f'g{n}', 'userFriendlyName': f'G{n}', 'bus': f'cell:b{bus}',
            'p_mw': '10', 'vm_pu': '1.0', 'min_q_mvar': low, 'max_q_mvar': high, **more}


def _drawn(*gens, study=STUDY):
    return {'p': study, **{f'b{n}': _bus(n) for n in (0, 1)}, **{g['id']: g for g in gens}}


def _net(in_data):
    net = pp.create_empty_network()
    buses = {f'cell:b{n}': pp.create_bus(net, 110, name=f'cell:b{n}', id=f'b{n}') for n in (0, 1)}
    pe.create_other_elements(in_data, net, 'p', buses)
    b0, b1 = buses.values()
    pp.create_ext_grid(net, b0, vm_pu=1.0, name='Grid', id='Grid')
    for n in ('L1', 'L2'):
        pp.create_line_from_parameters(net, b0, b1, 40, 0.12, 0.4, 9, 0.6, name=n, id=n)
    pp.create_load(net, b1, p_mw=60, q_mvar=30, name='Load', id='Load')
    return net


def _outage(net):
    result = json.loads(pe.contingency_analysis(net, {'element_type': 'line'}))
    assert result['summary']['q_limits_enforced'] is True
    return min(b['vm_pu'] for c in result['contingency_results'] for b in c['bus_results']), result


def test_equal_limits_other_than_zero_are_kept():
    limits, held, free = gen_q_limits.read(_drawn(_gen(1, 1, '5', '5'), _gen(2, 0, '-3.51', '-3.51')))
    assert limits == {'g1': (5.0, 5.0), 'g2': (-3.51, -3.51)} and not held and not free


def test_zero_is_a_limit_beside_a_generator_with_limits_only():
    drawn = _drawn(_gen(1, 1, '-5', '5'), _gen(2, 1, '0', '0'), _gen(3, 0, '0', '0'))
    limits, held, free = gen_q_limits.read(drawn)
    assert limits == {'g1': (-5.0, 5.0), 'g2': (0.0, 0.0)} and held == ['g2'] and free == ['g3']
    # An equal pair beside it counts too; an all-zero network has no limits.
    assert gen_q_limits.read(_drawn(_gen(1, 1, '5', '5'), _gen(2, 1, '0', '0')))[1] == ['g2']
    assert gen_q_limits.read(_drawn(_gen(1, 1, '0', '0'), _gen(2, 1, '0', '0'))) == ({}, [], ['g1', 'g2'])


@pytest.mark.parametrize('low, high', [(None, '5'), ('', ''), ('5', '-5'), ('nan', 'nan'), ('None', 'None')])
def test_missing_or_reversed_limits_are_none(low, high):
    assert gen_q_limits.read(_drawn(_gen(1, 1, low, high))) == ({}, [], [])


def test_an_outage_holds_a_generator_with_equal_limits_to_them():
    """At 5 / 5 it held 1.0 pu; now as at 4.9999 / 5."""
    v, _ = _outage(_net(_drawn(_gen(1, 1, '5', '5'))))
    near, _ = _outage(_net(_drawn(_gen(1, 1, '4.9999', '5'))))
    assert v < 0.99 and v == pytest.approx(near, abs=1e-5)


def test_an_outage_gets_nothing_from_a_generator_at_zero_beside_a_limited_one():
    v, result = _outage(_net(_drawn(_gen(1, 1, '-5', '5'), _gen(2, 1, '0', '0'))))
    near, _ = _outage(_net(_drawn(_gen(1, 1, '-5', '5'), _gen(2, 1, '-0.0001', '0.0001'))))
    assert v < 0.99 and v == pytest.approx(near, abs=1e-5)
    note, = [w for w in result['warnings'] if '0 / 0' in w]
    assert "1 taken as giving no reactive power" in note and "'G2' at bus 'Bus 1'" in note


def test_two_generators_with_equal_limits_give_both():
    """Neither has a range to share the bus's reactive power by."""
    v, _ = _outage(_net(_drawn(_gen(1, 1, '3', '3'), _gen(2, 1, '2', '2'))))
    one, _ = _outage(_net(_drawn(_gen(1, 1, '5', '5', p_mw='20'))))
    assert v == pytest.approx(one, abs=1e-6)


def test_zero_on_a_bus_of_its_own_is_free_and_said_so():
    v, result = _outage(_net(_drawn(_gen(1, 0, '-5', '5'), _gen(2, 1, '0', '0'))))
    assert v == pytest.approx(1.0, abs=1e-6)
    note, = [w for w in result['warnings'] if '0 / 0' in w]
    assert '1 taken as having no limits' in note and "'G2' at bus 'Bus 1'" in note


def test_no_word_where_no_generator_has_limits_or_the_study_holds_none():
    drawn = _drawn(_gen(1, 0, '-5', '5'), _gen(2, 1, '0', '0'))
    assert gen_q_limits.warning(drawn, STUDY)
    assert gen_q_limits.warning(drawn, {**STUDY, 'q_limits': 'false'}) is None
    assert gen_q_limits.warning(drawn, {'typ': 'ShortCircuitPandaPower Parameters'}) is None
    assert gen_q_limits.warning(_drawn(_gen(1, 0, '0', '0'), _gen(2, 1, '0', '0')), STUDY) is None


def test_the_voltage_stability_study_says_so_too():
    study = {'typ': 'VoltageStabilityPandaPower Parameters', 'curve': 'qv', 'qv_bus': 'cell:b1'}
    net = _net(_drawn(_gen(1, 0, '-5', '5'), _gen(2, 1, '0', '0'), study=study))
    assert any('0 / 0' in w for w in vs.study(net, study)['warnings'])


def test_the_load_flow_names_a_generator_past_equal_limits():
    def said(low, high):
        gen = {**_gen(1, 1, None, None), 'drawn_min_q_mvar': low, 'drawn_max_q_mvar': high}
        net = _net(_drawn(gen, study={'typ': 'PowerFlowPandaPower Parameters'}))
        pp.runpp(net)
        pe._electrisim_warn_generator_q(net)
        return [w for w in getattr(net, 'warnings', []) if 'reactive limits drawn' in w]
    assert len(said('1', '1')) == 1 and said('0', '0') == []
