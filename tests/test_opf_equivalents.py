"""
Elements pandapower's OPF reads past (opf_equivalents.py).

Fed by one grid, a network leaves the OPF nothing to dispatch: it has to give the load flow's answer. It did not with an
asymmetric load, an asymmetric static generator or an extended ward on the network. The multivoltage example has two
extended wards; the frontend left them out of its request, and 40 MW of its demand with them.
"""
import copy
import gzip
import json
import os

import pandapower as pp
import pytest

import opf_equivalents

HERE = os.path.dirname(os.path.abspath(__file__))
WARDS = [
    dict(typ='Extended Ward0', name='cell:w0', id='w0', bus='cell:kGttF-R99Y4PnLmRQpWG-316', ps_mw='23.942', qs_mvar='-12.24187',
         pz_mw='2.814571', qz_mvar='0', r_ohm='0', x_ohm='12.18951', vm_pu='1.02616', in_service='true'),
    dict(typ='Extended Ward1', name='cell:w1', id='w1', bus='cell:kGttF-R99Y4PnLmRQpWG-312', ps_mw='3.776', qs_mvar='-7.769979',
         pz_mw='9.174917', qz_mvar='0', r_ohm='0', x_ohm='50.56217', vm_pu='1.024001', in_service='true'),
]

ELEMENTS = {
    'asymmetric load': lambda n: pp.create_asymmetric_load(n, 1, p_a_mw=3, p_b_mw=5, p_c_mw=2, q_a_mvar=1, q_b_mvar=2, q_c_mvar=0,
                                                           scaling=0.8, name='al'),
    'asymmetric sgen': lambda n: pp.create_asymmetric_sgen(n, 1, p_a_mw=3, p_b_mw=5, p_c_mw=2, q_a_mvar=1, scaling=0.8, name='ag'),
    'extended ward': lambda n: pp.create_xward(n, 1, 8, 2, 2, 1, 0.5, 12, 1.02, name='xw'),
    'ward': lambda n: pp.create_ward(n, 1, 8, 2, 2, 1, name='w'),
    'impedance': lambda n: pp.create_impedance(n, 0, 2, .01, .05, 100, name='z'),
    'impedance on a base below its flow': lambda n: pp.create_impedance(n, 0, 2, .0001, .0005, 1, name='z'),
}


def _net():
    n = pp.create_empty_network()
    a, b, c = (pp.create_bus(n, 110, min_vm_pu=.8, max_vm_pu=1.2) for _ in range(3))
    pp.create_ext_grid(n, a, vm_pu=1.01)
    pp.create_load(n, c, 20, 5)
    for x, y in ((a, b), (b, c)):
        pp.create_line_from_parameters(n, x, y, 20, .1, .4, 9, 1)
    pp.create_poly_cost(n, 0, 'ext_grid', 1)
    return n


def _solve(n):
    said = []
    lf = copy.deepcopy(n)
    pp.runpp(lf)
    parts = opf_equivalents.replace_unmodelled(n, lambda net, m: said.append(m))
    pp.runopp(n, delta=1e-10)
    opf_equivalents.drop_parts(n, parts)
    return lf, n, said


@pytest.mark.parametrize('name', ELEMENTS)
def test_opf_gives_the_load_flow_where_nothing_can_be_dispatched(name):
    n = _net()
    ELEMENTS[name](n)
    lf, opf, said = _solve(n)
    assert not said
    assert list(opf.res_bus.index) == list(lf.res_bus.index)            # none of the added parts in the results
    assert list(opf.res_load.index) == list(lf.res_load.index) and opf.res_gen.empty
    for col, tol in (('vm_pu', 1e-6), ('va_degree', 1e-5)):
        assert opf.res_bus[col].tolist() == pytest.approx(lf.res_bus[col].tolist(), abs=tol)
    for col in ('p_mw', 'q_mvar'):
        assert opf.res_ext_grid.at[0, col] == pytest.approx(lf.res_ext_grid.at[0, col], abs=1e-3)


@pytest.mark.parametrize('name', ['asymmetric load', 'asymmetric sgen', 'extended ward'])
def test_out_of_service_adds_nothing(name):
    n = _net()
    ELEMENTS[name](n)
    for table in ('asymmetric_load', 'asymmetric_sgen', 'xward'):
        n[table]['in_service'] = False
    assert opf_equivalents.replace_unmodelled(n, None) == {'bus': [], 'gen': [], 'load': []}
    assert len(n.bus) == 3 and len(n.load) == 1 and n.gen.empty


def test_an_extended_ward_leaves_the_other_generators_dispatchable():
    n = _net()
    pp.create_gen(n, 2, 5, vm_pu=1.0, min_p_mw=0, max_p_mw=30)
    pp.create_poly_cost(n, 0, 'gen', 0.5)
    ELEMENTS['extended ward'](n)
    opf_equivalents.replace_unmodelled(n, None)
    assert n.gen['controllable'].tolist() == [True, False]
    pp.runopp(n)
    assert n.res_gen.at[0, 'p_mw'] == pytest.approx(30, abs=1e-2)       # the cheaper one, to its limit
    assert n.res_gen.at[1, 'p_mw'] == pytest.approx(0, abs=1e-6)


def test_facts_are_said_to_be_left_out():
    n = _net()
    pp.create_svc(n, 1, 1, -10, 1.02, 130, name='cell:s1')
    pp.create_ssc(n, 1, 0, 5, 1.02, name='cell:s2', in_service=False)
    n.user_friendly_names = {'cell:s1': 'SVC north'}
    said = []
    opf_equivalents.replace_unmodelled(n, lambda net, m: said.append(m))
    assert len(said) == 1 and 'SVC SVC north' in said[0] and 's2' not in said[0]


def test_multivoltage_with_its_extended_wards(client, quiet):
    with gzip.open(os.path.join(HERE, 'reference', 'multivoltage.opf_payload.json.gz'), 'rt', encoding='utf-8') as fh:
        p = json.load(fh)

    def cost(q):
        with quiet():
            out = json.loads(client.post('/', json=q).get_data(as_text=True))
        assert out.get('opf_converged'), str(out)[:400]
        return out
    without = cost(p)
    for i, w in enumerate(WARDS):
        p[str(900 + i)] = w
    out = cost(p)
    assert without['total_cost'] == pytest.approx(8084.02, abs=0.5)
    assert out['total_cost'] == pytest.approx(10125.08, abs=0.5)   # each ward drawn as a load, a shunt and a 0 MW generator behind a line
    assert len(out['busbars']) == len(without['busbars']) and len(out['generators']) == len(without['generators'])
    assert len(out['loads']) == len(without['loads'])


def test_the_diagram_s_facts_are_named_by_their_labels(client, quiet):
    with gzip.open(os.path.join(HERE, 'reference', 'multivoltage.opf_payload.json.gz'), 'rt', encoding='utf-8') as fh:
        p = json.load(fh)
    angles = dict(x_l_ohm='1', x_cvar_ohm='-10', thyristor_firing_angle_degree='130', controllable='true',
                  min_angle_degree='90', max_angle_degree='180')
    p['900'] = dict(typ='SVC0', name='cell:s', id='s', bus=WARDS[0]['bus'], userFriendlyName='SVC north', set_vm_pu='1.02', **angles)
    p['901'] = dict(typ='TCSC1', name='cell:t', id='t', busFrom=WARDS[0]['bus'], busTo=WARDS[1]['bus'], userFriendlyName='TCSC east',
                    set_p_to_mw='5', **angles)
    p['902'] = dict(typ='SSC2', name='cell:c', id='c', bus=WARDS[1]['bus'], userFriendlyName='SSC west', r_ohm='0', x_ohm='5',
                    set_vm_pu='1.02', vm_internal_pu='1.02', va_internal_degree='0', controllable='true')
    with quiet():
        out = json.loads(client.post('/', json=p).get_data(as_text=True))
    said = ' '.join(out['warnings'])
    assert out['total_cost'] == pytest.approx(8084.02, abs=0.5)
    assert all(label in said for label in ('SVC SVC north', 'TCSC TCSC east', 'SSC SSC west')) and 'cell:' not in said
