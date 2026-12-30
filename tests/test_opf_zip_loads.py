"""
Constant-impedance and constant-current loads in the OPF (opf_zip_loads.py).

pandapower's OPF drew such a load's power at 1 pu whatever the voltage: 5 MW for a constant-impedance load that the load flow
has at 4.55 MW. With nothing to dispatch the OPF has to give the load flow's answer; with something to dispatch, the load flow
has to confirm its solution, and no neighbouring dispatch may be cheaper.
"""
import copy
import gzip
import json
import os

import pandapower as pp
import pytest

import opf_zip_loads
import pf_zip_loads

HERE = os.path.dirname(os.path.abspath(__file__))
pf_zip_loads.install()
SHARES = {'impedance': (100, 100, 0, 0), 'current': (0, 0, 100, 100), 'mixed': (30, 60, 50, 10), 'part': (20, 20, 30, 30)}


def _load(n, bus, p, q, z_p, z_q, i_p, i_q, **more):
    return pp.create_load(n, bus, p, q, const_z_p_percent=z_p, const_z_q_percent=z_q, const_i_p_percent=i_p,
                          const_i_q_percent=i_q, **more)


def _net():
    n = pp.create_empty_network()
    a, b, c = (pp.create_bus(n, 20, min_vm_pu=.8, max_vm_pu=1.1) for _ in range(3))
    pp.create_ext_grid(n, a, vm_pu=1.02)
    for x, y in ((a, b), (b, c)):
        pp.create_line_from_parameters(n, x, y, 8, .3, .35, 10, 9)
    pp.create_load(n, c, 3, 1, scaling=0.9)
    pp.create_poly_cost(n, 0, 'ext_grid', 50)
    return n


def _opf(n, **kw):
    said = []
    opf_zip_loads.solve(n, lambda: pp.runopp(n, delta=1e-12, **kw), lambda net, m: said.append(m))
    return said


def _same(opf, lf, tol=1e-4):
    assert opf.res_bus['vm_pu'].tolist() == pytest.approx(lf.res_bus['vm_pu'].tolist(), abs=1e-5)
    for table in ('res_ext_grid', 'res_load', 'res_bus'):
        assert list(opf[table].index) == list(lf[table].index)
        for col in ('p_mw', 'q_mvar'):
            assert opf[table][col].tolist() == pytest.approx(lf[table][col].tolist(), abs=tol), (table, col)


@pytest.mark.parametrize('shares', SHARES)
def test_opf_gives_the_load_flow_where_nothing_can_be_dispatched(shares):
    n = _net()
    _load(n, 1, 4, 1.5, *SHARES[shares], scaling=1.1)
    _load(n, 2, 5, 2, *SHARES[shares])
    lf = copy.deepcopy(n)
    pp.runpp(lf, max_iteration=200)
    drawn = n.load.copy()
    assert _opf(n) == []
    _same(n, lf)
    assert n.load[['p_mw', 'q_mvar', 'scaling']].equals(drawn[['p_mw', 'q_mvar', 'scaling']])
    assert n.shunt.empty and n.res_shunt.empty


@pytest.mark.parametrize('shares', SHARES)
def test_the_dispatch_is_the_load_flow_s_and_the_cheapest(shares):
    n = _net()
    _load(n, 1, 4, 1.5, *SHARES[shares])
    _load(n, 2, 5, 2, *SHARES[shares])
    pp.create_gen(n, 2, 2, vm_pu=1.0, min_p_mw=0, max_p_mw=4, min_q_mvar=-6, max_q_mvar=6)
    pp.create_poly_cost(n, 0, 'gen', 45, cp2_eur_per_mw2=2)         # dearer than the grid within its range: an inner optimum
    n.bus['min_vm_pu'] = .95
    assert _opf(n) == []

    def cost(p, v):
        m = copy.deepcopy(n)
        m.gen['p_mw'], m.gen['vm_pu'] = p, v
        pp.runpp(m, max_iteration=200)
        inside = m.res_bus['vm_pu'].between(.95 - 1e-6, 1.1 + 1e-6).all() and abs(m.res_gen.at[0, 'q_mvar']) <= 6
        return m, 50 * m.res_ext_grid.at[0, 'p_mw'] + 45 * p + 2 * p * p, inside
    p, v = n.res_gen.at[0, 'p_mw'], n.res_gen.at[0, 'vm_pu']
    lf, best, inside = cost(p, v)
    assert inside and best == pytest.approx(n.res_cost, abs=1e-2)
    _same(n, lf, 1e-3)
    others = [cost(p + dp, v + dv) for dp in (-.3, 0, .3) for dv in (-.004, 0, .004) if dp or dv]
    dearer = [c - best for _, c, ok in others if ok]
    assert len(dearer) >= 4 and min(dearer) > 0


def test_a_dispatched_load_keeps_the_power_it_is_given():
    n = _net()
    _load(n, 1, 4, 1, 100, 100, 0, 0, controllable=True, min_p_mw=2, max_p_mw=4, min_q_mvar=1, max_q_mvar=1)
    n.load['controllable'] = [False, True]
    n.load.loc[0, ['min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar']] = 0
    _opf(n)
    assert n.res_load.at[1, 'p_mw'] == pytest.approx(2, abs=1e-3)       # the least it may take, not the least times V^2


def test_without_such_loads_the_problem_is_untouched():
    n = _net()
    _load(n, 1, 4, 1, 100, 100, 0, 0, in_service=False)
    seen = []
    opf_zip_loads.solve(n, lambda: seen.append((len(n.shunt), n.load.at[0, 'scaling'])), None)
    assert seen == [(0, 0.9)]


def test_the_network_is_put_back_when_there_is_no_solution():
    n = _net()
    _load(n, 2, 4, 1, 50, 50, 50, 50)
    n.bus['min_vm_pu'] = 1.09
    drawn = n.load.copy()
    with pytest.raises(pp.OPFNotConverged):
        _opf(n)
    assert n.load[['p_mw', 'q_mvar', 'scaling']].equals(drawn[['p_mw', 'q_mvar', 'scaling']]) and n.shunt.empty


def test_a_later_round_without_a_solution_says_so():
    n = _net()
    _load(n, 2, 5, 2, 0, 0, 100, 100)
    calls, said = [], []

    def run():
        calls.append(1)
        if len(calls) == 2:
            raise pp.OPFNotConverged('no')
        pp.runopp(n, delta=1e-12)
    opf_zip_loads.solve(n, run, lambda net, m: said.append(m))
    assert len(calls) == 3 and len(said) == 1 and 'constant-current' in said[0]
    v = n.res_bus.at[2, 'vm_pu']
    assert n.res_load.at[1, 'p_mw'] == pytest.approx(5 * v)


@pytest.mark.parametrize('z, i', [('100', '0'), ('0', '100')])
def test_through_the_app(client, quiet, z, i):
    with gzip.open(os.path.join(HERE, 'reference', 'multivoltage.opf_payload.json.gz'), 'rt', encoding='utf-8') as fh:
        p = json.load(fh)
    loads = [e for e in p.values() if isinstance(e, dict) and str(e.get('typ', '')).startswith('Load')]
    for e in loads:
        e['const_z_percent'], e['const_i_percent'] = z, i
    with quiet():
        out = json.loads(client.post('/', json=p).get_data(as_text=True))
    assert out.get('opf_converged'), str(out)[:400]
    v = {b['name']: b['vm_pu'] for b in out['busbars']}
    assert loads and len(out['loads']) == len(loads)
    share = 2 if z == '100' else 1
    drawn = sum(l['p_mw'] for l in out['loads'])
    full = {round(float(e['p_mw']) * float(e.get('scaling') or 1), 6): 1 for e in loads}
    big = max(full)
    got = [l['p_mw'] / big for l in out['loads'] if l['p_mw'] > .7 * big]
    assert got and all(any(g == pytest.approx(x ** share, abs=1e-6) for x in v.values()) for g in got)
    assert drawn < sum(float(e['p_mw']) for e in loads)
