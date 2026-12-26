"""
A transformer's charging (a negative i0_percent, MATPOWER's and PSS/E's b on a transformer) supplies reactive power.
pandapower dropped the sign and made it draw the same amount: 165 Mvar each way on the IEEE 118-bus system, where ETAP
and the published case300 solution showed the error (25 Dec 2026).
"""
import numpy as np
import pandapower as pp
import pytest

import pandapower_electrisim as pe
from test_harmonic_skin_effect import TRAFO, _volts
from test_pcs import GRID, LOAD, _bus, _post

FLOW = {'typ': 'PowerFlowPandaPower Parameters', 'frequency': '50', 'algorithm': 'nr', 'calculate_voltage_angles': 'auto',
        'initialization': 'auto', 'user_email': 't@t'}


def _net(i0, pfe=0.0, parallel=1):
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 345), pp.create_bus(net, 138)
    pp.create_ext_grid(net, a)
    pp.create_load(net, b, 200, 50)
    pp.create_transformer_from_parameters(net, a, b, sn_mva=500, vn_hv_kv=345, vn_lv_kv=138, vkr_percent=0.3, vk_percent=10,
                                          pfe_kw=pfe, i0_percent=i0, parallel=parallel)
    return net


def _pi_branch(b_mvar):
    """The same transformer as MATPOWER has it: r + jx with half the charging at each end. The grid's MW and Mvar, the load's pu."""
    r, x = 0.3 / 500, np.sqrt(10 ** 2 - 0.3 ** 2) / 500       # on 100 MVA
    y, half, v = 1 / complex(r, x), 1j * b_mvar / 200, 1.0 + 0j
    for _ in range(100):
        v = (y - np.conj((2 + 0.5j) / v)) / (y + half)
    s = 100 * np.conj((1 - v) * y + half)
    return s.real, s.imag, abs(v)


@pytest.mark.parametrize('i0', [-6.0, 6.0])
def test_it_solves_as_matpowers_branch(i0):
    net = _net(i0)
    pp.runpp(net, trafo_model='pi')
    p, q, v = _pi_branch(-i0 / 100 * 500)
    assert net.res_ext_grid.p_mw[0] == pytest.approx(p, abs=1e-5)
    assert net.res_ext_grid.q_mvar[0] == pytest.approx(q, abs=1e-5)
    assert net.res_bus.vm_pu[1] == pytest.approx(v, abs=1e-7)


@pytest.mark.parametrize('model', ['pi', 't'])
def test_its_size_is_what_it_was_and_its_sign_the_datas(model):
    q = {}
    for i0 in (-6.0, 0.0, 6.0):
        net = _net(i0, pfe=100.0, parallel=2)
        pp.runpp(net, trafo_model=model)
        q[i0] = net.res_ext_grid.q_mvar[0]
    assert q[6.0] - q[0.0] == pytest.approx(60, rel=0.03)      # two units of 30 Mvar
    assert q[0.0] - q[-6.0] == pytest.approx(60, rel=0.03)


def test_magnetising_current_is_exactly_pandapowers():
    import pandapower.build_branch as bb
    net = _net(0.5, pfe=100.0)
    v = np.array([138.0])
    patched, plain = bb._calc_y_from_dataframe, bb._calc_y_from_dataframe.__wrapped__
    for i0 in (0.5, 0.0, 0.01):                                # the last: less than the iron losses alone
        net.trafo.i0_percent = i0
        assert [x.tolist() for x in patched('pf', net.trafo, v, v, 100.0)] == [x.tolist() for x in plain('pf', net.trafo, v, v, 100.0)]


@pytest.mark.parametrize('side', ['hv', 'mv', 'lv'])
def test_a_three_winding_transformer_too(side):
    q = {}
    for i0 in (-2.0, 0.0, 2.0):
        net = pp.create_empty_network()
        h, m, l = (pp.create_bus(net, kv) for kv in (220, 110, 20))
        pp.create_ext_grid(net, h)
        pp.create_transformer3w_from_parameters(net, h, m, l, 220, 110, 20, 100, 100, 50, 10, 11, 9, 0.3, 0.3, 0.3, 0.0, i0)
        pp.runpp(net, trafo3w_losses=side)
        q[i0] = net.res_ext_grid.q_mvar[0]
    size = 1 if side == 'lv' else 2                            # 2 % of the winding's own rating
    assert q[2.0] - q[0.0] == pytest.approx(size, rel=0.03) and q[0.0] - q[-2.0] == pytest.approx(size, rel=0.03)


def _request(i0, **study):
    return {'0': {**FLOW, **study}, '1': _bus('h', 20), '2': _bus('a', 0.4), '3': {**GRID, 'bus': 'h'}, '4': {**LOAD, 'bus': 'a'},
            '5': {**TRAFO, 'i0_percent': str(i0)}}


def test_the_exported_script_gives_the_same(client, quiet):
    result = _post(client, quiet, _request(-5, exportPython=True))
    code = result.get('pandapower_python') or ''
    assert 'a transformer\'s charging' in code
    volts = next(b['vm_pu'] for b in result['busbars'] if b['name'] == 'a')
    for _ in range(2):                                         # twice in one session is the same
        space = {}
        with quiet():
            exec(compile(code, 'export.py', 'exec'), space)
        assert space['net'].res_bus.vm_pu.iloc[1] == pytest.approx(volts, abs=1e-6)
    assert 'charging' not in (_post(client, quiet, _request(5, exportPython=True)).get('pandapower_python') or '')


def test_a_harmonic_study_sees_a_capacitor(client, quiet):
    # Without load, the harmonic voltage at the transformer's LV side comes from the current through its reactance beside
    # its charging: X h in parallel with a capacitor of the charging's susceptance, which raises it as h grows.
    none, _ = _volts(client, quiet)
    less, _ = _volts(client, quiet, trafo={'i0_percent': '-5'})
    more, _ = _volts(client, quiet, trafo={'i0_percent': '5'})
    line = 0.008 / 0.4 ** 2                                    # pu on the transformer's 1 MVA
    x = np.sqrt(0.06 ** 2 - 0.01 ** 2)
    for h in none:
        z, zl = complex(0.01, h * x), complex(0.01 / 0.16, h * line)
        gain = lambda y: abs(zl + 1 / (1 / z + y)) / abs(zl + z)
        assert less[h] / none[h] == pytest.approx(gain(0.05j * h), rel=5e-3), h
        assert more[h] / none[h] == pytest.approx(gain(-0.05j / h), rel=5e-3), h
    assert less[13] / none[13] > 1.02
