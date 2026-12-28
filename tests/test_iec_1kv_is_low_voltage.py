"""IEC 60909-0, table 1: low voltage is 100 V to 1000 V, 1 kV included. pandapower stopped just below it."""
import math

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.shortcircuit as sc
import pytest
from pandapower.pypower.idx_bus_sc import C_MAX, C_MIN

import pandapower_electrisim as pe  # noqa: F401 - installs the correction
import sc_low_voltage


def _net(vn, rx=0.1, neutral=0.0):
    """A strong 20 kV grid, a transformer and a line: the fault at its end is set by c and the two impedances."""
    net = pp.create_empty_network()
    a, b, c = pp.create_bus(net, 20.0), pp.create_bus(net, vn), pp.create_bus(net, vn)
    pp.create_ext_grid(net, a, s_sc_max_mva=1e7, s_sc_min_mva=1e7, rx_max=0.1, rx_min=0.1,
                       x0x_max=1.0, r0x0_max=0.1, x0x_min=1.0, r0x0_min=0.1)
    pp.create_transformer_from_parameters(net, a, b, 1.0, 20.0, vn, 6.0 * rx, 6.0, 0.0, 0.0, vector_group='Dyn', vk0_percent=6.0,
                                          vkr0_percent=6.0 * rx, mag0_percent=100, mag0_rx=0, si0_hv_partial=0.9,
                                          rn_ohm=neutral, xn_ohm=0.0)
    pp.create_line_from_parameters(net, b, c, 1.0, 0.02, 0.05, 0.0, 1.0, endtemp_degree=20.0,
                                      r0_ohm_per_km=0.08, x0_ohm_per_km=0.2, c0_nf_per_km=0.0)
    return net


def _hand(vn, c, lv_tol):
    x_t = math.sqrt(1 - 0.01) * 0.06
    cmax = 1.05 if lv_tol == 6 else 1.1
    k_t = 0.95 * cmax / (1 + 0.6 * x_t)
    return c * vn / math.sqrt(3) / abs(complex(0.006, x_t) * vn ** 2 * k_t + complex(0.02, 0.05) + c * vn ** 2 / 1e7)


@pytest.mark.parametrize('case,lv_tol,c', [('max', 6, 1.05), ('max', 10, 1.10), ('min', 6, 0.95), ('min', 10, 0.95)])
def test_1kv_takes_the_low_voltage_factors(case, lv_tol, c):
    net = _net(1.0)
    sc.calc_sc(net, case=case, lv_tol_percent=lv_tol)
    ours = net.res_bus_sc.ikss_ka[2]
    if case == 'max':                                            # by hand; the minimum against a bus just below 1 kV
        assert ours == pytest.approx(_hand(1.0, c, lv_tol), rel=1e-4)
    below = _net(0.9999999)
    sc.calc_sc(below, case=case, lv_tol_percent=lv_tol)
    assert ours == pytest.approx(below.res_bus_sc.ikss_ka[2], rel=1e-5)
    assert (net.bus.vn_kv == [20.0, 1.0, 1.0]).all() and net._ppc['bus'][:, 9].max() == 20.0
    assert 1.0 in net._ppc['bus'][:, 9]                          # shown as below 1 kV to that function only


def test_the_peak_factor_limit_of_method_b():
    """1.8 up to 1 kV, 2.0 above it."""
    kappa = {}
    for vn in (1.0, 1.001):
        net = _net(vn, rx=0.001)
        net.line[['r_ohm_per_km']] = 1e-5
        sc.calc_sc(net, ip=True, kappa_method='B', topology='meshed')
        kappa[vn] = net.res_bus_sc.ip_ka[2] / net.res_bus_sc.ikss_ka[2] / math.sqrt(2)
    assert kappa[1.0] == pytest.approx(1.8, abs=1e-9)
    assert kappa[1.001] > 1.9


def test_above_1kv_stays_medium_voltage():
    net = _net(1.001)
    sc.calc_sc(net, lv_tol_percent=6)
    assert np.allclose(net._ppc['bus'][:3, [C_MAX, C_MIN]], [1.1, 1.0])


def test_a_network_without_a_1kv_bus_is_computed_as_before():
    from pandapower import build_bus
    ours, net = build_bus._add_c_to_ppc, pn.mv_oberrhein()
    net.ext_grid['s_sc_max_mva'], net.ext_grid['rx_max'] = 1000.0, 0.1
    net.line['endtemp_degree'], net.sgen['k'] = 80.0, 1.2
    sc.calc_sc(net, ip=True)
    got = net.res_bus_sc.to_numpy(float)
    build_bus._add_c_to_ppc = ours.__wrapped__
    try:
        sc.calc_sc(net, ip=True)
    finally:
        build_bus._add_c_to_ppc = ours
    assert np.array_equal(got, net.res_bus_sc.to_numpy(float), equal_nan=True)


@pytest.mark.parametrize('vn', [1.0, 0.69, 6.6])
def test_a_neutral_resistor_uses_the_same_factor_as_its_transformer(vn):
    """The resistor joins the zero sequence uncorrected: K_T's c_max has to be the one pandapower uses."""
    net = _net(vn, neutral=0.5)
    pe._electrisim_fold_neutral_impedance(net, 6)
    sc.calc_sc(net, fault='1ph', lv_tol_percent=6)
    c = 1.05 if vn <= 1.0 else 1.1
    k_t = 0.95 * c / (1 + 0.6 * math.sqrt(0.06 ** 2 - 0.006 ** 2))
    z = complex(0.006, math.sqrt(0.06 ** 2 - 0.006 ** 2)) * vn ** 2 * k_t
    assert net.res_bus_sc.ikss_ka[1] == pytest.approx(math.sqrt(3) * c * vn / abs(3 * z + 3 * 0.5), rel=2e-3)


def test_the_exported_script_gives_the_same_on_pandapower_alone(monkeypatch):
    from pandapower import build_bus
    from pandapower.shortcircuit import kappa

    def ikss():
        net = _net(1.0)
        sc.calc_sc(net, lv_tol_percent=6, ip=True, kappa_method='B', topology='meshed')
        return net.res_bus_sc[['ikss_ka', 'ip_ka']].to_numpy(float)

    ours = ikss()
    monkeypatch.setattr(build_bus, '_add_c_to_ppc', build_bus._add_c_to_ppc.__wrapped__)
    monkeypatch.setattr(kappa, '_kappa_method_b', kappa._kappa_method_b.__wrapped__)
    plain = ikss()
    exec('\n'.join(sc_low_voltage.EXPORT_LINES), {})            # monkeypatch puts ours back afterwards
    assert abs(plain[2, 0] / ours[2, 0] - 1) > 0.005
    assert np.allclose(ikss(), ours, rtol=1e-9)


def test_installing_twice_changes_nothing():
    from pandapower import build_bus
    from pandapower.shortcircuit import kappa
    first = build_bus._add_c_to_ppc, kappa._kappa_method_b
    sc_low_voltage.install()
    assert (build_bus._add_c_to_ppc, kappa._kappa_method_b) == first
