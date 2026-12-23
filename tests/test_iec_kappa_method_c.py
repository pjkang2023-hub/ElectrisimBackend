# -*- coding: utf-8 -*-
"""
IEC 60909 peak factor, method C (meshed networks): every reactance at the
equivalent frequency fc, the external grid's too. pandapower left a grid
given R/X 0 at 50 Hz, so on bess_overvoltage's 132 kV POC kappa came out
1.506 where ETAP and PSCAD give 1.447 (ip +4.1 %).

With all of a path's reactances scaled alike, R/X_c x fc/f is the path's own
R/X, so a grid behind two parallel lines gives the plain kappa of R/X.
"""
import math

import pandapower as pp
import pandapower.shortcircuit as sc
import pytest

import sc_current_sources

sc_current_sources.install()

S_SC = 2000.0                  # MVA
R_L, X_L = 0.12, 0.40          # ohm/km
KM = 30.0


def _net(f_hz, grid_rx):
    net = pp.create_empty_network(f_hz=f_hz)
    a = pp.create_bus(net, 132.0)
    b = pp.create_bus(net, 132.0)
    pp.create_ext_grid(net, a, s_sc_max_mva=S_SC, s_sc_min_mva=S_SC, rx_max=grid_rx, rx_min=grid_rx)
    for _ in range(2):          # two paths: meshed
        pp.create_line_from_parameters(net, a, b, KM, R_L, X_L, 0, 1.0)
    return net, b


def _hand_kappa(grid_rx):
    z_g = 1.1 * 132.0 ** 2 / S_SC
    x_g = z_g / math.sqrt(1 + grid_rx ** 2)
    r = grid_rx * x_g + R_L * KM / 2
    x = x_g + X_L * KM / 2
    return 1.02 + 0.98 * math.exp(-3 * r / x)


@pytest.mark.parametrize('f_hz', [50, 60])
@pytest.mark.parametrize('grid_rx', [0.0, 0.1])
def test_method_c_scales_the_grid_reactance(f_hz, grid_rx):
    net, b = _net(f_hz, grid_rx)
    sc.calc_sc(net, case='max', ip=True, topology='meshed', kappa_method='C')
    kappa = net.res_bus_sc.at[b, 'ip_ka'] / (math.sqrt(2) * net.res_bus_sc.at[b, 'ikss_ka'])
    assert kappa == pytest.approx(_hand_kappa(grid_rx), rel=1e-6)


def test_a_capacitor_susceptance_falls_with_frequency():
    import numpy as np
    import sc_kappa
    from pandapower.pypower.idx_bus import BS, GS
    bus = np.zeros((2, 13))
    bus[0, GS], bus[0, BS] = 0.0, 2.0          # a capacitor
    bus[1, GS], bus[1, BS] = 0.0, -5.0         # a pure reactance, X = 0.2
    sc_kappa.scale_shunts_to_fc(bus, 0.4)
    assert bus[0, BS] == pytest.approx(0.8)
    assert bus[1, BS] == pytest.approx(-1 / (0.2 * 0.4))
