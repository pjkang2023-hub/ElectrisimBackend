"""
IEC 60909's single-phase short circuit with full-converter current sources
(sc_current_sources): their share scaled by 3 Z(1) / (2 Z(1) + Z(0)) at the
fault, as pandapower 3.3 does not.
"""
import pandapower as pp
import pandapower.shortcircuit as sc
import pytest

import sc_current_sources

sc_current_sources.install()


def _grid(sgen=True, earthed=True):
    """A 110 kV grid, a 110/20 kV YNyn transformer (or YNd: no zero sequence at 20 kV), 2 km of cable, a 5 MVA inverter."""
    net = pp.create_empty_network()
    hv, mv, far = pp.create_bus(net, 110), pp.create_bus(net, 20), pp.create_bus(net, 20)
    pp.create_ext_grid(net, hv, s_sc_max_mva=2000, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
    pp.create_transformer_from_parameters(net, hv, mv, 40, 110, 20, 0.5, 12, 0, 0,
                                          vector_group='YNyn' if earthed else 'YNd', vk0_percent=12,
                                          vkr0_percent=0.5, mag0_percent=100, mag0_rx=0, si0_hv_partial=0.9)
    pp.create_line_from_parameters(net, mv, far, 2, 0.1, 0.12, 250, 0.4, r0_ohm_per_km=0.4, x0_ohm_per_km=0.36,
                                   c0_nf_per_km=250, endtemp_degree=80)
    pp.create_sgen(net, far, 4, sn_mva=5, k=1.2, in_service=sgen)
    return net, far


def _ik(net, bus, fault):
    sc.calc_sc(net, fault=fault, case='max', bus=bus, branch_results=False)
    return float(net.res_bus_sc.at[bus, 'ikss_ka'])


def test_the_current_source_share_of_an_earth_fault():
    """
    With the inverter, the earth fault grows by its three-phase share times
    3 |Z(1)| / |2 Z(1) + Z(0)| at the fault (pandapower 3.3 added it whole).
    """
    net, far = _grid()
    ik1, ik3 = _ik(net, far, '1ph'), _ik(net, far, '3ph')
    net0, _ = _grid(sgen=False)
    ik3_0, ik1_0 = _ik(net0, far, '3ph'), _ik(net0, far, '1ph')
    z1 = complex(net0.res_bus_sc.at[far, 'rk_ohm'], net0.res_bus_sc.at[far, 'xk_ohm'])
    z0 = complex(net0.res_bus_sc.at[far, 'rk0_ohm'], net0.res_bus_sc.at[far, 'xk0_ohm'])
    f = 3 * abs(z1) / abs(2 * z1 + z0)
    assert 0 < f < 1.5 and f != pytest.approx(1.0, abs=0.05)
    assert ik1 - ik1_0 == pytest.approx(f * (ik3 - ik3_0), rel=1e-3)


def test_no_earth_fault_share_without_a_zero_sequence_path():
    """
    Behind a YNd transformer the 20 kV side has no ground but its cable's
    capacitance: an earth fault there draws its 6 A, and the inverter adds
    next to nothing to it (pandapower 3.3 added its whole 0.17 kA).
    """
    net, far = _grid(earthed=False)
    with_inverter = _ik(net, far, '1ph')
    net.sgen.at[0, 'in_service'] = False
    without = _ik(net, far, '1ph')
    assert 0.003 < without < 0.01
    assert with_inverter == pytest.approx(without, abs=0.002)


def test_install_is_idempotent():
    import importlib
    calc = importlib.import_module('pandapower.shortcircuit.calc_sc')
    first = calc._calc_ikss_1ph
    sc_current_sources.install()
    assert calc._calc_ikss_1ph is first and getattr(first, '_electrisim_iec_current_sources', False)


# --- asynchronous static generators ---------------------------------------------------------------

def _bus_with(gen=False, **sgens):
    """A 20 kV bus on a grid through 2 km of cable, a synchronous generator there or not, and static generators by type."""
    net = pp.create_empty_network()
    g, b = pp.create_bus(net, 20), pp.create_bus(net, 20)
    pp.create_ext_grid(net, g, s_sc_max_mva=300, rx_max=0.1)
    pp.create_line_from_parameters(net, g, b, 2, 0.1, 0.12, 0, 0.4, endtemp_degree=80)
    if gen:
        pp.create_gen(net, b, 5, vn_kv=20, sn_mva=20, xdss_pu=0.2, cos_phi=0.8, rdss_ohm=0.1)
    for kind in sgens:
        pp.create_sgen(net, b, 4, sn_mva=5, k=1.2, rx=0.1, generator_type=kind, lrc_pu=5, max_ik_ka=1.0, kappa=1.5, current_source=False)
    return net, b


def _z(net, bus):
    sc.calc_sc(net, fault='3ph', case='max', bus=bus, branch_results=False)
    return complex(net.res_bus_sc.at[bus, 'rk_ohm'], net.res_bus_sc.at[bus, 'xk_ohm'])


@pytest.mark.parametrize('kind', ['async', 'async_doubly_fed'])
def test_an_async_unit_adds_to_the_generator_on_its_bus(kind):
    """Impedances in parallel at the fault: pandapower wrote the unit's over the generator's."""
    y = {(gen, unit): 1 / _z(*_bus_with(gen, **({kind: 1} if unit else {}))) for gen in (False, True) for unit in (False, True)}
    unit = y[False, True] - y[False, False]
    assert abs(unit) > 0.02
    assert abs((y[True, True] - y[True, False]) - unit) < 1e-6 * abs(unit)


def test_async_and_doubly_fed_units_on_one_bus_both_count():
    y0, a, d, both = (1 / _z(*_bus_with(False, **k)) for k in ({}, {'async': 1}, {'async_doubly_fed': 1}, {'async': 1, 'async_doubly_fed': 1}))
    assert abs((both - y0) - ((a - y0) + (d - y0))) < 1e-6 * abs(both)


@pytest.mark.parametrize('kind, flag, expected', [('async', 'false', False), ('async', False, False), ('async', 'true', True), ('async', True, True),
                                                  ('async_doubly_fed', 'false', False), ('async', None, True), ('current_source', 'false', True),
                                                  ('current_source', 'true', True), (None, 'false', True)])
def test_the_current_source_flag_as_the_drawing_sends_it(kind, flag, expected):
    """Text 'false' counted as true. A full converter stays a current source whatever its flag: many drawings carry 'false'."""
    import pandapower_electrisim as pe
    assert pe._electrisim_sgen_is_current_source({'generator_type': kind, 'current_source': flag}) is expected
