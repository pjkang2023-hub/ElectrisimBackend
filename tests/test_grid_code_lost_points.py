"""
Grid-code P-Q points that have a load flow and were lost: a plant whose cables' own charging was taken for an
artefact, and a PCC away from the grid whose first load flow, with the grid at the voltage level itself, has none.
"""
import math

import pandapower as pp
import pandas as pd
import pytest

import grid_code_pq_electrisim as gc


def _plant(q_mvar, km=40.0):
    """A plant at the end of a line from the grid, drawing q_mvar."""
    net = pp.create_empty_network(f_hz=50)
    grid, pcc = pp.create_bus(net, 33), pp.create_bus(net, 33)
    pp.create_ext_grid(net, grid)
    pp.create_line_from_parameters(net, grid, pcc, km, 0.06, 0.4, 0.0, 1.0)
    pp.create_sgen(net, pcc, p_mw=0.0, q_mvar=-q_mvar)
    return net


def _hold(q_mvar, target):
    calls = []

    def run(v_grid):
        net = _plant(q_mvar)
        net.ext_grid['vm_pu'] = v_grid
        calls.append(v_grid)
        try:
            pp.runpp(net)
        except pp.LoadflowNotConverged:
            return None
        return net
    ctx = {'v_applied': target, 'pcc_bus_idx': 1, 'ext_grid_bus_idx': 0}
    return gc._pq_at_pcc_voltage(ctx, run, lambda n: n, 'min'), calls, ctx


def _grid_voltage(q_mvar, v_pcc):
    """|V_grid| for the PCC at v_pcc with the plant drawing q_mvar, by hand (33 kV, 40 km of 0.06 + j0.4 ohm/km)."""
    r, x = 40 * 0.06, 40 * 0.4
    v = v_pcc * 33.0
    return math.hypot(v + x * q_mvar / v, r * q_mvar / v) / 33.0


def test_a_level_whose_first_load_flow_has_no_solution_is_found():
    q = 15.0                                    # over V^2 / 4X at 0.90 pu (13.8 Mvar): none with the grid at 0.90
    net, calls, ctx = _hold(q, 0.90)
    assert calls[0] == 0.90 and len(calls) > 1
    assert net is not None
    assert net.res_bus.vm_pu[1] == pytest.approx(0.90, abs=gc._PQ_PCC_V_TOL)
    assert net.ext_grid.vm_pu[0] == pytest.approx(_grid_voltage(q, 0.90), abs=2e-3)
    assert ctx['v_grid_by_level'][(0.90, 'min')] == net.ext_grid.vm_pu[0]      # the next trial starts there


def test_a_level_that_solves_at_once_is_found_as_before():
    net, calls, _ = _hold(2.0, 1.0)
    assert net.res_bus.vm_pu[1] == pytest.approx(1.0, abs=gc._PQ_PCC_V_TOL)
    assert len(calls) <= gc._PQ_PCC_V_ITER


def test_a_plant_no_grid_voltage_can_supply_is_still_a_divergence():
    net, calls, _ = _hold(200.0, 0.90)
    assert net is None
    assert len(calls) <= 1 + len(gc._PQ_PCC_V_STARTS)


def test_a_level_past_the_last_voltage_with_a_load_flow_is_still_a_divergence():
    q = 40.0                                    # the PCC cannot be held at 0.50 pu: past the nose
    net, calls, _ = _hold(q, 0.50)
    assert net is None
    assert len(calls) <= gc._PQ_PCC_V_ITER + gc._PQ_PCC_V_SEARCH


def test_what_the_network_itself_supplies_and_draws():
    net = pp.create_empty_network(f_hz=50)
    a, b = pp.create_bus(net, 275), pp.create_bus(net, 275)
    pp.create_line_from_parameters(net, a, b, 50, 0.03, 0.1, 200, 1.0, parallel=2)
    pp.create_line_from_parameters(net, a, b, 50, 0.03, 0.1, 200, 1.0, in_service=False)
    pp.create_shunt(net, a, q_mvar=30, step=2, max_step=2)
    pp.create_shunt(net, a, q_mvar=-20)
    pp.create_load(net, b, 5, 4)
    charging = 2 * math.pi * 50 * 2 * 50 * 200e-9 * 275 ** 2
    assert gc._pq_passive_q(net) == pytest.approx((1.21 * (charging + 20), 1.21 * (60 + 4)))


def test_a_cables_charging_is_not_an_artefact_and_more_than_it_still_is():
    ctx = {'pn_mw': 450.0}
    assert gc._pq_q_unphysical(385.0, 200.0, 'min', ctx)                       # nothing in the network to supply it
    assert not gc._pq_q_unphysical(385.0, 200.0, 'min', ctx, (400.0, 0.0))
    assert gc._pq_q_unphysical(600.0, 200.0, 'min', ctx, (400.0, 0.0))
    assert gc._pq_q_unphysical(-385.0, 200.0, 'max', ctx, (400.0, 0.0))        # charging does not draw Q
    assert not gc._pq_q_unphysical(-385.0, 200.0, 'max', ctx, (0.0, 400.0))


# --- the PCC at the level, not near it ---------------------------------------------------------------

def _weak(slope, target, jump=None):
    """A PCC that moves by `slope` times the grid's change, 1.0 at 1.0; `jump`: it skips 0.02 pu above that grid voltage."""
    class Net:
        def __init__(self, v):
            v_pcc = 1.0 + slope * (v - 1.0) + (0.02 if jump is not None and v > jump else 0.0)
            self.res_bus = pd.DataFrame({'vm_pu': [v, v_pcc]})
    calls = []

    def run(v_grid):
        calls.append(v_grid)
        return {'converged': True, 'net': Net(v_grid), 'limit_reason': None, 'q_pcc': 1.0, 'p_pcc': 1.0}
    ctx = {'v_applied': target, 'pcc_bus_idx': 1, 'ext_grid_bus_idx': 0}
    return gc._pq_at_pcc_voltage(ctx, run, lambda r: r.get('net') if r.get('converged') else None, 'max'), calls


@pytest.mark.parametrize('slope', [0.5, 1.0, 1.9, 2.5, 4.0])
@pytest.mark.parametrize('target', [0.9, 0.95, 1.05, 1.1])
def test_the_pcc_is_at_the_level_however_much_it_moves(slope, target):
    """From a slope of 2 the corrections never settled, and their sixth was reported, whatever its voltage."""
    result, calls = _weak(slope, target)
    assert result['converged']
    assert result['net'].res_bus.at[1, 'vm_pu'] == pytest.approx(target, abs=gc._PQ_PCC_V_TOL)
    assert len(calls) <= 12


def test_a_level_the_pcc_skips_is_not_reported_as_reached():
    grid_at = 1.0 + (0.95 - 0.01 - 1.0) / 2.5       # the PCC skips 0.94 to 0.96 there
    result, calls = _weak(2.5, 0.95, jump=grid_at)
    assert not result['converged'] and result['net'] is None and result['limit_reason'] == 'pcc_voltage'
    assert len(calls) <= gc._PQ_PCC_V_ITER + gc._PQ_PCC_V_SEARCH
