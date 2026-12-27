"""A generator comes off a reactive limit it need not be at: pandapower's load flow never freed one."""
import copy

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pytest

import pandapower_electrisim as pe  # noqa: F401 - installs the release
import pf_q_limits


def _wrong(net, tol=1e-5):
    """Generators at a limit with their voltage on the side where they need not be."""
    out = []
    for i in net.gen.index[net.gen.in_service]:
        q, v, g = net.res_gen.at[i, 'q_mvar'], net.res_gen.at[i, 'vm_pu'], net.gen.loc[i]
        if (abs(q - g.max_q_mvar) < 1e-4 and v > g.vm_pu + tol) or (abs(q - g.min_q_mvar) < 1e-4 and v < g.vm_pu - tol):
            out.append(i)
    return out


def _inside(net):
    q = net.res_gen.q_mvar[net.gen.in_service]
    return bool(((q <= net.gen.max_q_mvar[q.index] + 1e-6) & (q >= net.gen.min_q_mvar[q.index] - 1e-6)).all())


def _without_release(net):
    """pandapower's own loop on a copy."""
    from pandapower.pf import run_newton_raphson_pf as newton
    ours, plain = newton._run_ac_pf_with_qlims_enforced, copy.deepcopy(net)
    newton._run_ac_pf_with_qlims_enforced = ours._electrisim_original
    try:
        pp.runpp(plain, enforce_q_lims=True)
    finally:
        newton._run_ac_pf_with_qlims_enforced = ours
    return plain


def _pair(second=False):
    """
    A grid, then two buses with a machine each. With no limits the first machine gives more than it has and the second
    takes in more than it may; with the first at its limit the second has to give.
    """
    net = pp.create_empty_network()
    b = [pp.create_bus(net, 110.0) for _ in range(3)]
    pp.create_ext_grid(net, b[0], vm_pu=1.0)
    for f, t, km in ((0, 1, 40), (1, 2, 10)):
        pp.create_line_from_parameters(net, b[f], b[t], km, 0.12, 0.4, 0.0, 0.6)
    pp.create_load(net, b[1], p_mw=60.0, q_mvar=60.0)
    pp.create_gen(net, b[1], p_mw=0.0, vm_pu=1.0, min_q_mvar=-20.0, max_q_mvar=20.0)
    n = 2 if second else 1
    for _ in range(n):
        pp.create_gen(net, b[2], p_mw=10.0 / n, vm_pu=0.98, min_q_mvar=-5.0 / n, max_q_mvar=60.0 / n)
    return net


@pytest.mark.parametrize('numba', [True, False])
def test_a_generator_fixed_too_soon_holds_its_voltage_again(numba):
    net = _pair()
    before = _without_release(net)
    assert _wrong(before) == [1]                                # -5 Mvar with its voltage below 0.98 pu
    pp.runpp(net, enforce_q_lims=True, numba=numba)
    assert not _wrong(net) and _inside(net)
    assert net.res_gen.at[0, 'q_mvar'] == pytest.approx(20.0)
    assert net.res_bus.at[2, 'vm_pu'] == pytest.approx(0.98, abs=1e-9)
    # The same state, given: the first machine a fixed 20 Mvar and the second free.
    given = _pair()
    given.gen.at[0, 'in_service'] = False
    pp.create_sgen(given, 1, p_mw=0.0, q_mvar=20.0)
    pp.runpp(given)
    assert np.allclose(net.res_bus.vm_pu, given.res_bus.vm_pu, atol=1e-9)
    assert net.res_gen.at[1, 'q_mvar'] == pytest.approx(given.res_gen.at[1, 'q_mvar'], abs=1e-5)
    assert net.res_ext_grid.q_mvar[0] == pytest.approx(given.res_ext_grid.q_mvar[0], abs=1e-5)


def test_machines_sharing_a_bus_are_freed_together():
    one, two = _pair(), _pair(second=True)
    for net in (one, two):
        pp.runpp(net, enforce_q_lims=True)
    assert not _wrong(two) and _inside(two)
    assert np.allclose(one.res_bus.vm_pu, two.res_bus.vm_pu, atol=1e-9)
    assert two.res_gen.q_mvar[1] == pytest.approx(two.res_gen.q_mvar[2])


def test_the_mirror_case_comes_off_the_upper_limit():
    net = _pair()
    net.load['q_mvar'] = -60.0
    net.gen['vm_pu'] = [1.0, 1.02]
    net.gen.loc[1, ['min_q_mvar', 'max_q_mvar']] = [-60.0, 5.0]
    assert _wrong(_without_release(net)) == [1]
    pp.runpp(net, enforce_q_lims=True)
    assert not _wrong(net) and _inside(net)
    assert net.res_bus.at[2, 'vm_pu'] == pytest.approx(1.02, abs=1e-9)


@pytest.mark.parametrize('case', [pn.case9, pn.case14, pn.case39, pn.case57])
def test_with_none_on_the_wrong_side_nothing_changes(case):
    net = case()
    plain = _without_release(net)
    assert not _wrong(plain)
    pp.runpp(net, enforce_q_lims=True)
    for table in ('res_bus', 'res_gen', 'res_ext_grid', 'res_line'):
        assert np.array_equal(net[table].to_numpy(float), plain[table].to_numpy(float), equal_nan=True), table


def test_118_bus_outages_leave_none_on_the_wrong_side():
    net = pn.case118()
    before, after = 0, 0
    for i in net.line.index[:60]:
        trial = copy.deepcopy(net)
        trial.line.at[i, 'in_service'] = False
        try:
            before += len(_wrong(_without_release(trial)))
        except pp.LoadflowNotConverged:
            continue
        pp.runpp(trial, enforce_q_lims=True)
        after += len(_wrong(trial))
        assert _inside(trial)
    assert before > 0 and after == 0


def test_where_freeing_finds_no_load_flow_the_solution_inside_the_limits_stands(monkeypatch):
    from pandapower.pf import run_newton_raphson_pf as newton
    net = _pair()
    plain, real, calls = _without_release(net), newton._run_ac_pf_without_qlims_enforced, []

    def solve(ppci, options):
        out = real(ppci, options)
        # Fails while the second machine, once fixed, is free again.
        free = ppci['gen'][:, 7][-1] > 0
        calls.append(free)
        if free and False in calls:
            ppci['bus'][:, 7:9] = np.nan
            return out[0], False, out[2]
        return out

    monkeypatch.setattr(newton, '_run_ac_pf_without_qlims_enforced', solve)
    pp.runpp(net, enforce_q_lims=True)
    assert calls[-2:] == [True, False]
    assert np.allclose(net.res_bus.vm_pu, plain.res_bus.vm_pu, atol=1e-9)
    assert np.allclose(net.res_gen.q_mvar, plain.res_gen.q_mvar, atol=1e-6)


def test_installing_twice_changes_nothing():
    from pandapower.pf import run_newton_raphson_pf as newton
    first = newton._run_ac_pf_with_qlims_enforced
    pf_q_limits.install()
    assert newton._run_ac_pf_with_qlims_enforced is first


@pytest.mark.parametrize('load, line', [(2.05, 3), (2.25, 4)])
def test_limits_are_not_judged_from_a_load_flow_that_did_not_converge(load, line):
    """pandapower goes on from the unfinished one, to a "solution" on the unstable side of the voltage curve."""
    net = pn.case9()
    net.load['scaling'], net.gen['p_mw'] = load, net.gen.p_mw * 1.5
    net.line.at[line, 'in_service'] = False
    false = _without_release(net)
    jacobian = false._ppc['internal']['J'].toarray()
    assert false.res_bus.vm_pu.min() < 0.75 and (np.linalg.eigvals(jacobian).real < 0).sum() == 1
    with pytest.raises(pp.LoadflowNotConverged):
        pp.runpp(net, enforce_q_lims=True)


def test_a_failed_load_flow_ends_it_at_once(monkeypatch):
    from pandapower.pf import run_newton_raphson_pf as newton
    real, calls = newton._run_ac_pf_without_qlims_enforced, []

    def solve(ppci, options):
        out = real(ppci, options)
        calls.append(1)
        return out[0], len(calls) != 2, out[2]                  # the round after the first machine is fixed fails

    monkeypatch.setattr(newton, '_run_ac_pf_without_qlims_enforced', solve)
    net = _pair()
    with pytest.raises(pp.LoadflowNotConverged):
        pp.runpp(net, enforce_q_lims=True)
    assert len(calls) == 2
    monkeypatch.undo()
    pp.runpp(net, enforce_q_lims=True)                         # and the network is left as it was
    assert net.gen.in_service.all() and net.res_gen.at[1, 'vm_pu'] == pytest.approx(0.98, abs=1e-9)
