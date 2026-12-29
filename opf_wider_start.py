"""
Two more starts for an AC optimal power flow that the usual ones do not solve.

pandapower's interior-point solver starts from the load flow or from the middle
of the limits, and can stop on the way to a solution that exists: its steps
shrink to nothing against the voltage limits while the power balance is still
open. On the Icelandic network with two lines in series merged it stopped from
both starts at an upper limit of 1.1 pu, yet solved at 1.099.

Within ``phase_start()`` the flat start has the angles the transformers' phase
shifts give. pandapower's has every bus at the grid's angle, though a bus behind
a Dyn5 transformer sits 150 degrees away, and its load-flow start can settle on
a false solution for the same reason (CIGRE HV: buses at 0.01 pu). The CIGRE HV
and multivoltage templates solved with the shifts left out and not with them.

Within ``wider_start()`` the solver, from that same start, first solves the
problem with every voltage limit a little wider, then the problem as given, from
that solution.

Only the start differs: limits, costs and tolerances are those asked for, and a
network without a solution still has none.

``install()`` wraps the solver. Once, process-wide; idempotent. Outside
these two it is pandapower's own.
"""
import contextlib
import importlib
import threading

import numpy as np

F_BUS, T_BUS, SHIFT, BR_STATUS = 0, 1, 9, 10     # columns of the solver's branch table
BUS_TYPE, VA, REF = 1, 8, 3                      # and of its bus table

WIDER = (0.01, 0.05)     # pu, each side; the next where the one before leads nowhere

_state = threading.local()


@contextlib.contextmanager
def _start(kind):
    _state.kind = kind
    try:
        yield
    finally:
        _state.kind = None


def phase_start():
    return _start('phase')


def wider_start():
    return _start('wider')


def has_phase_shift(net):
    """Whether any transformer in service turns the voltage, so that phase_start() is not the flat start again."""
    for table, columns in (('trafo', ('shift_degree',)), ('trafo3w', ('shift_mv_degree', 'shift_lv_degree'))):
        t = net[table]
        for c in columns:
            if len(t) and c in t and (t.loc[t['in_service'].astype(bool), c].fillna(0).astype(float) % 360 != 0).any():
                return True
    return False


def _shifted_angles(bus, branch):
    """Each bus's angle in radians at no load: its grid's, turned by the transformers on the way to it."""
    neighbours = [[] for _ in range(len(bus))]
    for f, t, shift, on in branch[:, [F_BUS, T_BUS, SHIFT, BR_STATUS]].real:
        if on:
            neighbours[int(f)].append((int(t), -shift))
            neighbours[int(t)].append((int(f), shift))
    refs = [int(i) for i in np.flatnonzero(bus[:, BUS_TYPE].real == REF)]
    angle = np.full(len(bus), bus[refs[0], VA].real)
    reached = set(refs)
    queue = list(refs)
    angle[refs] = bus[refs, VA].real
    for b in queue:                                      # grows as it goes: nearest buses first
        for other, turn in neighbours[b]:
            if other not in reached:
                reached.add(other)
                angle[other] = angle[b] + turn
                queue.append(other)
    return np.radians((angle + 180.0) % 360.0 - 180.0)


def _solver(original):
    def pipsopf_solver(om, ppopt, out_opt=None):
        index = om.get_idx()[0]
        _state.voltages = slice(index['i1']['Vm'], index['iN']['Vm'])
        if getattr(_state, 'kind', None):
            ppc = om.get_ppc()
            _state.angles = slice(index['i1']['Va'], index['iN']['Va'])
            _state.turned = _shifted_angles(ppc['bus'], ppc['branch'])
        return original(om, ppopt, out_opt)
    pipsopf_solver._electrisim_original = original
    return pipsopf_solver


def _pips(original):
    def pips(f_fcn, x0=None, A=None, l=None, u=None, xmin=None, xmax=None, gh_fcn=None, hess_fcn=None, opt=None):
        def solve(start, low, high):
            return original(f_fcn, start, A, l, u, low, high, gh_fcn, hess_fcn, opt)

        kind = getattr(_state, 'kind', None)
        if not kind:
            return solve(x0, xmin, xmax)
        x0 = x0.copy()
        x0[_state.angles] = _state.turned
        if kind == 'phase':
            return solve(x0, xmin, xmax)
        solution = None
        for wider in WIDER:
            low, high = xmin.copy(), xmax.copy()
            low[_state.voltages] -= wider
            high[_state.voltages] += wider
            near = solve(x0, low, high)
            if near['eflag']:
                solution = solve(near['x'], xmin, xmax)
                if solution['eflag']:
                    break
        return solution or near
    pips._electrisim_original = original
    return pips


def install():
    solver = importlib.import_module('pandapower.pypower.pipsopf_solver')
    execute = importlib.import_module('pandapower.pypower.opf_execute')
    if not hasattr(solver.pips, '_electrisim_original'):
        solver.pips = _pips(solver.pips)
        execute.pipsopf_solver = _solver(execute.pipsopf_solver)
