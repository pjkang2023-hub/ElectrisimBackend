"""
A last start for an AC optimal power flow that the usual ones do not solve.

pandapower's interior-point solver starts from the load flow or from the middle
of the limits, and can stop on the way to a solution that exists: its steps
shrink to nothing against the voltage limits while the power balance is still
open. On the Icelandic network with two lines in series merged it stopped from
both starts at an upper limit of 1.1 pu, yet solved at 1.099.

Within ``wider_start()`` the solver first solves the same problem with every
voltage limit a little wider, then the problem as given, from that solution.
Only the start differs: limits, costs and tolerances are those asked for, and a
network without a solution still has none.

``install()`` wraps the solver. Once, process-wide; idempotent. Outside
``wider_start()`` it is pandapower's own.
"""
import contextlib
import importlib
import threading

WIDER = (0.01, 0.05)     # pu, each side; the next where the one before leads nowhere

_state = threading.local()


@contextlib.contextmanager
def wider_start():
    _state.on = True
    try:
        yield
    finally:
        _state.on = False


def _solver(original):
    def pipsopf_solver(om, ppopt, out_opt=None):
        index = om.get_idx()[0]
        _state.voltages = slice(index['i1']['Vm'], index['iN']['Vm'])
        return original(om, ppopt, out_opt)
    pipsopf_solver._electrisim_original = original
    return pipsopf_solver


def _pips(original):
    def pips(f_fcn, x0=None, A=None, l=None, u=None, xmin=None, xmax=None, gh_fcn=None, hess_fcn=None, opt=None):
        def solve(start, low, high):
            return original(f_fcn, start, A, l, u, low, high, gh_fcn, hess_fcn, opt)

        if not getattr(_state, 'on', False):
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
