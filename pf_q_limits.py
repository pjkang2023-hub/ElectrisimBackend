"""
Generators coming off their reactive limits in pandapower's load flow.

With enforce_q_lims pandapower 3.3 fixes every generator past a limit at that
limit and solves again, until none is past one - but never frees any. Fixed in
the same round as others, a generator can end on the wrong side: at its lower
limit with its voltage below the set point, able to raise it, or at its upper
limit above it. That is no operating point: on the IEEE 118-bus network with
one line out, the machine at bus 19 was left at -8 Mvar and 0.956 pu where it
holds its 0.962 pu with 12 Mvar.

Here, once no generator is past a limit, those on the wrong side hold their
voltage again and the load flow goes on, until there are none. Where that finds
no load flow, or keeps returning to the same generators, the last solution
inside the limits stands: pandapower's own, or one nearer.

A load flow that does not converge ends it, unsolved. pandapower judges the
limits from the unfinished one and goes on, which can end in a false solution:
the 145-bus network without its 5,650 MW line has none, yet by the order of its
elements "solved" with a bus at 0.815 pu and lines at nearly 180 degrees.

``install()`` replaces pandapower's loop. Once, process-wide; idempotent. A
load flow that converges with no generator on the wrong side is solved exactly
as before.
"""
import importlib

import numpy as np

from pandapower.pypower.idx_bus import BUS_TYPE, PD, PQ, QD, REF
from pandapower.pypower.idx_gen import GEN_BUS, GEN_STATUS, PG, QG, QMAX, QMIN, VG

V_TOL = 1e-6            # pu past the set point that counts as the wrong side
ALL_AT_ONCE = 5         # releases of every such generator together; then the furthest off only
MAX_RELEASES = 60


def _wrong_side(ppci, gen, side):
    """How far each generator's voltage, pu, is on the wrong side of its set point for the limit it is at; 0 if not."""
    v = np.abs(ppci['internal']['V'])[gen[:, GEN_BUS].real.astype(np.int64)]
    off = side * (v - gen[:, VG].real)
    return np.where(off > V_TOL, off, 0.0)


def _limited_load_flow(newton, original):
    def run(ppci, options):
        if options['enforce_q_lims'] == 2:                     # one violation at a time: not used by Electrisim
            return original(ppci, options)
        bus, gen = ppci['bus'], ppci['gen']
        ref_gens = ppci['internal']['ref_gens']
        demand, power, types = bus[:, [PD, QD]].copy(), gen[:, PG].copy(), bus[:, BUS_TYPE].copy()
        side = np.zeros(len(gen))                              # 1 at the upper limit, -1 at the lower, 0 free
        fixed = np.zeros(len(gen))
        limited = np.zeros(0, dtype=np.int64)                  # in the order they were fixed
        kept = None                                            # the last solution inside the limits
        releases = 0

        def fix():
            """The limited generators off, and their output taken from their buses' demand."""
            bus[:, [PD, QD]] = demand
            for i in limited:
                gen[i, QG], gen[i, GEN_STATUS] = fixed[i], 0
                b = int(gen[i, GEN_BUS].real)
                bus[b, [PD, QD]] = bus[b, [PD, QD]] - gen[i, [PG, QG]]
                if types[b] != REF:
                    bus[b, BUS_TYPE] = PQ

        def solve():
            nonlocal ppci, bus, gen
            ppci, success, iterations = newton._run_ac_pf_without_qlims_enforced(ppci, options)
            gen[:, PG] = power
            bus[:, PD] = demand[:, 0]
            bus, gen, branch = newton.ppci_to_pfsoln(ppci, options, limited)
            return success, iterations, branch

        while True:
            success, iterations, branch = solve()
            if not success:                                    # its reactive powers say nothing about the limits
                if kept is not None:                           # freed, they have no load flow: back to before
                    bus[:], gen[:], side, fixed, limited = kept
                    fix()
                    success, iterations, branch = solve()
                break
            on = gen[:, GEN_STATUS] > 0
            on[ref_gens] = False
            high, low = on & (gen[:, QG] > gen[:, QMAX]), on & (gen[:, QG] < gen[:, QMIN])
            new = np.flatnonzero(high | low)
            if len(new):
                side[high], side[low] = 1.0, -1.0
                fixed[high], fixed[low] = gen[high, QMAX].real, gen[low, QMIN].real
                limited = np.r_[limited, np.flatnonzero(high), np.flatnonzero(low)].astype(np.int64)
                fix()
                continue
            if releases >= MAX_RELEASES:
                break
            off = _wrong_side(ppci, gen, side)
            if not off.any():
                break
            kept = bus.copy(), gen.copy(), side.copy(), fixed.copy(), limited.copy()
            releases += 1
            free = off > 0 if releases <= ALL_AT_ONCE else off == off.max()
            free = (side != 0) & np.isin(gen[:, GEN_BUS], gen[free, GEN_BUS])        # a bus's machines share its voltage
            side[free] = 0.0
            gen[free, GEN_STATUS] = 1
            limited = limited[~free[limited]]
            bus[:, BUS_TYPE] = types
            fix()

        if len(limited):
            bus[:, BUS_TYPE] = types
            gen[limited, QG] = fixed[limited]
            gen[limited, GEN_STATUS] = 1
        bus[:, [PD, QD]] = demand
        return ppci, success, iterations, bus, gen, branch
    run._electrisim_q_limits, run._electrisim_original = True, original
    return run


def install():
    newton = importlib.import_module('pandapower.pf.run_newton_raphson_pf')
    original = newton._run_ac_pf_with_qlims_enforced
    if not getattr(original, '_electrisim_q_limits', False):
        newton._run_ac_pf_with_qlims_enforced = _limited_load_flow(newton, original)
