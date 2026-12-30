"""
Constant-impedance and constant-current loads in the AC optimal power flow.

pandapower 3.3's OPF reads past a load's constant-impedance and constant-current shares: the load drew its power at 1 pu
whatever the voltage, and the dispatch was not one its own load flow would confirm.

Here, while it solves, the constant-impedance share is a shunt, which the OPF does take: exact. The constant-current share,
P V, is a constant and a shunt that together have its power and its slope at the voltage V0 of the solution before,
P (V0 / 2 + V^2 / (2 V0)), and the problem is solved again from there until the voltages stay. There both agree, so the
solution meets the conditions of the problem with the constant-current load in it.

A load the OPF dispatches keeps the power it is given: that is what it draws, at any voltage. A DC optimal power flow has every
voltage at 1 pu, where the shares make no difference.
"""
import numpy as np
import pandapower as pp
from pandapower.auxiliary import OPFNotConverged

ROUNDS = 10
SETTLED = 1e-6                                          # pu; the power is then off by its square


def _shares(net):
    """The loads that depend on the voltage: [(load, bus, P, Q, zP, zQ, iP, iQ)], P and Q drawn at 1 pu, shares as fractions."""
    load, rows = net.load, []
    for i in load.index:
        if not bool(load.at[i, 'in_service']) or ('controllable' in load.columns and load.at[i, 'controllable'] == True):  # noqa: E712
            continue
        z_p, z_q, i_p, i_q = (float(np.nan_to_num(load.at[i, f'const_{k}_{u}_percent'])) / 100.0
                              if f'const_{k}_{u}_percent' in load.columns else 0.0 for k in 'zi' for u in 'pq')
        if any((z_p, z_q, i_p, i_q)):
            scaling = float(np.nan_to_num(load.at[i, 'scaling'], nan=1.0))
            rows.append((i, int(load.at[i, 'bus']), scaling * float(load.at[i, 'p_mw']),
                         scaling * float(load.at[i, 'q_mvar']), z_p, z_q, i_p, i_q))
    return rows


def solve(net, run, warn):
    """run(), pandapower's AC OPF on net, with each load drawing what it does at its voltage. warn(net, message)."""
    rows = _shares(net)
    if not rows:
        return run()
    drawn = net.load[['p_mw', 'q_mvar', 'scaling']].copy()
    shunts = {i: pp.create_shunt(net, bus, q_mvar=0.0, p_mw=0.0, name=f"{net.load.at[i, 'name']} (OPF)") for i, bus, *_ in rows}
    current = any(r[6] or r[7] for r in rows)

    def solve_at(v0):
        for i, bus, p, q, z_p, z_q, i_p, i_q in rows:
            v = v0[bus]
            net.load.loc[i, ['p_mw', 'q_mvar', 'scaling']] = (p * (1 - z_p - i_p + i_p * v / 2),
                                                             q * (1 - z_q - i_q + i_q * v / 2), 1.0)
            net.shunt.loc[shunts[i], ['p_mw', 'q_mvar']] = p * (z_p + i_p / (2 * v)), q * (z_q + i_q / (2 * v))
        run()
        return {r[1]: float(net.res_bus.at[r[1], 'vm_pu']) for r in rows}

    try:
        before = {r[1]: 1.0 for r in rows}
        now = solve_at(before)
        for _ in range(ROUNDS if current else 0):
            if max(abs(now[b] - before[b]) for b in now) <= SETTLED:
                break
            try:
                before, now = now, solve_at(now)
            except OPFNotConverged:
                now = solve_at(before)
                current = 'failed'
                break
        else:
            current = 'failed' if current else current
        for i, bus, p, q, z_p, z_q, i_p, i_q in rows:
            v = now[bus]
            net.res_load.loc[i, ['p_mw', 'q_mvar']] = (p * (1 - z_p - i_p + i_p * v + z_p * v * v),
                                                      q * (1 - z_q - i_q + i_q * v + z_q * v * v))
        if current == 'failed':
            off = max(abs(p) * abs(i_p) * (now[b] - before[b]) ** 2 / (2 * before[b]) for _, b, p, q, z_p, z_q, i_p, i_q in rows)
            warn(net, 'Optimal power flow: the power of the constant-current loads did not settle; it is up to '
                      f'{off:.3g} MW from what a load draws at its voltage.')
    finally:
        net.load[['p_mw', 'q_mvar', 'scaling']] = drawn
        for table in ('shunt', 'res_shunt'):
            net[table].drop(index=net[table].index.intersection(list(shunts.values())), inplace=True)
