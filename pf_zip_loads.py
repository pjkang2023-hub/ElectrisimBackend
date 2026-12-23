"""
Constant-impedance and constant-current loads in pandapower's load flow, each
bus drawing what its loads do.

pandapower 3.3 gives a bus one constant-Z and one constant-I share, the mean of
its loads' percentages by count, and applies them to the bus's whole demand:
other loads, motors and static generators too. A 100 % constant-Z load of 1 MW
beside a constant-power load of 9 MW made 5 MW of the 10 constant impedance.
The loads' own results are each load's own, so the bus did not balance. And a
grid's or generator's output is found from the bus's flow plus its demand at
1 pu, so beside such a load it was reported (and its reactive limits judged)
with the load's power at rated voltage: 10 MW for a load drawing 11.025 MW at
1.05 pu. Its Newton-Raphson also judged its starting voltages against the
demand at 1 pu, and could take them for the answer: a constant-Z load beside
generation equal to it, the grid at 1.04 pu, was solved in no iterations.

Here the bus table's four share columns hold MW and Mvar at 1 pu instead of
fractions, and the demand at V is PD + I (V - 1) + Z (V^2 - 1). That is exact
whatever else is on the bus: generation cancelling the demand, or a generator
at its limit counted in it.

``install()`` replaces the functions that write and read those columns,
together. Once, process-wide; idempotent. Without such loads nothing changes.
"""
import functools
import importlib

import numpy as np

from pandapower.pypower.idx_bus import CID_P, CID_Q, CZD_P, CZD_Q, PD, QD, VM

_SHARES = ((CID_P, 'p_mw', 'const_i_p_percent'), (CZD_P, 'p_mw', 'const_z_p_percent'),
           (CID_Q, 'q_mvar', 'const_i_q_percent'), (CZD_Q, 'q_mvar', 'const_z_q_percent'))


def _module(name):
    return importlib.import_module('pandapower.' + name)       # packages export functions of the same name


def set_bus_shares(net, ppc):
    """The constant-current and constant-impedance MW and Mvar at 1 pu of each bus's loads."""
    bus = ppc['bus']
    bus[:, [CID_P, CZD_P, CID_Q, CZD_Q]] = 0.0
    load = net['load']
    rows = net['_pd2ppc_lookups']['bus'][load['bus'].to_numpy(dtype=np.int64)]
    on = net['_is_elements']['load'].astype(float) * load['scaling'].to_numpy(dtype=float)
    for column, power, percent in _SHARES:
        amount = load[power].to_numpy(dtype=float) * on * load[percent].to_numpy(dtype=float) / 100.0
        live = amount != 0
        np.add.at(bus[:, column], rows[live], amount[live])


def bus_demand(bus, vm):
    """Each bus's demand, MVA, at the voltages vm (None: at 1 pu)."""
    demand = bus[:, PD] + 1j * bus[:, QD]
    if vm is None:
        return demand
    d_i, d_z = vm - 1.0, vm ** 2 - 1.0
    return demand + (bus[:, CID_P] * d_i + bus[:, CZD_P] * d_z) + 1j * (bus[:, CID_Q] * d_i + bus[:, CZD_Q] * d_z)


def _writes_shares(original):
    @functools.wraps(original)
    def calc(net, ppc, sequence=None):
        original(net, ppc, sequence=sequence)
        if net['_options']['voltage_depend_loads'] and len(net['load']):
            set_bus_shares(net, ppc)
    calc._electrisim_zip = True
    return calc


def _at_its_voltage(original):
    """pfsoln's _update_p or _update_q, the bus's demand being that at its voltage."""
    @functools.wraps(original)
    def update(baseMVA, bus, *args):
        if not np.any(bus[:, [CID_P, CZD_P, CID_Q, CZD_Q]]):
            return original(baseMVA, bus, *args)
        nominal = bus[:, [PD, QD]].copy()
        s = bus_demand(bus, bus[:, VM].real)
        actual = np.column_stack([s.real, s.imag])
        bus[:, [PD, QD]] = actual
        try:
            return original(baseMVA, bus, *args)
        finally:
            same = bus[:, [PD, QD]] == actual                  # an xward's own bus has its PD written there
            bus[:, [PD, QD]] = np.where(same, nominal, bus[:, [PD, QD]])
    update._electrisim_zip = True
    return update


def _from_its_start(original):
    """newtonpf, its starting voltages judged against the demand at them."""
    @functools.wraps(original)
    def newtonpf(Ybus, Sbus, V0, ref, pv, pq, ppci, options, *args, **kwargs):
        if options['voltage_depend_loads']:
            Sbus = _module('pypower.makeSbus').makeSbus(ppci['baseMVA'], ppci['bus'], ppci['gen'], vm=np.abs(V0))
        return original(Ybus, Sbus, V0, ref, pv, pq, ppci, options, *args, **kwargs)
    newtonpf._electrisim_zip = True
    return newtonpf


def install():
    build = _module('build_bus')
    if getattr(build._calc_pq_elements_and_add_on_ppc, '_electrisim_zip', False):
        return
    calc = _writes_shares(build._calc_pq_elements_and_add_on_ppc)
    for name in ('build_bus', 'pd2ppc', 'powerflow', 'timeseries.ts_runpp'):
        _module(name)._calc_pq_elements_and_add_on_ppc = calc
    _module('pypower.makeSbus')._get_Sload = bus_demand
    newton = _module('pf.run_newton_raphson_pf')
    newton.newtonpf = _from_its_start(newton.newtonpf)
    solution = _module('pypower.pfsoln')
    for name in ('_update_p', '_update_q'):
        patched = _at_its_voltage(getattr(solution, name))
        for module in (solution, _module('pf.pfsoln_numba')):
            setattr(module, name, patched)
