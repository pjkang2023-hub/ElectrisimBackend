"""
Elements pandapower's optimal power flow reads past, written as parts it does solve.

pandapower 3.3's OPF takes a ward as the load flow does, but

- an impedance's sn_mva, only the base of its per-unit values, also becomes the most it may carry;
- an asymmetric load or static generator is left out altogether;
- an extended ward keeps its loads and loses its voltage source, so it holds no voltage;
- an SVC, SSC or TCSC is left out altogether.

None of it says so: the dispatch comes out for another network, or there is no solution. All but the last have an exact balanced
equivalent and are replaced by it here. The last have none, and the result says they were left out.
"""
import math

import pandas as pd
import pandapower as pp

_BIG_Q = 9999.0
_BIG_S = 1e6                                            # MVA: a base no flow reaches


def _name(net, table, i):
    name = net[table].at[i, 'name']
    return str((getattr(net, 'user_friendly_names', None) or {}).get(name, name))


def _in_service(net, table):
    df = getattr(net, table, None)
    return [] if df is None or df.empty else [i for i in df.index if bool(df.at[i, 'in_service'])]


def _num(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def replace_unmodelled(net, warn):
    """
    Put the equivalents in place on net, ahead of its limits and costs. warn(net, message) reports what has none.
    Returns the parts added, {table: [index]}, for drop_parts to take out of the results.
    """
    parts = {'bus': [], 'gen': [], 'load': []}

    for table, sign in (('asymmetric_load', 1.0), ('asymmetric_sgen', -1.0)):
        df = getattr(net, table, None)
        for i in _in_service(net, table):
            scaling = _num(df.at[i, 'scaling'], 1.0) if 'scaling' in df.columns else 1.0
            p, q = (sign * scaling * sum(_num(df.at[i, f'{s}_{ph}_{u}']) for ph in 'abc') for s, u in (('p', 'mw'), ('q', 'mvar')))
            # A generator as a negative load: a static generator could be given a price and dispatched.
            parts['load'].append(int(pp.create_load(net, int(df.at[i, 'bus']), p_mw=p, q_mvar=q, name=f"{df.at[i, 'name']} (OPF)")))
            df.at[i, 'in_service'] = False

    for i in _in_service(net, 'xward'):
        x = net.xward.loc[i]
        bus, on = int(x['bus']), f"{x['name']} (OPF)"
        vn = float(net.bus.at[bus, 'vn_kv'])
        pp.create_ward(net, bus, ps_mw=_num(x['ps_mw']), qs_mvar=_num(x['qs_mvar']), pz_mw=_num(x['pz_mw']),
                       qz_mvar=_num(x['qz_mvar']), name=on)
        inner = pp.create_bus(net, vn, name=on)
        z_base = vn * vn / net.sn_mva
        r, xx = _num(x['r_ohm']), _num(x['x_ohm'])
        if math.hypot(r, xx) < 1e-6 * z_base:
            xx = 1e-6 * z_base                          # a source right on the bus: still a branch the solver can take
        pp.create_impedance(net, bus, inner, rft_pu=r / z_base, xft_pu=xx / z_base, sn_mva=net.sn_mva, name=on)
        had = 'controllable' in net.gen.columns
        g = pp.create_gen(net, inner, p_mw=0.0, vm_pu=_num(x['vm_pu'], 1.0), min_q_mvar=-_BIG_Q, max_q_mvar=_BIG_Q, name=on)
        if not had:
            net.gen['controllable'] = True               # pandapower's own default for the diagram's generators
        net.gen['controllable'] = net.gen['controllable'].map(lambda c: True if pd.isna(c) else bool(c))
        net.gen.at[g, 'controllable'] = False            # held at 0 MW and vm_pu
        parts['bus'].append(int(inner))
        parts['gen'].append(int(g))
        net.xward.at[i, 'in_service'] = False

    z = net.impedance
    if len(z):                                          # the same ohms on a base that limits nothing
        k = _BIG_S / z['sn_mva'].astype(float)
        for cols, by in (('rx', k), ('gb', 1.0 / k)):
            for c in z.columns:
                if c[0] in cols and c.endswith('_pu'):
                    z[c] = z[c].astype(float) * by
        z['sn_mva'] = _BIG_S

    out = []
    for table, label in (('svc', 'SVC'), ('ssc', 'SSC'), ('tcsc', 'TCSC')):
        out += [f'{label} {_name(net, table, i)}' for i in _in_service(net, table)]
    if out:
        warn(net, f"Optimal power flow does not model SVC, SSC and TCSC elements, so the dispatch is without: {', '.join(out)}. "
                  f"An SVC or SSC then holds no voltage, and a TCSC carries no power.")
    return parts


def drop_parts(net, parts):
    """The added parts out of the result tables: the diagram has no such bus, generator or load."""
    for table, rows in parts.items():
        res = net[f'res_{table}']
        res.drop(index=res.index.intersection(rows), inplace=True)
