"""
The dead parts of the AC network a run energises: which of what the load flow
left without a voltage is behind an open switch that a timed "close" event
closes, and can start the EMT study at zero voltage.

A dead section is what closed switches and branches in service join together
with no source reaching it: buses, lines, cables, transformers and the loads
and shunts on them - or one line alone, its switches open at both ends. From
the live network, across each switch the run closes, the sections it can reach
are followed one after the other. A section holding a source or a converter is
not passive: its model starts from a load flow there is none of, so it stays
out, and the reason is kept for the run's warnings.
"""

# What a section may hold and still be passive. Everything else with an AC bus - sources, converters, equivalents - may not.
_PASSIVE = {'load', 'motor', 'shunt', 'asymmetric_load', 'line', 'trafo', 'trafo3w', 'switch', 'bus'}
_BUS_COLUMNS = ('bus', 'from_bus', 'to_bus', 'hv_bus', 'mv_bus', 'lv_bus')
_KINDS = {'ext_grid': 'external grid', 'gen': 'generator', 'sgen': 'static generator', 'storage': 'storage',
          'asymmetric_sgen': 'asymmetric static generator', 'vsc': 'converter', 'b2b_vsc': 'converter', 'bi_vsc': 'converter',
          'ward': 'ward equivalent', 'xward': 'extended ward equivalent', 'dcline': 'DC line', 'svc': 'SVC', 'ssc': 'STATCOM',
          'tcsc': 'TCSC'}


class DeadSections:
    """What a run's close events energise. Empty (falsy) where they reach nothing dead."""

    def __init__(self):
        self.buses = []        # the dead buses to build
        self.lines = {}        # dead line with an open switch -> {'from' | 'to': its end is 'closed', 'breaker' or 'open'}
        self.breakers = set()  # the open switches the run closes that touch them
        self.reasons = {}      # switch -> why closing it is not modelled

    def __bool__(self):
        return bool(self.buses or self.lines)


def plan(net, live, closes, label):
    """
    ``live``: the buses with a load-flow voltage; ``closes``: the open switches
    a "close" event names; ``label(table, index)``: an element's name for a message.
    """
    out = DeadSections()
    if not closes:
        return out
    flagged = set()
    for col in ('electrisim_aux', 'electrisim_grounding'):      # a converter's own bus; a zigzag's delta, not built as a bus
        if col in net.bus.columns:
            flagged |= set(net.bus.index[net.bus[col] == True])
    buses = [int(b) for b in net.bus.index if bool(net.bus.at[b, 'in_service']) and b not in flagged]
    known = set(buses)

    parent = {('bus', b): ('bus', b) for b in buses}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        parent[root(a)] = root(b)

    # The switches at each line's ends, and those that open a transformer.
    at_end, opened = {}, set()
    for si in net.switch.index:
        et, el, b = net.switch.at[si, 'et'], int(net.switch.at[si, 'element']), int(net.switch.at[si, 'bus'])
        closed = bool(net.switch.at[si, 'closed'])
        if et == 'b':
            if closed and b in known and el in known:
                join(('bus', b), ('bus', el))
        elif et == 'l':
            at_end.setdefault((el, b), []).append(si)
        elif not closed:
            opened.add(('trafo' if et == 't' else 'trafo3w', el))

    ends = {}        # line with an open switch -> its ends
    for li in net.line.index:
        fb, tb = int(net.line.at[li, 'from_bus']), int(net.line.at[li, 'to_bus'])
        if not bool(net.line.at[li, 'in_service']) or fb not in known or tb not in known:
            continue
        state = {}
        for side, b in (('from', fb), ('to', tb)):
            open_ones = [si for si in at_end.get((li, b), []) if not bool(net.switch.at[si, 'closed'])]
            state[side] = ('closed' if not open_ones else
                           'breaker' if len(open_ones) == 1 and open_ones[0] in closes else 'open')
        if state['from'] == state['to'] == 'closed':
            join(('bus', fb), ('bus', tb))
            continue
        ends[li] = state
        parent[('line', li)] = ('line', li)
        for side, b in (('from', fb), ('to', tb)):
            if state[side] == 'closed':
                join(('line', li), ('bus', b))
    for table, columns in (('trafo', ('hv_bus', 'lv_bus')), ('trafo3w', ('hv_bus', 'mv_bus', 'lv_bus'))):
        for ti in net[table].index if table in net else ():
            at = [int(net[table].at[ti, c]) for c in columns]
            if bool(net[table].at[ti, 'in_service']) and (table, ti) not in opened and all(b in known for b in at):
                for b in at[1:]:
                    join(('bus', at[0]), ('bus', b))

    # The sections that are live, and what keeps a dead one from being modelled.
    energised = {root(('bus', b)) for b in live if b in known}
    blocked = {}
    for name, b in _active(net, label):
        if b in known:
            blocked.setdefault(root(('bus', b)), []).append(name)

    # Each switch the run closes: what it joins.
    links = []
    for si in sorted(closes):
        et, el, b = net.switch.at[si, 'et'], int(net.switch.at[si, 'element']), int(net.switch.at[si, 'bus'])
        if et == 'b':
            if b in known and el in known:
                links.append((si, ('bus', b), ('bus', el)))
            else:
                out.reasons[si] = 'a bus it joins is out of service'
        elif et == 'l':
            if el in ends:
                if 'breaker' in [ends[el][s] for s, c in (('from', 'from_bus'), ('to', 'to_bus')) if int(net.line.at[el, c]) == b]:
                    links.append((si, ('line', el), ('bus', b)))
                else:
                    out.reasons[si] = f"another switch at that end of line {label('line', el)} is open"
            else:
                out.reasons[si] = f"line {label('line', el)}, or a bus it joins, is out of service"
        else:
            out.reasons[si] = ('closing a switch onto a transformer is not modelled; a transformer energised in the run is named by '
                               'ac_energise_trafo, or put behind a bus coupler')

    # From the live network outwards.
    was_live, moved = set(energised), True
    while moved:
        moved = False
        for _, x, y in links:
            for here, there in ((root(x), root(y)), (root(y), root(x))):
                if here in energised and there not in energised and there not in blocked:
                    energised.add(there)
                    moved = True
    reached = energised - was_live

    out.buses = [b for b in buses if root(('bus', b)) in reached]
    out.lines = {li: dict(state) for li, state in ends.items() if root(('line', li)) in reached}
    for si, x, y in links:
        a, b = root(x), root(y)
        if a in energised and b in energised:
            if a in reached or b in reached:
                out.breakers.add(si)
            elif x[0] == 'line':
                out.reasons[si] = (f"line {label('line', x[1])} is live from its other end at the start, and closing the open end of "
                                   'a live line is not modelled')
            continue
        stuck = next((r for r in (a, b) if r in blocked and r not in energised), None)
        if stuck is not None and (a in energised or b in energised):
            names = blocked[stuck]
            out.reasons[si] = ('the section behind it has no voltage at the start and holds ' + ', '.join(names[:3])
                               + (f' and {len(names) - 3} more' if len(names) > 3 else '')
                               + ': only a section without sources or converters can be energised')
        else:
            out.reasons[si] = 'neither side of it has a voltage at the start, and no event of this run brings it one'
    # A breaker at the other end of a line that is energised, onto what is not: that end stays open.
    for li, state in out.lines.items():
        for side, col in (('from', 'from_bus'), ('to', 'to_bus')):
            if state[side] == 'breaker' and root(('bus', int(net.line.at[li, col]))) not in energised:
                state[side] = 'open'
    return out


def _active(net, label):
    """(name, bus) of everything in service that is more than an impedance."""
    for table in net.keys():
        df = net[table]
        if table in _PASSIVE or str(table).startswith(('res_', '_')) or not hasattr(df, 'columns') or 'in_service' not in df.columns:
            continue
        for col in _BUS_COLUMNS:
            if col in df.columns:
                for i in df.index[df['in_service'].astype(bool)]:
                    yield f"{_KINDS.get(table, table)} {label(table, i)}", int(df.at[i, col])
    # A solid-state transformer: load-flow loads and generators stand for its stages.
    for rec in getattr(net, 'electrisim_ssts', None) or []:
        if rec.get('in_service'):
            for b in (rec.get('bus_mv'), rec.get('bus_lvac')):
                if b is not None:
                    yield f"solid-state transformer {rec.get('label')}", int(b)


def nominal_power(net, table, i, vn_kv):
    """A load's, motor's or shunt's P and Q (MW, Mvar) at its bus's nominal voltage, as pandapower takes them:
    the load flow gives a dead one none."""
    row = net[table].loc[i]
    num = lambda c, d: float(row[c]) if c in row.index and row[c] == row[c] and row[c] is not None else d
    if table == 'motor':
        p = num('pn_mech_mw', 0.0) / (num('efficiency_percent', 100.0) / 100.0) * num('loading_percent', 100.0) / 100.0 * num('scaling', 1.0)
        cos_phi = min(max(num('cos_phi', 1.0), 1e-3), 1.0)
        return p, p * (1.0 / cos_phi ** 2 - 1.0) ** 0.5
    p, q = num('p_mw', 0.0), num('q_mvar', 0.0)
    if table == 'load':
        return p * num('scaling', 1.0), q * num('scaling', 1.0)
    step = num('step', 1.0)
    p, q = p * step, q * step
    if 'step_dependency_table' in row.index and row['step_dependency_table'] == True:
        tab = net['shunt_characteristic_table']
        hit = tab[(tab['id_characteristic'] == row['id_characteristic_table']) & (tab['step'] == row['step'])]
        if len(hit):
            p, q = float(hit['p_mw'].iloc[0]), float(hit['q_mvar'].iloc[0])
    k = (vn_kv / (num('vn_kv', 0.0) or vn_kv)) ** 2
    return p * k, q * k
