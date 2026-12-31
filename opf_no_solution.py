"""
Why an optimal power flow found no solution.

A solver that stops says only that it did not converge. Here the problem is
solved again on a copy of the network with wider limits: all of them first,
then one kind at a time, least first. A kind that gives a solution on its own is
what stands in the way, and that solution names the elements that need more room. Without a solution even then, no limit is the reason.

Nothing found here is a result: the answer to the study stays "no solution".
"""
import copy
import time

import numpy as np

import limit_check

MAX_BUSES = 400
BUDGET_S = 40.0

_BRANCHES = ('line', 'trafo', 'trafo3w')
_SOURCES = ('gen', 'ext_grid', 'sgen', 'storage')


def _dispatched(net, table):
    t = net[table]
    if table in ('gen', 'ext_grid') or not len(t):
        return t.index
    return t.index[t['controllable'].fillna(False).astype(bool)] if 'controllable' in t else t.index[:0]


def _widen(net, table, low, high, by):
    """Each dispatched source's range low..high wider by the share ``by`` of its larger end, each way."""
    t = net[table]
    if low not in t or high not in t or not len(t):
        return
    on = _dispatched(net, table)
    ends = t.loc[on, [low, high]].astype(float)
    room = ends.abs().max(axis=1).clip(lower=1.0) * by
    t.loc[on, low], t.loc[on, high] = ends[low] - room, ends[high] + room


def _free_loading(net, by):
    for table in _BRANCHES:
        if len(net[table]) and 'max_loading_percent' in net[table]:
            net[table]['max_loading_percent'] = net[table]['max_loading_percent'].astype(float) * (1.0 + by)


def _free_voltage(net, by):
    net.bus['min_vm_pu'] = (net.bus['min_vm_pu'].astype(float) - by).clip(lower=0.5)
    net.bus['max_vm_pu'] = net.bus['max_vm_pu'].astype(float) + by
    for column, sign in (('min_vm_pu', -1.0), ('max_vm_pu', 1.0)):
        if column in net.gen:
            net.gen[column] = net.gen[column].astype(float) + sign * by


def _free_q(net, by):
    for table in _SOURCES:
        _widen(net, table, 'min_q_mvar', 'max_q_mvar', by)


def _free_p(net, by):
    for table in _SOURCES:
        _widen(net, table, 'min_p_mw', 'max_p_mw', by)


# Each kind of limit and how far it is widened, least first: the solver uses all the room it gets, so the least that
# gives a solution is what says something about the network.
KINDS = (('the voltage limits', _free_voltage, (0.02, 0.05, 0.1, 0.3), '{:g} pu'),
         ('the reactive power limits of the sources', _free_q, (0.1, 0.5, 2.0, 50.0), '{:.0%}'),
         ('the loading limits of lines and transformers', _free_loading, (0.1, 0.5, 2.0, 50.0), '{:.0%}'))


def _names(rows, name, unit, most=5):
    rows = sorted(rows, key=lambda r: -r[0])
    text = ', '.join(f'{name(i)} ({value:{form}}{unit}, limit {limit:g})' for _, i, value, limit, form in rows[:most])
    return text + (f' and {len(rows) - most} more' if len(rows) > most else '')


def _outside(net, free, kind, label):
    """The elements the solution without one kind of limit has outside it, as a phrase ('' for none)."""
    if kind is _free_voltage:
        rows = []
        for b in net.bus.index[net.bus['in_service'].astype(bool)]:
            v, low, high = (float(x) for x in (free.res_bus.at[b, 'vm_pu'], net.bus.at[b, 'min_vm_pu'], net.bus.at[b, 'max_vm_pu']))
            if limit_check.below(v, low):
                rows.append((low - v, b, v, low, '.3f'))
            elif limit_check.above(v, high):
                rows.append((v - high, b, v, high, '.3f'))
        return 'bus ' + _names(rows, lambda b: label('bus', b), ' pu') if rows else ''
    if kind is _free_loading:
        parts = []
        for table in _BRANCHES:
            t = net[table]
            if not len(t) or 'max_loading_percent' not in t:
                continue
            rows = []
            for i in t.index[t['in_service'].astype(bool)]:
                x, limit = float(free[f'res_{table}'].at[i, 'loading_percent']), float(t.at[i, 'max_loading_percent'])
                if np.isfinite(limit) and limit_check.above(x, limit):
                    rows.append((x - limit, i, x, limit, '.0f'))
            if rows:
                parts.append(('line ' if table == 'line' else 'transformer ') + _names(rows, lambda i, k=table: label(k, i), ' %'))
        return '; '.join(parts)
    parts = []
    for table in _SOURCES:
        t = net[table]
        rows = []
        for i in t.index[t['in_service'].astype(bool)] if len(t) else ():
            q = float(free[f'res_{table}'].at[i, 'q_mvar'])
            for column, sign in (('min_q_mvar', -1.0), ('max_q_mvar', 1.0)):
                limit = float(t.at[i, column]) if column in t else np.nan
                if np.isfinite(limit) and sign * (q - limit) > 1e-3 * max(1.0, abs(limit)):
                    rows.append((sign * (q - limit), i, q, limit, '.1f'))
        if rows:
            parts.append({'gen': 'generator ', 'ext_grid': 'grid '}.get(table, 'source ') + _names(rows, lambda i, k=table: label(k, i), ' Mvar'))
    return '; '.join(parts)


def reason(net, solve, label, clock=time.monotonic):
    """
    A sentence or two on why solve(net) - an AC optimal power flow that raises
    when it finds nothing - has no answer; '' when it could not be looked into.
    label(table, index) names an element.
    """
    if len(net.bus) > MAX_BUSES:
        return ''
    start = clock()

    def widened(*kinds):
        trial = copy.deepcopy(net)
        for free, by in kinds:
            free(trial, by)
        try:
            solve(trial)
        except Exception:                       # noqa: BLE001 - no solution this way either
            return None
        ok = np.isfinite(trial.res_bus.loc[trial.bus['in_service'].astype(bool), 'vm_pu']).all()
        return trial if ok else None

    widest = [(free, steps[-1]) for _, free, steps, _ in KINDS]
    everything = widened(*widest)
    if everything is None:
        if widened(*widest, (_free_p, 2.0)) is not None:
            return ('The active power limits leave no solution that the solver can find: with only the voltage, reactive power and '
                    'loading limits widened there is none, with the active power limits widened too there is one. Compare what the '
                    'sources may give, and their minimum outputs, with the load and the losses.')
        return ('No solution was found even with the voltage, reactive power, loading and active power limits widened far, so the '
                'limits are not the reason. Look at whether the load flow of this network solves, at its data, and at the costs.')
    alone = []
    for name, free, steps, unit in KINDS:
        if clock() - start > BUDGET_S:
            break
        if widened((free, steps[-1])) is None:
            continue
        for by in steps:
            trial = widened((free, by))
            if trial is not None:
                outside = _outside(net, trial, free, label)
                alone.append(f'with {name} ' + (f'{unit.format(by)} wider' if by != steps[-1] else 'taken away')
                             + (f' (outside them then: {outside})' if outside else ''))
                break
    if alone:
        return ('The limits leave no solution that the solver can find. It finds one ' + ', and also one '.join(alone)
                + '. Widen those limits, or add support where they are passed.')
    return ('The limits leave no solution that the solver can find: it finds one only with several kinds of them - voltage, reactive '
            'power, loading - widened together. In that solution '
            + ('; '.join(filter(None, (_outside(net, everything, free, label) for _, free, _, _ in KINDS))) or 'none is passed by much')
            + ' would be outside.')
