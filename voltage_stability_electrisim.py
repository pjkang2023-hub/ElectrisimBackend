"""
Voltage stability curves on the drawn network, by load flow.

PV curve: every load raised together at its own power factor, by a factor lam from the drawn
network, each step started from the last, until the load flow no longer solves; then bisection
to the last factor that does. That is the nose, to the tolerance set. A solution dropping suddenly
from the last (a step onto the lower branch) is taken as past the nose. Generators stay at their
set power unless scale_gens, so the slack bus takes the rise.

Its lower branch (lower_branch, on unless 'false'), past the nose: the load factor no longer
fixes a point there, so the weakest bus's voltage does - a generator of no power holds it, as the
QV curve's does, stepped down from the nose by lower_v_step_pu, and the load factor is the one at
which that generator gives no reactive power (found by secant, then bisection), where the network's own solution
has that voltage. It stops at lambda_lower_min (0.3 by default) or lower_v_min_pu (0.3).

Generators' reactive limits (min_q_mvar, max_q_mvar) are held unless q_limits is 'false': a
machine or converter at its limit lets its voltage go and brings the nose in. Each one reaching a
limit is reported with the load factor where it first did.

QV curve: a fictitious generator at the bus holds its voltage, stepped down from v_max_pu; the
reactive power it supplies, against that voltage. Q at its lowest is the bus's reactive margin:
its negative is how much reactive load the bus can take before collapse, and a positive lowest
Q means the bus already needs that much support. The generators' reactive limits are held here as
on the PV curve (q_limits), the fictitious generator's own unlimited: without them the machines
nearby give whatever the bus asks and the margin comes out several times too large.

The nose ignores thermal limits, so the first line or transformer past its rating along the curve is
reported apart, first_thermal_limit, by interpolating between the steps: usually the margin that matters.

Each curve is at the network's own topology: run it again with an element out for N-1.
"""
import copy
import math
from collections import Counter

import numpy as np
import pandapower as pp

import pandapower_electrisim as pe

JUMP_PU = 0.15          # a fall between steps larger than this is off the upper branch


def _f(value, default):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _names(net):
    names = getattr(net, 'user_friendly_names', {}) or {}
    return {b: str(names.get(net.bus.at[b, 'name']) or net.bus.at[b, 'name']) for b in net.bus.index}


def _hidden(net):
    aux = net.bus['electrisim_aux'] == True if 'electrisim_aux' in net.bus.columns else None
    return {b for b in net.bus.index if aux is not None and aux.at[b]}


def _solve(net, lam, base, warm):
    """A copy of net at load factor lam, solved from net's results; None if it does not solve."""
    trial = copy.deepcopy(net)
    trial.load['scaling'] = base['load'] * lam
    if base['gen'] is not None:
        trial.gen.loc[base['gen_index'], 'p_mw'] = base['gen'] * lam
    if base['sgen'] is not None:
        trial.sgen['scaling'] = base['sgen'] * lam
    try:
        pe._electrisim_runpp(trial, algorithm='nr', calculate_voltage_angles=True, init='results' if warm else 'auto', max_iteration=30,
                             enforce_q_lims=base.get('q_limits', False))
    except pp.LoadflowNotConverged:
        return None
    vm = trial.res_bus['vm_pu'].to_numpy()
    if not np.isfinite(vm).any():
        return None
    return trial


def _heaviest(n):
    """The most loaded line or transformer, per cent of its rating, and its name."""
    names = getattr(n, 'user_friendly_names', {}) or {}
    best = (0.0, None)
    for table in ('line', 'trafo', 'trafo3w'):
        res = n[f'res_{table}'] if f'res_{table}' in n else None
        if res is None or not len(res) or 'loading_percent' not in res.columns:
            continue
        loading = res['loading_percent'].to_numpy(dtype=float)
        if not np.isfinite(loading).any():
            continue
        k = int(np.nanargmax(loading))
        if loading[k] > best[0]:
            raw = str(n[table].at[res.index[k], 'name'])
            best = (float(loading[k]), str(names.get(raw) or raw))
    return best


def _first_limit(points, heaviest):
    """Where the heaviest loading first passes 100 %, interpolated; its load factor, power and element."""
    if heaviest[0][0] > 100.0:
        return {'lambda': 1.0, 'p_total_mw': round(points[0][1], 4), 'element': heaviest[0][1], 'loading_percent': round(heaviest[0][0], 2), 'margin_mw': 0.0, 'already_over': True}
    for k in range(1, len(points)):
        if heaviest[k][0] > 100.0:
            a = (100.0 - heaviest[k - 1][0]) / max(heaviest[k][0] - heaviest[k - 1][0], 1e-9)
            lam = points[k - 1][0] + a * (points[k][0] - points[k - 1][0])
            p = points[k - 1][1] + a * (points[k][1] - points[k - 1][1])
            return {'lambda': round(lam, 5), 'p_total_mw': round(p, 4), 'element': heaviest[k][1], 'loading_percent': 100.0,
                    'margin_mw': round(p - points[0][1], 4), 'already_over': False}
    return None


def _at_q_limit(n):
    """The generators at a reactive limit in n's results: {index: 'max' or 'min'}."""
    out = {}
    if not len(n.gen) or 'max_q_mvar' not in n.gen.columns:
        return out
    for g in n.gen.index:
        if g not in n.res_gen.index or not bool(n.gen.at[g, 'in_service']) or str(n.gen.at[g, 'name']) in (LOWER_GEN, QV_GEN):
            continue
        q = float(n.res_gen.at[g, 'q_mvar'])
        for side, lim in (('max', n.gen.at[g, 'max_q_mvar']), ('min', n.gen.at[g, 'min_q_mvar'])):
            lim = _f(lim, float('nan'))
            if math.isfinite(lim) and abs(q - lim) <= 1e-4 * max(1.0, abs(lim)):
                out[g] = side
    return out


def _gen_labels(net):
    """Each generator's name; with its bus's where several share one, so that each can be told apart."""
    friendly = getattr(net, 'user_friendly_names', {}) or {}
    buses = _names(net)
    raw = {g: str(friendly.get(net.gen.at[g, 'name']) or net.gen.at[g, 'name']) for g in net.gen.index}
    count = Counter(raw.values())
    out = {g: name if count[name] == 1 else f"{name} at {buses.get(net.gen.at[g, 'bus'], net.gen.at[g, 'bus'])}" for g, name in raw.items()}
    count = Counter(out.values())
    return {g: name if count[name] == 1 else f'{name} ({g})' for g, name in out.items()}


LOWER_GEN = 'PV curve lower branch'
QV_GEN = 'QV curve'
NO_LIMIT = 1e9
MAX_LOWER_SOLVES = 250


def _voltage_controlled_buses(net):
    """Buses whose voltage an in-service generator, external grid, SSC or VSC sets, with every bus
    joined to one by a closed bus-bus switch (pandapower merges those into one bus)."""
    held = set()
    for table in ('gen', 'ext_grid', 'ssc', 'vsc'):
        df = getattr(net, table, None)
        if df is None or not len(df) or 'bus' not in df.columns:
            continue
        on = df['in_service'] if 'in_service' in df.columns else [True] * len(df)
        held |= {int(b) for b, ok in zip(df['bus'], on) if bool(ok)}
    sw = getattr(net, 'switch', None)
    if sw is not None and len(sw):
        ties = sw[(sw['et'] == 'b') & (sw['closed'].astype(bool))]
        pairs = [(int(a), int(b)) for a, b in zip(ties['bus'], ties['element'])]
        grown = True
        while grown:
            grown = False
            for a, b in pairs:
                if (a in held) != (b in held):
                    held |= {a, b}
                    grown = True
    return held


def _lower_branch(nose, lam_nose, base, bus, shown, params, p_total, voltages):
    """
    Past the nose: the weakest bus held at each voltage below the nose's by a generator of no power, and
    the load factor where that generator gives no reactive power. [(lam, p, voltages)], and why it stopped.
    """
    dv = max(_f(params.get('lower_v_step_pu'), 0.02), 1e-3)
    lam_min = _f(params.get('lambda_lower_min'), 0.3)
    v_min = _f(params.get('lower_v_min_pu'), 0.3)
    work = copy.deepcopy(nose)
    v = float(nose.res_bus.at[bus, 'vm_pu'])
    g = pp.create_gen(work, bus, p_mw=0.0, vm_pu=v, name=LOWER_GEN, slack=False, min_q_mvar=-NO_LIMIT, max_q_mvar=NO_LIMIT)
    tol_q = 1e-5 * max(abs(p_total(nose)), 1.0)
    solves = 0

    def keep_limited(n):
        """
        The machines at their reactive limit in n made fixed P and Q, for the solves that start from it: each would
        otherwise begin with every machine holding its voltage again, far from the branch, and find it slowly or not.
        """
        if not base.get('q_limits') or base['gen'] is not None or base['sgen'] is not None or getattr(n, 'electrisim_pcs', None):
            return
        slack = n.gen['slack'].fillna(False).astype(bool) if 'slack' in n.gen.columns else None
        for i in _at_q_limit(n):
            if slack is not None and slack.at[i]:
                continue
            n.gen.at[i, 'in_service'] = False
            pp.create_sgen(n, int(n.gen.at[i, 'bus']), p_mw=float(n.res_gen.at[i, 'p_mw']), q_mvar=float(n.res_gen.at[i, 'q_mvar']), name=f'{LOWER_GEN} {i}')

    keep_limited(work)

    def q_at(lam, start):
        nonlocal solves
        solves += 1
        trial = _solve(start, lam, base, True)
        if trial is None:
            return None, None
        return float(trial.res_gen.at[g, 'q_mvar']), trial

    # The nose found lies below the true one by up to the tolerance, so just past it the load factor can be a
    # little above lam_nose: held at lam_nose the search stuck there, and the branch ended at its first points.
    lam_top = 1.05 * lam_nose

    def load_factor(v, start, near, probe):
        """The load factor where the held bus needs no reactive power at voltage v, and its solution; None if none."""
        start.gen.at[g, 'vm_pu'] = v
        expected = start.res_bus['vm_pu'].to_numpy(dtype=float)

        def look(lam, at):
            q, n = q_at(lam, at)
            # Another solution than the one followed (the upper branch's, say) is no use.
            if n is not None and np.nanmax(np.abs(n.res_bus['vm_pu'].to_numpy(dtype=float) - expected)) > JUMP_PU:
                return None, None
            return q, n

        a, b = near, near - probe * lam_nose
        qa, na = look(a, start)
        qb, nb = look(b, start)
        if (qa is None) != (qb is None):                      # the edge of what solves: both probes on its good side
            if qa is None:
                a, qa, na = b, qb, nb
                b = a - probe * lam_nose
            else:
                b = a + probe * lam_nose
            qb, nb = look(b, na)
        for _ in range(25):
            if qa is None or qb is None:
                return None
            if abs(qa) < tol_q:
                return a, na
            if abs(qb) < tol_q:
                return b, nb
            bracket = (qa < 0.0) != (qb < 0.0)
            if bracket and abs(b - a) < 1e-7 * lam_nose:      # a generator meeting its limit: Q steps across zero
                return b, nb
            c = b - qb * (b - a) / (qb - qa) if qb != qa else None
            if bracket:
                lo, hi = min(a, b), max(a, b)
                edge = 0.02 * (hi - lo)
                c = 0.5 * (lo + hi) if c is None else min(max(c, lo + edge), hi - edge)
            elif c is None:
                return None
            c = min(max(c, 0.0), lam_top)
            nearest, nn = (b, nb) if abs(c - b) <= abs(c - a) else (a, na)
            qc, nc = look(c, nn)
            for _ in range(5):                                # no solution there: less far
                if qc is not None:
                    break
                c = 0.5 * (c + nearest)
                qc, nc = look(c, nn)
            if qc is None or c in (a, b):
                return None
            if bracket and (qc < 0.0) == (qb < 0.0):          # keep the pair across zero
                b, qb, nb = c, qc, nc
            elif bracket:
                a, qa, na = c, qc, nc
            elif abs(qb) <= abs(qa):
                a, qa, na, b, qb, nb = b, qb, nb, c, qc, nc
            else:
                b, qb, nb = c, qc, nc
        return None

    def predicted(v_new):
        """The last solution, its voltages and load factor carried on along the branch to v_new."""
        start = copy.deepcopy(trail[-1][2])
        if len(trail) < 2:
            return start, trail[-1][1]
        (v0, l0, n0), (v1, l1, n1) = trail[-2:]
        k = (v_new - v1) / (v1 - v0)
        for col in ('vm_pu', 'va_degree'):
            x0, x1 = (n.res_bus[col].to_numpy(dtype=float) for n in (n0, n1))
            start.res_bus[col] = x1 + k * (x1 - x0)
        return start, l1 + k * (l1 - l0)

    # The held bus's voltage falls along the branch, but each step at a fixed load factor has a turning point of
    # its own: past it only a start close to the answer finds it, so each step begins from the last two carried on.
    points, trail, stop = [], [(v, lam_nose, work)], None
    h, easy = dv, 0
    while True:
        if solves > MAX_LOWER_SOLVES:
            stop = f'{MAX_LOWER_SOLVES} load flows were used; a larger voltage step reaches further'
            break
        if v - h < v_min:
            stop = f'the weakest bus reached {v_min:g} pu'
            break
        found = None
        for probe in (0.02, 1e-3) if len(trail) < 2 else (1e-3, 1e-5):
            start, near = predicted(v - h)
            found = load_factor(v - h, start, near, probe)
            if found is not None:
                break
        if found is None and h > dv / 8.0:
            h, easy = 0.5 * h, 0                              # a shorter step from the last solution
            continue
        if found is None:
            stop = f'no solution with the weakest bus at {v - h:.3f} pu (its voltage turns back up there, or the branch ends)'
            break
        v -= h
        easy += 1
        if easy >= 3:
            h, easy = min(2.0 * h, dv), 0
        lam_now, last = found
        keep_limited(last)
        trail = [trail[-1], (v, lam_now, last)]
        points.append((lam_now, p_total(last), voltages(last)))
        if lam_now < lam_min:
            stop = f'the load factor fell below {lam_min:g}'
            break
    return points, stop


def pv_curve(net, params):
    tol = max(_f(params.get('tolerance'), 0.002), 1e-4)
    step = max(_f(params.get('step'), 0.1), tol)
    lam_max = _f(params.get('lambda_max'), 20.0)
    scale_gens = str(params.get('scale_gens') or '').lower() in ('true', '1', 'yes')
    if not len(net.load):
        return {'error': True, 'message': 'A PV curve needs a load to raise.'}
    base = {'load': net.load['scaling'].to_numpy(dtype=float).copy(),
            'gen': net.gen['p_mw'].to_numpy(dtype=float).copy() if scale_gens and len(net.gen) else None,
            'gen_index': net.gen.index.copy(),
            'sgen': net.sgen['scaling'].to_numpy(dtype=float).copy() if scale_gens and len(net.sgen) else None,
            'q_limits': str(params.get('q_limits') or 'true').strip().lower() not in ('false', '0', 'no', 'off')}
    last = _solve(net, 1.0, base, False)
    if last is None:
        return {'error': True, 'message': 'The load flow does not solve at the drawn load.'}
    names, hidden = _names(net), _hidden(net)
    shown = [b for b in net.bus.index if b not in hidden and np.isfinite(last.res_bus.at[b, 'vm_pu'])]

    def p_total(n):
        return float(n.res_load['p_mw'].sum())

    def voltages(n):
        return {b: float(n.res_bus.at[b, 'vm_pu']) for b in shown}

    def on_branch(n, prev):
        return n is not None and all(np.isfinite(n.res_bus.at[b, 'vm_pu']) and n.res_bus.at[b, 'vm_pu'] >= prev.res_bus.at[b, 'vm_pu'] - JUMP_PU for b in shown)

    points = [(1.0, p_total(last), voltages(last))]
    heavy = [_heaviest(last)]
    limited = {}
    labels = _gen_labels(net)

    def note_limits(n, lam_n):
        for g, side in _at_q_limit(n).items():
            limited.setdefault(g, {'generator': labels.get(g, str(g)), 'limit': side, 'lambda': round(lam_n, 5)})

    note_limits(last, 1.0)
    lam = 1.0
    bound = None
    while lam < lam_max:
        trial = _solve(last, min(lam + step, lam_max), base, True)
        if not on_branch(trial, last):
            bound = lam + step
            break
        lam = min(lam + step, lam_max)
        last = trial
        points.append((lam, p_total(last), voltages(last)))
        heavy.append(_heaviest(last))
        note_limits(last, lam)
    if bound is None:
        warnings = [f'No nose found up to {lam_max:g} times the drawn load.']
    else:
        warnings = []
        low, high = lam, bound
        while high - low > tol:
            mid = 0.5 * (low + high)
            trial = _solve(last, mid, base, True)
            if on_branch(trial, last):
                low, last = mid, trial
                points.append((mid, p_total(last), voltages(last)))
                heavy.append(_heaviest(last))
                note_limits(last, mid)
            else:
                high = mid
        lam = low
    p0 = points[0][1]
    nose_v = voltages(last)
    weakest = min(nose_v, key=lambda b: nose_v[b])
    lower = None
    # The lower branch holds a bus with a generator of its own; a bus whose voltage another element
    # already sets (a generator at its Q limit is often the weakest at the nose) cannot take a second
    # set point, so the weakest bus nothing holds is traced.
    held = _voltage_controlled_buses(last)
    free = [b for b in nose_v if b not in held]
    lower_bus = min(free, key=lambda b: nose_v[b]) if free else None
    if bound is not None and lower_bus is None:
        warnings.append('No lower branch: every bus shown has its voltage set by a generator or grid.')
    if bound is not None and lower_bus is not None and str(params.get('lower_branch') or 'true').strip().lower() not in ('false', '0', 'no', 'off'):
        low_points, why = _lower_branch(last, lam, base, lower_bus, shown, params, p_total, voltages)
        lower = {'lambda': [round(x[0], 5) for x in low_points], 'p_total_mw': [round(x[1], 4) for x in low_points],
                 'buses': [{'name': names[b], 'vm_pu': [round(x[2][b], 5) for x in low_points]} for b in shown], 'stopped': why, 'held_bus': names[lower_bus]}
    return {'error': False, 'lower_branch': lower, 'q_limited': sorted(limited.values(), key=lambda x: x['lambda']), 'lambda': [round(p[0], 5) for p in points], 'p_total_mw': [round(p[1], 4) for p in points],
            'buses': [{'name': names[b], 'vm_pu': [round(p[2][b], 5) for p in points]} for b in shown],
            'nose': None if bound is None else {'lambda': round(lam, 5), 'p_total_mw': round(p_total(last), 4), 'margin_mw': round(p_total(last) - p0, 4),
                                               'margin_percent': round(100.0 * (lam - 1.0), 3), 'weakest_bus': names[weakest], 'weakest_vm_pu': round(nose_v[weakest], 5)},
            'first_thermal_limit': _first_limit(points, heavy), 'max_loading_percent': [round(x[0], 2) for x in heavy],
            'p_base_mw': round(p0, 4), 'warnings': warnings + list(getattr(last, 'warnings', []) or [])}


def qv_curve(net, params):
    name = str(params.get('qv_bus') or '').strip()
    hit = [b for b in net.bus.index if name and name in (str(net.bus.at[b, 'name']), _names(net)[b])]
    if not hit:
        return {'error': True, 'message': f"A QV curve needs a bus: no bus '{name}'."}
    bus = hit[0]
    v_max, v_min = _f(params.get('v_max_pu'), 1.1), _f(params.get('v_min_pu'), 0.4)
    step = max(_f(params.get('v_step_pu'), 0.02), 1e-3)
    q_limits = str(params.get('q_limits') or 'true').strip().lower() not in ('false', '0', 'no', 'off')
    labels = _gen_labels(net)
    work = copy.deepcopy(net)
    g = pp.create_gen(work, bus, p_mw=0.0, vm_pu=v_max, name=QV_GEN, slack=False, min_q_mvar=-NO_LIMIT, max_q_mvar=NO_LIMIT)
    # The bus's own machines hold no voltage of theirs beside the fictitious generator's (two set points on one bus do
    # not solve): each keeps its power, and its reactive power is taken off the bus's need.
    own = [i for i in work.gen.index if i != g and int(work.gen.at[i, 'bus']) == int(bus) and bool(work.gen.at[i, 'in_service'])]
    for i in own:
        scale = _f(work.gen.at[i, 'scaling'], 1.0) if 'scaling' in work.gen.columns else 1.0
        work.gen.at[i, 'in_service'] = False
        pp.create_sgen(work, bus, p_mw=float(work.gen.at[i, 'p_mw']) * scale, q_mvar=0.0, name=f'{QV_GEN} {i}')

    def reach(i, col):
        return _f(work.gen.at[i, col], float('nan')) if col in work.gen.columns else float('nan')

    bounded = q_limits and all(math.isfinite(reach(i, c)) for i in own for c in ('min_q_mvar', 'max_q_mvar'))

    def supplied(n, v):
        """The fictitious generator's reactive power: the bus's need less its own machines', each at its upper limit
        while the bus is held below its set voltage, at its lower one above it, and between them at it."""
        q = float(n.res_gen.at[g, 'q_mvar'])
        if not bounded:
            return q
        for i in own:
            low, high, dv = reach(i, 'min_q_mvar'), reach(i, 'max_q_mvar'), v - float(work.gen.at[i, 'vm_pu'])
            q -= high if dv < -1e-6 else low if dv > 1e-6 else min(max(q, low), high)
        return q

    limited = {}
    points = []
    warnings = []
    if own and not bounded:
        warnings.append("The bus's own machine has no reactive limit here: the curve is what the bus needs in all, that machine's share included.")
    warm = False
    v = v_max
    while v >= v_min - 1e-9:
        work.gen.at[g, 'vm_pu'] = v
        try:
            pe._electrisim_runpp(work, algorithm='nr', calculate_voltage_angles=True, init='results' if warm else 'auto', max_iteration=30,
                                 enforce_q_lims=q_limits)
        except pp.LoadflowNotConverged:
            warnings.append(f'The load flow did not solve at {v:.3f} pu, so the curve stops there.')
            break
        points.append((round(v, 5), supplied(work, v)))
        if q_limits:
            for i, side in _at_q_limit(work).items():
                limited.setdefault((i, side), {'generator': labels.get(i, str(i)), 'limit': side, 'v_pu': round(v, 5)})
        warm = True
        v -= step
    if not points:
        return {'error': True, 'message': 'The load flow did not solve at any voltage tried.', 'warnings': warnings}
    k = int(np.argmin([q for _, q in points]))
    q_min, v_crit = points[k][1], points[k][0]
    if k == len(points) - 1:
        warnings.append('Q is lowest at the end of the range: widen it to find the true minimum.')
    return {'error': False, 'bus': _names(net)[bus], 'v_pu': [p[0] for p in points], 'q_mvar': [round(p[1], 4) for p in points],
            'q_min_mvar': round(q_min, 4), 'v_at_q_min_pu': v_crit, 'reactive_margin_mvar': round(-q_min, 4), 'q_limits': q_limits, 'limited': list(limited.values()),
            'warnings': warnings + list(getattr(net, 'warnings', []) or [])}


def study(net, params):
    kind = str(params.get('curve') or 'pv').strip().lower()
    return qv_curve(net, params) if kind == 'qv' else pv_curve(net, params)
