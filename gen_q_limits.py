"""
A generator's reactive limits as drawn: which of them are limits.

The canvas stores 0 / 0 for a generator nobody gave limits, and an imported
network has 0 / 0 for a machine that gives no reactive power. Electrisim kept
limits only when the upper was above the lower, so every equal pair was dropped
and the machine left unlimited: in the reduced GB network, with a line out, the
five at 0 / 0 supplied whatever their buses lacked and a bus stood at 1.000 pu
where ETAP, its machines at their limits, has 0.900.

Equal limits other than 0 / 0 are limits. 0 / 0 is where another generator on
the same bus has limits; otherwise it is none given. ``warning`` names the
generators at 0 / 0 in a network that has limits elsewhere, where either
reading may be meant.
"""
FIELDS = ('min_q_mvar', 'max_q_mvar')
DRAWN = ('drawn_min_q_mvar', 'drawn_max_q_mvar')        # as the load flow screen sends them, for its warning alone
STUDIES = ('contingencyanalysis', 'optimalpowerflow', 'voltagestability')     # that hold generators to their limits
MAX_NAMED = 10


def _pair(row, keys):
    """(lower, upper) as drawn; None where either is missing or they are the wrong way round."""
    try:
        low, high = (float(row.get(key)) for key in keys)
    except (TypeError, ValueError):
        return None
    return (low, high) if high >= low else None


def read(in_data, keys=FIELDS):
    """({generator's key in in_data: (lower, upper)}, [keys of 0 / 0 taken as zero], [keys of 0 / 0 taken as none given])."""
    drawn = {k: _pair(v, keys) for k, v in in_data.items()
             if isinstance(v, dict) and str(v.get('typ', '')).startswith('Generator')}
    limits = {k: p for k, p in drawn.items() if p is not None and p != (0.0, 0.0)}
    zeros = [k for k, p in drawn.items() if p == (0.0, 0.0)]
    limited_buses = {in_data[k].get('bus') for k in limits}
    held = [k for k in zeros if in_data[k].get('bus') in limited_buses]
    limits.update((k, (0.0, 0.0)) for k in held)
    return limits, held, [k for k in zeros if k not in limits]


def warning(in_data, params):
    """
    What to tell the study with these parameters of the generators at 0 / 0; None where it holds no generator to its
    limits, and in a network with none at 0 / 0 or with no limits at all.
    """
    params = params if isinstance(params, dict) else {}
    study = str(params.get('typ', '')).lower().replace(' ', '')
    on = str(params.get('q_limits') or 'true').strip().lower() not in ('false', '0', 'no', 'off')
    if not on or not any(s in study for s in STUDIES):
        return None
    limits, held, free = read(in_data)
    if not limits or not (held or free):
        return None

    def named(keys):
        def label(k):
            bus = next((v for v in in_data.values() if isinstance(v, dict) and v.get('name') == in_data[k].get('bus')), {})
            return (f"'{in_data[k].get('userFriendlyName') or in_data[k].get('name')}' at bus "
                    f"'{bus.get('userFriendlyName') or in_data[k].get('bus')}'")
        more = f' and {len(keys) - MAX_NAMED} more' if len(keys) > MAX_NAMED else ''
        return ', '.join(label(k) for k in keys[:MAX_NAMED]) + more

    parts = []
    if free:
        parts.append(f'{len(free)} taken as having no limits, so voltages may be better than they can hold: {named(free)}. '
                     'If they give no reactive power, set limits just apart, such as -0.001 and 0.001 Mvar')
    if held:
        parts.append(f'{len(held)} taken as giving no reactive power, as another generator on the bus has limits: {named(held)}')
    return f'{len(free) + len(held)} generator(s) have reactive limits of 0 / 0. ' + '. '.join(parts) + '.'
