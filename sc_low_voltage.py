"""
IEC 60909's low voltage reaches up to 1 kV, 1 kV included (IEC 60909-0, table 1: 100 V to 1000 V).

pandapower 3.3 counts only buses below 1 kV. At exactly 1 kV it took the
medium-voltage factors: c_max 1.10 whatever the voltage tolerance and c_min
1.00, where 6 % gives 1.05 and 0.95. The IEEE 30-bus network's 1 kV bus read
2.4 % above ETAP. The peak factor's limit in method B, 1.8 for low voltage and
2.0 above it, had the same boundary.

``install()`` shows both functions a 1 kV bus as one just below it, so there is
no second copy of their tables. Once, process-wide; idempotent. A network with
no bus of exactly 1 kV is computed exactly as before.
"""
import functools
import importlib

import numpy as np

from pandapower.pypower.idx_bus import BASE_KV

LV_MAX_KV = 1.0
_TOL = 1e-9                     # 1000 V written in kV, or worked out from a ratio


def is_low_voltage(vn_kv):
    return vn_kv <= LV_MAX_KV + _TOL


def _with_1kv_as_low_voltage(original):
    @functools.wraps(original)
    def run(net, ppc):
        kv = ppc['bus'][:, BASE_KV]
        at = np.flatnonzero((kv >= LV_MAX_KV) & is_low_voltage(kv))
        if not len(at):
            return original(net, ppc)
        given = kv[at].copy()
        ppc['bus'][at, BASE_KV] = np.nextafter(LV_MAX_KV, 0.0)
        try:
            return original(net, ppc)
        finally:
            ppc['bus'][at, BASE_KV] = given
    run._electrisim_1kv = True
    return run


def install():
    for module, name in (('pandapower.build_bus', '_add_c_to_ppc'), ('pandapower.shortcircuit.kappa', '_kappa_method_b')):
        module = importlib.import_module(module)
        original = getattr(module, name)
        if not getattr(original, '_electrisim_1kv', False):
            setattr(module, name, _with_1kv_as_low_voltage(original))


# The same for a script exported to run on pandapower alone.
EXPORT_LINES = [
    "# IEC 60909 counts 1 kV itself as low voltage; pandapower only what is below it.",
    "import pandapower.build_bus as _bus, pandapower.shortcircuit.kappa as _kappa",
    "def _with_1kv_as_low_voltage(f):",
    "    def run(net, ppc):",
    "        kv = ppc['bus'][:, 9].copy()             # BASE_KV",
    "        ppc['bus'][abs(kv - 1.0) < 1e-9, 9] = 1.0 - 1e-12",
    "        try:",
    "            return f(net, ppc)",
    "        finally:",
    "            ppc['bus'][:, 9] = kv",
    "    return run",
    "_bus._add_c_to_ppc = _with_1kv_as_low_voltage(_bus._add_c_to_ppc)",
    "_kappa._kappa_method_b = _with_1kv_as_low_voltage(_kappa._kappa_method_b)",
    "",
]
