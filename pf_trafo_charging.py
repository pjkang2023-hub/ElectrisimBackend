"""
Transformers with charging (a negative i0_percent) in pandapower.

A transformer's no-load current normally magnetises it: it draws reactive
power. Transmission data gives some transformers charging instead, which
supplies it - MATPOWER's and PSS/E's branch b on a transformer - and it comes
over as a negative i0_percent. pandapower 3.3 squares i0_percent and makes
every one inductive, so such a transformer took the reactive power it should
have given: 165 Mvar each way on the IEEE 118-bus system, 0.018 pu at one bus.

``install()`` gives the branch its sign back wherever pandapower builds it
(load flow, contingency, optimal power flow, time series). Once, process-wide;
idempotent. A transformer whose i0_percent is not negative is unchanged.
"""
import functools

import numpy as np

import pandapower.build_branch as _build_branch


def install():
    original = _build_branch._calc_y_from_dataframe
    if getattr(original, '_electrisim_charging', False):
        return

    @functools.wraps(original)
    def _calc_y_from_dataframe(mode, trafo_df, vn_lv, vn_trafo_lv, net_sn_mva):
        g, b = original(mode, trafo_df, vn_lv, vn_trafo_lv, net_sn_mva)
        i0 = _build_branch.get_trafo_values(trafo_df, 'i0_percent')
        return g, np.where(i0 < 0, np.abs(b), b)

    _calc_y_from_dataframe._electrisim_charging = True
    _build_branch._calc_y_from_dataframe = _calc_y_from_dataframe


# The same for a script exported to run on pandapower alone.
EXPORT_LINES = [
    "# A negative i0_percent is a transformer's charging: it supplies reactive power.",
    "# pandapower ignores the sign, so it is given back here.",
    "import numpy as np",
    "import pandapower.build_branch as _bb",
    "_calc_y = _bb._calc_y_from_dataframe",
    "def _calc_y_with_charging(mode, trafo_df, *args):",
    "    g, b = _calc_y(mode, trafo_df, *args)",
    "    return g, np.where(_bb.get_trafo_values(trafo_df, 'i0_percent') < 0, np.abs(b), b)",
    "_bb._calc_y_from_dataframe = _calc_y_with_charging",
    "",
]
