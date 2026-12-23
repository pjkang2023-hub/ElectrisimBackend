"""
IEC 60909's peak factor by method C (equivalent frequency), with every
source's reactance at the equivalent frequency, as pandapower 3.3 does not.

Method C takes the network at fc = 20 Hz (24 Hz at 60 Hz): each reactance
times fc/f, then kappa from R/X_c x fc/f. pandapower scales the branches and
a bus shunt with a conductance, but not one with none - its "TODO: Check
this" - so an external grid given R/X 0 kept its 50 Hz reactance, as did a
generator given no resistance (its fictitious R_Gf is only in the peak's
admittance: the radial reference grid's gas engine, ip up to 1 % off). On a
meshed network with a stiff grid that took kappa high: bess_overvoltage's
132 kV POC 1.506 for the 1.447 ETAP and PSCAD give (ip +4.1 %), the same
hand-worked at fc with and without the grid scaled.

``install()`` puts this method C in pandapower's kappa module, where
_add_kappa_to_ppc calls it. Once, process-wide; idempotent.
"""
import copy
import importlib

import numpy as np
from scipy.sparse.linalg import factorized

from pandapower.pypower.idx_brch import BR_X
from pandapower.pypower.idx_bus import BS, GS
from pandapower.pypower.idx_bus_sc import BS_P, GS_P, R_EQUIV, X_EQUIV

_kappa_mod = importlib.import_module('pandapower.shortcircuit.kappa')


def scale_shunts_to_fc(bus, ratio):
    """
    Each bus shunt at the equivalent frequency, in place: an inductive one
    (a source's impedance, R + jX) with X x ratio; a pure capacitance with
    its susceptance x ratio.
    """
    g = bus[:, GS].astype(float)
    b = bus[:, BS].astype(float)
    capacitive = (g == 0) & (b > 0)
    other = ((g != 0) | (b != 0)) & ~capacitive
    if np.any(other):
        z = 1.0 / (g[other] + 1j * b[other])
        y = 1.0 / (z.real + 1j * z.imag * ratio)
        bus[other, GS] = y.real
        bus[other, BS] = y.imag
    if np.any(capacitive):
        bus[capacitive, BS] = b[capacitive] * ratio


def kappa_method_c(net, ppc):
    """pandapower's _kappa_method_c, with every bus shunt at fc."""
    if net.f_hz == 50:
        fc = 20
    elif net.f_hz == 60:
        fc = 24
    else:
        raise ValueError("Frequency has to be 50 Hz or 60 Hz according to the standard")
    ratio = fc / net.f_hz
    ppc_c = copy.deepcopy(ppc)
    ppc_c["branch"][:, BR_X] *= ratio
    # Generators: their peak admittances, as pandapower.
    gens = ~np.isnan(ppc_c["bus"][:, GS_P])
    ppc_c["bus"][np.ix_(gens, [BS, GS])] = ppc_c["bus"][np.ix_(gens, [BS_P, GS_P])]
    scale_shunts_to_fc(ppc_c["bus"], ratio)
    _kappa_mod._calc_ybus(ppc_c)
    if net["_options"]["inverse_y"]:
        _kappa_mod._calc_zbus(net, ppc_c)
    else:
        ppc_c["internal"]["ybus_fact"] = factorized(ppc_c["internal"]["Ybus"])
    _kappa_mod._calc_rx(net, ppc_c, np.arange(ppc_c["bus"].shape[0]))
    rx_equiv_c = ppc_c["bus"][:, R_EQUIV] / ppc_c["bus"][:, X_EQUIV] * ratio
    return _kappa_mod._kappa(rx_equiv_c)


kappa_method_c._electrisim_kappa_c = True


def install():
    if getattr(_kappa_mod._kappa_method_c, '_electrisim_kappa_c', False):
        return
    _kappa_mod._kappa_method_c = kappa_method_c
