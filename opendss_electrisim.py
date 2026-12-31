import opendssdirect as dss
from typing import List, Optional
import cmath
import copy
import math
import json
import random
import re
import statistics
import threading

from storage_q_capability import (
    resolve_storage_pq,
    storage_rating_warning,
    interp_storage_pq_limits,
    _truthy as _storage_qcap_truthy,
)
from sc_fault_location import (
    collect_fault_bus_refs,
    filter_bus_result_rows,
    normalize_fault_bus_mode,
)

# Output classes for OpenDSS results (similar to pandapower_electrisim.py structure)
class BusbarOut(object):
    def __init__(self, name: str, id: str, vm_pu: float, va_degree: float,
                 p_mw: float = None, q_mvar: float = None, pf: float = None, q_p: float = None,
                 vm_kv: float = None):
        self.name = name
        self.id = id
        self.vm_pu = vm_pu
        self.va_degree = va_degree
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.pf = pf
        self.q_p = q_p
        self.vm_kv = vm_kv
                        
class BusbarsOut(object):
    def __init__(self, busbars: List[BusbarOut]):
        self.busbars = busbars

class BusbarScOut(object):
    """Short circuit bus result - compatible with Pandapower res_bus_sc format for frontend."""
    def __init__(self, name: str, id: str, ikss_ka: float, ip_ka: float, ith_ka: float, rk_ohm: float, xk_ohm: float):
        self.name = name
        self.id = id
        self.ikss_ka = ikss_ka
        self.ip_ka = ip_ka
        self.ith_ka = ith_ka
        self.rk_ohm = rk_ohm
        self.xk_ohm = xk_ohm

class LineOut(object):
    def __init__(self, name: str, id: str, p_from_mw: float, q_from_mvar: float, p_to_mw: float, q_to_mvar: float, i_from_ka: float, i_to_ka: float, loading_percent: float):          
        self.name = name
        self.id = id
        self.p_from_mw = p_from_mw
        self.q_from_mvar = q_from_mvar 
        self.p_to_mw = p_to_mw 
        self.q_to_mvar = q_to_mvar            
        self.i_from_ka = i_from_ka 
        self.i_to_ka = i_to_ka               
        self.loading_percent = loading_percent 
                       
class LinesOut(object):
    def __init__(self, lines: List[LineOut]):
        self.lines = lines

class ExternalGridOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, pf: float, q_p: float):        
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.pf = pf
        self.q_p = q_p
                       
class ExternalGridsOut(object):
    def __init__(self, externalgrids: List[ExternalGridOut]):
        self.externalgrids = externalgrids

class GeneratorOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, va_degree: float, vm_pu: float):          
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar
        self.va_degree = va_degree
        self.vm_pu = vm_pu
                       
class GeneratorsOut(object):
    def __init__(self, generators: List[GeneratorOut]):
        self.generators = generators             

class StaticGeneratorOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float):          
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar
                       
class StaticGeneratorsOut(object):
    def __init__(self, staticgenerators: List[StaticGeneratorOut]):
        self.staticgenerators = staticgenerators

class LoadOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float,
                 p_set_mw: float = None, vm_pu: float = None):
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.p_set_mw = p_set_mw
        self.vm_pu = vm_pu                       
                       
class LoadsOut(object):
    def __init__(self, loads: List[LoadOut]):
        self.loads = loads             

class TransformerOut(object):
    def __init__(self, name: str, id: str, i_hv_ka: float, i_lv_ka: float, loading_percent: float, 
                 p_hv_mw: float = 0.0, q_hv_mvar: float = 0.0, p_lv_mw: float = 0.0, q_lv_mvar: float = 0.0, 
                 pl_mw: float = 0.0, ql_mvar: float = 0.0):          
        self.name = name
        self.id = id           
        self.i_hv_ka = i_hv_ka 
        self.i_lv_ka = i_lv_ka
        self.loading_percent = loading_percent
        self.p_hv_mw = p_hv_mw
        self.q_hv_mvar = q_hv_mvar
        self.p_lv_mw = p_lv_mw
        self.q_lv_mvar = q_lv_mvar
        self.pl_mw = pl_mw
        self.ql_mvar = ql_mvar
                                                             
                       
class TransformersOut(object):
    def __init__(self, transformers: List[TransformerOut]):
        self.transformers = transformers

class Transformer3WOut(object):
    def __init__(self, name: str, id: str, i_hv_ka: float, i_mv_ka: float, i_lv_ka: float,
                 loading_percent: float, p_hv_mw: float = 0.0, q_hv_mvar: float = 0.0,
                 p_mv_mw: float = 0.0, q_mv_mvar: float = 0.0, p_lv_mw: float = 0.0, q_lv_mvar: float = 0.0):
        self.name = name
        self.id = id
        self.i_hv_ka = i_hv_ka
        self.i_mv_ka = i_mv_ka
        self.i_lv_ka = i_lv_ka
        self.loading_percent = loading_percent
        self.p_hv_mw = p_hv_mw
        self.q_hv_mvar = q_hv_mvar
        self.p_mv_mw = p_mv_mw
        self.q_mv_mvar = q_mv_mvar
        self.p_lv_mw = p_lv_mw
        self.q_lv_mvar = q_lv_mvar

class Transformers3WOut(object):
    def __init__(self, transformers3w: List[Transformer3WOut]):
        self.transformers3w = transformers3w

class ShuntOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, vm_pu: float):          
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar  
        self.vm_pu = vm_pu                          
                       
class ShuntsOut(object):
    def __init__(self, shunts: List[ShuntOut]):
        self.shunts = shunts              
                
class CapacitorOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, vm_pu: float):         
        self.name = name
        self.id = id
        self.p_mw = p_mw 
        self.q_mvar = q_mvar  
        self.vm_pu = vm_pu                          
                       
class CapacitorsOut(object):
    def __init__(self, capacitors: List[CapacitorOut]):
        self.capacitors = capacitors              

class StorageOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float,
                 inv_control_mode: str = '', vm_pu: float = None, note: str = ''):
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.inv_control_mode = inv_control_mode
        self.vm_pu = vm_pu
        self.note = note or ''                       
                       
class StoragesOut(object):
    def __init__(self, storages: List[StorageOut]):
        self.storages = storages

class PVSystemOut(object):
    def __init__(self, name: str, id: str, p_mw: float, q_mvar: float, vm_pu: float, va_degree: float, irradiance: float, temperature: float, inv_control_mode: str = ''):
        self.name = name
        self.id = id
        self.p_mw = p_mw
        self.q_mvar = q_mvar
        self.vm_pu = vm_pu
        self.va_degree = va_degree
        self.irradiance = irradiance
        self.temperature = temperature
        self.inv_control_mode = inv_control_mode

class PVSystemsOut(object):
    def __init__(self, pvsystems: List[PVSystemOut]):
        self.pvsystems = pvsystems              

# Helper functions for OpenDSS element creation
# Frontend sends simple mxCell_ names (mxCell_126, mxCell_129, etc.)
# Frontend now sends bus names in the correct format (mxCell_126)
# OpenDSS may convert bus names to 
def _sanitize_opendss_name(name):
    """Replace spaces with underscores so the name is safe in OpenDSS commands.
    OpenDSS uses spaces as parameter delimiters, so any space inside a bus or
    element name breaks the command string."""
    if name is None:
        return name
    return name.replace(' ', '_')


# The DC network and the converters on it: OpenDSS models neither, and a DC
# bus taken for an AC one sat in the results at 0 pu, its cables (X1=None)
# failing to build.
_OPENDSS_DC_TYP_PREFIXES = ('DC Bus', 'DC Line', 'DC Breaker', 'DC Diode', 'DC/DC Converter', 'Load DC')
_OPENDSS_CONVERTER_TYP_PREFIXES = ('PCS', 'Solid-State Transformer', 'VSC', 'B2B VSC')


def _opendss_is_dc_typ(typ):
    return str(typ or '').startswith(_OPENDSS_DC_TYP_PREFIXES)


def _opendss_is_ac_bus_typ(typ):
    typ = str(typ or '')
    return 'Bus' in typ and not _opendss_is_dc_typ(typ)


def _opendss_grid_behind_impedance(data):
    """
    Put each external grid of a diagram behind the Thevenin impedance its
    OpenDSS Vsource has (a bus and an Impedance element), as OpenDSS sees it.
    pandapower holds an external grid's own bus at vm_pu; a converter whose Q
    follows its voltage - a grid-forming PCS in Q-V droop - then answered a
    different voltage there than in OpenDSS.
    """
    buses = {v.get('name'): v for v in data.values() if isinstance(v, dict) and _opendss_is_ac_bus_typ(v.get('typ'))}
    for key, grid in list(data.items()):
        if not (isinstance(grid, dict) and str(grid.get('typ', '')).startswith('External Grid')):
            continue
        bus = buses.get(grid.get('bus'))
        vn = _opendss_float(bus.get('vn_kv'), 0.0) if bus else 0.0
        s_sc = _opendss_float(grid.get('s_sc_max_mva'), 0.0)
        s_sc = s_sc if s_sc > 0.1 else 10000.0                 # as _ext_grid_vsource_impedance
        rx = _opendss_float(grid.get('rx_max'), 0.0)
        thevenin = _thevenin_impedance_ohm(vn, s_sc, rx if rx > 0 else 0.25)   # else OpenDSS's X1/R1 = 4
        if thevenin is None:
            continue
        r_ohm, x_ohm = thevenin[0], thevenin[1]
        source = f"{grid.get('name')}_source"
        z_base = vn ** 2 / 100.0
        data[f'{key}_source_bus'] = {'typ': 'Bus', 'name': source, 'id': source, 'vn_kv': vn}
        data[f'{key}_source_z'] = {'typ': 'Impedance', 'name': f'{source}_z', 'id': f'{source}_z',
                                   'busFrom': source, 'busTo': grid['bus'], 'rft_pu': r_ohm / z_base,
                                   'xft_pu': x_ohm / z_base, 'sn_mva': 100.0, 'in_service': True}
        grid['bus'] = source


def _opendss_electrisim_load_flow(in_data, frequency, return_net=False, grid_behind_impedance=True):
    """
    Electrisim's own (pandapower) load flow of the diagram as its JSON result: by default with its
    grid as OpenDSS has it (a source behind its impedance), else as pandapower's slack bus.
    """
    import copy
    import pandapower as pp
    import pandapower_electrisim as pe
    data = copy.deepcopy(in_data)
    if grid_behind_impedance:
        _opendss_grid_behind_impedance(data)
    bus_kv = {e.get('name'): e.get('vn_kv') for e in data.values()
              if isinstance(e, dict) and str(e.get('typ', '')).startswith('Bus')}

    def kv_of(bus):
        try:
            return float(bus_kv.get(bus))
        except (TypeError, ValueError):
            return 0.0

    for elem in data.values():
        # The OpenDSS request names a two-winding transformer's terminals busFrom / busTo, in
        # either order (create_transformer_element takes the higher-voltage bus as HV);
        # pandapower wants hv_bus / lv_bus.
        if (isinstance(elem, dict) and str(elem.get('typ', '')).startswith(('Transformer', 'Two Winding'))
                and not elem.get('hv_bus') and not elem.get('lv_bus')):
            a, b = elem.get('busFrom'), elem.get('busTo')
            elem['hv_bus'], elem['lv_bus'] = (a, b) if kv_of(a) >= kv_of(b) else (b, a)
        # The OpenDSS dialogs leave these empty and the server drops empty fields; pandapower's
        # load builder reads them by key.
        if isinstance(elem, dict) and str(elem.get('typ', '')).startswith('Load'):
            for field, default in (('sn_mva', 0), ('const_z_percent', 0), ('const_i_percent', 0),
                                   ('type', 'wye'), ('q_mvar', 0)):
                if elem.get(field) in (None, ''):
                    elem[field] = default
        if isinstance(elem, dict) and str(elem.get('typ', '')).startswith('Asymmetric'):
            for field, default in (('sn_mva', 0), ('scaling', 1), ('type', 'wye'),
                                   *((f'{q}_{ph}_{u}', 0) for q, u in (('p', 'mw'), ('q', 'mvar')) for ph in 'abc')):
                if elem.get(field) in (None, ''):
                    elem[field] = default
        if isinstance(elem, dict) and str(elem.get('typ', '')).startswith('Capacitor'):
            if elem.get('loss_factor') in (None, ''):
                elem['loss_factor'] = 0
            if elem.get('vn_kv') in (None, ''):
                elem['vn_kv'] = bus_kv.get(elem.get('bus'))
    key = next((k for k, v in data.items()
                if isinstance(v, dict) and 'Parameters' in str(v.get('typ', ''))), '0')
    data[key] = {'typ': 'PowerFlowPandaPower Parameters', 'frequency': frequency, 'algorithm': 'nr',
                 'calculate_voltage_angles': 'auto', 'initialization': 'auto'}
    net = pp.create_empty_network(f_hz=float(frequency))
    busbars = pe.create_busbars(data, net)
    pe.create_other_elements(data, net, key, busbars)
    out = pe.powerflow(net, 'nr', 'auto', 'auto', False, data, busbars)
    out = json.loads(out) if isinstance(out, str) else out
    if not isinstance(out, dict) or out.get('error'):
        raise RuntimeError(out.get('error') if isinstance(out, dict) else 'no result')
    if return_net:
        return out, net
    return out


def _opendss_angle_frame(dss_mod, execute_dss_command=None):
    """
    Each bus's phase shift from the circuit's source in OpenDSS, from its connections: 0 across a
    line or any other two-bus element, and across a transformer whose windings mix delta and
    wye the LV winding lags the HV one by 30 degrees (OpenDSS's ANSI default) or leads it with
    LeadLag=Lead (winding 1 is HV when the kV are equal). {bus name (lower): degrees}. (A no-load
    solve gave the same where it converged; on IEEE 145 and 300 it did not.)
    """
    import collections
    adj = collections.defaultdict(list)

    def bus_of(ref):
        return str(ref).split('.')[0].lower()

    for full in dss_mod.Circuit.AllElementNames() or []:
        cls = full.split('.')[0].lower()
        if cls in ('vsource', 'isource', 'load', 'generator', 'pvsystem', 'storage', 'monitor', 'energymeter',
                   'capcontrol', 'regcontrol', 'invcontrol', 'fault'):
            continue
        dss_mod.Circuit.SetActiveElement(full)
        if not dss_mod.CktElement.Enabled():
            continue
        buses = [bus_of(x) for x in dss_mod.CktElement.BusNames() or []]
        if cls == 'line' and any(dss_mod.CktElement.IsOpen(t, 1) for t in (1, 2)):
            continue
        if cls == 'transformer':
            dss_mod.Transformers.Name(full.split('.', 1)[1])
            windings = []
            for w in range(1, int(dss_mod.Transformers.NumWindings()) + 1):
                dss_mod.Transformers.Wdg(w)
                windings.append((bus_of(buses[w - 1]) if w - 1 < len(buses) else None,
                                 bool(dss_mod.Transformers.IsDelta()), float(dss_mod.Transformers.kV())))
            lead = str(dss_mod.Properties.Value('LeadLag') or '').strip().lower() in ('lead', 'euro')
            hv = max(range(len(windings)), key=lambda i: (windings[i][2], -i))
            for i, (bus, delta, kv) in enumerate(windings):
                if i == hv or bus is None or windings[hv][0] is None:
                    continue
                shift = 0.0 if delta == windings[hv][1] else (30.0 if lead else -30.0)
                adj[windings[hv][0]].append((bus, shift))
                adj[bus].append((windings[hv][0], -shift))
            continue
        if len(buses) >= 2 and buses[0] and buses[1] and buses[0] != buses[1]:
            adj[buses[0]].append((buses[1], 0.0))
            adj[buses[1]].append((buses[0], 0.0))
    frame = {}
    roots = []
    for name in dss_mod.Vsources.AllNames() or []:
        dss_mod.Vsources.Name(name)
        roots.append(bus_of(dss_mod.CktElement.BusNames()[0]))
    for name in dss_mod.Generators.AllNames() or []:
        if name and name.lower() != 'none':
            dss_mod.Generators.Name(name)
            roots.append(bus_of(dss_mod.CktElement.BusNames()[0]))
    for root in roots:
        if root in frame:
            continue
        frame[root] = 0.0
        todo = [root]
        while todo:
            x = todo.pop()
            for y, shift in adj[x]:
                if y not in frame:
                    frame[y] = frame[x] + shift
                    todo.append(y)
    return frame


def _pandapower_angle_frame(net, bus_by_name):
    """
    Each bus's phase shift from its grid in pandapower, exactly: the transformers' shift_degree
    summed along the network (the LV side lags its HV side by shift_degree), from 0 at each
    external grid (or a generator where an island has none). {bus name (lower): degrees}.
    """
    import collections
    adj = collections.defaultdict(list)

    def link(a, b, shift):
        adj[int(a)].append((int(b), -shift))
        adj[int(b)].append((int(a), shift))

    def active(table):
        t = net[table] if table in net and len(net[table]) else None
        return t[t['in_service'].astype(bool)] if t is not None and 'in_service' in t else t

    for table, f, t in (('line', 'from_bus', 'to_bus'), ('impedance', 'from_bus', 'to_bus')):
        rows = active(table)
        if rows is not None:
            for x, y in zip(rows[f], rows[t]):
                link(x, y, 0.0)
    if 'switch' in net and len(net.switch):
        sw = net.switch[(net.switch.et == 'b') & net.switch.closed.astype(bool)]
        for x, y in zip(sw.bus, sw.element):
            link(x, y, 0.0)
    rows = active('trafo')
    if rows is not None:
        for x, y, sh in zip(rows.hv_bus, rows.lv_bus, rows.shift_degree.fillna(0.0)):
            link(x, y, float(sh))
    rows = active('trafo3w')
    if rows is not None:
        for h, m, l, sm, sl in zip(rows.hv_bus, rows.mv_bus, rows.lv_bus,
                                   rows.shift_mv_degree.fillna(0.0), rows.shift_lv_degree.fillna(0.0)):
            link(h, m, float(sm))
            link(h, l, float(sl))
    frame = {}
    roots = [int(b) for b in net.ext_grid.bus] + [int(b) for b in net.gen.bus]
    for root in roots:
        if root in frame:
            continue
        frame[root] = 0.0
        todo = [root]
        while todo:
            x = todo.pop()
            for y, shift in adj[x]:
                if y not in frame:
                    frame[y] = frame[x] + shift
                    todo.append(y)
    return {name: frame.get(int(b), 0.0) for name, b in bus_by_name.items()}


def _opendss_seed_generators_from_pandapower(dss_mod, execute_dss_command, in_data, frequency, generators_dict):
    """
    The fundamental for harmonic analysis at Electrisim's own (pandapower) operating point, for
    grids where OpenDSS cannot find one itself (IEEE 24/39/145/300, GB reduced, Italian 10-bus:
    its voltage-controlled generator, Model=3, loses the solution part way up a load ramp).

    Each voltage-controlled generator becomes what OpenDSS makes of it in harmonics mode
    anyway - a source behind its subtransient impedance (Xdpp, XRdp) - with the EMF that
    delivers pandapower's P and Q at pandapower's bus voltage, and each grid source's EMF is
    set the same way from pandapower's slack. The solve that follows then reproduces
    pandapower's load flow (the one Electrisim reports); harmonic results are unchanged in
    kind, since the generator's harmonic model is that same source.

    Returns (True, '', Electrisim's load-flow result) or (False, why, None). The circuit is left
    with the substitutions made.
    """
    import copy
    import pandapower as pp

    def number(text, default):
        try:
            out = float(text)
        except (TypeError, ValueError):
            return default
        return out if math.isfinite(out) else default

    model3 = {}
    for key, name in (generators_dict or {}).items():
        try:
            dss_mod.Generators.Name(name)
            if dss_mod.Properties.Value('Model').strip() == '3':
                model3[key] = name
        except Exception:   # noqa: BLE001 - not a generator OpenDSS knows
            continue
    if not model3:
        return False, 'no voltage-controlled generator', None
    try:
        pp_out, net = _opendss_electrisim_load_flow(in_data, frequency, return_net=True,
                                                    grid_behind_impedance=False)
    except Exception as exc:   # noqa: BLE001 - said in the result
        return False, f"Electrisim's load flow failed: {exc}", None

    bus_by_name = {str(net.bus.at[b, 'name']).lower(): b for b in net.bus.index}
    gen_by_name = {str(net.gen.at[g, 'name']).lower(): g for g in net.gen.index}
    # Every generator pandapower holds a voltage with, whatever OpenDSS made of it (some come
    # over as P-Q, Model=1), and every Model=3 one.
    for key, name in (generators_dict or {}).items():
        if str(key).lower() in gen_by_name or name.lower() in gen_by_name:
            model3.setdefault(key, name)
    pp_frame = _pandapower_angle_frame(net, bus_by_name)
    dss_frame = _opendss_angle_frame(dss_mod, execute_dss_command)

    plans = []
    for key, name in model3.items():
        g = gen_by_name.get(str(key).lower(), gen_by_name.get(name.lower()))
        dss_mod.Generators.Name(name)
        bus = dss_mod.CktElement.BusNames()[0].split('.')[0].lower()
        b = bus_by_name.get(bus)
        if g is None or b is None or bus not in dss_frame:
            missing = ('generator' if g is None else 'bus' if b is None else 'no-load angle')
            return False, f"generator {name} at bus {bus}: {missing} not found", None
        if not bool(net.gen.at[g, 'in_service']):
            continue
        vm, va = float(net.res_bus.at[b, 'vm_pu']), float(net.res_bus.at[b, 'va_degree'])
        p_mw, q_mvar = float(net.res_gen.at[g, 'p_mw']), float(net.res_gen.at[g, 'q_mvar'])
        if not all(math.isfinite(v) for v in (vm, va, p_mw, q_mvar)):
            return False, "Electrisim's load flow has no finite result at generator " + name, None
        # Xdpp is per unit of the machine's own rating; the bus voltage is per unit of the bus's.
        gen_kv = float(dss_mod.Generators.kV())
        kv = float(net.bus.at[b, 'vn_kv'])
        kva = float(dss_mod.Generators.kVARated() or 0.0) or max(abs(complex(p_mw, q_mvar)) * 1000.0 / 0.85, 1.0)
        xdpp = number(dss_mod.Properties.Value('Xdpp'), 0.20) or 0.20
        xr = number(dss_mod.Properties.Value('XRdp'), 20.0) or 20.0
        z_base = gen_kv ** 2 / (kva / 1000.0)
        z = complex(xdpp * z_base / xr, xdpp * z_base)
        angle = va + dss_frame[bus] - pp_frame.get(bus, 0.0)
        v = vm * kv * 1000.0 / math.sqrt(3) * cmath.exp(1j * math.radians(angle))
        i = (complex(p_mw, q_mvar) * 1e6 / 3.0 / v).conjugate()
        e = v + z * i
        delta = 'delta' in dss_mod.Properties.Value('conn').lower()
        z0 = z * 1000.0 if delta else z   # a delta machine offers zero sequence no path
        plans.append((name, bus, kv, e, z, z0))

    # Each grid source: the EMF behind its impedance that gives pandapower's slack P and Q at
    # pandapower's slack voltage, so the grid's bus sits at its set point as in pandapower and ETAP.
    grid_edits = []
    grid_at = {}
    for g in net.ext_grid.index:
        if bool(net.ext_grid.at[g, 'in_service']):
            grid_at[str(net.bus.at[net.ext_grid.at[g, 'bus'], 'name']).lower()] = g
    for vs_name in [n for n in dss_mod.Vsources.AllNames() or [] if not n.lower().endswith('_emf')]:
        dss_mod.Vsources.Name(vs_name)
        bus = dss_mod.CktElement.BusNames()[0].split('.')[0].lower()
        g, b = grid_at.get(bus), bus_by_name.get(bus)
        if g is None or b is None or bus not in dss_frame:
            continue
        vm, va = float(net.res_bus.at[b, 'vm_pu']), float(net.res_bus.at[b, 'va_degree'])
        p_mw, q_mvar = float(net.res_ext_grid.at[g, 'p_mw']), float(net.res_ext_grid.at[g, 'q_mvar'])
        if not all(math.isfinite(v) for v in (vm, va, p_mw, q_mvar)):
            return False, "Electrisim's load flow has no finite result at the grid", None
        kv = float(net.bus.at[b, 'vn_kv'])
        source_kv = float(dss_mod.Vsources.BasekV())
        z = complex(number(dss_mod.Properties.Value('R1'), 0.0), number(dss_mod.Properties.Value('X1'), 0.0))
        angle = va + dss_frame[bus] - pp_frame.get(bus, 0.0)
        v = vm * kv * 1000.0 / math.sqrt(3) * cmath.exp(1j * math.radians(angle))
        e = v + z * (complex(p_mw, q_mvar) * 1e6 / 3.0 / v).conjugate()
        grid_edits.append(f'Edit Vsource.{vs_name} pu={abs(e) * math.sqrt(3) / (source_kv * 1000.0):.8f} '
                          f'angle={math.degrees(cmath.phase(e)):.6f}')
    for command in grid_edits:
        execute_dss_command(command)
    # pandapower's loads draw their set power at any voltage; OpenDSS's turn to constant
    # impedance outside Vminpu-Vmaxpu (0.95-1.05 by default).
    execute_dss_command('BatchEdit Load..* Vminpu=0.5 Vmaxpu=1.5')

    for name, bus, kv, e, z, z0 in plans:
        execute_dss_command(f'Edit Generator.{name} enabled=no')
        execute_dss_command(
            f'New Vsource.{name}_emf Bus1={bus} basekv={kv} phases=3 '
            f'pu={abs(e) * math.sqrt(3) / (kv * 1000.0):.8f} angle={math.degrees(cmath.phase(e)):.6f} '
            f'R1={z.real:.6f} X1={z.imag:.6f} R0={z0.real:.6f} X0={z0.imag:.6f}')
    return True, '', pp_out


def _opendss_seed_mismatch(dss_mod, pp_out):
    """(largest |V| difference in pu, bus, OpenDSS pu, Electrisim pu) between the solved circuit
    and Electrisim's load flow, by positive-sequence kV (OpenDSS's own per-unit bases can differ)."""
    worst = None
    for row in (pp_out or {}).get('busbars') or []:
        try:
            vm, vm_kv = float(row['vm_pu']), float(row['vm_kv'])
            name = str(row['name']).lower()
        except (KeyError, TypeError, ValueError):
            continue
        if not (vm > 0 and vm_kv > 0):
            continue
        try:
            dss_mod.Circuit.SetActiveBus(name)
            if dss_mod.Bus.Name().lower() != name:
                continue
            v = dss_mod.Bus.SeqVoltages()
        except Exception:   # noqa: BLE001 - a bus OpenDSS does not have
            continue
        if len(v) < 2 or not math.isfinite(v[1]):
            continue
        got = v[1] * math.sqrt(3) / 1000.0 / (vm_kv / vm)
        if worst is None or abs(got - vm) > worst[0]:
            worst = (abs(got - vm), row.get('name'), got, vm)
    return worst


def _opendss_take_seed_load_flow(base_result, pp_out, drawn_data, note):
    """
    The load-flow part of a harmonic result whose fundamental was seeded from Electrisim's load
    flow: OpenDSS's own did not converge, so its tables held its last iterate. Each row takes the
    seeded operating point's values (pandapower's, which the seeded fundamental reproduces), and
    the warnings about OpenDSS's failed iterate give way to one saying what was done. An element
    whose row there has no voltage (a load, a static generator) takes its bus's.
    """
    def rows(*tables):
        out = {}
        for t in tables:
            for r in pp_out.get(t) or []:
                if isinstance(r, dict) and r.get('name') is not None:
                    out[str(r['name'])] = r
        return out

    pp_bus = rows('busbars')
    bus_of = {str(e.get('name')): e.get('bus') for e in drawn_data.values()
              if isinstance(e, dict) and e.get('bus') is not None}
    sources = {'busbars': ('busbars',), 'lines': ('lines',), 'loads': ('loads',),
               'transformers': ('transformers',), 'transformers3w': ('transformers3W',),
               'shunts': ('shunts',), 'capacitors': ('capacitors',), 'storages': ('storages',), 'pvsystems': (),
               'generators': ('generators', 'staticgenerators'), 'externalgrids': ('externalgrids',)}
    for table, from_tables in sources.items():
        by_name = rows(*from_tables)
        for row in base_result.get(table) or []:
            src = by_name.get(str(row.get('name'))) or {}
            row.update({k: v for k, v in src.items() if k not in ('name', 'id') and not isinstance(v, (dict, list))})
            bus = pp_bus.get(str(bus_of.get(str(row.get('name'))))) or {}
            row.update({k: bus[k] for k in ('vm_pu', 'va_degree') if k in row and k not in src and k in bus})
    stale = ('The load flow did not converge', 'OpenDSS load flow did not converge', 'OpenDSS found no load flow of its own')
    kept = [w for w in base_result.get('warnings') or []
            if not str(w).startswith(stale) and not (str(w).startswith("Load '") and ' draws ' in str(w))]
    base_result['warnings'] = kept + [note]


def _opendss_converter_stand_ins(in_data, frequency):
    """
    Each converter as the load or source its AC side is in Electrisim's own
    load flow, which solves the DC network behind it: OpenDSS has neither,
    and without them the AI campus reference lost its data halls - 25 MW
    of SSTs at 35 kV, 24 MW of rectifiers at 0.48 kV - and its PV and SOFC.

    Returns [{'name', 'label', 'bus', 'p_mw', 'q_mvar'}], p and q drawn from
    the bus (negative: supplied), and says in the warnings what it did.
    """
    converters = {e.get('name'): e for e in (in_data or {}).values()
                  if isinstance(e, dict) and str(e.get('typ', '')).startswith(_OPENDSS_CONVERTER_TYP_PREFIXES)}
    if not converters:
        _opendss_warn_dc_left_out(in_data)
        return []
    try:
        # With voltage-controlled generators the grid's bus is held at its set voltage
        # (_opendss_hold_set_points), as pandapower's slack; else it is behind its impedance.
        held = any(isinstance(e, dict) and str(e.get('typ', '')).startswith('Generator')
                   and str(e.get('in_service', True)).strip().lower() not in ('false', 'no', '0')
                   for e in in_data.values())
        result = _opendss_electrisim_load_flow(in_data, frequency, grid_behind_impedance=not held)
    except Exception as exc:   # noqa: BLE001 - said in the warning
        print(f"[OpenDSS] Converter AC-side load flow failed: {exc}")
        _opendss_warn_dc_left_out(in_data, failure=str(exc))
        return []

    def finite(*values):
        return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)

    stand_ins = []

    def add(row, side, bus_field, p_draw, q_draw):
        element = converters.get(row.get('name'))
        bus = element.get(bus_field) if element else None
        # A converter carrying nothing (a catcher's rectifier at rest) is left out: a load of no
        # power injects 0/0 of its fundamental, and every harmonic solve came out NaN - read as 0 % THD.
        if bus and finite(p_draw, q_draw) and math.hypot(float(p_draw), float(q_draw)) >= 1e-3:
            stand_ins.append({'name': f"{row['name']}_{side}", 'bus': bus, 'p_mw': float(p_draw),
                              'q_mvar': float(q_draw),
                              'label': element.get('userFriendlyName') or row['name'],
                              # A PCS's or an SST's LV inverter: its own choice; a rectifier's AC
                              # side, or an SST's MV, an active front end's unless told.
                              'spectrum': element.get('spectrum') or ('afe' if side in ('ac', 'mv') else 'none'),
                              'spectrum_csv': element.get('spectrum_csv') or ''})

    angles = {b.get('name'): b.get('va_degree') for b in result.get('busbars') or []}
    for row in result.get('pcs') or []:
        if not finite(row.get('p_mw'), row.get('q_mvar')):
            continue
        element = converters.get(row.get('name'))
        if (row.get('control') == 'grid_forming' and row.get('islanded') and element
                and finite(row.get('vm_pu'), row.get('s_rated_mva'), angles.get(element.get('bus')))):
            stand_ins.append(_pcs_voltage_source(row, element, float(angles[element.get('bus')])))
            continue
        add(row, 'ac', 'bus', -row['p_mw'], -row['q_mvar'])        # generator convention
    for row in result.get('vscs') or []:
        add(row, 'ac', 'bus', row.get('p_mw'), row.get('q_mvar'))       # load convention
    for row in result.get('ssts') or []:
        if row.get('in_service') is False:
            continue
        add(row, 'mv', 'bus_mv', row.get('p_mv_mw'), row.get('q_mv_mvar'))
        if row.get('p_lv_ac_mw') is not None:
            add(row, 'lv', 'bus_lv_ac', -row['p_lv_ac_mw'], -(row.get('q_lv_ac_mvar') or 0.0))
    _opendss_warn_dc_left_out(in_data, stand_ins=stand_ins)
    return stand_ins


# A grid-forming PCS's reactor (pu of its rating, X then R): EMT's, which it builds each behind.
PCS_REACTOR_PU = (0.15, 0.01)


def _pcs_voltage_source(row, element, va_degree):
    """
    An island's grid-forming PCS as what holds its voltage: a source behind
    its reactor, its EMF its terminal voltage plus the drop its current makes
    across the reactor, E = V + Z I, so the load flow's fundamental is
    Electrisim's; no harmonic EMF of its own (OpenDSS's default source
    spectrum) and no zero sequence - a three-wire converter. As a constant
    power source an island of them had no voltage reference: OpenDSS left it
    unsolved, every bus at 0 % THD, and its SSTs' harmonics went nowhere.
    Its active damping, harmonic_r_pu: its control drawing current in phase
    with its terminals' harmonic voltage - a virtual resistance across them
    at the harmonics, none at the fundamental (the harmonic study's alone).
    In series with its reactor instead it does little: the island's
    resonance is the cables against the reactors and T2s, as the SSTs' bus
    sees them.
    """
    x_pu, r_pu = PCS_REACTOR_PU
    try:
        damping = max(0.0, float(element.get('harmonic_r_pu') or 0.0))
    except (TypeError, ValueError):
        damping = 0.0
    s_rated = float(row['s_rated_mva'])
    v = float(row['vm_pu']) * cmath.exp(1j * math.radians(va_degree))
    s = complex(float(row['p_mw']), float(row['q_mvar'])) / s_rated
    e = v + complex(r_pu, x_pu) * (s / v).conjugate()
    return {'kind': 'vsource', 'name': f"{row['name']}_ac", 'bus': element.get('bus'),
            'label': element.get('userFriendlyName') or row['name'], 'p_mw': -float(row['p_mw']),
            'q_mvar': -float(row['q_mvar']), 's_rated_mva': s_rated, 'e_pu': abs(e),
            'e_angle_degree': math.degrees(cmath.phase(e)), 'r_pu': r_pu, 'x_pu': x_pu,
            'harmonic_r_pu': damping}


def _opendss_add_harmonic_damping(stand_ins, BusbarsDictVoltage, BusbarsDictConnectionToName,
                                  execute_dss_command):
    """
    In harmonics mode, after the fundamental: each grid-forming PCS's active
    damping as a resistor across its terminals, star floating (a three-wire
    converter). Returns how many.
    """
    n = 0
    for st in stand_ins or ():
        r_pu = st.get('harmonic_r_pu') or 0.0
        bus_name = BusbarsDictConnectionToName.get(st.get('bus'))
        kv = BusbarsDictVoltage.get(bus_name) if bus_name else None
        if st.get('kind') != 'vsource' or r_pu <= 0 or not kv:
            continue
        name = _sanitize_opendss_name(st['name'])
        r_ohm = r_pu * float(kv) ** 2 / st['s_rated_mva']
        execute_dss_command(f"New Reactor.{name}_damping Bus1={bus_name} Bus2={name}_damping_n.4.4.4 "
                            f"Phases=3 R={r_ohm:.6f} X=0.000001")
        n += 1
    return n


def _opendss_create_converter_stand_in(dss, stand_in, BusbarsDictVoltage, BusbarsDictConnectionToName,
                                       execute_dss_command):
    """
    A constant-P/Q load (or Model 1 generator where it supplies) for one
    converter's AC side. Delta: a converter has no neutral, and wye on the
    delta winding of its transformer it would be the only path to ground.
    Its harmonic current spectrum: an active front end's (two-level, with its
    line filter) by default, a six-pulse bridge's, none, or a custom table.
    Before, it had none and every bus read 0 % THD.
    """
    bus_name = BusbarsDictConnectionToName.get(stand_in['bus'])
    kv = BusbarsDictVoltage.get(bus_name) if bus_name else None
    if not kv:
        return
    name = _sanitize_opendss_name(stand_in['name'])
    if stand_in.get('kind') == 'vsource':
        z_base = float(kv) ** 2 / stand_in['s_rated_mva']
        r1, x1 = stand_in['r_pu'] * z_base, stand_in['x_pu'] * z_base
        execute_dss_command(
            f"New Vsource.{name} Bus1={bus_name} Phases=3 basekV={kv} pu={stand_in['e_pu']:.6f} "
            f"angle={stand_in['e_angle_degree']:.6f} R1={r1:.6f} X1={x1:.6f} R0={r1:.6f} X0={1e4 * z_base:.3f}")
        return
    spectrum = _converter_spectrum(dss, stand_in, name, execute_dss_command)
    p_kw, q_kvar = stand_in['p_mw'] * 1000.0, stand_in['q_mvar'] * 1000.0
    if p_kw >= 0:
        execute_dss_command(
            f"New Load.{name} Bus1={bus_name} Phases=3 conn=delta kV={kv} kW={p_kw:.4f} "
            f"kvar={q_kvar:.4f} model=1 Vminpu=0.5 Vmaxpu=2.0 spectrum={spectrum}")
    else:
        execute_dss_command(
            f"New Generator.{name} Bus1={bus_name} Phases=3 conn=delta kV={kv} kW={-p_kw:.4f} "
            f"kvar={-q_kvar:.4f} Model=1 Vminpu=0.5 Vmaxpu=2.0 spectrum={spectrum}")


# A converter's harmonic currents, % of its fundamental. Generic values, ours, for a
# study before a vendor's data: a two-level active front end at some 5 kHz behind its
# LCL filter (current THD near 3 %, inside IEEE 519's 5 % TDD), and a six-pulse diode
# bridge behind a 3 % line reactor (characteristic orders 6k +/- 1).
CONVERTER_SPECTRA = {
    'afe': "5,2.0,0\n7,1.5,0\n11,0.8,0\n13,0.6,0\n17,0.4,0\n19,0.3,0\n23,0.2,0\n25,0.2,0",
    'six_pulse': "5,17.5,0\n7,11.1,0\n11,4.5,0\n13,2.9,0\n17,1.5,0\n19,1.0,0\n23,0.9,0\n25,0.8,0",
}

# IEEE 519-2022, Table 1: the voltage distortion limits at a point of common coupling, by
# its voltage - (up to kV, individual harmonic %, THD %).
IEEE519_VOLTAGE_LIMITS = ((1.0, 5.0, 8.0), (69.0, 3.0, 5.0), (161.0, 1.5, 2.5), (float('inf'), 1.0, 1.5))


def ieee519_voltage_limits(kv):
    """IEEE 519-2022's limits for a bus of ``kv``: (individual harmonic %, THD %)."""
    for top, single, thd in IEEE519_VOLTAGE_LIMITS:
        if kv <= top:
            return single, thd
    return IEEE519_VOLTAGE_LIMITS[-1][1:]


def _converter_spectrum(dss, stand_in, name, execute_dss_command):
    """The OpenDSS spectrum for a converter's stand-in: its named one, a custom table, or none."""
    choice = str(stand_in.get('spectrum') or 'afe').strip().lower()
    if choice == 'none':
        return _no_harmonics_spectrum(dss, execute_dss_command)
    csv_text = stand_in.get('spectrum_csv', '') if choice == 'custom' else CONVERTER_SPECTRA.get(choice)
    if not csv_text:
        return _no_harmonics_spectrum(dss, execute_dss_command)
    spectrum_name = _sanitize_opendss_name(f"{name}_spectrum")
    csv_text = "1,100,0\n" + csv_text if not str(csv_text).lstrip().startswith('1,') else csv_text
    if _create_spectrum_from_csv(dss, spectrum_name, csv_text, execute_dss_command):
        return spectrum_name
    return _no_harmonics_spectrum(dss, execute_dss_command)


def _opendss_warn_dc_left_out(in_data, stand_ins=None, failure=None):
    """Say what of the DC network and its converters the OpenDSS circuit leaves out."""
    dc_buses, dc_load_mw, n_dc_loads, converters = [], 0.0, 0, []
    for elem in (in_data or {}).values():
        if not isinstance(elem, dict):
            continue
        typ = str(elem.get('typ', ''))
        label = elem.get('userFriendlyName') or elem.get('name', '')
        if typ.startswith('DC Bus'):
            dc_buses.append(label)
        elif typ.startswith('Load DC'):
            n_dc_loads += 1
            dc_load_mw += _opendss_float(elem.get('p_dc_mw', elem.get('p_mw')), 0.0)
        elif typ.startswith(_OPENDSS_CONVERTER_TYP_PREFIXES):
            converters.append(label)
    if not dc_buses and not converters:
        return
    parts = []
    if dc_buses:
        parts.append(f"{len(dc_buses)} DC bus{'es' if len(dc_buses) != 1 else ''}")
    if n_dc_loads:
        parts.append(f"{n_dc_loads} DC load{'s' if n_dc_loads != 1 else ''} of {dc_load_mw:.3g} MW")
    message = "OpenDSS has no DC or converter model, so the DC network is left out"
    if parts:
        message += f" ({', '.join(parts)})"
    if stand_ins:
        def describe(s):
            sign = 1.0 if s['p_mw'] >= 0 else -1.0
            verb = 'draws' if sign > 0 else 'supplies'
            if s.get('kind') == 'vsource':
                verb = f"holds its island's voltage behind its {s['x_pu']:g} pu reactor and supplies"
            return (f"{s['label']} {verb} {round(sign * s['p_mw'], 3) + 0.0:g} MW, "
                    f"{round(sign * s['q_mvar'], 3) + 0.0:g} Mvar")
        message += (". Each converter is the constant load or source its AC side is in Electrisim's "
                    "own load flow, which solves the DC network, without harmonic injection: "
                    + '; '.join(describe(s) for s in stand_ins))
        stood_in = {s['label'] for s in stand_ins}
        missing = [c for c in converters if c not in stood_in]
        if missing:
            message += f". Left out, with no AC power in that load flow: {', '.join(missing)}"
    elif converters:
        message += (f", with the converter{'s' if len(converters) != 1 else ''} on its AC side "
                    f"({', '.join(converters)}): this result does not include what they draw or supply")
        if failure:
            message += f" (the load flow that gives their AC power failed: {failure})"
    _opendss_warn(message + '.')


_opendss_warnings = []
# Requested storage dispatch (Electrisim / pandapower sign) for post-solve checks.
_opendss_storage_dispatch = {}
# OpenDSSDirect is process-global and not thread-safe. Flask runs threaded=True.
_opendss_engine_lock = threading.Lock()
# First FaultStudy after a cold build often returns milliamps (Voc≈0). Treat below 1 A as empty.
_ISC_KA_FLOOR = 0.001


def _reset_opendss_warnings():
    global _opendss_warnings, _opendss_storage_dispatch
    _opendss_warnings = []
    _opendss_storage_dispatch = {}


def _opendss_warn(message):
    """Log a warning and collect it for the frontend response."""
    print(f"[OpenDSS] WARNING: {message}")
    if message not in _opendss_warnings:        # a rebuilt circuit says it again
        _opendss_warnings.append(message)


# Per-shunt metadata (step table, discrete voltage control) filled while creating reactors.
_opendss_shunt_meta = {}
# (class, element) -> {phase: OpenDSS name} of the asymmetric loads and generators of the circuit last built.
_opendss_phase_parts = {}


def _opendss_is_true(val):
    return val in (True, 'true', 'True', '1', 1)


def _opendss_float(val, default=0.0):
    try:
        if val is None or val == '':
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _opendss_storage_fixed_pf_suffix(element_data, storage_state):
    """Map Electrisim lagging/leading PF to OpenDSS Storage pf=.

    Electrisim: lagging = absorb Q, leading = inject Q.
    OpenDSS (generator convention): +pf produces vars, -pf absorbs vars while discharging.
    While charging, kW is negative so the sign is reversed to keep the same Q direction.
    """
    charging = storage_state == 'CHARGING'
    mag_raw = element_data.get('pf_charge') if charging else element_data.get('pf')
    if mag_raw is None or str(mag_raw).strip() == '':
        mag_raw = element_data.get('pf', 1.0)
    mode = element_data.get('pf_charge_q_mode') if charging else element_data.get('pf_q_mode')
    if not mode:
        mode = element_data.get('pf_q_mode') or 'lagging'
    try:
        pf_val = float(mag_raw)
    except (TypeError, ValueError):
        return ''
    if pf_val < 0:
        mode = 'leading'
        pf_mag = abs(pf_val)
    else:
        pf_mag = abs(pf_val)
    if not (0.5 <= pf_mag <= 1.0):
        return ''
    leading = str(mode).lower() == 'leading'
    if storage_state == 'DISCHARGING':
        pf_opendss = pf_mag if leading else -pf_mag
    elif storage_state == 'CHARGING':
        pf_opendss = -pf_mag if leading else pf_mag
    else:
        pf_opendss = pf_val
    return f' pf={pf_opendss}'


def _opendss_parse_shunt_characteristic_rows(raw_json):
    """Parse Electrisim [{'step','p_mw','q_mvar'}, ...] JSON the same way as pandapower."""
    if raw_json is None:
        return []
    try:
        if isinstance(raw_json, list):
            data = raw_json
        elif isinstance(raw_json, str):
            data = json.loads(raw_json.strip() or '[]')
        else:
            return []
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    by_step = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        try:
            st = int(round(float(row.get('step', 0))))
            pm = float(row.get('p_mw', 0.0))
            qv = float(row.get('q_mvar', 0.0))
        except (TypeError, ValueError):
            continue
        by_step[st] = {'step': st, 'p_mw': pm, 'q_mvar': qv}
    return sorted(by_step.values(), key=lambda r: r['step'])


def _opendss_shunt_uses_zero_based(electrisim_step, characteristic_rows, line_flow_bands=None, use_table=True):
    """Mirrors pandapower's _electrisim_shunt_uses_zero_based so both solvers pick the same step."""
    if not use_table:
        return False
    try:
        if int(round(float(electrisim_step))) == 0:
            return True
    except (TypeError, ValueError):
        pass
    for r in characteristic_rows or []:
        try:
            if int(r.get('step', -1)) == 0:
                return True
        except (TypeError, ValueError):
            continue
    for b in line_flow_bands or []:
        try:
            if int(b.get('step', -1)) == 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _opendss_shunt_step_to_pp(step_val, zero_based):
    try:
        s = int(round(float(step_val)))
    except (TypeError, ValueError):
        s = 1
    if zero_based:
        return max(1, s + 1)
    return max(0, s)


def _opendss_shunt_max_step_to_pp(max_step, zero_based):
    try:
        m = int(round(float(max_step)))
    except (TypeError, ValueError):
        m = 1
    return max(1, m + 1) if zero_based else max(1, m)


def _opendss_shunt_nominals_for_step(rows, step_val, p_fallback, q_fallback):
    try:
        si = int(round(float(step_val)))
    except (TypeError, ValueError):
        si = 1
    for r in rows or []:
        if int(r['step']) == si:
            return float(r['p_mw']), float(r['q_mvar'])
    return p_fallback, q_fallback


def _opendss_shunt_pq_at_pp_step(spec, step_pp):
    """Nominal P [MW], Q [MVAr] at 1.0 pu for a pandapower-style step index."""
    p_fb = spec.get('p_fallback', 0.0)
    q_fb = spec.get('q_fallback', 0.0)
    rows = spec.get('characteristic_rows') or []
    if spec.get('use_characteristic') and rows:
        el_step = (step_pp - 1) if spec.get('zero_based') else step_pp
        return _opendss_shunt_nominals_for_step(rows, el_step, p_fb, q_fb)
    return p_fb * float(step_pp), q_fb * float(step_pp)


def _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name):
    if not bus_name or not BusbarsDictVoltage:
        return None
    if bus_name in BusbarsDictVoltage:
        return BusbarsDictVoltage[bus_name]
    lower = str(bus_name).lower()
    for key, val in BusbarsDictVoltage.items():
        if str(key).lower() == lower:
            return val
    return None


def _opendss_read_bus_vm_pu(dss_mod, bus_name, BusbarsDictVoltage):
    """Positive-sequence L-L voltage in pu after a solve."""
    if not bus_name:
        return None
    try:
        dss_mod.Circuit.SetActiveBus(str(bus_name))
        voltages = dss_mod.Bus.Voltages()
        if voltages is None or len(voltages) < 6:
            return None
        va = complex(voltages[0] / 1000.0, voltages[1] / 1000.0)
        vb = complex(voltages[2] / 1000.0, voltages[3] / 1000.0)
        vc = complex(voltages[4] / 1000.0, voltages[5] / 1000.0)
        a = complex(-0.5, math.sqrt(3) / 2.0)
        a2 = complex(-0.5, -math.sqrt(3) / 2.0)
        v1 = (va + a * vb + a2 * vc) / 3.0
        v1_ll_kv = abs(v1) * math.sqrt(3)
        try:
            base_ln = float(dss_mod.Bus.kVBase())
            if base_ln > 0:
                return v1_ll_kv / (base_ln * math.sqrt(3))
        except (TypeError, ValueError):
            pass
        base_kv = _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name)
        if base_kv and float(base_kv) > 0:
            return v1_ll_kv / float(base_kv)
    except Exception:
        return None
    return None


def _opendss_shunt_rp_ohms(bus_voltage_kv, p_mw):
    if bus_voltage_kv is None or p_mw is None or p_mw <= 0:
        return None
    v_volts = float(bus_voltage_kv) * 1000.0
    p_watts = float(p_mw) * 1e6
    if p_watts <= 0:
        return None
    return (v_volts ** 2) / p_watts


def _opendss_apply_shunt_rating(execute_dss_command, spec, p_mw, q_mvar):
    """Update an existing Reactor/Capacitor to the nominal P/Q at 1.0 pu."""
    reactor_name = spec.get('reactor_name')
    bus_voltage = spec.get('bus_voltage')
    if not reactor_name:
        return
    q_kvar = float(q_mvar) * 1000.0
    prefix = spec.get('dss_class', 'Reactor')
    if abs(q_kvar) < 1.0:
        execute_dss_command(f'{prefix}.{reactor_name}.enabled=no')
        return
    execute_dss_command(f'{prefix}.{reactor_name}.enabled=yes')
    rp = _opendss_shunt_rp_ohms(bus_voltage, p_mw)
    if q_kvar >= 0:
        cmd = f'Edit Reactor.{reactor_name} kvar={q_kvar:.0f}'
        if rp is not None:
            cmd += f' Rp={rp:.2f}'
        execute_dss_command(cmd)
    else:
        execute_dss_command(f'Edit Capacitor.{reactor_name} kvar={abs(q_kvar):.0f}')


def _opendss_apply_discrete_shunt_control(dss_mod, execute_dss_command, BusbarsDictVoltage, max_iters=20):
    """
    Approximate pandapower DiscreteShuntController: step shunt Q to drive bus voltage
    toward vm_set_pu. Positive q_mvar is inductive (higher step lowers voltage).
    """
    specs = [m for m in _opendss_shunt_meta.values() if m.get('discrete_shunt_control')]
    if not specs:
        return
    for _ in range(max_iters):
        changed = False
        for spec in specs:
            vm = _opendss_read_bus_vm_pu(dss_mod, spec.get('bus_name'), BusbarsDictVoltage)
            if vm is None:
                continue
            vm_set = float(spec.get('vm_set_pu', 1.0))
            tol = float(spec.get('tol', 1e-3))
            increment = int(spec.get('increment', 1) or 1)
            if increment < 1:
                increment = 1
            step = int(spec.get('step', 1))
            max_step = int(spec.get('max_step', 1) or 1)
            on_table = bool(spec.get('use_characteristic'))
            min_step = 1 if on_table else 0      # without its table, step 0 is off, as in pandapower
            q_now = _opendss_shunt_pq_at_pp_step(spec, step)[1] if on_table else spec.get('q_fallback', 0.0)
            q_sign = 1.0 if q_now >= 0 else -1.0
            if vm > vm_set + tol:
                new_step = step + increment if q_sign >= 0 else step - increment
            elif vm < vm_set - tol:
                new_step = step - increment if q_sign >= 0 else step + increment
            else:
                continue
            new_step = max(min_step, min(max_step, new_step))
            if new_step == step:
                continue
            spec['step'] = new_step
            p_mw, q_mvar = _opendss_shunt_pq_at_pp_step(spec, new_step)
            _opendss_apply_shunt_rating(execute_dss_command, spec, p_mw, q_mvar)
            changed = True
        if not changed:
            break
        execute_dss_command('solve')


def _opendss_circuit_has_usable_solution(dss_mod):
    """
    Finite slack power and finite voltages, not all zero (Newton can miss
    Converged() at MaxIterations; a dead source converges, at 0 V everywhere).
    """
    try:
        total = dss_mod.Circuit.TotalPower()
        if not total or not math.isfinite(float(total[0])):
            return False
        buses = dss_mod.Circuit.AllBusNames() or []
        for bname in buses[:3]:
            dss_mod.Circuit.SetActiveBus(bname)
            v = dss_mod.Bus.Voltages()
            if not v:
                return False
            if not math.isfinite(float(v[0])):
                return False
        return any(float(v) > 0 for v in dss_mod.Circuit.AllBusVMag())
    except Exception:
        return False


def _opendss_circuit_converged(dss_mod):
    """
    Whether the snapshot result can be reported. OpenDSS can stop at MaxIterations with
    Converged()=False on an operating point that is already valid, so finite voltages and
    slack power decide here; a diverged solve leaves NaN behind and is rejected.
    """
    return _opendss_circuit_has_usable_solution(dss_mod)


def _opendss_set_all_generator_vminpu(execute_dss_command, generators_dict, vminpu):
    for gen_name in (generators_dict or {}):
        if not gen_name:
            continue
        execute_dss_command(f'Edit Generator.{gen_name} Vminpu={float(vminpu):.3f}')


def _opendss_snapshot_solve_plans(algorithm, max_iterations):
    """
    Ordered snapshot attempts. A diverged solve leaves NaN in the node voltages and
    OpenDSS has no executive command to clear them, so every fallback here is applied
    to a freshly rebuilt circuit rather than to the failed one.
    """
    try:
        requested_iters = int(float(max_iterations))
    except (TypeError, ValueError):
        requested_iters = 100
    retry_iters = max(200, requested_iters)
    requested = str(algorithm or 'Normal')
    candidates = [
        (requested, requested_iters, None),
        # Newton at the requested iteration count first: a longer run can walk a
        # marginal case away from the finite iterate this one stops at.
        ('Newton', requested_iters, None),
        ('Newton', retry_iters, None),
        ('Newton', retry_iters, 0.90),
    ]
    plans = []
    seen = set()
    for algo, iters, vminpu in candidates:
        key = (algo.lower(), iters, vminpu)
        if key in seen:
            continue
        seen.add(key)
        label = f'{algo}, MaxIterations={iters}'
        if vminpu is not None:
            label += f', generator Vminpu={vminpu:.2f}'
        plans.append({'label': label, 'algorithm': algo,
                      'max_iterations': iters, 'gen_vminpu': vminpu})
    # Last resort: OpenDSS's Model=3 (PV) generator often fails on meshed transmission
    # grids (case9, case30, case300 ...). Hold each set-point with an outer loop on its
    # kvar instead, the generators being constant P-Q (Model=1) inside each solve.
    plans.append({'label': f'Normal, MaxIterations={retry_iters}, PV generators by outer Q loop',
                  'algorithm': 'Normal', 'max_iterations': retry_iters, 'gen_vminpu': None,
                  'pv_q_loop': True})
    return plans


def _opendss_bus_v1_pu(dss_mod, bus_name, kv=None):
    """
    Positive-sequence voltage of a bus in pu of ``kv`` (line-to-line), or None. A set-point is per unit of
    its own element's kV; without ``kv`` the bus's base counts, which OpenDSS picks as the nearest of the
    voltage bases and may miss (case14's 12 kV generator bus at 1.09 pu had 14 kV).
    """
    try:
        dss_mod.Circuit.SetActiveBus(bus_name)
        base_ln_kv = float(kv) / math.sqrt(3) if kv else float(dss_mod.Bus.kVBase())
        seq = dss_mod.Bus.SeqVoltages()
        if base_ln_kv <= 0 or not seq or len(seq) < 2:
            return None
        v1 = float(seq[1]) / (base_ln_kv * 1000.0)
        return v1 if math.isfinite(v1) else None
    except Exception:
        return None


def _opendss_source_ll_kv(dss_mod):
    """The active Vsource's rated kV when it is three-phase (line-to-line then), else None."""
    if dss_mod.CktElement.NumPhases() != 3:
        return None
    return _opendss_float(dss_mod.Properties.Value('basekv'), None)


def _opendss_pv_q_loop(dss_mod, execute_dss_command, generators_dict, tol_pu=1e-4, max_outer=60):
    """Solve with every voltage set-point held the way pandapower and ETAP hold it.

    Controls and what each holds:
      * each Model=3 generator becomes Model=1 (P-Q) and its kvar holds its Vpu;
      * each Vsource's pu (its EMF) holds its own bus at that pu, so the external grid
        is a swing bus at vm_pu, its short-circuit impedance still in the circuit for
        harmonics and faults (OpenDSS otherwise drops the line charging and the slack's
        flow across it: case24's 1,159 MVA grid put the 230 kV buses at 1.4-1.6 pu).
    The sensitivity matrix is measured once by moving each control in turn (a diagonal
    estimate from one joint move above 150 controls), then refined with Broyden updates.
    When the full case does not solve from a flat start, load and generation are ramped
    from 10 % to 100 %, each solve starting from the last one and the set-points held at
    every step. Generators have no Q limits here, as in pandapower's load flow.
    Returns True when every regulating control is within ``tol_pu`` on a converged solve
    at full load. loadmult is restored either way.
    """
    import numpy as np

    controls = []          # {'kind': 'gen'|'src', 'name', 'bus', 'vset', 'u', 'umin', 'umax', 'step'}
    pq_gens = []           # (name, kW, kvar) of every generator, to scale P (and PQ units' Q)
    for gen_name in dict.fromkeys((generators_dict or {}).values()):
        if not gen_name:
            continue
        try:
            dss_mod.Circuit.SetActiveElement(f'Generator.{gen_name}')
            if not dss_mod.CktElement.Name():
                continue
            dss_mod.Generators.Name(str(gen_name))
            model = int(float(dss_mod.Properties.Value('Model') or 1))
            kw = float(dss_mod.Generators.kW())
            kvar = float(dss_mod.Generators.kvar())
            pq_gens.append([gen_name, kw, kvar, model == 3])
            if model != 3:
                continue
            kva = float(dss_mod.Generators.kVARated() or 0.0)
            controls.append({
                'kind': 'gen', 'name': gen_name,
                'bus': dss_mod.CktElement.BusNames()[0].split('.')[0],
                'vset': float(dss_mod.Properties.Value('Vpu') or 1.0),
                'kv': _opendss_float(dss_mod.Properties.Value('kV'), None),
                'u': kvar,
                # No Q limits, as pandapower's load flow (enforce_q_lims off).
                'umax': float('inf'),
                'umin': float('-inf'),
                'step': max(abs(kva) * 0.02, abs(kvar) * 0.05, 1000.0),
                'max_move': max(abs(kva) * 0.25, abs(kw) * 0.25, 10000.0),
            })
        except Exception as e:
            print(f'[OpenDSS] PV loop: generator {gen_name} skipped ({e})')
    try:
        names = list(dss_mod.Vsources.AllNames() or [])
    except Exception:
        names = []
    for src in names:
        try:
            dss_mod.Circuit.SetActiveElement(f'Vsource.{src}')
            pu = float(dss_mod.Properties.Value('pu') or 1.0)
            controls.append({
                'kind': 'src', 'name': src,
                'bus': dss_mod.CktElement.BusNames()[0].split('.')[0],
                'kv': _opendss_source_ll_kv(dss_mod), 'vset': pu, 'u': pu, 'umin': 0.5 * pu, 'umax': 2.0 * pu, 'step': 0.01,
                'max_move': 0.05,
            })
        except Exception as e:
            print(f'[OpenDSS] PV loop: source {src} skipped ({e})')
    if not any(c['kind'] == 'gen' for c in controls):
        return False
    n = len(controls)
    for name, kw, kvar, is_pv in pq_gens:
        if is_pv:
            execute_dss_command(f'Edit Generator.{name} Model=1')

    def set_u(i, u):
        c = controls[i]
        c['u'] = u
        if c['kind'] == 'gen':
            execute_dss_command(f"Edit Generator.{c['name']} kvar={u:.6f}")
        else:
            execute_dss_command(f"Edit Vsource.{c['name']} pu={u:.8f}")

    def solve_v():
        execute_dss_command('solve')
        if not (_opendss_circuit_has_usable_solution(dss_mod) and dss_mod.Solution.Converged()):
            return None
        v = [_opendss_bus_v1_pu(dss_mod, c['bus'], c['kv']) for c in controls]
        if any(x is None or x < 0.3 or x > 3.0 for x in v):
            return None
        return np.array(v)

    def set_scale(s):
        execute_dss_command(f'set loadmult={s:.6g}')
        for name, kw, kvar, is_pv in pq_gens:
            if is_pv:
                execute_dss_command(f'Edit Generator.{name} kW={kw * s:.6f}')
            else:
                execute_dss_command(f'Edit Generator.{name} kW={kw * s:.6f} kvar={kvar * s:.6f}')

    vset = np.array([c['vset'] for c in controls])
    S = None
    active = np.ones(n, dtype=bool)

    def measure(v):
        """Sensitivity of every controlled voltage to every control, at the current point."""
        J = np.zeros((n, n))
        if n <= 150:
            for j in range(n):
                u0 = controls[j]['u']
                set_u(j, u0 + controls[j]['step'])
                vj = solve_v()
                set_u(j, u0)
                if vj is None:
                    return None
                J[:, j] = (vj - v) / controls[j]['step']
        else:
            u0 = [c['u'] for c in controls]
            for j in range(n):
                set_u(j, u0[j] + controls[j]['step'])
            vj = solve_v()
            for j in range(n):
                set_u(j, u0[j])
            if vj is None:
                return None
            for j in range(n):
                J[j, j] = (vj[j] - v[j]) / controls[j]['step']
        for j in range(n):
            if abs(J[j, j]) < 1e-12:
                J[j, j] = 1e-12
        return J

    def regulate(v, iters, tol):
        """Newton steps with Broyden updates; returns (v, ok)."""
        nonlocal S
        damp = 1.0
        for _ in range(iters):
            err = vset - v
            if not active.any() or np.max(np.abs(err[active])) < tol:
                return v, True
            idx = np.flatnonzero(active)
            try:
                du_act = np.linalg.solve(S[np.ix_(idx, idx)], err[idx])
            except np.linalg.LinAlgError:
                du_act = np.linalg.lstsq(S[np.ix_(idx, idx)], err[idx], rcond=None)[0]
            # Damped: one OpenDSS solve that diverges leaves NaN voltages the next solves
            # start from, so no control moves more than its limit per step.
            scale = 1.0
            for k, i in enumerate(idx):
                lim = controls[i]['max_move'] * damp
                if abs(du_act[k]) > lim:
                    scale = min(scale, lim / abs(du_act[k]))
            du_act = du_act * scale
            u_prev = [c['u'] for c in controls]
            du = np.zeros(n)
            for k, i in enumerate(idx):
                c = controls[i]
                u_new = c['u'] + du_act[k]
                if u_new > c['umax'] or u_new < c['umin']:
                    u_new = min(max(u_new, c['umin']), c['umax'])
                    if c['kind'] == 'gen':
                        active[i] = False
                du[i] = u_new - c['u']
                set_u(i, u_new)
            v_new = solve_v()
            if v_new is None:
                # Undo the step, clear OpenDSS's diverged voltages (a mode change
                # re-initialises them), measure afresh and go on with half the move.
                if damp < 1e-3:
                    return None, False
                for i in range(n):
                    set_u(i, u_prev[i])
                execute_dss_command('set Mode=Snapshot')
                v_back = solve_v()
                if v_back is None:
                    return None, False
                S_new = measure(v_back)
                if S_new is None:
                    return None, False
                S = S_new
                v = solve_v()
                if v is None:
                    return None, False
                damp *= 0.5
                continue
            dv = v_new - v
            denom = float(du @ du)
            if denom > 0:
                S = S + np.outer(dv - S @ du, du) / denom
            v = v_new
        err = vset - v
        return v, bool(not active.any() or np.max(np.abs(err[active])) < tol)

    try:
        lm0 = float(dss_mod.Solution.LoadMult())
    except Exception:
        lm0 = 1.0
    ok = False
    try:
        # Ramp from the start: a diverged OpenDSS solve leaves NaN voltages behind that
        # every later solve on the same circuit starts from, so full load is not tried first.
        scales = [round(0.1 + 0.025 * k, 4) for k in range(37)]   # 10 % .. 100 %
        set_scale(scales[0])
        for i, c in enumerate(controls):
            if c['kind'] == 'gen':   # the drawn kvar belongs to full load
                set_u(i, c['u'] * scales[0])
        v = solve_v()
        if v is None:
            print('[OpenDSS] PV loop: no solution at 10 % load')
            return False
        S = measure(v)
        if S is None:
            print('[OpenDSS] PV loop: sensitivities could not be measured')
            return False
        v = solve_v()
        for s in scales:
            if s != scales[0]:
                set_scale(s)
                v = solve_v()
                if v is None:
                    execute_dss_command('set Mode=Snapshot')   # re-initialise, then try once more
                    v = solve_v()
                if v is None:
                    print(f'[OpenDSS] PV loop: no solution at {s:.0%} load')
                    return False
            final = s == 1.0
            v, ok = regulate(v, max_outer if final else 25, tol_pu if final else 1e-3)
            if v is None:
                print(f'[OpenDSS] PV loop: set-points lost at {s:.0%} load')
                return False
        if not ok:
            print(f'[OpenDSS] PV loop: largest set-point error {float(np.max(np.abs(vset - v))):.2e} pu '
                  f'after {max_outer} steps at full load')
        return ok
    finally:
        if lm0 != 1.0 or not ok:
            execute_dss_command(f'set loadmult={lm0:.6g}')


def _opendss_hold_set_points(dss_mod, execute_dss_command, generators_dict, tol_pu=1e-4, gen_tol_pu=2e-3,
                             max_steps=40):
    """
    After a converged solve with voltage-controlled generators (Model=3): each external
    grid's EMF is moved until its bus is at the voltage set on it, as _opendss_pv_q_loop
    does, and each generator's bus is checked. OpenDSS's Vsource holds the EMF behind its
    short-circuit impedance, so a grid's bus was 0.03 pu low on CIGRE HV, and the result
    depended on which attempt had converged. True when every set-point is held; a grid
    without such generators is left as it is.
    """
    try:
        if dss_mod.Solution.Mode() != 0:   # one snapshot only: a daily run would run its day again
            return True
    except Exception:
        return True
    gens = []
    for gen_name in dict.fromkeys((generators_dict or {}).values()):
        if not gen_name or dss_mod.Circuit.SetActiveElement(f'Generator.{gen_name}') < 0:
            continue
        if not dss_mod.CktElement.Enabled() or int(float(dss_mod.Properties.Value('Model') or 1)) != 3:
            continue
        gens.append((gen_name, dss_mod.CktElement.BusNames()[0].split('.')[0],
                     float(dss_mod.Properties.Value('Vpu') or 1.0),
                     _opendss_float(dss_mod.Properties.Value('kV'), None)))
    if not gens:
        return True
    sources = []
    for src in dss_mod.Vsources.AllNames() or []:
        dss_mod.Circuit.SetActiveElement(f'Vsource.{src}')
        if not dss_mod.CktElement.Enabled() or dss_mod.CktElement.NumPhases() != 3:
            continue
        pu = float(dss_mod.Properties.Value('pu') or 1.0)
        sources.append({'name': src, 'bus': dss_mod.CktElement.BusNames()[0].split('.')[0],
                        'kv': _opendss_source_ll_kv(dss_mod), 'vset': pu, 'u': pu, 'slope': 1.0, 'last': None})
    limit, good = 0.05, None   # the largest move, and the last EMFs that gave a solution
    for _ in range(max_steps):
        worst = 0.0
        for c in sources:
            v = _opendss_bus_v1_pu(dss_mod, c['bus'], c['kv'])
            if v is None:
                return False
            if c['last'] and abs(c['u'] - c['last'][0]) > 1e-9:
                # Secant; kept in a range that neither stalls nor reverses the step.
                c['slope'] = min(max((v - c['last'][1]) / (c['u'] - c['last'][0]), 0.1), 3.0)
            c['last'] = (c['u'], v)
            worst = max(worst, abs(c['vset'] - v))
        if worst < tol_pu:
            break
        good = [c['u'] for c in sources]
        while True:
            for c, u in zip(sources, good):
                move = (c['vset'] - c['last'][1]) / c['slope']
                c['u'] = u + min(max(move, -limit), limit)
                execute_dss_command(f"Edit Vsource.{c['name']} pu={c['u']:.8f}")
            # The mode set again after the edit: without it, Monte Carlo samples solved from here
            # missed the snapshot with the same loads by up to 0.014 pu.
            execute_dss_command('set Mode=Snapshot')
            execute_dss_command('solve')
            if _opendss_circuit_has_usable_solution(dss_mod) and dss_mod.Solution.Converged():
                break
            # Diverged: back to the last solution (a mode change clears the voltages), then half the move.
            limit /= 2.0
            for c, u in zip(sources, good):
                execute_dss_command(f"Edit Vsource.{c['name']} pu={u:.8f}")
            execute_dss_command('set Mode=Snapshot')
            execute_dss_command('solve')
            if limit < 1e-3 or not (_opendss_circuit_has_usable_solution(dss_mod) and dss_mod.Solution.Converged()):
                print('[OpenDSS] Set-points: no solution while the external grid was brought to its voltage')
                return False
    else:
        print(f'[OpenDSS] Set-points: an external grid still {worst:.2e} pu from its voltage')
        return False
    for gen_name, bus, vset, kv in gens:
        v = _opendss_bus_v1_pu(dss_mod, bus, kv)
        if v is None or abs(v - vset) > gen_tol_pu:
            print(f'[OpenDSS] Set-points: generator {gen_name} at {v} pu, set to {vset}')
            return False
    return True


SET_POINTS_FREE_NOTE = (
    "OpenDSS found no solution that holds every voltage set-point, so these results are its own solution: the "
    "external grid is a source behind its short-circuit impedance, and its bus or a generator's may be away "
    "from the voltage set on it. Compare with the load flow (pandapower).")


SEEDED_LABEL = "generators as sources at Electrisim's load-flow operating point"
SEEDED_NOTE = (
    "OpenDSS found no load flow of its own that holds the generators' voltage set-points. These results are its solution with "
    "each voltage-controlled generator and the external grid set to deliver the P and Q of Electrisim's load flow (pandapower): "
    "OpenDSS's network gives the same voltages within {:.4f} pu{}. This checks that load flow; it is not an independent one.")
SEEDED_MATCH_PU = 0.02        # further apart, it is another solution or another network


def _opendss_solve_seeded(dss_mod, execute_dss_command, drawn_data, frequency, generators_dict, loadmodel):
    """
    The circuit solved with its generators at Electrisim's operating point:
    {'worst': the largest difference in voltage}, or None where that finds no
    solution or another one, which is then no better than OpenDSS's own.
    """
    seeded, why, pp_out = _opendss_seed_generators_from_pandapower(
        dss_mod, execute_dss_command, drawn_data, frequency, generators_dict)
    if not seeded:
        print(f"[OpenDSS] Generators not set from Electrisim's load flow: {why}")
        return None
    # The loads as constant impedance first: a linear solve, close to the solution.
    execute_dss_command('set LoadModel=Admittance')
    execute_dss_command('solve')
    execute_dss_command(f'set LoadModel={loadmodel}')
    execute_dss_command('solve')
    if not (_opendss_circuit_converged(dss_mod) and dss_mod.Solution.Converged()):
        print("[OpenDSS] No solution from Electrisim's operating point")
        return None
    worst = _opendss_seed_mismatch(dss_mod, pp_out)
    if worst and worst[0] > SEEDED_MATCH_PU:
        print(f"[OpenDSS] Electrisim's load flow not reproduced: {worst}")
        return None
    return {'worst': worst}


def _opendss_queue_unheld_plan(plans, plan):
    """The first attempt that converged without holding the set-points goes last, to be taken as it is."""
    if plan.get('unheld') and not any(p.get('set_points_free') for p in plans):
        plans.append(dict(plan, set_points_free=True, unheld=False, label=f"{plan['label']}, set-points not held"))


def _opendss_solve_snapshot_plan(dss_mod, execute_dss_command, plan, generators_dict=None):
    """Solve a freshly built circuit for one plan; Vminpu plans relax then restore PQ behaviour."""
    if plan.get('pv_q_loop'):
        if not generators_dict:
            execute_dss_command('solve')
            return _opendss_circuit_converged(dss_mod)
        ok = _opendss_pv_q_loop(dss_mod, execute_dss_command, generators_dict)
        print(f"[OpenDSS] PV generators by outer Q loop: {'held' if ok else 'not held'}")
        plan['loop_lost'] = not ok
        return ok and _opendss_circuit_converged(dss_mod)
    vminpu = plan.get('gen_vminpu')
    if vminpu is not None and generators_dict:
        _opendss_set_all_generator_vminpu(execute_dss_command, generators_dict, vminpu)
    execute_dss_command('solve')
    if vminpu is not None and generators_dict and _opendss_circuit_has_usable_solution(dss_mod):
        _opendss_set_all_generator_vminpu(execute_dss_command, generators_dict, 0.50)
        execute_dss_command('solve')
    if generators_dict and not plan.get('set_points_free') and _opendss_circuit_has_usable_solution(dss_mod) \
            and dss_mod.Solution.Converged():
        plan['unheld'] = not _opendss_hold_set_points(dss_mod, execute_dss_command, generators_dict)
        return not plan['unheld']
    return _opendss_circuit_converged(dss_mod)


def _opendss_parse_line_flow_step_table(raw_json):
    """[{p_mw_min, p_mw_max, step}, ...] — same rules as pandapower line-flow bands."""
    if raw_json is None:
        return []
    try:
        if isinstance(raw_json, list):
            data = raw_json
        elif isinstance(raw_json, str):
            data = json.loads(raw_json.strip() or '[]')
        else:
            return []
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    out = []
    for row in data:
        if not isinstance(row, dict):
            continue
        try:
            out.append({
                'p_mw_min': float(row.get('p_mw_min', 0)),
                'p_mw_max': float(row.get('p_mw_max', 0)),
                'step': int(row.get('step', 0)),
            })
        except (TypeError, ValueError):
            continue
    out.sort(key=lambda r: (r['p_mw_min'], r['p_mw_max']))
    return out


def _opendss_line_flow_pick_step(bands, p_mw):
    if not bands:
        return 0
    try:
        pv = float(p_mw)
    except (TypeError, ValueError):
        pv = 0.0
    if pv < float(bands[0]['p_mw_min']):
        return int(bands[0]['step'])
    if pv > float(bands[-1]['p_mw_max']):
        return int(bands[-1]['step'])
    n = len(bands)
    for i, b in enumerate(bands):
        lo = float(b['p_mw_min'])
        hi = float(b['p_mw_max'])
        st = int(b['step'])
        if i == n - 1:
            if lo <= pv <= hi:
                return st
        elif lo <= pv < hi:
            return st
    return int(bands[-1]['step'])


def _opendss_find_line_name(ref, LinesDict, LinesDictId):
    if not ref:
        return None
    ref_s = str(ref).strip()
    if not ref_s:
        return None
    if LinesDict and ref_s in LinesDict:
        return LinesDict[ref_s]
    san = _sanitize_opendss_name(ref_s)
    if LinesDict and san in LinesDict:
        return LinesDict[san]
    for name, lid in (LinesDictId or {}).items():
        if str(lid) == ref_s or _sanitize_opendss_name(str(lid)) == san:
            return (LinesDict or {}).get(name, name)
    return None


def _opendss_line_p_mw(dss_mod, line_name, p_reference='p_from_mw', use_abs=True):
    dss_mod.Circuit.SetActiveElement(f'Line.{line_name}')
    powers = dss_mod.CktElement.Powers() or []
    n_cond = dss_mod.CktElement.NumConductors()
    n_ph = dss_mod.CktElement.NumPhases()
    term = 1 if str(p_reference or '').lower() == 'p_to_mw' else 0
    p_kw, _q = _opendss_terminal_pq_kw(powers, term, n_cond, n_ph)
    p_mw = p_kw / 1000.0
    if use_abs:
        p_mw = abs(p_mw)
    return p_mw


def _opendss_apply_line_flow_shunt_control(dss_mod, execute_dss_command, LinesDict, LinesDictId, max_iters=3):
    """
    Match pandapower line_flow_step_control: map monitored line P to shunt step.
    Pandapower attaches this even when DiscreteShuntController is off.
    """
    specs = [m for m in _opendss_shunt_meta.values() if m.get('line_flow_step_control')]
    if not specs:
        return
    for _ in range(max_iters):
        changed = False
        for spec in specs:
            line_name = _opendss_find_line_name(
                spec.get('line_flow_reference_line_id'), LinesDict, LinesDictId)
            bands = spec.get('line_flow_bands') or []
            if not line_name or not bands:
                continue
            try:
                p_mw = _opendss_line_p_mw(
                    dss_mod, line_name,
                    spec.get('line_flow_p_reference') or 'p_from_mw',
                    spec.get('line_flow_p_use_abs', True),
                )
            except Exception as ex:
                print(f"[OpenDSS] Line-flow shunt: could not read line '{line_name}': {ex}")
                continue
            el_step = _opendss_line_flow_pick_step(bands, p_mw)
            step_pp = _opendss_shunt_step_to_pp(el_step, spec.get('zero_based'))
            if int(step_pp) == int(spec.get('step') or 0):
                continue
            spec['step'] = int(step_pp)
            p_now, q_now = _opendss_shunt_pq_at_pp_step(spec, step_pp)
            print(
                f"[OpenDSS] Line-flow shunt {spec.get('reactor_name')}: "
                f"|P|={p_mw:.2f} MW -> step {el_step} (Q={q_now} MVAr)"
            )
            _opendss_apply_shunt_rating(execute_dss_command, spec, p_now, q_now)
            changed = True
        if not changed:
            break
        execute_dss_command('solve')


def _format_opendss_bus_terminal(bus_name, phase=1, conn='wye'):
    """Return OpenDSS bus string with node notation, e.g. 'Bus5.1' or 'Bus5.1.2'."""
    try:
        p = int(phase)
    except (TypeError, ValueError):
        p = 1
    if p < 1 or p > 3:
        p = 1
    c = (conn or 'wye').strip().lower()
    if c == 'delta':
        p2 = 1 if p >= 3 else p + 1
        return f"{bus_name}.{p}.{p2}"
    return f"{bus_name}.{p}"


def _resolve_1ph_kv(bus_voltage_ll, conn='wye', explicit_kv=None):
    """Rated kV for single-phase OpenDSS elements."""
    if explicit_kv not in (None, '', '0'):
        try:
            return float(explicit_kv)
        except (TypeError, ValueError):
            pass
    try:
        v = float(bus_voltage_ll)
    except (TypeError, ValueError):
        return 0.0
    if v <= 0:
        return v
    if (conn or 'wye').strip().lower() == 'delta':
        return v
    return v / math.sqrt(3)


def _element_phase_conn(element_data):
    try:
        phase = int(element_data.get('phase', 1) or 1)
    except (TypeError, ValueError):
        phase = 1
    if phase < 1 or phase > 3:
        phase = 1
    conn = (element_data.get('conn') or 'wye').strip().lower()
    if conn not in ('wye', 'delta'):
        conn = 'wye'
    return phase, conn

def _resolve_load_1ph_kv(bus_voltage_ll, conn, explicit_kv=None):
    """Rated kV for OpenDSS Load (phases=1). Explicit kV from UI is often L-L bus vn_kv."""
    if explicit_kv not in (None, '', '0'):
        kv = float(explicit_kv)
    else:
        return _resolve_1ph_kv(bus_voltage_ll, conn, None)
    conn_l = (conn or 'wye').strip().lower()
    try:
        v_ll = float(bus_voltage_ll)
    except (TypeError, ValueError):
        return kv
    if conn_l == 'wye' and v_ll > 0 and abs(kv - v_ll) / v_ll < 0.25:
        return v_ll / math.sqrt(3)
    return kv


def _opendss_ckt_pq_mw(powers, terminal_index=0):
    """Extract P/Q in MW/MVAr for any element terminal (1ph or 3ph)."""
    if not powers or len(powers) < 2:
        return 0.0, 0.0
    try:
        n_conductors = dss.CktElement.NumConductors()
        n_phases = dss.CktElement.NumPhases()
    except Exception:
        n_conductors = 0
        n_phases = 3
    p_kw, q_kvar = _opendss_terminal_pq_kw(powers, terminal_index, n_conductors, n_phases)
    p_mw = p_kw / 1000.0 if not math.isnan(p_kw) else 0.0
    q_mvar = q_kvar / 1000.0 if not math.isnan(q_kvar) else 0.0
    return p_mw, q_mvar


def _collect_voltage_bases_from_in_data(in_data, BusbarsDictVoltage):
    """Build OpenDSS voltagebases list from buses and equipment rated voltages."""
    levels = set()
    for v in (BusbarsDictVoltage or {}).values():
        try:
            fv = float(v)
            if fv > 0:
                levels.add(fv)
        except (TypeError, ValueError):
            pass
    for elem in in_data.values():
        typ = elem.get('typ', '')
        if _opendss_is_dc_typ(typ):
            continue
        for key in ('vn_kv', 'vn_hv_kv', 'vn_lv_kv', 'vn_mv_kv', 'kV', 'kv'):
            raw = elem.get(key)
            if raw in (None, '', '0'):
                continue
            try:
                fv = float(raw)
                if fv > 0:
                    levels.add(fv)
            except (TypeError, ValueError):
                pass
    return sorted(levels, reverse=True)

def _opendss_correct_bus_bases(dss_mod, execute_dss_command, in_data):
    """
    OpenDSS gives a bus the voltage base nearest its no-load voltage. Where a
    transformer's tap or another level lies between, that is a neighbour's:
    case14's 12 kV bus held at 1.09 pu had 14 kV and read 0.93 pu. A bus drawn
    with a level between half and twice that has the drawn one, as in pandapower.
    """
    drawn = {}
    for el in in_data.values():
        if isinstance(el, dict) and str(el.get('typ', '')).startswith('Bus') and not _opendss_is_dc_typ(el.get('typ', '')):
            kv = _opendss_float(el.get('vn_kv'), 0.0)
            if kv > 0 and el.get('name'):
                drawn[_sanitize_opendss_name(el['name']).lower()] = kv
    for bus in list(dss_mod.Circuit.AllBusNames()):
        kv = drawn.get(bus.lower())
        dss_mod.Circuit.SetActiveBus(bus)
        base = float(dss_mod.Bus.kVBase() or 0.0) * math.sqrt(3)
        if kv and base > 0 and abs(base - kv) > 0.005 * kv and 0.5 < base / kv < 2.0:
            execute_dss_command(f'SetkVBase Bus={bus} kVLL={kv:g}')


def _resolve_external_grid_basekv(in_data, bus_basekv, slack_bus=None):
    """Use transformer HV rating when slack bus vn_kv was imported at LV level.

    Only transformers whose HV terminal is the slack bus count: a slack on the LV side
    of a step-down transformer (CIGRE HV: 22 kV slack under 220/22 kV) keeps its own kV.
    Without ``slack_bus`` every transformer counts (old behaviour).
    """
    try:
        bus_kv = float(bus_basekv)
    except (TypeError, ValueError):
        bus_kv = 110.0
    slack_key = _sanitize_opendss_name(slack_bus) if slack_bus not in (None, '') else None
    hv_levels = []
    for elem in in_data.values():
        typ = elem.get('typ', '')
        if not (typ.startswith('Transformer') or typ.startswith('Two Winding')):
            continue
        if slack_key is not None:
            hv_ref = elem.get('busFrom') or elem.get('hv_bus')
            if hv_ref in (None, '') or _sanitize_opendss_name(hv_ref) != slack_key:
                continue
        try:
            hv = float(elem.get('vn_hv_kv') or 0)
            if hv > 0:
                hv_levels.append(hv)
        except (TypeError, ValueError):
            pass
    if hv_levels and bus_kv < max(hv_levels):
        return max(hv_levels)
    return bus_kv


def _thevenin_impedance_ohm(vn_kv_ll, s_sc_mva, rx, r0x0=None, s_sc_min_mva=None):
    """Pandapower-compatible Thevenin R/X in Ohm (|Z| = vn_kv^2 / s_sc_mva, rx = R/X)."""
    import math
    vn = float(vn_kv_ll)
    s_sc = float(s_sc_mva)
    rx = float(rx)
    if vn <= 0 or s_sc <= 0.1 or rx <= 0:
        return None
    z = (vn ** 2) / s_sc
    x = z / math.sqrt(1.0 + rx * rx)
    r = rx * x
    if r0x0 and float(r0x0) > 0 and s_sc_min_mva and float(s_sc_min_mva) > 0.1:
        z0 = (vn ** 2) / float(s_sc_min_mva)
        r0x0f = float(r0x0)
        x0 = z0 / math.sqrt(1.0 + r0x0f * r0x0f)
        r0 = r0x0f * x0
    else:
        r0, x0 = r, x
    return r, x, r0, x0


def _ext_grid_vsource_impedance(element_data, bus_voltage_ll):
    """Build OpenDSS Vsource impedance clause from external grid SC parameters.

    Always includes Mvasc3 (Electrisim s_sc_max_mva) so exported DSS scripts show
    short-circuit power. When R/X is known, Thevenin ohms follow so they govern.
    """
    try:
        s_sc_max = float(element_data.get('s_sc_max_mva') or 10000.0)
    except (TypeError, ValueError):
        s_sc_max = 10000.0
    try:
        rx_max = float(element_data.get('rx_max') or 0)
    except (TypeError, ValueError):
        rx_max = 0.0
    try:
        s_sc_min = float(element_data.get('s_sc_min_mva') or 0)
    except (TypeError, ValueError):
        s_sc_min = 0.0
    try:
        r0x0_max = float(element_data.get('r0x0_max') or 0)
    except (TypeError, ValueError):
        r0x0_max = 0.0

    if s_sc_max <= 0.1:
        s_sc_max = 10000.0

    thev = _thevenin_impedance_ohm(
        bus_voltage_ll, s_sc_max, rx_max, r0x0_max,
        s_sc_min if s_sc_min > 0.1 else None,
    )
    # Mvasc1 always, and no larger: without it OpenDSS takes 2100 MVA, which beside a grid
    # below 1400 MVA is a negative R0, and below about 150 MVA an error.
    mvasc1 = min(s_sc_min, s_sc_max) if s_sc_min > 0.1 else s_sc_max
    mvasc_part = f" Mvasc3={s_sc_max:g} Mvasc1={mvasc1:g}"
    if rx_max > 0:
        mvasc_part += f" x1r1={1.0 / rx_max:g}"
    if thev is not None:
        r, x, r0, x0 = thev
        return (
            'thevenin',
            f"{mvasc_part} R1={r:.6f} X1={x:.6f} R0={r0:.6f} X0={x0:.6f}",
            s_sc_max,
        )
    return 'mvasc3', mvasc_part, s_sc_max


def _prescan_external_grid(in_data):
    """Read first External Grid or Source 1ph element for New Circuit / Vsource.source setup."""
    for _elem in in_data.values():
        typ = _elem.get('typ', '')
        if not (typ.startswith('External Grid') or typ.startswith('Source 1ph')):
            continue
        bus_ref = _elem.get('bus', '')
        ext_bus = _sanitize_opendss_name(bus_ref)
        try:
            ext_pu = float(_elem.get('vm_pu', 1.0) or 1.0)
        except (TypeError, ValueError):
            ext_pu = 1.0
        try:
            ext_angle = float(_elem.get('va_degree', 0) or 0)
        except (TypeError, ValueError):
            ext_angle = 0.0
        if ext_pu == 0:
            ext_pu = 1.0
        ext_basekv = None
        for _belem in in_data.values():
            if 'Bus' in _belem.get('typ', '') and _sanitize_opendss_name(_belem.get('name', '')) == ext_bus:
                ext_basekv = _resolve_external_grid_basekv(in_data, _belem.get('vn_kv', 110), slack_bus=bus_ref)
                break
        if ext_basekv is None:
            ext_basekv = 110.0
        mode, imp_suffix, mvasc3 = _ext_grid_vsource_impedance(_elem, ext_basekv)
        phases = 1 if typ.startswith('Source 1ph') else 3
        phase, conn = _element_phase_conn(_elem)
        bus_terminal = _format_opendss_bus_terminal(ext_bus, phase, conn)
        if phases == 1:
            ext_basekv = _resolve_1ph_kv(ext_basekv, conn, _elem.get('kv'))
        return {
            'bus': ext_bus,
            'bus_terminal': bus_terminal,
            'basekv': ext_basekv,
            'pu': ext_pu,
            'angle': ext_angle,
            'mode': mode,
            'impedance_suffix': imp_suffix,
            'mvasc3': mvasc3,
            'phases': phases,
            'element': _elem,
            'typ': typ,
        }
    return None


def _new_circuit_command(ext_scan):
    """
    OpenDSS New Circuit line including Mvasc3 (s_sc_max_mva) when known, with
    Mvasc1 the same: OpenDSS refuses its default, 2100 MVA, beside a weak grid.
    The external grid's own data replaces both when it is created.
    """
    if not ext_scan:
        return 'New Circuit.OpenDSS_Circuit'
    parts = [
        f"New Circuit.OpenDSS_Circuit bus1={ext_scan.get('bus_terminal', ext_scan['bus'])}",
        f"basekv={ext_scan['basekv']}",
        f"pu={ext_scan['pu']}",
        f"phases={ext_scan.get('phases', 3)}",
        f"angle={ext_scan['angle']}",
    ]
    if ext_scan.get('mvasc3'):
        parts.append(f"Mvasc3={ext_scan['mvasc3']} Mvasc1={ext_scan['mvasc3']}")
    return ' '.join(parts)

def _opendss_active_element_voltage(dss_mod):
    """
    (vm_pu, va_degree) at the active circuit element's own bus: its positive
    sequence, as the busbars have it. 1 pu at 0 degrees when it has none.
    """
    vm_pu, va_degree = 1.0, 0.0
    try:
        bus_names = dss_mod.CktElement.BusNames()
        bus_name = bus_names[0].split('.')[0] if bus_names else None
        if bus_name and dss_mod.Circuit.SetActiveBus(bus_name) >= 0:
            seq = dss_mod.Bus.SeqVoltages()
            kv_base = dss_mod.Bus.kVBase()
            if len(seq) >= 2 and kv_base > 0 and not math.isnan(seq[1]):
                vm_pu = seq[1] / (kv_base * 1000.0)
            bus_angles = dss_mod.Bus.puVmagAngle()
            if len(bus_angles) >= 2 and not math.isnan(bus_angles[1]):
                va_degree = bus_angles[1]
    except Exception:
        pass
    return vm_pu, va_degree


def _bus_vm_pu_from_opendss(V1_mag_ll_kv, BusbarsDictVoltage, matched_bus_id):
    """Per-unit L-L voltage: prefer OpenDSS calcv base over diagram vn_kv."""
    try:
        base_kv_ln = float(dss.Bus.kVBase())
        base_kv_dss = base_kv_ln * math.sqrt(3)
        if base_kv_dss > 0 and V1_mag_ll_kv == V1_mag_ll_kv:
            return V1_mag_ll_kv / base_kv_dss
    except (TypeError, ValueError):
        pass
    base_kv_user = BusbarsDictVoltage.get(matched_bus_id)
    if base_kv_user is not None and float(base_kv_user) > 0:
        return V1_mag_ll_kv / float(base_kv_user)
    return 1.0


def _apply_equipment_bus_voltages(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName):
    """Override bus vn_kv using transformer LV rating, PV kV, and external grid context."""
    def bus_key(ref):
        if not ref:
            return None
        name = _sanitize_opendss_name(ref)
        return BusbarsDictConnectionToName.get(name, name)

    for elem in in_data.values():
        typ = elem.get('typ', '')
        if typ.startswith('Transformer') or typ.startswith('Two Winding'):
            bt = bus_key(elem.get('busTo') or elem.get('lv_bus'))
            try:
                vn_lv = float(elem.get('vn_lv_kv') or 0)
            except (TypeError, ValueError):
                continue
            # HV bus keeps network vn_kv (e.g. 10.6 kV); vn_hv_kv is transformer nameplate only
            if vn_lv > 0 and bt in BusbarsDictVoltage:
                BusbarsDictVoltage[bt] = vn_lv
        elif typ.startswith('PVSystem'):
            b = bus_key(elem.get('bus'))
            try:
                kv = float(elem.get('kv') or elem.get('kV') or 0)
            except (TypeError, ValueError):
                kv = 0
            if kv > 0 and b in BusbarsDictVoltage:
                BusbarsDictVoltage[b] = kv
        elif typ.startswith('External Grid'):
            b = bus_key(elem.get('bus'))
            if b in BusbarsDictVoltage:
                BusbarsDictVoltage[b] = _resolve_external_grid_basekv(
                    in_data, BusbarsDictVoltage[b], slack_bus=elem.get('bus'))

def create_busbars(in_data, dss, export_commands=False, opendss_commands=None):
    """Create busbars in OpenDSS circuit - Let OpenDSS handle bus creation automatically  when elements are connected"""
    BusbarsDictVoltage = {}  
    BusbarsDictConnectionToName = {}
    if opendss_commands is None:
        opendss_commands = []  
   
    
        # Collect bus information from input data for reference
    bus_elements = {}
    for x in in_data:         
        if _opendss_is_ac_bus_typ(in_data[x]['typ']):
            bus_name_raw = in_data[x]['name']
            bus_name = _sanitize_opendss_name(bus_name_raw)
            bus_id = in_data[x].get('id', bus_name_raw)  # Get ID for error messages
            bus_voltage_raw = in_data[x].get('vn_kv', None)
            
            # Validate bus voltage
            if bus_voltage_raw is None:
                error_msg = (
                    f"Bus '{bus_name_raw}' (ID: {bus_id}) is missing the 'vn_kv' (nominal voltage) attribute.\n\n"
                    f"Please set the nominal voltage in kV for this bus element.\n"
                    f"Common values: 110, 30, 20, 10, etc."
                )
                raise ValueError(error_msg)
            
            # Convert to float and validate it's a positive number
            try:
                bus_voltage = float(bus_voltage_raw)
            except (ValueError, TypeError):
                error_msg = (
                    f"Bus '{bus_name_raw}' (ID: {bus_id}) has an invalid 'vn_kv' value: '{bus_voltage_raw}'.\n\n"
                    f"The voltage must be a positive number in kV.\n"
                    f"Common values: 110, 30, 20, 10, etc."
                )
                raise ValueError(error_msg)
            
            # Check if voltage is zero or negative
            if bus_voltage <= 0:
                error_msg = (
                    f"Bus '{bus_name_raw}' (ID: {bus_id}) has an invalid voltage: {bus_voltage} kV.\n\n"
                    f"The nominal voltage must be a positive number greater than 0.\n"
                    f"Common values: 110, 30, 20, 10, etc.\n\n"
                    f"Please correct the 'vn_kv' attribute for this bus element."
                )
                raise ValueError(error_msg)
            
            bus_elements[bus_name] = bus_name
            BusbarsDictVoltage[bus_name] = bus_voltage
    
    # Map both bus name and bus id (cell id) to the sanitized bus name for OpenDSS.
    # This ensures that any reference (original name with spaces, sanitized name,
    # cell id with # or _) resolves to the same space-free OpenDSS bus name.
    for bus_name in bus_elements.keys():
        BusbarsDictConnectionToName[bus_name] = bus_name
    for x in in_data:
        if _opendss_is_ac_bus_typ(in_data[x].get('typ', '')):
            bus_name_raw = in_data[x].get('name', '')
            bus_name = _sanitize_opendss_name(bus_name_raw)
            bus_id = in_data[x].get('id', '')
            # Map original name (with spaces) to sanitized name
            if bus_name_raw and bus_name_raw != bus_name:
                BusbarsDictConnectionToName[bus_name_raw] = bus_name
            if bus_name and bus_id and bus_id != bus_name:
                BusbarsDictConnectionToName[bus_id] = bus_name
                BusbarsDictConnectionToName[bus_id.replace('#', '_')] = bus_name
                BusbarsDictConnectionToName[bus_id.replace('_', '#')] = bus_name  

    _apply_equipment_bus_voltages(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName)
    
    return BusbarsDictVoltage, BusbarsDictConnectionToName

def create_other_elements(in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName, export_commands=False, opendss_commands=None, execute_dss_command=None,
                          generator_conn='delta', converter_stand_ins=None):
    """Create other elements in OpenDSS circuit

    generator_conn: how a (PV, Model 3) generator connects - delta for the load
    flow and harmonics, so it holds the line voltage; the short-circuit study
    keeps it wye, its zero-sequence path to ground.
    converter_stand_ins: from _opendss_converter_stand_ins, each converter's AC side.
    """
    global _opendss_shunt_meta, _opendss_phase_parts
    _opendss_shunt_meta = {}
    _opendss_phase_parts = {}
    if opendss_commands is None:
        opendss_commands = []
    
    # If execute_dss_command is not provided, create a default one
    if execute_dss_command is None:
        def execute_dss_command(command):
            """Execute DSS command and optionally collect it for export"""
            print(f"[OpenDSS] {command}")  # Log all commands
            dss.Text.Command(command)  # Use Text.Command (run_command is deprecated)
            if export_commands:
                opendss_commands.append(command)
    
    # Initialize tracking dictionaries
    LinesDict = {}
    LinesDictId = {}
    LoadsDict = {}
    LoadsDictId = {}
    TransformersDict = {}
    TransformersDictId = {}
    Transformers3WDict = {}
    Transformers3WDictId = {}
    ShuntsDict = {}
    ShuntsDictId = {}
    CapacitorsDict = {}
    CapacitorsDictId = {}
    GeneratorsDict = {}
    GeneratorsDictId = {}
    StoragesDict = {}
    StoragesDictId = {}
    PVSystemsDict = {}
    PVSystemsDictId = {}
    ExternalGridsDict = {}
    ExternalGridsDictId = {}
    
    # Track which elements have already been created to prevent duplicates
    created_elements = set()


    
    # First pass: create External Grid / Source 1ph (Vsource) so the slack bus is defined before other elements
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if "Bus" in element_type or element_type == "PowerFlowOpenDss Parameters":
                continue
            if element_type.startswith("Source 1ph"):
                if 'bus' not in element_data or element_data['bus'] not in BusbarsDictConnectionToName:
                    continue
                create_source_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command)
                ExternalGridsDict[element_name] = element_name
                ExternalGridsDictId[element_name] = element_id
                continue
            if not element_type.startswith("External Grid"):
                continue
            if 'bus' not in element_data or element_data['bus'] not in BusbarsDictConnectionToName:
                continue
            create_external_grid_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command)
            ExternalGridsDict[element_name] = element_name
            ExternalGridsDictId[element_name] = element_id
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Extract the circuit source element name (first ext grid mapped to Vsource.source)
    circuit_source_element_name = None
    for item in created_elements:
        if isinstance(item, str) and item.startswith('circuit_source_element:'):
            circuit_source_element_name = item.split(':', 1)[1]
            break

    # Second pass: create Lines and Impedances (establish bus connectivity at same voltage level)
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Line 1ph"):
                create_line_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command)
            elif "Line" in element_type and not _opendss_is_dc_typ(element_type):
                create_line_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Impedance"):
                create_impedance_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Third pass: create 2-winding Transformers (exclude Three Winding Transformer)
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Transformer 1ph"):
                create_transformer_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command)
            elif (element_type.startswith("Transformer") or element_type.startswith("Two Winding Transformer")) and not element_type.startswith("Three Winding Transformer"):
                create_transformer_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Grounding Transformer"):
                create_grounding_transformer_element(dss, element_data, element_name, element_id, in_data, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Third-b pass: create 3-winding Transformers
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Three Winding Transformer"):
                create_transformer3w_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, Transformers3WDict, Transformers3WDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Fourth pass: create Shunt elements (Reactors, Capacitors) - constant impedance elements
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith("Shunt Reactor"):
                create_shunt_reactor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, ShuntsDict, ShuntsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Capacitor"):
                create_capacitor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, CapacitorsDict, CapacitorsDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Fifth pass: create power injection elements (Generators, Loads, Storage, PVSystems)
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if "Bus" in element_type or element_type == "PowerFlowOpenDss Parameters":
                continue
            if element_type.startswith("External Grid") or element_type.startswith("Source 1ph") or "Line" in element_type or element_type.startswith("Transformer") or element_type.startswith("Two Winding Transformer") or element_type.startswith("Three Winding") or element_type.startswith("Shunt Reactor") or element_type.startswith("Capacitor"):
                continue
            if element_type.startswith("Load 1ph"):
                create_load_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Load"):
                create_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Motor"):
                # Motors are modeled as Loads in OpenDSS
                create_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Static Generator") or element_type.startswith("Wind Turbine"):
                create_static_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Asymmetric Load"):
                create_asymmetric_element(dss, 'Load', element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Asymmetric Static Generator"):
                create_asymmetric_element(dss, 'Generator', element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Generator 1ph"):
                create_generator_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command)
            elif element_type.startswith("Generator"):
                create_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command,
                                         conn=generator_conn)
            elif element_type.startswith("Storage"):
                create_storage_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, StoragesDict, StoragesDictId, created_elements, execute_dss_command)
            elif element_type.startswith("PVSystem"):
                create_pvsystem_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, PVSystemsDict, PVSystemsDictId, created_elements, execute_dss_command)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Sixth pass: create Switch elements (OpenDSS: open/close Lines, disable Transformers, or Reactor for bus-bus)
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            if not element_type.startswith("Switch"):
                continue
            create_switch_element(dss, element_data, LinesDict, TransformersDict, BusbarsDictConnectionToName, execute_dss_command,
                                  Transformers3WDict)
        except ValueError as ve:
            raise
        except Exception as e:
            continue

    # Seventh pass: create OpenDSS control elements after their controlled equipment exists.
    # These are not electrical terminals, so their canvas attachment is a reference rather
    # than a bus connection.
    for x in in_data:
        try:
            element_data = in_data[x]
            element_type = element_data.get('typ', '')
            element_name = _sanitize_opendss_name(element_data.get('name', ''))
            element_id = element_data.get('id', '')
            if element_type.startswith('RegControl'):
                create_regcontrol_element(
                    dss, element_data, element_name, element_id, TransformersDict,
                    TransformersDictId, BusbarsDictConnectionToName, execute_dss_command, in_data)
            elif element_type.startswith('CapControl'):
                create_capcontrol_element(
                    dss, element_data, element_name, element_id, CapacitorsDict,
                    CapacitorsDictId, BusbarsDictConnectionToName, execute_dss_command, in_data)
            elif element_type.startswith('StorageController'):
                create_storagecontroller_element(
                    dss, element_data, element_name, element_id, StoragesDict,
                    StoragesDictId, execute_dss_command)
            elif element_type.startswith('WindTurbineController'):
                # Pref applied to linked Wind Turbine on the frontend for snapshot studies.
                pass
        except ValueError:
            raise
        except Exception as e:
            print(f'[OpenDSS] Control element creation failed: {e}')
            continue

    for stand_in in converter_stand_ins or ():
        try:
            _opendss_create_converter_stand_in(dss, stand_in, BusbarsDictVoltage, BusbarsDictConnectionToName,
                                               execute_dss_command)
        except Exception as e:
            print(f"[OpenDSS] Converter stand-in {stand_in.get('name')} failed: {e}")

    _opendss_warn_left_out(in_data, created_elements)

    # After all elements: set voltage bases and run calcv so OpenDSS assigns correct base kV
    # to every bus (including those with PVSystems/Loads). Running calcv before power
    # injection elements can leave the first solve at zero power until the circuit is rebuilt.
    try:
        vb_list = _collect_voltage_bases_from_in_data(in_data, BusbarsDictVoltage)
        if vb_list:
            execute_dss_command('set voltagebases=[' + ','.join(str(v) for v in vb_list) + ']')
        execute_dss_command('calcv')
        _opendss_correct_bus_bases(dss, execute_dss_command, in_data)
    except Exception as e:
        print(f'[OpenDSS] Voltage bases: {type(e).__name__}: {e}')

    return (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
            Transformers3WDict, Transformers3WDictId,
            ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
            StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
            circuit_source_element_name)

# Individual element creation functions - OpenDSS single-phase elements
def _element_scaling(element_data):
    """The element's scaling factor, which multiplies its P and Q as in the load flow (pandapower's); 1 where none is entered."""
    value = _opendss_float(element_data.get('scaling'), 1.0)
    return value if math.isfinite(value) else 1.0


def _storage_soc_percent(element_data):
    """
    A storage's state of charge (%), 50 where none is entered, as in the load flow. OpenDSS's own default is 100, at
    which a storage told to charge sits idle.
    """
    value = _opendss_float(element_data.get('soc_percent'), 50.0)
    return min(max(value, 0.0), 100.0) if math.isfinite(value) else 50.0


def _storage_idle_note(req, p_mw):
    """Why a storage that was to run at req['p_mw'] sits idle at p_mw, or '' where it runs."""
    req_p = float(req.get('p_mw') or 0.0)
    if not (abs(req_p) > 0.05 and abs(p_mw) < 0.15 * abs(req_p)):
        return ''
    return (f'Idling at {p_mw:.3f} MW instead of requested {"charging" if req_p > 0 else "discharging"} {abs(req_p):g} MW. '
            f'OpenDSS blocks charge at 100% SOC and discharge at reserve; '
            f'idling load is {float(req.get("pct_idling_kw") or 1):g}% of kWRated.')


_OPENDSS_INJECTION_TYP_PREFIXES = ('Load', 'Motor', 'Static Generator', 'Wind Turbine', 'Asymmetric Load',
                                   'Asymmetric Static Generator', 'Generator', 'Storage', 'PVSystem')
_OPENDSS_NO_MODEL_TYP_PREFIXES = ('Ward', 'Extended Ward', 'SVC', 'TCSC', 'SSC')


def _opendss_warn_left_out(in_data, created_elements):
    """Name what is drawn in service and connected but is not in the circuit: elements OpenDSS has no model for here, and
    loads, generators and storages that could not be created."""
    no_model, failed = {}, {}
    dc_buses = {e.get('name') for e in in_data.values()
                if isinstance(e, dict) and str(e.get('typ', '')).startswith('DC Bus')}
    for elem in in_data.values():
        if not isinstance(elem, dict) or str(elem.get('in_service', True)).strip().lower() in ('false', 'no', '0'):
            continue
        typ = str(elem.get('typ', ''))
        if 'Parameters' in typ or 'Controller' in typ or _opendss_is_dc_typ(typ):
            continue
        kind = typ.rstrip('0123456789').strip()
        label = str(elem.get('userFriendlyName') or elem.get('name', ''))
        if typ.startswith(_OPENDSS_NO_MODEL_TYP_PREFIXES):
            no_model.setdefault(kind, []).append(label)
        elif (typ.startswith(_OPENDSS_INJECTION_TYP_PREFIXES) and elem.get('bus') not in dc_buses
              and _sanitize_opendss_name(elem.get('name', '')) not in created_elements):
            failed.setdefault(kind, []).append(label)
    for rows, why in ((no_model, 'OpenDSS has no model for it here'), (failed, 'it could not be connected or its data read')):
        for kind, labels in rows.items():
            shown = ', '.join(labels[:10]) + (f' and {len(labels) - 10} more' if len(labels) > 10 else '')
            _opendss_warn(f"Left out of this OpenDSS result, {why}: {kind} {shown}.")


def _asymmetric_phase_powers(element_data):
    """{phase: (kW, kvar)} of an asymmetric load or generator, scaled as in the load flow."""
    scaling = _element_scaling(element_data) * 1000.0
    return {ph: (_opendss_float(element_data.get(f'p_{ph}_mw')) * scaling,
                 _opendss_float(element_data.get(f'q_{ph}_mvar')) * scaling) for ph in 'abc'}


def create_asymmetric_element(dss, dss_class, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName,
                              names, ids, created_elements, execute_dss_command=None):
    """
    An asymmetric load or static generator: a single-phase Load or Generator per phase, phase to ground, or connected delta
    a-b, b-c and c-a, as pandapower's unbalanced load flow takes them. The first phase with a power has the element's own name;
    a phase without any is not created (OpenDSS would divide by its zero rating).
    """
    if element_name in created_elements or not element_data.get('bus'):
        return
    bus_name = BusbarsDictConnectionToName.get(element_data['bus']) or _sanitize_opendss_name(element_data['bus'])
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        return
    conn = 'delta' if str(element_data.get('type') or '').strip().lower() == 'delta' else 'wye'
    kv = _resolve_1ph_kv(bus_voltage, conn)
    powers = _asymmetric_phase_powers(element_data)
    drawn = [ph for ph in 'abc' if any(powers[ph])]
    if dss_class == 'Load':
        # Its data window has no spectrum to choose: linear, as a new load's default.
        spectrum = _resolve_named_spectrum_for_element(
            dss, element_data, 'none', f'load_{element_name}', execute_dss_command)
        more = f'spectrum={spectrum} %SeriesRL=100'
    else:
        spectrum = _resolve_named_spectrum_for_element(
            dss, element_data, 'defaultgen', f'harm_sgen_{element_name}', execute_dss_command)
        more = f'Model=1 Vminpu=0.5 Vmaxpu=2.0 spectrum={spectrum}'
    in_service = str(element_data.get('in_service', True)).strip().lower() not in ('false', 'no', '0', 'none')
    parts = {}
    for ph in drawn or ['a']:
        name = f'{element_name}_ph_{ph}' if parts else element_name
        p_kw, q_kvar = powers[ph]
        terminal = _format_opendss_bus_terminal(bus_name, 'abc'.index(ph) + 1, conn)
        execute_dss_command(f'New {dss_class}.{name} phases=1 Bus1={terminal} kV={kv} kW={p_kw} kvar={q_kvar} conn={conn} {more}')
        if not in_service or not drawn:
            execute_dss_command(f'{dss_class}.{name}.enabled=no')
        parts[ph] = name
    _opendss_phase_parts[(dss_class, element_name)] = parts
    names[element_name] = element_name
    ids[element_name] = element_id
    created_elements.add(element_name)


def _opendss_phase_pq_mw(dss_mod, dss_class, element_name):
    """{phase: (P, Q)} in MW and Mvar an asymmetric element takes from its bus, or None for any other element."""
    parts = _opendss_phase_parts.get((dss_class, element_name))
    if parts is None:
        return None
    out = dict.fromkeys('abc', (0.0, 0.0))
    for ph, name in parts.items():
        dss_mod.Circuit.SetActiveElement(f'{dss_class}.{name}')
        if dss_mod.CktElement.Enabled():
            powers = dss_mod.CktElement.Powers()     # every conductor's: both ends of a delta phase, the grounded neutral's 0
            p, q = sum(powers[0::2]) / 1000.0, sum(powers[1::2]) / 1000.0
            out[ph] = (p if math.isfinite(p) else 0.0, q if math.isfinite(q) else 0.0)
    dss_mod.Circuit.SetActiveElement(f'{dss_class}.{next(iter(parts.values()))}')
    return out


def create_load_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_connection = element_data.get('bus')
    if not bus_connection:
        return
    bus_name = BusbarsDictConnectionToName.get(bus_connection) or _sanitize_opendss_name(bus_connection)
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        return
    phase, conn = _element_phase_conn(element_data)
    # Delta 1ph loads need two energized nodes; radial Line 1ph (wye) only energizes one.
    if conn == 'delta':
        _opendss_warn(
            f"Load '{element_name}' conn=delta on single-phase radial feeder; using wye (L-N) on phase {phase}"
        )
        conn = 'wye'
    bus_terminal = _format_opendss_bus_terminal(bus_name, phase, conn)
    kv = _resolve_load_1ph_kv(bus_voltage, conn, element_data.get('kv'))
    if element_data.get('p_kw') not in (None, ''):
        p_kw = float(element_data.get('p_kw') or 0)
    else:
        p_kw = float(element_data.get('p_mw', 0) or 0) * 1000
    if element_data.get('q_kvar') not in (None, ''):
        q_kvar = float(element_data.get('q_kvar') or 0)
    else:
        q_kvar = float(element_data.get('q_mvar', 0) or 0) * 1000
    load_name = element_name.replace(' ', '_')
    try:
        # Signed: a load can supply reactive power (q_mvar < 0); abs() made it draw it.
        load_cmd = f"New Load.{load_name} phases=1 Bus1={bus_terminal} kV={kv} kW={p_kw} kvar={q_kvar} conn={conn}"
        spectrum = element_data.get('spectrum', 'defaultload')
        if spectrum and str(spectrum).lower() == 'none':
            load_cmd += f" spectrum={_no_harmonics_spectrum(dss, execute_dss_command)}"
        elif spectrum:
            load_cmd += f" spectrum={spectrum}"
        pct_series_rl = element_data.get('pctSeriesRL', '')
        if pct_series_rl not in ('', None):
            load_cmd += f" %SeriesRL={float(pct_series_rl)}"
        execute_dss_command(load_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Load.{load_name}.enabled=no')
        LoadsDict[element_name] = load_name
        LoadsDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


def create_generator_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_connection = element_data.get('bus')
    if not bus_connection:
        return
    bus_name = BusbarsDictConnectionToName.get(bus_connection) or _sanitize_opendss_name(bus_connection)
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        return
    phase, conn = _element_phase_conn(element_data)
    if conn == 'delta':
        _opendss_warn(
            f"Generator '{element_name}' conn=delta on single-phase radial feeder; using wye (L-N) on phase {phase}"
        )
        conn = 'wye'
    bus_terminal = _format_opendss_bus_terminal(bus_name, phase, conn)
    kv = _resolve_load_1ph_kv(bus_voltage, conn, element_data.get('kv'))
    if element_data.get('p_kw') not in (None, ''):
        p_kw = float(element_data.get('p_kw') or 0)
    else:
        p_kw = float(element_data.get('p_mw', 0) or 0) * 1000
    if element_data.get('q_kvar') not in (None, ''):
        q_kvar = float(element_data.get('q_kvar') or 0)
    else:
        q_kvar = float(element_data.get('q_mvar', 0) or 0) * 1000
    try:
        model = int(element_data.get('model', 1) or 1)
    except (TypeError, ValueError):
        model = 1
    gen_name = element_name.replace(' ', '_')
    try:
        gen_cmd = (
            f"New Generator.{gen_name} phases=1 Bus1={bus_terminal} kV={kv} "
            f"kW={p_kw} kvar={q_kvar} Model={model} conn={conn}"
        )
        sn_kva = element_data.get('sn_kva')
        if sn_kva not in (None, '', '0', 0):
            gen_cmd += f" kVA={float(sn_kva)}"
        spectrum = element_data.get('spectrum', 'defaultgen')
        if spectrum and str(spectrum).lower() == 'none':
            gen_cmd += f" spectrum={_no_harmonics_spectrum(dss, execute_dss_command)}"
        elif spectrum:
            gen_cmd += f" spectrum={spectrum}"
        execute_dss_command(gen_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Generator.{gen_name}.enabled=no')
        GeneratorsDict[element_name] = gen_name
        GeneratorsDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


def create_line_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_from_ref = element_data.get('busFrom')
    bus_to_ref = element_data.get('busTo')
    if not bus_from_ref or not bus_to_ref:
        return
    bus_from_name = BusbarsDictConnectionToName.get(bus_from_ref) or _sanitize_opendss_name(bus_from_ref)
    bus_to_name = BusbarsDictConnectionToName.get(bus_to_ref) or _sanitize_opendss_name(bus_to_ref)
    phase, conn = _element_phase_conn(element_data)
    t1 = _format_opendss_bus_terminal(bus_from_name, phase, conn)
    t2 = _format_opendss_bus_terminal(bus_to_name, phase, conn)
    n_par = _element_parallel(element_data)
    r_ohm_per_km = float(element_data.get('r_ohm_per_km', 0.122) or 0.122) / n_par
    x_ohm_per_km = float(element_data.get('x_ohm_per_km', 0.112) or 0.112) / n_par
    length_km = float(element_data.get('length_km', 1) or 1)
    c_nf_per_km = _scaled_per_km(element_data.get('c_nf_per_km'), n_par)
    try:
        line_cmd = f'New Line.{element_name} phases=1 Bus1={t1} Bus2={t2} R1={r_ohm_per_km} X1={x_ohm_per_km} Length={length_km} units=km'
        if c_nf_per_km not in (None, '', '0', 0):
            line_cmd += f' C1={float(c_nf_per_km)}'
        line_cmd += _line_rating_suffix(element_data)
        execute_dss_command(line_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Line.{element_name}.enabled=no')
        LinesDict[element_name] = element_name
        LinesDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


def create_source_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_connection = element_data.get('bus')
    if not bus_connection:
        return
    bus_name = BusbarsDictConnectionToName.get(bus_connection) or _sanitize_opendss_name(bus_connection)
    bus_voltage = BusbarsDictVoltage.get(bus_name)
    if bus_voltage is None:
        raise ValueError(f"Missing voltage for bus '{bus_name}' connected to Source 1ph '{element_name}'.")
    phase, conn = _element_phase_conn(element_data)
    bus_terminal = _format_opendss_bus_terminal(bus_name, phase, conn)
    basekv = _resolve_1ph_kv(bus_voltage, conn, element_data.get('kv'))
    vm_pu = float(element_data.get('vm_pu', 1.0) or 1.0)
    if vm_pu == 0:
        vm_pu = 1.0
    try:
        angle = float(element_data.get('va_degree', 0) or 0)
    except (TypeError, ValueError):
        angle = 0.0
    mode, imp_suffix, mvasc3 = _ext_grid_vsource_impedance(element_data, bus_voltage)
    imp_part = imp_suffix if imp_suffix else (f" mvasc3={mvasc3}" if mvasc3 else '')
    if 'circuit_source_configured' not in created_elements:
        edit_cmd = (f"Edit Vsource.source Bus1={bus_terminal} basekv={basekv} "
                    f"pu={vm_pu} Phases=1 angle={angle}{imp_part}")
        execute_dss_command(edit_cmd)
        created_elements.add('circuit_source_configured')
        created_elements.add(f'circuit_source_element:{element_name}')
    else:
        execute_dss_command(
            f"New Vsource.{element_name} Bus1={bus_terminal} basekv={basekv} "
            f"pu={vm_pu} Phases=1 angle={angle}{imp_part}"
        )
    in_service = element_data.get('in_service', True)
    is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
    if not is_in_service:
        target = 'Vsource.source' if f'circuit_source_element:{element_name}' in created_elements else f'Vsource.{element_name}'
        execute_dss_command(f'{target}.enabled=no')
    created_elements.add(element_name)


def create_transformer_1ph_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command=None):
    if element_name in created_elements:
        return
    bus_from_ref = element_data.get('busFrom') or element_data.get('hv_bus')
    bus_to_ref = element_data.get('busTo') or element_data.get('lv_bus')
    if not bus_from_ref or not bus_to_ref:
        return
    bus_from_name = BusbarsDictConnectionToName.get(bus_from_ref) or _sanitize_opendss_name(bus_from_ref)
    bus_to_name = BusbarsDictConnectionToName.get(bus_to_ref) or _sanitize_opendss_name(bus_to_ref)
    phase, conn = _element_phase_conn(element_data)
    try:
        sn_kva = float(element_data.get('sn_kva', 25) or 25) * _element_parallel(element_data)
        vk_percent = float(element_data.get('vk_percent', 2.0) or 2.0)
        vkr_percent = float(element_data.get('vkr_percent', 0.6) or 0.6)
        kv_hv = float(element_data.get('vn_hv_kv', BusbarsDictVoltage.get(bus_from_name) or 7.2) or 7.2)
        kv_lv = float(element_data.get('vn_lv_kv', BusbarsDictVoltage.get(bus_to_name) or 0.12) or 0.12)
        tap_pos = float(element_data.get('tap_pos', 0) or 0)
    except (TypeError, ValueError):
        return
    if float(BusbarsDictVoltage.get(bus_from_name) or 0) >= float(BusbarsDictVoltage.get(bus_to_name) or 0):
        hv_name, lv_name = bus_from_name, bus_to_name
    else:
        hv_name, lv_name = bus_to_name, bus_from_name
        kv_hv, kv_lv = kv_lv, kv_hv
    hv_term = _format_opendss_bus_terminal(hv_name, phase, conn)
    lv_term = _format_opendss_bus_terminal(lv_name, phase, 'wye')
    pri_conn = 'delta' if conn == 'delta' else 'wye'
    xhl = vk_percent
    rs_hv = vkr_percent / 2.0
    rs_lv = vkr_percent / 2.0
    try:
        cmd = (
            f"New Transformer.{element_name} phases=1 Windings=2 "
            f"Buses=[{hv_term} {lv_term}] Conns=[{pri_conn} wye] "
            f"kVs=[{kv_hv} {kv_lv}] kVAs=[{sn_kva} {sn_kva}] "
            f"XHL={xhl} %Rs=[{rs_hv} {rs_lv}] Taps=[{1 + tap_pos * 0.00625} 1]"
        )
        execute_dss_command(cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ['false', 'no', '0']
        if not is_in_service:
            execute_dss_command(f'Transformer.{element_name}.enabled=no')
        TransformersDict[element_name] = element_name
        TransformersDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception:
        pass


# Individual element creation functions
def _element_parallel(element_data):
    """
    How many identical circuits or units the element stands for. OpenDSS has
    no such property and it was never read: a double-circuit line went in as
    one circuit (twice the impedance, half the rating), as pandapower does not.
    """
    try:
        n = int(float(element_data.get('parallel') or 1))
    except (TypeError, ValueError):
        n = 1
    return n if n >= 1 else 1


def _scaled_per_km(value, factor):
    """A per-km line constant times factor, left as given when absent."""
    if value in (None, ''):
        return value
    return float(value) * factor


def _line_rated_ka(element_data):
    """The line's thermal rating as pandapower takes it: max_i_ka x df x parallel."""
    try:
        amps = float(element_data.get('max_i_ka'))
    except (TypeError, ValueError):
        return 0.0
    try:
        df = float(element_data.get('df') if element_data.get('df') not in (None, '') else 1.0)
    except (TypeError, ValueError):
        df = 1.0
    rated = amps * (df if df > 0 else 1.0) * _element_parallel(element_data)
    return rated if rated > 0 and not math.isinf(rated) else 0.0


def _line_rating_suffix(element_data):
    """
    The line's thermal rating for OpenDSS: max_i_ka (derated by df) as
    normamps and emergamps. Without it every line had OpenDSS's default 400 A,
    which the DG screening's thermal check measured against - a 420 A cable
    read 5 % high, a 362 A line 10 % low.
    """
    try:
        amps = float(element_data.get('max_i_ka')) * 1000.0
    except (TypeError, ValueError):
        return ''
    try:
        df = float(element_data.get('df') if element_data.get('df') not in (None, '') else 1.0)
    except (TypeError, ValueError):
        df = 1.0
    amps *= df if df > 0 else 1.0
    amps *= _element_parallel(element_data)
    if not (amps > 0) or math.isinf(amps):
        return ''
    return f' normamps={amps:g} emergamps={amps:g}'


def create_line_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command=None):
    """Create a line element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    # Get bus connections
    bus_from_ref = element_data.get('busFrom')
    bus_to_ref = element_data.get('busTo')
    
    if bus_from_ref and bus_to_ref:
        
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_from_ref_backend = bus_from_ref
        bus_to_ref_backend = bus_to_ref
        
        # Get bus names from connection mapping
        if bus_from_ref_backend in BusbarsDictConnectionToName:
            bus_from_name = BusbarsDictConnectionToName[bus_from_ref_backend]
        else:
            bus_from_name = _sanitize_opendss_name(bus_from_ref_backend)
            
        if bus_to_ref_backend in BusbarsDictConnectionToName:
            bus_to_name = BusbarsDictConnectionToName[bus_to_ref_backend]
        else:
            bus_to_name = _sanitize_opendss_name(bus_to_ref_backend)        
        
        # Extract line parameters from input data (like the previous version)
        r_ohm_per_km = element_data.get('r_ohm_per_km')
        x_ohm_per_km = element_data.get('x_ohm_per_km')
        c_nf_per_km = element_data.get('c_nf_per_km')
        length_km = element_data.get('length_km')
        r0_ohm_per_km = element_data.get('r0_ohm_per_km')
        x0_ohm_per_km = element_data.get('x0_ohm_per_km')
        c0_nf_per_km = element_data.get('c0_nf_per_km')
        
        # Validate r0_ohm_per_km, x0_ohm_per_km and c0_nf_per_km for OpenDSS - must be greater than 0
        if r0_ohm_per_km is not None:
            try:
                r0_value = float(r0_ohm_per_km)
                if r0_value <= 0:
                    raise ValueError(f"Line '{element_name}': Parameter r0_ohm_per_km must be greater than 0 (current value: {r0_value}). Please update the line parameters.")
            except (TypeError, ValueError) as e:
                if "must be greater than 0" in str(e):
                    raise
                raise ValueError(f"Line '{element_name}': Invalid value for r0_ohm_per_km: {r0_ohm_per_km}")
        
        if x0_ohm_per_km is not None:
            try:
                x0_value = float(x0_ohm_per_km)
                if x0_value <= 0:
                    raise ValueError(f"Line '{element_name}': Parameter x0_ohm_per_km must be greater than 0 (current value: {x0_value}). Please update the line parameters.")
            except (TypeError, ValueError) as e:
                if "must be greater than 0" in str(e):
                    raise
                raise ValueError(f"Line '{element_name}': Invalid value for x0_ohm_per_km: {x0_ohm_per_km}")
        
        if c0_nf_per_km is not None:
            try:
                c0_value = float(c0_nf_per_km)
                if c0_value <= 0:
                    raise ValueError(f"Line '{element_name}': Parameter c0_nf_per_km must be greater than 0 (current value: {c0_value}). Please update the line parameters.")
            except (TypeError, ValueError) as e:
                if "must be greater than 0" in str(e):
                    raise
                raise ValueError(f"Line '{element_name}': Invalid value for c0_nf_per_km: {c0_nf_per_km}")
        
        # n identical circuits in parallel: series impedances / n, shunt
        # capacitances x n (the rating x n is in _line_rating_suffix).
        n_par = _element_parallel(element_data)
        if n_par > 1:
            r_ohm_per_km = _scaled_per_km(r_ohm_per_km, 1.0 / n_par)
            x_ohm_per_km = _scaled_per_km(x_ohm_per_km, 1.0 / n_par)
            r0_ohm_per_km = _scaled_per_km(r0_ohm_per_km, 1.0 / n_par)
            x0_ohm_per_km = _scaled_per_km(x0_ohm_per_km, 1.0 / n_par)
            c_nf_per_km = _scaled_per_km(c_nf_per_km, n_par)
            c0_nf_per_km = _scaled_per_km(c0_nf_per_km, n_par)

        try:
            # Create line using OpenDSS command with parameters from frontend
            line_cmd = f'New Line.{element_name} phases=3 Bus1={bus_from_name} Bus2={bus_to_name} R1={r_ohm_per_km} X1={x_ohm_per_km} Length={length_km} units=km'
            
            # Add optional parameters only if they exist
            if r0_ohm_per_km is not None:
                line_cmd += f' R0={r0_ohm_per_km}'
            if x0_ohm_per_km is not None:
                line_cmd += f' X0={x0_ohm_per_km}'
            if c_nf_per_km is not None:
                line_cmd += f' C1={c_nf_per_km}'
            if c0_nf_per_km is not None:
                line_cmd += f' C0={c0_nf_per_km}'
            line_cmd += _line_rating_suffix(element_data)
                
            execute_dss_command(line_cmd)
            
            # Handle in_service status AFTER creating the element
            # This prevents topology issues during network creation
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                # Disable the line after it's been created
                cmd = f'Line.{element_name}.enabled=no'
                print(f"[OpenDSS] {cmd}")
                dss.Text.Command(cmd)
            
            # print(f"Command: {line_cmd}")  # Reduced logging
            
            actual_name = dss.Lines.Name()
            LinesDict[element_name] = actual_name
            LinesDictId[element_name] = element_id
            created_elements.add(element_name)
            
        except Exception as e:
            pass
    else:
        pass


def create_impedance_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LinesDict, LinesDictId, created_elements, execute_dss_command=None):
    """Create an impedance element in OpenDSS (modeled as Line with R1, X1, Length=1)"""
    if element_name in created_elements:
        return
    bus_from_ref = element_data.get('busFrom')
    bus_to_ref = element_data.get('busTo')
    if not bus_from_ref or not bus_to_ref:
        return
    bus_from_name = BusbarsDictConnectionToName.get(bus_from_ref) or _sanitize_opendss_name(bus_from_ref)
    bus_to_name = BusbarsDictConnectionToName.get(bus_to_ref) or _sanitize_opendss_name(bus_to_ref)
    r_ohm = float(element_data.get('r_ohm', 0) or 0)
    x_ohm = float(element_data.get('x_ohm', 0) or 0)
    # Avoid R1=0 X1=0 (short circuit) - OpenDSS can hang or fail to converge
    MIN_IMPEDANCE_OHM = 0.001
    if r_ohm <= 0 and x_ohm <= 0:
        r_ohm = MIN_IMPEDANCE_OHM
        x_ohm = MIN_IMPEDANCE_OHM
    elif r_ohm <= 0:
        r_ohm = MIN_IMPEDANCE_OHM
    elif x_ohm <= 0:
        x_ohm = MIN_IMPEDANCE_OHM
    try:
        line_cmd = f'New Line.{element_name} phases=3 Bus1={bus_from_name} Bus2={bus_to_name} R1={r_ohm} X1={x_ohm} Length=1 units=km'
        if execute_dss_command:
            execute_dss_command(line_cmd)
        else:
            dss.Text.Command(line_cmd)
        in_service = element_data.get('in_service', True)
        is_in_service = True
        if isinstance(in_service, bool):
            is_in_service = in_service
        elif isinstance(in_service, str):
            is_in_service = in_service.lower() not in ['false', 'no', '0']
        elif in_service in [0, None]:
            is_in_service = False
        if not is_in_service:
            cmd = f'Line.{element_name}.enabled=no'
            if execute_dss_command:
                execute_dss_command(cmd)
            else:
                dss.Text.Command(cmd)
        LinesDict[element_name] = element_name
        LinesDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception as e:
        pass


def _resolve_in_dict(key, d):
    """Resolve element key in dict, trying key and #/_ variants."""
    if not key:
        return None
    k = _sanitize_opendss_name(key)
    if k in d:
        return d[k]
    k_alt = k.replace('_', '#') if '_' in k else k.replace('#', '_')
    if k_alt in d:
        return d[k_alt]
    for dict_key in d:
        if (dict_key or '').replace('#', '_') == (k or '').replace('#', '_'):
            return d[dict_key]
    return None


def create_switch_element(dss, element_data, LinesDict, TransformersDict, BusbarsDictConnectionToName, execute_dss_command=None,
                          Transformers3WDict=None):
    """
    A switch in OpenDSS. An open one at a line or a three-winding transformer
    opens the terminal it sits on (the bus keeps its name, and the line's
    charging stays on at the other end); at a two-winding transformer it takes
    the transformer out, as pandapower does; between buses it is a reactor
    (0.001 ohm closed, 1e8 ohm open). A closed one leaves its element as it is:
    another switch may hold it open, or it may be out of service. What could
    not be done is said in the warnings.
    """
    run = execute_dss_command or dss.Text.Command
    label = element_data.get('userFriendlyName') or element_data.get('name') or 'Switch'
    closed = element_data.get('closed', True)
    if isinstance(closed, str):
        closed = closed.strip().lower() not in ('false', 'no', '0', 'open')
    et = str(element_data.get('et') or 'l').strip().lower()

    def bus_name(ref):
        ref = str(ref or '')
        for key in (ref, ref.replace('#', '_'), ref.replace('_', '#')):
            if BusbarsDictConnectionToName.get(key):
                return BusbarsDictConnectionToName[key]
        return _sanitize_opendss_name(ref)

    def open_terminal(element, name):
        """Open the terminal at the switch's bus, or the last one where it is at none of them."""
        dss.Circuit.SetActiveElement(f'{element}.{name}')
        if dss.CktElement.Name().lower() != f'{element}.{name}'.lower():
            raise RuntimeError(f'{element} {name} is not in the circuit')
        buses = [str(b).split('.')[0].lower() for b in dss.CktElement.BusNames()]
        at = bus_name(element_data.get('bus')).lower()
        if at not in buses:
            _opendss_warn(f"Switch '{label}' is at neither end of the element it opens: its second end is opened.")
        run(f'Open {element}.{name} {buses.index(at) + 1 if at in buses else 2}')

    try:
        if et == 'b':
            if element_data.get('bus') and element_data.get('element'):
                run(f"New Reactor.{_sanitize_opendss_name(element_data.get('name', 'Switch'))} phases=3 "
                    f"Bus1={bus_name(element_data['bus'])} Bus2={bus_name(element_data['element'])} "
                    f"R={0.001 if closed else 1e8} X=0")
            return
        if closed:
            return
        if et in ('l', 'line'):
            kind, known = 'Line', LinesDict
        elif et in ('t', 'trafo', 'transformer'):
            kind, known = 'Transformer', TransformersDict
        elif et in ('t3', 'trafo3w', 'trafo3winding'):
            kind, known = 'Transformer', Transformers3WDict or {}
        else:
            raise RuntimeError(f'its kind of element, {et}, is not known')
        name = _resolve_in_dict(element_data.get('element', ''), known)
        if name is None:
            raise RuntimeError('the element it opens is not in the OpenDSS circuit')
        if kind == 'Transformer' and known is TransformersDict:
            run(f'Transformer.{name}.enabled=no')
        else:
            open_terminal(kind, name)
    except Exception as e:
        _opendss_warn(f"{'Closed' if closed else 'Open'} switch '{label}' could not be set in OpenDSS, "
                      f"so this result is without it: {e}")


# Built-in harmonic spectra (IEEE benchmark, harmonicscelsorocha)
SPECTRUM_TCR_PU_CSV = """1,100.000000000000000,46.916,
5,7.015117401093600,-124.4,
7,2.504872003481350,-29.867,
11,1.358541615423910,-23.745,
13,0.750004730100467,71.502,
17,0.615726638033792,77.119,
19,0.317862751404840,173.43,
23,0.431460844228331,178.02,
25,0.128550886420828,-83.446,
29,0.399901613910279,-80.445,
"""
SPECTRUM_HVDC_PU_CSV = """1,100.00000000000000,-49.555
5,19.40778541333880,-67.771
7,13.08897155783310,11.903
11,7.57732345594305,-7.1346
13,5.85910781864768,68.571
17,3.79203876625535,46.526
19,3.29191547755610,116.46
23,2.26336610311224,87.465
25,2.41141974977754,159.32
29,1.92737759576316,126.79
"""

# Electrisim UI "Linear" harmonic mode: magnitude ~ 100/h (% of fundamental), angle 0.
# OpenDSS does not provide a built-in Spectrum named "Linear"; passing spectrum=Linear yields
# no harmonic injection and zero harmonic voltages/currents after mode=harmonics.
SPECTRUM_LINEAR_UI_CSV = """3,33.333333,0
5,20.0,0
7,14.285714,0
11,9.090909,0
13,7.692308,0
"""


def _spectrum_dss_from_csv(spectrum_name, csv_text):
    """Parse CSV (harmonic,magnitude,angle per line) and return OpenDSS New Spectrum command string.
    Used for injecting TCR_PU/HVDC_PU into imported DSS files."""
    harmonics, mags, angles = [], [], []
    for line in csv_text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(',') if p.strip()]
        if len(parts) >= 3:
            try:
                h = int(float(parts[0]))
                m = float(parts[1])
                a = float(parts[2])
                harmonics.append(h)
                mags.append(m)
                angles.append(a)
            except (ValueError, IndexError):
                continue
    if not harmonics:
        return None
    harm_str = ' '.join(str(h) for h in harmonics)
    mag_str = ' '.join(f'{m:.6g}' for m in mags)
    ang_str = ' '.join(f'{a:.6g}' for a in angles)
    return f'New Spectrum.{spectrum_name} NumHarm={len(harmonics)} harmonic=({harm_str}) %mag=({mag_str}) angle=({ang_str})'


def _create_spectrum_from_csv(dss, spectrum_name, csv_text, execute_dss_command):
    """Parse CSV (harmonic,magnitude,angle per line) and create OpenDSS Spectrum object."""
    harmonics, mags, angles = [], [], []
    for line in csv_text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(',') if p.strip()]
        if len(parts) >= 3:
            try:
                h = int(float(parts[0]))
                m = float(parts[1])
                a = float(parts[2])
                harmonics.append(h)
                mags.append(m)
                angles.append(a)
            except (ValueError, IndexError):
                continue
    if not harmonics:
        return False
    harm_str = ' '.join(str(h) for h in harmonics)
    mag_str = ' '.join(f'{m:.6g}' for m in mags)
    ang_str = ' '.join(f'{a:.6g}' for a in angles)
    cmd = f'New Spectrum.{spectrum_name} NumHarm={len(harmonics)} harmonic=({harm_str}) %mag=({mag_str}) angle=({ang_str})'
    execute_dss_command(cmd)
    return True


NO_HARMONICS_SPECTRUM = 'electrisim_no_harmonics'


def _no_harmonics_spectrum(dss, execute_dss_command):
    """
    A spectrum of the fundamental alone, for elements set to "None".

    OpenDSS gives an element without spectrum= its class default - a load
    defaultload, a generator defaultgen - so leaving it out, as "None" did,
    left every element injecting harmonics.
    """
    try:
        dss.Circuit.SetActiveClass('Spectrum')
        if NO_HARMONICS_SPECTRUM in [str(n).lower() for n in dss.ActiveClass.AllNames()]:
            return NO_HARMONICS_SPECTRUM
    except Exception:
        pass
    run = execute_dss_command or dss.Text.Command
    run(f'New Spectrum.{NO_HARMONICS_SPECTRUM} NumHarm=1 harmonic=(1) %mag=(100) angle=(0)')
    return NO_HARMONICS_SPECTRUM


def _resolve_named_spectrum_for_element(dss, element_data, default_spectrum, spectrum_object_name, execute_dss_command):
    """
    Resolve spectrum= for Generator, static Generator, PVSystem, Vsource: named spectrum or
    custom CSV (creates New Spectrum.<spectrum_object_name> and references it).
    """
    spectrum = element_data.get('spectrum', default_spectrum)
    if spectrum is None:
        return None
    if str(spectrum).strip().lower() == 'none':
        return _no_harmonics_spectrum(dss, execute_dss_command)
    spectrum = str(spectrum).strip()
    sl = spectrum.lower()
    if sl == 'custom':
        csv_text = element_data.get('spectrum_csv', '') or ''
        if csv_text.strip():
            safe_name = _sanitize_opendss_name(spectrum_object_name)
            if _create_spectrum_from_csv(dss, safe_name, csv_text, execute_dss_command):
                return safe_name
        return default_spectrum
    if sl == 'linear':
        lin_name = _sanitize_opendss_name(f"{spectrum_object_name}_linear")
        if _create_spectrum_from_csv(dss, lin_name, SPECTRUM_LINEAR_UI_CSV, execute_dss_command):
            return lin_name
        return default_spectrum
    return spectrum


def create_load_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, LoadsDict, LoadsDictId, created_elements, execute_dss_command=None):
    """Create a load element in OpenDSS (handles both Load and Motor types)"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        # Get voltage from the bus data
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        if bus_voltage is None:
            return                 
        
        # Detect if this is a Motor or regular Load
        element_type = element_data.get('typ', '')
        is_motor = element_type.startswith('Motor')
        
        if is_motor:
            import math
            # Motor: calculate P and Q to match pandapower's motor model
            # P_electric = pn_mech_mw * loading_percent / efficiency_percent * scaling
            pn_mw = float(element_data.get('pn_mech_mw', 0) or element_data.get('pn_mw', 0))
            efficiency_raw = float(element_data.get('efficiency_percent', 0.9))
            loading_raw = float(element_data.get('loading_percent', efficiency_raw))
            scaling = float(element_data.get('scaling', 1.0))
            
            # Detect if values are fractions (<=1) or actual percentages (>1)
            efficiency = efficiency_raw if efficiency_raw > 1 else efficiency_raw * 100
            loading = loading_raw if loading_raw > 1 else loading_raw * 100
            
            # P_elec = P_mech * (loading% / 100) / (efficiency% / 100) * scaling
            if efficiency > 0:
                p_mw = pn_mw * (loading / 100.0) / (efficiency / 100.0) * scaling
            else:
                p_mw = pn_mw * scaling
            
            # Use cos_phi (same as pandapower), fall back to cos_phi_n
            cos_phi = float(element_data.get('cos_phi', 0) or element_data.get('cos_phi_n', 0.85))
            
            # Q = P * tan(acos(cos_phi))
            if cos_phi > 0 and cos_phi < 1.0:
                q_mvar = p_mw * math.tan(math.acos(cos_phi))
            else:
                q_mvar = 0
        else:
            # Regular Load: get P and Q directly
            p_mw_raw = element_data.get('p_mw')
            q_mvar_raw = element_data.get('q_mvar')
            
            # Convert to float
            scaling = _element_scaling(element_data)
            p_mw = float(p_mw_raw) * scaling
            q_mvar = float(q_mvar_raw) * scaling
        
        # Convert to kW and kVar
        p_kw = p_mw * 1000
        q_kvar = q_mvar * 1000             
        
        load_name = element_name.replace(' ', '_')
        
        try:
            # Create load command string
            # Signed: a load can supply reactive power (q_mvar < 0, IEEE 39-bus bus 12 and 20,
            # GB reduced); abs() made it draw it and OpenDSS's load flow found no solution.
            load_cmd = f"New Load.{load_name} Bus1={bus_name} kV={bus_voltage} kW={p_kw} kvar={q_kvar}"
            
            # For motors, add model parameter
            if is_motor:
                load_cmd += " model=1"  # Constant P+jQ model for motors
            
            # Append harmonic analysis properties if provided
            # A motor (no spectrum of its own) took defaultload, a 6-pulse
            # rectifier; a directly fed induction motor injects no harmonics.
            spectrum = element_data.get('spectrum') or ('none' if is_motor else 'defaultload')
            if spectrum and spectrum.lower() != 'none':
                spectrum_to_use = spectrum
                # For TCR_PU / HVDC_PU: use built-in IEEE benchmark spectra
                if spectrum.upper() == 'TCR_PU':
                    if _create_spectrum_from_csv(dss, 'TCR_PU', SPECTRUM_TCR_PU_CSV, execute_dss_command):
                        spectrum_to_use = 'TCR_PU'
                    else:
                        spectrum_to_use = 'defaultload'
                elif spectrum.upper() == 'HVDC_PU':
                    if _create_spectrum_from_csv(dss, 'HVDC_PU', SPECTRUM_HVDC_PU_CSV, execute_dss_command):
                        spectrum_to_use = 'HVDC_PU'
                    else:
                        spectrum_to_use = 'defaultload'
                # For custom: create Spectrum object before Load
                elif spectrum.lower() == 'custom':
                    csv_text = element_data.get('spectrum_csv', '') or ''
                    if csv_text.strip():
                        spec_name = f"load_{load_name}"
                        if _create_spectrum_from_csv(dss, spec_name, csv_text, execute_dss_command):
                            spectrum_to_use = spec_name
                        # else: keep spectrum_to_use='custom' which may fail; fallback to defaultload
                    else:
                        spectrum_to_use = 'defaultload'  # no CSV provided
                elif spectrum.lower() == 'linear':
                    spec_name = _sanitize_opendss_name(f"load_linear_{load_name}")
                    if _create_spectrum_from_csv(dss, spec_name, SPECTRUM_LINEAR_UI_CSV, execute_dss_command):
                        spectrum_to_use = spec_name
                    else:
                        spectrum_to_use = 'defaultload'
                load_cmd += f" spectrum={spectrum_to_use}"
            elif spectrum:
                load_cmd += f" spectrum={_no_harmonics_spectrum(dss, execute_dss_command)}"
            # %SeriesRL: IEEE benchmark uses 100% for harmonic loads (TCR_PU, HVDC_PU)
            spectrum_upper = (spectrum or '').upper()
            if spectrum_upper in ('TCR_PU', 'HVDC_PU'):
                load_cmd += " %SeriesRL=100"  # Force 100% for benchmark alignment
            else:
                pct_series_rl = element_data.get('pctSeriesRL', '')
                if pct_series_rl not in ('', None):
                    try:
                        load_cmd += f" %SeriesRL={float(pct_series_rl)}"
                    except (ValueError, TypeError):
                        load_cmd += " %SeriesRL=100"
                else:
                    load_cmd += " %SeriesRL=100"
            # conn: TCR_PU -> delta, HVDC_PU -> wye (IEEE benchmark harmonics cancelling)
            if spectrum_upper == 'TCR_PU':
                conn_val = 'delta'
            elif spectrum_upper == 'HVDC_PU':
                conn_val = 'wye'
            else:
                conn_val = (element_data.get('conn') or element_data.get('type') or 'wye').strip().lower()
                conn_val = conn_val if conn_val in ('wye', 'delta') else 'wye'
            load_cmd += f" conn={conn_val}"
            # puXharm: Special reactance for harmonics (default 0.0 means use %SeriesRL calculation)
            pu_xharm = element_data.get('puXharm', '')
            if pu_xharm not in ('', None, '0', '0.0'):
                try:
                    load_cmd += f" puXharm={float(pu_xharm)}"
                except (ValueError, TypeError):
                    pass
            # XRharm: X/R ratio for harmonics (default 6.0, used when puXharm > 0)
            xr_harm = element_data.get('XRharm', '')
            if xr_harm not in ('', None):
                try:
                    load_cmd += f" XRharm={float(xr_harm)}"
                except (ValueError, TypeError):
                    pass
            
            # Create load using OpenDSS command
            execute_dss_command(load_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                cmd = f'Load.{load_name}.enabled=no'
                print(f"[OpenDSS] {cmd}")
                dss.Text.Command(cmd)
            # print(f"Command: {load_cmd}")  # Reduced logging
            
            LoadsDict[element_name] = load_name
            LoadsDictId[element_name] = element_id
            created_elements.add(element_name)
            
        except Exception as e:
            pass
    else:
        pass
def create_static_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command=None):
    """Create a static generator element in OpenDSS"""

    # Wind Turbine: derive p_mw from wind speed + power curve when present
    typ = str(element_data.get('typ') or '')
    if typ.startswith('Wind Turbine'):
        raw = element_data.get('wind_power_curve_json')
        if raw is not None and (not isinstance(raw, str) or str(raw).strip()):
            try:
                points = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(points, list) and len(points) >= 2:
                    v = float(element_data.get('wind_speed_ms'))
                    approx = str(element_data.get('wind_curve_approx') or 'linear').strip().lower()
                    knots = sorted(
                        ((float(pt['v_ms']), float(pt['p_mw'])) for pt in points if isinstance(pt, dict)),
                        key=lambda x: x[0]
                    )
                    if len(knots) >= 2:
                        if v <= knots[0][0]:
                            element_data['p_mw'] = knots[0][1]
                        elif v >= knots[-1][0]:
                            element_data['p_mw'] = knots[-1][1]
                        elif approx == 'constant':
                            for i in range(len(knots) - 1):
                                v0, p0 = knots[i]
                                v1, _p1 = knots[i + 1]
                                if v0 <= v < v1:
                                    element_data['p_mw'] = p0
                                    break
                        else:
                            for i in range(len(knots) - 1):
                                v0, p0 = knots[i]
                                v1, p1 = knots[i + 1]
                                if v0 <= v <= v1:
                                    span = v1 - v0
                                    element_data['p_mw'] = p0 if abs(span) < 1e-12 else p0 + (v - v0) / span * (p1 - p0)
                                    break
            except (json.JSONDecodeError, TypeError, ValueError, KeyError):
                pass
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to static generator '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        if bus_voltage is not None:
            p_mw_raw = element_data.get('p_mw')
            q_mvar_raw = element_data.get('q_mvar')

            # Convert to float
            scaling = _element_scaling(element_data)
            p_mw = float(p_mw_raw) * scaling
            q_mvar = float(q_mvar_raw) * scaling
            
            # Convert to kW and kVar
            p_kw = p_mw * 1000
            q_kvar = q_mvar * 1000        
            
            gen_name = element_name.replace(' ', '_')
            
            try:
                # Model=1 = constant kW and kvar, the PQ injection a pandapower sgen represents.
                # Model=3 is constant kW / constant kV, which pins the terminal at 1.0 pu and lets
                # Q float, so it must not be used here. Maxkvar/Minkvar only apply to Model=3.
                # Vminpu default 0.90 converts the generator to constant-Z when collector
                # voltage is low, so P collapses (e.g. 15 MW → ~8 MW). Keep PQ over a wide band.
                gen_cmd = (
                    f"New Generator.{gen_name} Bus1={bus_name} Phases=3 kV={bus_voltage} "
                    f"kW={p_kw:.3f} kvar={q_kvar:.3f} Model=1 "
                    f"Vminpu=0.5 Vmaxpu=2.0"
                )
                
                # Append harmonic analysis properties if provided
                spec_name = _sanitize_opendss_name(f"harm_sgen_{gen_name}")
                spectrum_resolved = _resolve_named_spectrum_for_element(
                    dss, element_data, 'defaultgen', spec_name, execute_dss_command)
                if spectrum_resolved:
                    gen_cmd += f" spectrum={spectrum_resolved}"
                xdpp = element_data.get('Xdpp', '')
                if xdpp not in ('', None):
                    try:
                        gen_cmd += f" Xdpp={float(xdpp)}"
                    except (ValueError, TypeError):
                        pass
                xrdp = element_data.get('XRdp', '')
                if xrdp not in ('', None):
                    try:
                        gen_cmd += f" XRdp={float(xrdp)}"
                    except (ValueError, TypeError):
                        pass
                
                execute_dss_command(gen_cmd)
                
                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'Generator.{gen_name}.enabled=no'
                    print(f"[OpenDSS] {cmd}")
                    dss.Text.Command(cmd)
                # print(f"? Command: {gen_cmd}")  # Reduced logging
                
                # Store in GeneratorsDict
                GeneratorsDict[element_name] = gen_name
                GeneratorsDictId[element_name] = element_id
                created_elements.add(element_name)
                
            except Exception as e:
                pass
        else:
            pass
    else:
        pass
GENERATOR_NO_Q_LIMIT_KVAR = 1e8


def create_generator_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, GeneratorsDict, GeneratorsDictId, created_elements, execute_dss_command=None,
                             conn='delta'):
    """Create a generator element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        # Get voltage from the bus data
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        if bus_voltage is None:
             #  ? Generator {element_name} cannot be created - no voltage information for bus {bus_name})
            return         
        # Get generator parameters with proper null handling
        p_mw_raw = element_data.get('p_mw')
        q_mvar_raw = element_data.get('q_mvar', 0)
        vm_pu_raw = element_data.get('vm_pu', 1.0)
        cos_phi_raw = element_data.get('cos_phi', 0.85)

        # Convert to float
        scaling = _element_scaling(element_data)
        p_mw = float(p_mw_raw) * scaling
        q_mvar = float(q_mvar_raw) * scaling
        vm_pu = float(vm_pu_raw)
        cos_phi = float(cos_phi_raw)
        
        # Convert to kW and kVar
        p_kw = p_mw * 1000
        
        # If q_mvar is 0, calculate from cos_phi (matching pandapower generator behavior)
        if q_mvar == 0 and p_mw > 0 and cos_phi > 0 and cos_phi < 1.0:
            import math
            q_kvar = p_kw * math.tan(math.acos(cos_phi))
        else:
            q_kvar = q_mvar * 1000

        try:
            # Model=3 = constant kW / constant kV, matching pandapower gen (a PV bus).
            # Connected delta it regulates the mean line-to-line voltage, the
            # positive sequence pandapower holds. Wye (OpenDSS's default) it
            # regulates phase-to-ground, and on a bus with no other ground - the
            # delta side of a gas turbine's YNd step-up - its correction went
            # into the zero sequence: 52 pu V0, V1 unmoved, no convergence.
            # Maxkvar/Minkvar out of reach: the load flow puts no Q limit on a
            # generator, and OpenDSS's own default (2 x kvar) let CIGRE HV's
            # bus 11 sag to 0.987 pu at a 1.03 pu set-point without a word.
            # Vpu is Model 3's voltage setpoint. Without it every generator held
            # its bus at 1.0 pu whatever vm_pu the diagram gave.
            gen_cmd = (
                f"New Generator.{element_name} Bus1={bus_name} kV={bus_voltage} "
                f"kW={p_kw} kvar={q_kvar} Model=3 Vpu={vm_pu} PF={cos_phi} conn={conn} "
                f"Vminpu=0.5 Vmaxpu=2.0 Maxkvar={GENERATOR_NO_Q_LIMIT_KVAR:.0f} Minkvar={-GENERATOR_NO_Q_LIMIT_KVAR:.0f}"
            )
            
            # Add fault study parameters if provided (sub-transient reactance/resistance)
            xdss_pu_raw = element_data.get('xdss_pu')
            rdss_ohm_raw = element_data.get('rdss_ohm')
            sn_mva_raw = element_data.get('sn_mva')
            
            # Convert to float safely
            xdss_pu = float(xdss_pu_raw) if xdss_pu_raw is not None else 0.0
            rdss_ohm = float(rdss_ohm_raw) if rdss_ohm_raw is not None else 0.0
            sn_mva = float(sn_mva_raw) if sn_mva_raw is not None else 0.0
            
            # kVA rating - only add if meaningful (non-zero)
            if sn_mva > 0:
                gen_cmd += f" kva={sn_mva * 1000}"
            
            # Xdp/Xdpp - only add if meaningful (non-zero)
            if xdss_pu > 0:
                gen_cmd += f" Xdp={xdss_pu}"
                gen_cmd += f" Xdpp={xdss_pu}"
            
            # XRdp: X/R ratio for fault studies
            if xdss_pu > 0 and rdss_ohm > 0 and sn_mva > 0:
                bus_kv = float(BusbarsDictVoltage.get(bus_name, 1.0))
                x_ohm = xdss_pu * (bus_kv ** 2) / sn_mva
                xr_ratio = x_ohm / rdss_ohm
                gen_cmd += f" XRdp={xr_ratio}"
            
            # Harmonic analysis properties
            spec_name = _sanitize_opendss_name(f"harm_gen_{element_name}")
            spectrum_resolved = _resolve_named_spectrum_for_element(
                dss, element_data, 'defaultgen', spec_name, execute_dss_command)
            if spectrum_resolved:
                gen_cmd += f" spectrum={spectrum_resolved}"
            # Override Xdpp from harmonic tab if provided (may differ from short-circuit Xdpp)
            harm_xdpp = element_data.get('Xdpp')
            if harm_xdpp not in ('', None) and xdss_pu == 0:
                try:
                    xdpp_val = float(harm_xdpp)
                    if xdpp_val > 0:
                        gen_cmd += f" Xdpp={xdpp_val}"
                except (ValueError, TypeError):
                    pass
            harm_xrdp = element_data.get('XRdp')
            if harm_xrdp not in ('', None) and not (xdss_pu > 0 and rdss_ohm > 0 and sn_mva > 0):
                try:
                    gen_cmd += f" XRdp={float(harm_xrdp)}"
                except (ValueError, TypeError):
                    pass

            # Create generator using OpenDSS command
            execute_dss_command(gen_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                cmd = f'Generator.{element_name}.enabled=no'
                print(f"[OpenDSS] {cmd}")
                dss.Text.Command(cmd)

            GeneratorsDict[element_name] = element_name
            GeneratorsDictId[element_name] = element_id
            created_elements.add(element_name)
            
        except Exception as e:
            pass
    else:
        pass


def _opendss_n_per_terminal(n_conductors, n_phases):
    """P/Q pairs per terminal in CktElement.Powers() / Currents()."""
    if n_conductors:
        return int(n_conductors) * 2
    return int(n_phases or 3) * 2


def _opendss_terminal_pq_kw(powers, terminal_index, n_conductors=0, n_phases=3):
    """Sum active (kW) and reactive (kvar) power for one OpenDSS terminal."""
    n_per_terminal = _opendss_n_per_terminal(n_conductors, n_phases)
    start = terminal_index * n_per_terminal
    p_kw = 0.0
    q_kvar = 0.0
    for i in range(0, min(n_per_terminal, max(0, len(powers) - start)), 2):
        p_kw += float(powers[start + i])
        if start + i + 1 < len(powers):
            q_kvar += float(powers[start + i + 1])
    return p_kw, q_kvar


def _opendss_terminal_i_ka(currents, terminal_index, n_conductors=0, n_phases=3):
    """
    Average phase/conductor current magnitude (kA) for one OpenDSS terminal,
    from CktElement.Currents() - rectangular (re, im) pairs. Lines passed
    CurrentsMagAng() (magnitude, angle in degrees) and got sqrt(mag^2 +
    angle^2): 98 A for the 8 A on the transmission reference grid's 110 kV
    line, and loadings to match.
    """
    n_per_terminal = _opendss_n_per_terminal(n_conductors, n_phases)
    start = terminal_index * n_per_terminal
    n_cond = int(n_conductors) if n_conductors else int(n_phases or 3)
    i_sum = 0.0
    count = 0
    for c in range(n_cond):
        idx = start + c * 2
        if idx + 1 < len(currents):
            i_sum += math.sqrt(float(currents[idx]) ** 2 + float(currents[idx + 1]) ** 2)
            count += 1
    return (i_sum / count / 1000.0) if count else 0.0


def vector_group_to_opendss_conns(vector_group):
    """Convert vector group notation to OpenDSS connection format
    
    Vector group examples:
    - Dyn: Delta (HV) - Wye with neutral (LV)
    - Yy: Wye (HV) - Wye (LV)
    - Yd: Wye (HV) - Delta (LV)
    - Dd: Delta (HV) - Delta (LV)
    - YNd: Wye with neutral (HV) - Delta (LV)
    
    OpenDSS format: (hv_conn lv_conn)
    Connections: wye, delta, zigzag
    """
    if not vector_group:
        return "wye wye"  # Default
    
    # Convert to uppercase for easier parsing
    vg = vector_group.upper()
    
    # Mapping for connection types
    conn_map = {
        'Y': 'wye',
        'D': 'delta',
        'Z': 'zigzag'
    }
    
    # Parse HV connection (first character)
    hv_conn = conn_map.get(vg[0], 'wye')
    
    # Parse LV connection (after 'N' if present, or second character)
    if len(vg) >= 2:
        # Skip 'N' if present (indicates neutral/grounded)
        lv_start = 2 if len(vg) > 2 and vg[1] == 'N' else 1
        if lv_start < len(vg):
            lv_conn = conn_map.get(vg[lv_start], 'wye')
        else:
            lv_conn = 'wye'
    else:
        lv_conn = 'wye'
    
    return f"{hv_conn} {lv_conn}"


def vector_group_to_opendss_conns_3w(vector_group):
    """Convert 3-winding vector group (e.g. YNdd) to OpenDSS conns format: 'wye delta delta'
    Vector group: first char=HV, then MV, then LV. N indicates neutral/grounded (ignored for conn type).
    """
    if not vector_group or not isinstance(vector_group, str):
        return "wye wye wye"
    vg = vector_group.upper().replace(' ', '')
    conn_map = {'Y': 'wye', 'D': 'delta', 'Z': 'zigzag'}
    result = []
    i = 0
    for _ in range(3):
        while i < len(vg) and vg[i] == 'N':
            i += 1
        if i < len(vg):
            result.append(conn_map.get(vg[i], 'wye'))
            i += 1
        else:
            result.append('wye')
    return ' '.join(result[:3])


def create_transformer3w_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, Transformers3WDict, Transformers3WDictId, created_elements, execute_dss_command=None):
    """Create a 3-winding transformer element in OpenDSS.
    OpenDSS syntax: New Transformer.Name Phases=3 Windings=3 XHL=... XHT=... XLT=...
    Buses=(bus1 bus2 bus3) kVs=(kv1 kv2 kv3) kVAs=(kva1 kva2 kva3) conns=(wye delta delta) %Rs=[r1 r2 r3]
    Pandapower mapping: vk_hv_percent (HV-MV) -> XHL; vk_lv_percent (HV-LV) -> XHT; vk_mv_percent (MV-LV) -> XLT
    """
    if element_name in created_elements:
        return

    hv_bus_ref = element_data.get('hv_bus')
    mv_bus_ref = element_data.get('mv_bus')
    lv_bus_ref = element_data.get('lv_bus')

    if not (hv_bus_ref and mv_bus_ref and lv_bus_ref):
        return

    hv_bus_name = BusbarsDictConnectionToName.get(hv_bus_ref) or _sanitize_opendss_name(hv_bus_ref)
    mv_bus_name = BusbarsDictConnectionToName.get(mv_bus_ref) or _sanitize_opendss_name(mv_bus_ref)
    lv_bus_name = BusbarsDictConnectionToName.get(lv_bus_ref) or _sanitize_opendss_name(lv_bus_ref)

    try:
        vn_hv = float(element_data.get('vn_hv_kv', 400))
        vn_mv = float(element_data.get('vn_mv_kv', 33))
        vn_lv = float(element_data.get('vn_lv_kv', 33))
        sn_hv = float(element_data.get('sn_hv_mva', 100)) * 1000  # kVA
        sn_mv = float(element_data.get('sn_mv_mva', 50)) * 1000
        sn_lv = float(element_data.get('sn_lv_mva', 50)) * 1000
        vk_hv = float(element_data.get('vk_hv_percent', 15))
        vk_mv = float(element_data.get('vk_mv_percent', 15))
        vk_lv = float(element_data.get('vk_lv_percent', 15))
        vkr_hv = float(element_data.get('vkr_hv_percent', 1))
        vkr_mv = float(element_data.get('vkr_mv_percent', 1))
        vkr_lv = float(element_data.get('vkr_lv_percent', 1))
        pfe_kw = float(element_data.get('pfe_kw', 0))
        i0_percent = float(element_data.get('i0_percent', 0))
        vector_group = element_data.get('vector_group', 'YNdd')

        # Base conversion - this is the subtle one.
        #
        # Pandapower trafo3w (https://pandapower.readthedocs.io/en/latest/elements/trafo3w.html)
        # defines each per-pair short-circuit voltage on the MIN apparent power of the pair:
        #   vk_hv_percent on min(sn_hv, sn_mv)   (HV-MV pair)
        #   vk_mv_percent on min(sn_mv, sn_lv)   (MV-LV pair)
        #   vk_lv_percent on min(sn_hv, sn_lv)   (HV-LV pair)
        #
        # OpenDSS Transformer with Windings=3 expects XHL/XHT/XLT on the WINDING-1 kVA base
        # (https://opendss.epri.com/Three-WindingTransformers.html and OpenDSS primer). With
        # winding 1 = HV, winding 2 = MV, winding 3 = LV we have XHL = 1-2 (HV-MV),
        # XHT = 1-3 (HV-LV), XLT = 2-3 (MV-LV), all referenced to sn_hv.
        #
        # The conversion factor for each pair is sn_hv / min(sn_x, sn_y). Without it the
        # 500/250/250 and 500/500/15 style transformers get impedances that are off by a
        # factor of 2 to ~33, which drives large voltage and reactive-power differences
        # versus pandapower.
        sn_hv_mva_val = sn_hv / 1000.0  # sn_hv above is already converted to kVA
        sn_mv_mva_val = sn_mv / 1000.0
        sn_lv_mva_val = sn_lv / 1000.0
        base_hm = min(sn_hv_mva_val, sn_mv_mva_val) if min(sn_hv_mva_val, sn_mv_mva_val) > 0 else sn_hv_mva_val
        base_ml = min(sn_mv_mva_val, sn_lv_mva_val) if min(sn_mv_mva_val, sn_lv_mva_val) > 0 else sn_hv_mva_val
        base_lh = min(sn_hv_mva_val, sn_lv_mva_val) if min(sn_hv_mva_val, sn_lv_mva_val) > 0 else sn_hv_mva_val

        vk_hm_snhv = vk_hv * sn_hv_mva_val / base_hm
        vk_ml_snhv = vk_mv * sn_hv_mva_val / base_ml
        vk_lh_snhv = vk_lv * sn_hv_mva_val / base_lh
        vkr_hm_snhv = vkr_hv * sn_hv_mva_val / base_hm
        vkr_ml_snhv = vkr_mv * sn_hv_mva_val / base_ml
        vkr_lh_snhv = vkr_lv * sn_hv_mva_val / base_lh

        xhl = math.sqrt(max(0.0, vk_hm_snhv ** 2 - vkr_hm_snhv ** 2))
        xht = math.sqrt(max(0.0, vk_lh_snhv ** 2 - vkr_lh_snhv ** 2))
        xlt = math.sqrt(max(0.0, vk_ml_snhv ** 2 - vkr_ml_snhv ** 2))

        # Per-winding resistances for OpenDSS %Rs=[r1 r2 r3].
        # OpenDSS treats each %R_i as the resistance of winding i on winding i's own kVA base.
        # Starting from the three per-pair vkr values on sn_hv base, apply the delta-to-star
        # conversion pandapower itself uses (see trafo3w docs "Electric Model"):
        #   R_H = 1/2 (vkr_hm + vkr_lh - vkr_ml)
        #   R_M = 1/2 (vkr_ml + vkr_hm - vkr_lh)
        #   R_L = 1/2 (vkr_ml + vkr_lh - vkr_hm)
        # then rescale R_M and R_L to their own winding bases.
        rH_snhv = 0.5 * (vkr_hm_snhv + vkr_lh_snhv - vkr_ml_snhv)
        rM_snhv = 0.5 * (vkr_ml_snhv + vkr_hm_snhv - vkr_lh_snhv)
        rL_snhv = 0.5 * (vkr_ml_snhv + vkr_lh_snhv - vkr_hm_snhv)
        r1_pct = max(0.0, rH_snhv)
        r2_pct = max(0.0, rM_snhv * (sn_mv_mva_val / sn_hv_mva_val)) if sn_hv_mva_val > 0 else 0.0
        r3_pct = max(0.0, rL_snhv * (sn_lv_mva_val / sn_hv_mva_val)) if sn_hv_mva_val > 0 else 0.0

        conns = vector_group_to_opendss_conns_3w(vector_group)

        # OLTC taps - must match create_transformer_element (2w) and pandapower_electrisim 3w branch.
        # Previously 3w transformers were always exported at Taps=1, which skewed voltages and slack Q.
        tap_pos_raw = element_data.get('tap_pos', '0')
        tap_step_percent_raw = element_data.get('tap_step_percent', '1.5')
        tap_side = str(element_data.get('tap_side', 'hv')).lower()
        try:
            tap_pos = float(tap_pos_raw)
        except (TypeError, ValueError):
            tap_pos = 0.0
        try:
            tap_step_percent = float(tap_step_percent_raw)
        except (TypeError, ValueError):
            tap_step_percent = 1.5
        tap_change = tap_pos * tap_step_percent / 100.0
        tap_hv, tap_mv, tap_lv = 1.0, 1.0, 1.0
        if tap_side == 'hv':
            tap_hv = 1.0 + tap_change
        elif tap_side == 'mv':
            tap_mv = 1.0 + tap_change
        elif tap_side == 'lv':
            tap_lv = 1.0 + tap_change

        # No-load loss and magnetizing
        noloadloss = (pfe_kw / sn_hv * 100) if sn_hv > 0 else 0

        cmd_parts = [
            f"New Transformer.{element_name} Phases=3 Windings=3",
            f"XHL={xhl} XHT={xht} XLT={xlt}",
            f"Buses=({hv_bus_name} {mv_bus_name} {lv_bus_name})",
            f"kVs=({vn_hv} {vn_mv} {vn_lv})",
            f"kVAs=({sn_hv} {sn_mv} {sn_lv})",
            f"conns=({conns})",
            f"%Rs=[{r1_pct} {r2_pct} {r3_pct}]",
        ]
        # Only pass Taps when off-nominal. Explicit Taps=[1 1 1] on Windings=3 has been observed to
        # yield Converged=True with all bus Voltages() = 0; omit property = default 1.0 per winding.
        # Use Taps=(...) array form (matches conns=(...) in DSS) when taps are non-neutral.
        if max(abs(tap_hv - 1.0), abs(tap_mv - 1.0), abs(tap_lv - 1.0)) > 1e-9:
            cmd_parts.append(f"Taps=({tap_hv} {tap_mv} {tap_lv})")
        if noloadloss > 0:
            cmd_parts.append(f"%noloadloss={noloadloss}")
        if i0_percent != 0:   # negative: charging, as in pandapower (pf_trafo_charging)
            cmd_parts.append(f"%imag={i0_percent}")

        transformer_cmd = " ".join(cmd_parts)
        execute_dss_command(transformer_cmd)

        in_service = element_data.get('in_service', True)
        is_in_service = in_service if isinstance(in_service, bool) else str(in_service).lower() not in ('false', 'no', '0')
        if not is_in_service:
            execute_dss_command(f'Transformer.{element_name}.enabled=no')

        Transformers3WDict[element_name] = element_name
        Transformers3WDictId[element_name] = element_id
        created_elements.add(element_name)
    except Exception as e:
        pass


def create_transformer_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, TransformersDict, TransformersDictId, created_elements, execute_dss_command=None):
    """Create a transformer element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_from_ref = element_data.get('busFrom') or element_data.get('hv_bus')
    bus_to_ref = element_data.get('busTo') or element_data.get('lv_bus')

    if bus_from_ref and bus_to_ref:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_from_ref_backend = bus_from_ref
        bus_to_ref_backend = bus_to_ref
        
        # Resolve bus names from references (could be IDs or names)
        if bus_from_ref_backend in BusbarsDictConnectionToName:
            bus_from_name = BusbarsDictConnectionToName[bus_from_ref_backend]
        else:
            bus_from_name = _sanitize_opendss_name(bus_from_ref_backend)
            
        if bus_to_ref_backend in BusbarsDictConnectionToName:
            bus_to_name = BusbarsDictConnectionToName[bus_to_ref_backend]
        else:
            bus_to_name = _sanitize_opendss_name(bus_to_ref_backend)
        
        
        try:
            # Get voltage ratings from the connected buses
            bus_from_voltage = BusbarsDictVoltage.get(bus_from_name)
            bus_to_voltage = BusbarsDictVoltage.get(bus_to_name)
            
            # Get transformer parameters from frontend data - no defaults
            sn_mva_raw = element_data.get('sn_mva')
            vk_percent_raw = element_data.get('vk_percent')
            vkr_percent_raw = element_data.get('vkr_percent')
            vn_hv_kv_raw = element_data.get('vn_hv_kv')
            vn_lv_kv_raw = element_data.get('vn_lv_kv')
            vector_group = element_data.get('vector_group', 'Dyn')  # Default to Dyn if not specified
            
            # Validate that both bus voltages are available
            # No defaults or fallbacks - user must provide proper voltage information
            if bus_from_voltage is None:
                error_msg = (
                    f"Missing voltage information for bus '{bus_from_name}' connected to transformer '{element_name}'.\n\n"
                    f"Please ensure:\n"
                    f"1. The bus element has a 'vn_kv' (nominal voltage) attribute set, OR\n"
                    f"2. The transformer has 'vn_hv_kv' parameter set\n\n"
                    f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
                )
                raise ValueError(error_msg)
            
            if bus_to_voltage is None:
                error_msg = (
                    f"Missing voltage information for bus '{bus_to_name}' connected to transformer '{element_name}'.\n\n"
                    f"Please ensure:\n"
                    f"1. The bus element has a 'vn_kv' (nominal voltage) attribute set, OR\n"
                    f"2. The transformer has 'vn_lv_kv' parameter set\n\n"
                    f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
                )
                raise ValueError(error_msg)
           
            
            # Convert to float
            sn_mva = float(sn_mva_raw)
            vk_percent = float(vk_percent_raw)
            vkr_percent = float(vkr_percent_raw)

            # Prefer explicit transformer rated voltages over bus vn_kv (import may tag all buses as HV)
            if vn_hv_kv_raw not in (None, '', '0') and vn_lv_kv_raw not in (None, '', '0'):
                kv_hv = float(vn_hv_kv_raw)
                kv_lv = float(vn_lv_kv_raw)
            else:
                v_from = float(bus_from_voltage)
                v_to = float(bus_to_voltage)
                if v_from >= v_to:
                    kv_hv, kv_lv = v_from, v_to
                else:
                    kv_hv, kv_lv = v_to, v_from

            if float(bus_from_voltage) >= float(bus_to_voltage):
                bus_hv_name, bus_lv_name = bus_from_name, bus_to_name
            else:
                bus_hv_name, bus_lv_name = bus_to_name, bus_from_name
            
            # Convert MVA to kVA; n units in parallel are one of n x the
            # rating at the same per-unit impedance, with n x the iron losses.
            n_par = _element_parallel(element_data)
            sn_kva = sn_mva * 1000 * n_par
            
            # Convert vector group to OpenDSS connection format
            conns = vector_group_to_opendss_conns(vector_group)
            
            # Get loss parameters from frontend
            pfe_kw_raw = element_data.get('pfe_kw', '0')
            i0_percent_raw = element_data.get('i0_percent', '0')
            
            # Convert loss parameters to float
            pfe_kw = float(pfe_kw_raw) * n_par
            i0_percent = float(i0_percent_raw)
            
            # Get tap parameters from frontend
            tap_pos_raw = element_data.get('tap_pos', '0')
            tap_step_percent_raw = element_data.get('tap_step_percent', '1.5')
            tap_side = element_data.get('tap_side', 'hv')
            
            # Convert to numbers
            tap_pos = float(tap_pos_raw)
            tap_step_percent = float(tap_step_percent_raw)
            
            # Calculate tap values for each winding
            # Tap is a multiplier: 1.0 = neutral position
            # tap_pos * tap_step_percent gives the percentage change
            tap_change = tap_pos * tap_step_percent / 100.0
            
            if tap_side.lower() == 'hv':
                # Tap on HV side (winding 1)
                tap_hv = 1.0 + tap_change
                tap_lv = 1.0
            else:
                # Tap on LV side (winding 2)
                tap_hv = 1.0
                tap_lv = 1.0 + tap_change
            
            # Calculate no-load loss percentage from iron losses
            # %noloadloss = (total_iron_losses_kw / rated_kVA) * 100
            # This is a scalar property in OpenDSS applied to the transformer core
            if pfe_kw > 0 and sn_kva > 0:
                noloadloss_percent = (pfe_kw / sn_kva) * 100
            else:
                noloadloss_percent = 0
            
            # Split the winding resistance between HV and LV sides
            # Total %Rs should be split approximately 50/50 between windings for typical transformers
            rs_hv = vkr_percent / 2.0
            rs_lv = vkr_percent / 2.0
            
            # CRITICAL: OpenDSS XHL is the REACTANCE component only (not total impedance)
            # pandapower vk_percent = |Z_sc| = sqrt(vkr_percent^2 + vkx_percent^2)
            # OpenDSS XHL = vkx_percent = sqrt(vk_percent^2 - vkr_percent^2)
            if vk_percent > vkr_percent:
                xhl_percent = math.sqrt(vk_percent**2 - vkr_percent**2)
            else:
                xhl_percent = vk_percent  # Fallback: if vkr >= vk (shouldn't happen)
            
            # Create complete OpenDSS transformer command with calculated taps and losses
            # XHL = reactive component, %Rs = resistive components per winding
            transformer_cmd = f"New Transformer.{element_name} Phases=3 Windings=2 Buses=({bus_hv_name} {bus_lv_name}) Conns=({conns}) kVs=({kv_hv} {kv_lv}) kVAs=({sn_kva} {sn_kva}) XHL={xhl_percent} %Rs=[{rs_hv} {rs_lv}] Taps=[{tap_hv} {tap_lv}]"
            
            # Add loss parameters if they are non-zero
            # %noloadloss and %imag are scalar properties in OpenDSS (not per-winding arrays)
            if noloadloss_percent > 0:
                transformer_cmd += f" %noloadloss={noloadloss_percent}"
            
            # %imag is the magnetizing current as % of rated current (scalar property).
            # A negative one is charging (MATPOWER's transformer b: IEEE 118-bus, case300, GB
            # reduced), which supplies reactive power, as in pandapower (pf_trafo_charging).
            if i0_percent != 0:
                transformer_cmd += f" %imag={i0_percent}"
            
            # Harmonic analysis property: XRConst
            # When Yes, X/R ratio is constant for all frequencies (series RL model)
            xr_const = element_data.get('XRConst', 'No')
            if xr_const and str(xr_const).lower() in ('yes', 'true'):
                transformer_cmd += " XRConst=Yes"
            
            execute_dss_command(transformer_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                cmd = f'Transformer.{element_name}.enabled=no'
                print(f"[OpenDSS] {cmd}")
                dss.Text.Command(cmd)
            # print(f"Command: {transformer_cmd}")  # Reduced logging
            
            # Log loss parameters if they are included
            if noloadloss_percent > 0 or i0_percent > 0:
                pass
            TransformersDict[element_name] = element_name
            TransformersDictId[element_name] = element_id
            created_elements.add(element_name)
            
        except Exception as e:
            try:
                pass
            except Exception as debug_e:
                pass
    else:
        pass
def grounding_transformer_dss_command(name, bus, kv, z, neutral_node=4):
    """
    A zigzag grounding transformer in OpenDSS: a wye-delta unit with its delta
    left floating. Its zero-sequence impedance is its leakage (XHL, %R, on a
    1 MVA base) and its neutral resistor or reactor is the wye winding's own
    rneut / xneut, so a ground fault sees Z0 + 3 Z_N, as in pandapower. Its
    neutral is a node of its own on the bus (``neutral_node``): left on the
    bus's node 0 it would be solidly grounded and rneut ignored.
    ``z``: r0, x0, r_n, x_n in ohm (pandapower_electrisim._electrisim_grounding_params).
    """
    z_base = kv * kv / 1.0
    x_pct = max(100.0 * z['x0'] / z_base, 1e-6)
    r_pct = 100.0 * z['r0'] / z_base
    return (f"New Transformer.{name} Phases=3 Windings=2 XHL={x_pct} "
            f"wdg=1 bus={bus}.1.2.3.{neutral_node} conn=wye kV={kv} kVA=1000 %R={r_pct / 2} "
            f"rneut={z['r_n']} xneut={z['x_n']} "
            f"wdg=2 bus={name}_delta conn=delta kV={kv} kVA=1000 %R={r_pct / 2}")


def create_grounding_transformer_element(dss, element_data, element_name, element_id, in_data, BusbarsDictVoltage,
                                         BusbarsDictConnectionToName, TransformersDict, TransformersDictId,
                                         created_elements, execute_dss_command=None):
    """A zigzag grounding transformer: on its bus, or behind the breaker that joins it to one."""
    from pandapower_electrisim import _electrisim_grounding_params
    if element_name in created_elements:
        return
    ref = element_data.get('bus')
    if ref not in BusbarsDictConnectionToName:
        ref = next((row.get('bus') for row in in_data.values()
                    if isinstance(row, dict) and str(row.get('typ', '')).startswith('Switch')
                    and row.get('element') == element_data.get('name')
                    and row.get('bus') in BusbarsDictConnectionToName), None)
    if ref is None:
        return
    bus = BusbarsDictConnectionToName[ref]
    kv = float(BusbarsDictVoltage.get(bus))
    z = _electrisim_grounding_params(element_data, kv)
    run = execute_dss_command or dss.Text.Command
    node = 4 + sum(1 for e in created_elements if str(e).startswith('__gt_'))
    run(grounding_transformer_dss_command(element_name, bus, kv, z, neutral_node=node))
    created_elements.add(f'__gt_{element_name}')
    if str(element_data.get('in_service', True)).lower() in ('false', 'no', '0'):
        run(f'Transformer.{element_name}.enabled=no')
    TransformersDict[element_name] = element_name
    if element_data.get('name') not in (None, '') and element_data.get('name') != element_name:
        TransformersDict[element_data['name']] = element_name
    TransformersDictId[element_name] = element_id
    created_elements.add(element_name)


def create_shunt_reactor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, ShuntsDict, ShuntsDictId, created_elements, execute_dss_command=None):
    """Create a shunt reactor element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        # Get voltage from the bus data
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to shunt reactor '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        # Nominal P/Q at 1.0 pu — same step / characteristic-table rules as pandapower.
        q_fallback = _opendss_float(element_data.get('q_mvar'), 0.0)
        p_fallback = _opendss_float(element_data.get('p_mw'), 0.0)
        characteristic_rows = _opendss_parse_shunt_characteristic_rows(
            element_data.get('shunt_characteristic_table_json'))
        line_flow_bands = _opendss_parse_line_flow_step_table(
            element_data.get('line_flow_step_table_json'))
        use_characteristic = _opendss_is_true(element_data.get('step_dependency_table')) and bool(characteristic_rows)
        step_electrisim = _opendss_float(element_data.get('step', 1), 1.0)
        max_step_electrisim = _opendss_float(element_data.get('max_step', 1), 1.0)
        zero_based = _opendss_shunt_uses_zero_based(
            step_electrisim, characteristic_rows, line_flow_bands, use_characteristic)
        step_pp = _opendss_shunt_step_to_pp(step_electrisim, zero_based)
        max_step_pp = _opendss_shunt_max_step_to_pp(max_step_electrisim, zero_based)
        if use_characteristic:
            p_mw, q_mvar = _opendss_shunt_nominals_for_step(
                characteristic_rows, step_electrisim, p_fallback, q_fallback)
        else:
            p_mw = p_fallback * float(step_pp)
            q_mvar = q_fallback * float(step_pp)

        # At step 0: created at one step, then disabled, so that a control can switch it on and the results show it at 0.
        starts_off = not use_characteristic and step_pp == 0 and abs(q_fallback) >= 1e-3
        if starts_off:
            p_mw, q_mvar = p_fallback, q_fallback

        q_kvar = q_mvar * 1000.0

        # OpenDSS Reactor element: constant impedance (kV + kvar), matches pandapower shunt.
        # Optional Rp = V_LL^2 / P_total for no-load losses when p_mw > 0.
        # Sign convention (aligned with pandapower create_shunt):
        #   q_mvar > 0  -> inductive (absorbs Q)  -> OpenDSS Reactor with kvar > 0
        #   q_mvar < 0  -> capacitive (delivers Q) -> model as OpenDSS Capacitor
        try:
            reactor_name = f"ShuntReactor_{element_name}"
            dss_class = 'Reactor' if q_kvar >= 0 else 'Capacitor'

            # A purely resistive shunt (MATPOWER's GS with no BS: case300's 0.6 kV buses) is
            # still a load on its bus: only a shunt with neither P nor Q is left out.
            resistive_only = abs(q_kvar) < 1.0 and p_mw > 0
            if abs(q_kvar) < 1.0 and not resistive_only:
                print(f"[OpenDSS] Skipping Reactor {reactor_name}: kvar={q_kvar:.6f} is too small (would produce NaN impedance)")
                ShuntsDict[element_name] = reactor_name
                ShuntsDictId[element_name] = element_id
                created_elements.add(element_name)
                return

            if resistive_only:
                execute_dss_command(f"New Reactor.{reactor_name} Bus1={bus_name} Phases=3 "
                                    f"R={_opendss_shunt_rp_ohms(bus_voltage, p_mw):.6g} X=0")
            elif q_kvar >= 0:
                cmd_parts = [f"New Reactor.{reactor_name} Bus1={bus_name} Phases=3 kV={bus_voltage} kvar={q_kvar:.0f}"]
                rp_ohms = _opendss_shunt_rp_ohms(bus_voltage, p_mw)
                if rp_ohms is not None:
                    cmd_parts.append(f" Rp={rp_ohms:.2f}")
                execute_dss_command("".join(cmd_parts))
            else:
                cap_cmd = (f"New Capacitor.{reactor_name} Bus1={bus_name} Phases=3 "
                           f"kV={bus_voltage} kvar={abs(q_kvar):.0f}")
                execute_dss_command(cap_cmd)
            
            in_service = element_data.get('in_service', True)
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service or starts_off:
                cmd = f'{dss_class}.{reactor_name}.enabled=no'
                print(f"[OpenDSS] {cmd}")
                dss.Text.Command(cmd)

            ShuntsDict[element_name] = reactor_name
            ShuntsDictId[element_name] = element_id
            created_elements.add(element_name)

            vm_set = _opendss_float(element_data.get('vm_set_pu'), 1.0)
            if vm_set is None:
                vm_set = 1.0
            try:
                increment = int(_opendss_float(element_data.get('shunt_control_increment', 1), 1))
            except (TypeError, ValueError):
                increment = 1
            if increment < 1:
                increment = 1
            tol = _opendss_float(element_data.get('shunt_control_tol'), 1e-3)
            _opendss_shunt_meta[element_name] = {
                'reactor_name': reactor_name,
                'dss_class': dss_class,
                'bus_name': bus_name,
                'bus_voltage': float(bus_voltage) if bus_voltage is not None else None,
                'p_fallback': p_fallback,
                'q_fallback': q_fallback,
                'step': int(step_pp),
                'max_step': int(max_step_pp),
                'zero_based': bool(zero_based),
                'use_characteristic': bool(use_characteristic),
                'characteristic_rows': characteristic_rows,
                'discrete_shunt_control': _opendss_is_true(element_data.get('discrete_shunt_control')) and is_in_service,
                'vm_set_pu': float(vm_set),
                'increment': increment,
                'tol': float(tol) if tol is not None else 1e-3,
                'line_flow_step_control': (
                    _opendss_is_true(element_data.get('line_flow_step_control')) and is_in_service
                ),
                'line_flow_reference_line_id': element_data.get('line_flow_reference_line_id') or '',
                'line_flow_bands': line_flow_bands,
                'line_flow_p_use_abs': _opendss_is_true(
                    element_data.get('line_flow_p_use_abs', True)),
                'line_flow_p_reference': element_data.get('line_flow_p_reference') or 'p_from_mw',
            }
        except Exception as e:
            pass
    else:
        pass
def create_capacitor_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, CapacitorsDict, CapacitorsDictId, created_elements, execute_dss_command=None):
    """Create a capacitor element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to capacitor '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        if bus_voltage is not None:
            # Get capacitor parameters with proper null handling
            q_mvar_raw = element_data.get('q_mvar')
            
            # Check if required parameter is present
            if q_mvar_raw is None:
               # ? Capacitor {element_name} cannot be created - missing q_mvar parameter")
                return
            
            # Convert to float
            q_mvar = float(q_mvar_raw)
            
            # Convert to kVar
            q_kvar = q_mvar * 1000           
            
            
            try:
                filter_order = float(element_data.get('filter_order') or 0)
                if filter_order > 1:
                    # A harmonic filter: the bank in series to its reactor, the reactor's star point
                    # floating (no zero sequence on an ungrounded or resistance-earthed system); its
                    # resistor in series (single-tuned) or across the reactor (high-pass).
                    from pandapower_electrisim import harmonic_filter
                    hf = harmonic_filter(abs(q_mvar), bus_voltage, filter_order,
                                         str(element_data.get('filter_type') or 'high_pass'),
                                         element_data.get('filter_q'))
                    node = f"{bus_name}_{element_name}_f"
                    q_c_kvar = 1000.0 * float(bus_voltage) ** 2 / hf['x_c_ohm']
                    execute_dss_command(f"New Capacitor.{element_name} Bus1={bus_name} Bus2={node} Phases=3 "
                                        f"kvar={q_c_kvar:.4f} kV={bus_voltage}")
                    damping = (f"R={hf['r_ohm']:.6f}" if hf['type'] == 'single_tuned'
                               else f"R=0 Rp={hf['r_ohm']:.6f}")
                    execute_dss_command(f"New Reactor.{element_name}_l Bus1={node} Bus2={node}_n.4.4.4 Phases=3 "
                                        f"X={hf['x_l_ohm']:.6f} {damping}")
                else:
                    # Use bus name directly - OpenDSS will create bus automatically
                    # Its kvar is at its own rating (vn_kv) where the request gives one, as in
                    # pandapower: IEEE 145-bus has 100 kV capacitors on 230 kV buses.
                    try:
                        rated_kv = float(element_data.get('vn_kv'))
                    except (TypeError, ValueError):
                        rated_kv = 0.0
                    rated_kv = rated_kv if math.isfinite(rated_kv) and rated_kv > 0 else bus_voltage
                    simple_cmd = f"New Capacitor.{element_name} Bus1={bus_name} kvar={abs(q_kvar)} kV={rated_kv}"
                    execute_dss_command(simple_cmd)
                    # Its losses, as pandapower takes them: P = |Q| x loss_factor at its rating, a
                    # conductance. MATPOWER's shunt Gs comes over so (IEEE 145-bus: 2.83), and without
                    # it neither solver found the grid's operating point. A shunt resistor (a Reactor
                    # of R only): linear, so no harmonic source.
                    try:
                        loss_factor = float(element_data.get('loss_factor') or 0.0)
                    except (TypeError, ValueError):
                        loss_factor = 0.0
                    loss_kw = abs(q_kvar) * loss_factor
                    if math.isfinite(loss_kw) and loss_kw > 1e-3:
                        execute_dss_command(f"New Reactor.{element_name}_loss Bus1={bus_name} Phases=3 "
                                            f"R={float(rated_kv) ** 2 * 1000.0 / loss_kw:.6f} X=0")
                # print(f"Command: {simple_cmd}")  # Reduced logging
                
                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'Capacitor.{element_name}.enabled=no'
                    print(f"[OpenDSS] {cmd}")
                    dss.Text.Command(cmd)
                    dss.Circuit.SetActiveElement(f'Reactor.{element_name}_loss')
                    if dss.CktElement.Name().lower() == f'reactor.{element_name}_loss'.lower():
                        dss.Text.Command(f'Reactor.{element_name}_loss.enabled=no')

                CapacitorsDict[element_name] = element_name
                CapacitorsDictId[element_name] = element_id
                created_elements.add(element_name)
                
            except Exception as e:
                pass
        else:
            pass
    else:
        pass


# --- Inverter control helpers (OpenDSS InvControl + XYCurve) ---
# Reference: https://opendss.epri.com/InvControl.html

_IEEE_1547_VV_X = [0.92, 0.98, 1.02, 1.08]
_IEEE_1547_VV_Y = [0.44, 0.0, -0.44, -0.44]
_IEEE_1547_VW_X = [1.06, 1.1]
_IEEE_1547_VW_Y = [1.0, 0.0]
_DEFAULT_WATTVAR_X = [0.2, 0.5, 1.0]
_DEFAULT_WATTVAR_Y = [0.44, 0.22, 0.0]
_INVCONTROL_TIME_MODES = ('VOLTVAR', 'VOLTWATT', 'WATTPF', 'WATTVAR', 'DYNAMICREACCURR')
_DER_TYP_PREFIXES = ('Storage', 'PVSystem')


def _parse_float_array(value, default=None):
    """Parse space- or comma-separated floats from frontend string."""
    if default is None:
        default = []
    if value is None or value == '':
        return list(default)
    if isinstance(value, (list, tuple)):
        try:
            return [float(v) for v in value]
        except (TypeError, ValueError):
            return list(default)
    try:
        parts = str(value).replace(',', ' ').split()
        return [float(p) for p in parts if p.strip()]
    except (TypeError, ValueError):
        return list(default)


def _element_typ_is_der(typ):
    t = str(typ or '')
    return any(t.startswith(p) for p in _DER_TYP_PREFIXES)


def _in_data_needs_time_control(in_data):
    """Return True if the model contains controls that need queued control actions."""
    for x in in_data:
        try:
            element_data = in_data[x]
            typ = str(element_data.get('typ', ''))
            if typ.startswith(('RegControl', 'CapControl', 'StorageController')):
                return True
            if not _element_typ_is_der(element_data.get('typ', '')):
                continue
            mode = str(element_data.get('inv_control_mode', 'NONE')).upper()
            if mode in _INVCONTROL_TIME_MODES:
                return True
        except Exception:
            continue
    return False


def _resolve_controlled_element(reference, elements, buses=None):
    """Resolve a canvas name/id (or a bus reference) to an OpenDSS element name."""
    reference = str(reference or '').strip()
    if not reference:
        return None
    resolved = _resolve_in_dict(reference, elements)
    if resolved:
        return resolved
    safe_reference = _sanitize_opendss_name(reference)
    if safe_reference in elements:
        return elements[safe_reference]
    if buses:
        for element_name in elements:
            if str(element_name).lower() == reference.lower():
                return element_name
    return None


def _dss_bool(value, default=True):
    if value is None or value == '':
        return default
    return str(value).strip().lower() not in ('false', 'no', '0', 'off')


def create_regcontrol_element(dss, element_data, element_name, element_id, TransformersDict,
                              TransformersDictId, BusbarsDictConnectionToName,
                              execute_dss_command=None, all_elements=None):
    """Create an OpenDSS RegControl attached to an existing Transformer."""
    if execute_dss_command is None:
        execute_dss_command = dss.Text.Command
    transformer_ref = element_data.get('transformer') or element_data.get('element') or element_data.get('bus')
    transformer = _resolve_controlled_element(
        transformer_ref, TransformersDict, BusbarsDictConnectionToName)
    if not transformer and all_elements:
        for candidate in (all_elements.values() if hasattr(all_elements, 'values') else all_elements):
            if str(candidate.get('typ', '')).startswith(('Transformer', 'Two Winding')) and str(transformer_ref) in (
                str(candidate.get('busFrom', '')), str(candidate.get('busTo', '')), str(candidate.get('bus', ''))
            ):
                transformer = _resolve_controlled_element(candidate.get('name'), TransformersDict)
                break
    if not transformer:
        print(f'[OpenDSS] RegControl {element_name} skipped: transformer not found ({transformer_ref})')
        return
    winding = int(float(element_data.get('winding', 2) or 2))
    vreg = float(element_data.get('vreg', 120) or 120)
    band = float(element_data.get('band', 3) or 3)
    ptratio = float(element_data.get('ptratio', 60) or 60)
    ctprim = float(element_data.get('ctprim', 300) or 300)
    delay = float(element_data.get('delaying', element_data.get('delay', 15)) or 0)
    enabled = 'yes' if _dss_bool(element_data.get('enabled'), True) else 'no'
    execute_dss_command(
        f'New RegControl.{element_name} Transformer={transformer} Winding={winding} '
        f'VReg={vreg} Band={band} PTRatio={ptratio} CTPrim={ctprim} Delay={delay} Enabled={enabled}')


def create_capcontrol_element(dss, element_data, element_name, element_id, CapacitorsDict,
                              CapacitorsDictId, BusbarsDictConnectionToName,
                              execute_dss_command=None, all_elements=None):
    """Create an OpenDSS CapControl attached to an existing Capacitor."""
    if execute_dss_command is None:
        execute_dss_command = dss.Text.Command
    capacitor_ref = element_data.get('capacitor') or element_data.get('element') or element_data.get('bus')
    capacitor = _resolve_controlled_element(
        capacitor_ref, CapacitorsDict, BusbarsDictConnectionToName)
    if not capacitor and all_elements:
        for candidate in (all_elements.values() if hasattr(all_elements, 'values') else all_elements):
            if str(candidate.get('typ', '')).startswith('Capacitor') and str(capacitor_ref) == str(candidate.get('bus', '')):
                capacitor = _resolve_controlled_element(candidate.get('name'), CapacitorsDict)
                break
    if not capacitor:
        print(f'[OpenDSS] CapControl {element_name} skipped: capacitor not found ({capacitor_ref})')
        return
    control_type = str(element_data.get('control_type', element_data.get('type', 'Voltage')) or 'Voltage').capitalize()
    if control_type.lower() == 'kvar':
        control_type = 'kvar'
    on_setting = float(element_data.get('on_setting', element_data.get('onsetting', 115)) or 0)
    off_setting = float(element_data.get('off_setting', element_data.get('offsetting', 125)) or 0)
    ct_ratio = float(element_data.get('ctratio', 1) or 1)
    pt_ratio = float(element_data.get('ptratio', 1) or 1)
    delay = float(element_data.get('delay', 15) or 0)
    enabled = 'yes' if _dss_bool(element_data.get('enabled'), True) else 'no'
    execute_dss_command(
        f'New CapControl.{element_name} Capacitor={capacitor} Type={control_type} '
        f'ONSetting={on_setting} OFFSetting={off_setting} CTRatio={ct_ratio} '
        f'PTRatio={pt_ratio} Delay={delay} Enabled={enabled}')


def create_storagecontroller_element(dss, element_data, element_name, element_id, StoragesDict,
                                     StoragesDictId, execute_dss_command=None):
    """Create an OpenDSS StorageController and put controlled storage in EXTERNAL mode."""
    if execute_dss_command is None:
        execute_dss_command = dss.Text.Command
    storage_ref = element_data.get('element') or element_data.get('storage') or ''
    references = storage_ref if isinstance(storage_ref, (list, tuple)) else str(storage_ref).replace(';', ',').split(',')
    storage_names = [
        _resolve_controlled_element(reference, StoragesDict)
        for reference in references
        if str(reference).strip()
    ]
    storage_names = [name for name in storage_names if name]
    if not storage_names:
        print(f'[OpenDSS] StorageController {element_name} skipped: storage not found ({storage_ref})')
        return
    mode = str(element_data.get('mode', 'PeakShave') or 'PeakShave')
    kw_target = float(element_data.get('kwtarget', element_data.get('kWTarget', 0)) or 0)
    reserve = float(element_data.get('pct_reserve', element_data.get('reserve', 20)) or 0)
    enabled = 'yes' if _dss_bool(element_data.get('enabled'), True) else 'no'
    storage_target = (
        f'Element=Storage.{storage_names[0]}'
        if len(storage_names) == 1
        else f'ElementList=[{" ".join("Storage." + name for name in storage_names)}]'
    )
    execute_dss_command(
        f'New StorageController.{element_name} {storage_target} Mode={mode} '
        f'kWTarget={kw_target} %Reserve={reserve} Enabled={enabled}')
    for storage_name in storage_names:
        execute_dss_command(f'Storage.{storage_name}.DispMode=EXTERNAL')


def _resolve_voltvar_curve(element_data):
    """Return (xarray, yarray) for Volt-VAR curve from DER parameters."""
    preset = str(element_data.get('vv_curve_preset', 'IEEE_1547')).upper()
    if preset == 'IEEE_1547':
        return list(_IEEE_1547_VV_X), list(_IEEE_1547_VV_Y)
    x_vals = _parse_float_array(element_data.get('vv_xarray'), _IEEE_1547_VV_X)
    y_vals = _parse_float_array(element_data.get('vv_yarray'), _IEEE_1547_VV_Y)
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return list(_IEEE_1547_VV_X), list(_IEEE_1547_VV_Y)
    return x_vals, y_vals


def _resolve_voltwatt_curve(element_data):
    """Return (xarray, yarray) for Volt-Watt curve from DER parameters."""
    preset = str(element_data.get('vw_curve_preset', 'IEEE_1547')).upper()
    if preset == 'IEEE_1547':
        return list(_IEEE_1547_VW_X), list(_IEEE_1547_VW_Y)
    x_vals = _parse_float_array(element_data.get('vw_xarray'), _IEEE_1547_VW_X)
    y_vals = _parse_float_array(element_data.get('vw_yarray'), _IEEE_1547_VW_Y)
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return list(_IEEE_1547_VW_X), list(_IEEE_1547_VW_Y)
    return x_vals, y_vals


def _resolve_wattpf_curve(element_data):
    """Return (xarray, yarray) for Watt-PF curve from DER parameters."""
    x_vals = _parse_float_array(element_data.get('wattpf_xarray'), [0.0, 0.5, 1.0])
    y_vals = _parse_float_array(element_data.get('wattpf_yarray'), [1.0, 0.98, 0.95])
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return [0.0, 0.5, 1.0], [1.0, 0.98, 0.95]
    return x_vals, y_vals


def _resolve_wattvar_curve(element_data):
    """Return (xarray, yarray) for Watt-VAR curve from DER parameters."""
    x_vals = _parse_float_array(element_data.get('wattvar_xarray'), _DEFAULT_WATTVAR_X)
    y_vals = _parse_float_array(element_data.get('wattvar_yarray'), _DEFAULT_WATTVAR_Y)
    if len(x_vals) < 2 or len(y_vals) < 2 or len(x_vals) != len(y_vals):
        return list(_DEFAULT_WATTVAR_X), list(_DEFAULT_WATTVAR_Y)
    return x_vals, y_vals


def create_xycurve_element(dss, curve_name, xarray, yarray, execute_dss_command=None):
    """Create an OpenDSS XYCurve for InvControl volt-var or watt-pf functions."""
    if execute_dss_command is None:
        execute_dss_command = dss.Text.Command
    safe_name = _sanitize_opendss_name(curve_name)
    npts = len(xarray)
    if npts < 2 or npts != len(yarray):
        return None
    x_str = ' '.join(str(v) for v in xarray)
    y_str = ' '.join(str(v) for v in yarray)
    cmd = f"New XYCurve.{safe_name} npts={npts} xarray=[{x_str}] yarray=[{y_str}]"
    execute_dss_command(cmd)
    return safe_name


def create_invcontrol_for_der(dss, der_class, element_name, element_data, execute_dss_command=None):
    """Create InvControl linked to a Storage or PVSystem. Returns True if created."""
    if execute_dss_command is None:
        execute_dss_command = dss.Text.Command
    mode = str(element_data.get('inv_control_mode', 'NONE')).upper()
    if mode in ('NONE', '', 'OFF', 'FIXED_Q', 'FIXED_PF'):
        return False

    der_class = str(der_class or 'Storage').strip()
    if der_class not in ('Storage', 'PVSystem'):
        der_class = 'Storage'

    der_name = _sanitize_opendss_name(element_name)
    ctrl_name = _sanitize_opendss_name(f"{element_name}_InvCtrl")
    der_list = f"{der_class}.{der_name}"

    if mode == 'VOLTVAR':
        x_vals, y_vals = _resolve_voltvar_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_VV", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=VOLTVAR DERList=[{der_list}] "
            f"VVC_Curve1={curve_name} RefReactivePower=VARMAX"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'VOLTWATT':
        x_vals, y_vals = _resolve_voltwatt_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_VW", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=VOLTWATT DERList=[{der_list}] "
            f"voltwatt_curve={curve_name}"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'WATTPF':
        x_vals, y_vals = _resolve_wattpf_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_WattPF", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=WATTPF DERList=[{der_list}] "
            f"WattPF_Curve={curve_name}"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'WATTVAR':
        x_vals, y_vals = _resolve_wattvar_curve(element_data)
        curve_name = create_xycurve_element(
            dss, f"{element_name}_WattVar", x_vals, y_vals, execute_dss_command)
        if not curve_name:
            return False
        cmd = (
            f"New InvControl.{ctrl_name} Mode=WATTVAR DERList=[{der_list}] "
            f"WattVar_Curve={curve_name}"
        )
        execute_dss_command(cmd)
        return True

    if mode == 'DYNAMICREACCURR':
        cmd = (
            f"New InvControl.{ctrl_name} Mode=DYNAMICREACCURR DERList=[{der_list}]"
        )
        execute_dss_command(cmd)
        return True

    return False


def create_invcontrol_for_storage(dss, element_name, element_data, execute_dss_command=None):
    """Backward-compatible wrapper: InvControl for Storage."""
    return create_invcontrol_for_der(
        dss, 'Storage', element_name, element_data, execute_dss_command)


def create_storage_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, StoragesDict, StoragesDictId, created_elements, execute_dss_command=None):
    """Create a storage element in OpenDSS with full BESS/Battery storage support.
    Maps pandapower parameters to OpenDSS and supports OpenDSS-specific properties.
    Reference: https://opendss.epri.com/Properties5.html
    """
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)
        
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to storage '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
        
        if bus_voltage is not None:
            # Get storage parameters
            p_mw_raw = element_data.get('p_mw')
            q_mvar_raw = element_data.get('q_mvar')           
            # Convert to float
            p_mw = float(p_mw_raw) if p_mw_raw is not None else 0.0
            q_mvar = float(q_mvar_raw) if q_mvar_raw is not None else 0.0

            # P–Q capability curve, setpoint mode, and kVA priority (Electrisim convention)
            try:
                p_mw, q_mvar, _, _ = resolve_storage_pq(element_data)
                note = storage_rating_warning(element_data)
                if note:
                    _opendss_warn(note)
            except Exception:
                pass
            # After the rating, as the load flow does.
            scaling = _element_scaling(element_data)
            p_mw, q_mvar = p_mw * scaling, q_mvar * scaling
            
            # Convert to kW and kVar (OpenDSS uses kW/kvar)
            p_kw = p_mw * 1000
            q_kvar = q_mvar * 1000

            # Determine OpenDSS State from dispatch power:
            #   pandapower p_mw < 0 → discharging/generating → State=DISCHARGING
            #   pandapower p_mw > 0 → charging/consuming    → State=CHARGING
            #   pandapower p_mw == 0 → idling               → State=IDLING
            # OpenDSS kW is generator convention: positive = discharging, negative = charging.
            if p_kw < 0:
                storage_state = 'DISCHARGING'
                kw_rated = abs(p_kw)
                kw_dispatch = abs(p_kw)
            elif p_kw > 0:
                storage_state = 'CHARGING'
                kw_rated = abs(p_kw)
                kw_dispatch = -abs(p_kw)
            else:
                storage_state = 'IDLING'
                kw_rated = float(element_data.get('sn_mva', 1) or 1) * 1000
                kw_dispatch = 0.0

            # Rated apparent power (kVA) from sn_mva
            sn_mva = float(element_data.get('sn_mva', 0) or 0)
            kva_rated = sn_mva * 1000 if sn_mva > 0 else kw_rated
                        
            try:
                # Negate q_kvar: Pandapower uses load convention (positive=absorbing),
                # OpenDSS Storage uses generator convention (positive=supplying)
                kvar_opendss = -q_kvar
                # Number of phases and connection type
                phases_raw = element_data.get('phases', 3)
                try:
                    phases = int(float(phases_raw)) if phases_raw is not None else 3
                    phases = max(1, min(3, phases))
                except (TypeError, ValueError):
                    phases = 3
                conn_raw = str(element_data.get('conn', 'wye')).lower()
                conn = 'delta' if conn_raw == 'delta' else 'wye'

                inv_mode = str(element_data.get('inv_control_mode', 'NONE')).upper()
                pf_suffix = ''
                if inv_mode == 'FIXED_PF':
                    pf_suffix = _opendss_storage_fixed_pf_suffix(element_data, storage_state)

                # Energy must be on the New command *before* State. OpenDSS default %stored=100;
                # applying kWhrated while full immediately forces CHARGING → IDLING
                # (terminal P = %IdlingkW of kWRated). A later %stored write does not restore charging.
                energy_suffix = ''
                max_e_mwh = element_data.get('max_e_mwh')
                kWhrated = 0.0
                if max_e_mwh is not None:
                    try:
                        kWhrated = float(max_e_mwh) * 1000  # MWh to kWh
                        if kWhrated > 0:
                            energy_suffix += f" kWhrated={kWhrated}"
                    except (TypeError, ValueError):
                        kWhrated = 0.0
                pct_stored = _storage_soc_percent(element_data)
                energy_suffix += f" %stored={pct_stored}"

                qcap_suffix = ''
                if _storage_qcap_truthy(element_data.get('reactive_capability_curve')):
                    lim = interp_storage_pq_limits(element_data, p_mw)
                    if lim is not None:
                        q_mi, q_ma = lim
                        # OpenDSS generator convention: kvarMax = max supplying, kvarMaxAbs = max absorbing
                        kvar_max_gen = max(0.0, -float(q_mi)) * 1000.0
                        kvar_max_abs = max(0.0, float(q_ma)) * 1000.0
                        if kvar_max_gen > 0:
                            qcap_suffix += f" kvarMax={kvar_max_gen}"
                        if kvar_max_abs > 0:
                            qcap_suffix += f" kvarMaxAbs={kvar_max_abs}"

                simple_cmd = (
                    f"New Storage.{element_name} phases={phases} Bus1={bus_name} kV={bus_voltage} "
                    f"conn={conn} "
                    f"kWRated={kw_rated} kVA={kva_rated}{energy_suffix} "
                    f"kW={kw_dispatch} kvar={kvar_opendss}{qcap_suffix} "
                    f"State={storage_state}{pf_suffix}"
                )
                
                # Append harmonic analysis spectrum if provided
                spectrum = element_data.get('spectrum', 'default')
                if spectrum and spectrum.lower() not in ('none', ''):
                    sl_sp = str(spectrum).strip().lower()
                    if sl_sp == 'linear':
                        lin_name = _sanitize_opendss_name(f"{element_name}_stor_linear")
                        if _create_spectrum_from_csv(dss, lin_name, SPECTRUM_LINEAR_UI_CSV, execute_dss_command):
                            simple_cmd += f" spectrum={lin_name}"
                        else:
                            simple_cmd += " spectrum=default"
                    else:
                        simple_cmd += f" spectrum={spectrum}"
                elif spectrum is not None and str(spectrum).strip().lower() == 'none':
                    simple_cmd += f" spectrum={_no_harmonics_spectrum(dss, execute_dss_command)}"
                
                execute_dss_command(simple_cmd)
                
                # Apply follow-up OpenDSS properties via Text.Command
                follow_up_cmds = []
                
                # soc_percent -> %stored (state of charge)
                follow_up_cmds.append(f'Storage.{element_name}.%stored={pct_stored}')
                
                # min_e_mwh / max_e_mwh -> %reserve (percent of rated kWh held in reserve)
                # Skip when pct_reserve >= 100% as that would block all discharge
                min_e_mwh = element_data.get('min_e_mwh')
                if min_e_mwh is not None and max_e_mwh is not None:
                    try:
                        min_e = float(min_e_mwh)
                        max_e = float(max_e_mwh)
                        if max_e > 0 and min_e >= 0 and min_e < max_e:
                            pct_reserve = (min_e / max_e) * 100
                            follow_up_cmds.append(f'Storage.{element_name}.%reserve={pct_reserve}')
                    except (TypeError, ValueError):
                        pass
                
                # OpenDSS-specific: %Charge, %Discharge (percent of rated kW)
                pct_charge = element_data.get('pct_charge')
                if pct_charge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%Charge={float(pct_charge)}')
                    except (TypeError, ValueError):
                        pass
                
                pct_discharge = element_data.get('pct_discharge')
                if pct_discharge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%Discharge={float(pct_discharge)}')
                    except (TypeError, ValueError):
                        pass
                
                # OpenDSS-specific: %EffCharge, %EffDischarge
                pct_eff_charge = element_data.get('pct_eff_charge')
                if pct_eff_charge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%EffCharge={float(pct_eff_charge)}')
                    except (TypeError, ValueError):
                        pass
                
                pct_eff_discharge = element_data.get('pct_eff_discharge')
                if pct_eff_discharge is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%EffDischarge={float(pct_eff_discharge)}')
                    except (TypeError, ValueError):
                        pass

                # OpenDSS-specific: %IdlingkW, %IdlingkVar (self-depletion + auxiliary loads)
                pct_idling_kw = element_data.get('pct_idling_kw')
                if pct_idling_kw is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%IdlingkW={float(pct_idling_kw)}')
                    except (TypeError, ValueError):
                        pass

                pct_idling_kvar = element_data.get('pct_idling_kvar')
                if pct_idling_kvar is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.%Idlingkvar={float(pct_idling_kvar)}')
                    except (TypeError, ValueError):
                        pass

                # OpenDSS-specific: DischargeTrigger, ChargeTrigger
                discharge_trigger = element_data.get('discharge_trigger')
                if discharge_trigger is not None:
                    try:
                        val = float(discharge_trigger)
                        if val != 0.0:
                            follow_up_cmds.append(f'Storage.{element_name}.DischargeTrigger={val}')
                    except (TypeError, ValueError):
                        pass

                charge_trigger = element_data.get('charge_trigger')
                if charge_trigger is not None:
                    try:
                        val = float(charge_trigger)
                        if val != 0.0:
                            follow_up_cmds.append(f'Storage.{element_name}.ChargeTrigger={val}')
                    except (TypeError, ValueError):
                        pass

                # OpenDSS-specific: TimeChargeTrig (fractional hours; -1 disables)
                time_charge_trig = element_data.get('time_charge_trig')
                if time_charge_trig is not None:
                    try:
                        follow_up_cmds.append(f'Storage.{element_name}.TimeChargeTrig={float(time_charge_trig)}')
                    except (TypeError, ValueError):
                        pass

                # Snapshot dispatch: re-assert State/kW after energy and DispMode writes.
                # OpenDSS default %stored=100; CHARGING a full battery becomes IDLING at
                # %IdlingkW (typically 1% of kWRated). A later %stored write does not restore charging.
                if p_kw == 0:
                    state = element_data.get('state')
                    if state and str(state).upper() in ('IDLING', 'CHARGING', 'DISCHARGING'):
                        follow_up_cmds.append(f'Storage.{element_name}.State={str(state).upper()}')
                
                # OpenDSS-specific: DispMode (DEFAULT, FOLLOW, EXTERNAL, LOADLEVEL, PRICE)
                disp_mode = element_data.get('disp_mode')
                if disp_mode and str(disp_mode).upper() in ('DEFAULT', 'FOLLOW', 'EXTERNAL', 'LOADLEVEL', 'PRICE'):
                    follow_up_cmds.append(f'Storage.{element_name}.DispMode={str(disp_mode).upper()}')
                watt_priority_raw = element_data.get('watt_priority')
                if watt_priority_raw is not None and str(watt_priority_raw).lower() in ('true', '1', 'yes'):
                    follow_up_cmds.append(f'Storage.{element_name}.WattPriority=yes')
                if p_kw != 0:
                    follow_up_cmds.append(f'Storage.{element_name}.State={storage_state}')
                    follow_up_cmds.append(f'Storage.{element_name}.kW={kw_dispatch}')
                
                for cmd in follow_up_cmds:
                    if execute_dss_command:
                        execute_dss_command(cmd)
                    else:
                        dss.Text.Command(cmd)

                _opendss_storage_dispatch[element_name] = {
                    'p_mw': p_mw,
                    'state': storage_state,
                    'kw_rated': kw_rated,
                    'pct_idling_kw': float(element_data.get('pct_idling_kw') or 1),
                    'user_name': str(element_data.get('userFriendlyName') or element_data.get('name') or element_name),
                }
                
                # InvControl for voltage-dependent inverter modes (Q-V droop, Watt-PF, ...)
                try:
                    create_invcontrol_for_der(
                        dss, 'Storage', element_name, element_data, execute_dss_command)
                except Exception as inv_err:
                    print(f"[OpenDSS] InvControl for {element_name} failed: {inv_err}")

                if p_kw != 0:
                    _st_cmd = f'Storage.{element_name}.State={storage_state}'
                    _kw_cmd = f'Storage.{element_name}.kW={kw_dispatch}'
                    if execute_dss_command:
                        execute_dss_command(_st_cmd)
                        execute_dss_command(_kw_cmd)
                    else:
                        dss.Text.Command(_st_cmd)
                        dss.Text.Command(_kw_cmd)
                
                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'Storage.{element_name}.enabled=no'
                    print(f"[OpenDSS] {cmd}")
                    dss.Text.Command(cmd)
       
                
                StoragesDict[element_name] = element_name
                StoragesDictId[element_name] = element_id
                created_elements.add(element_name)
                
            except Exception as e:
                pass
        else:
            pass
    else:
        pass
def create_pvsystem_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, PVSystemsDict, PVSystemsDictId, created_elements, execute_dss_command=None):
    """Create a PVSystem element in OpenDSS with comprehensive parameter support"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)

        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to PV system '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)

        if bus_voltage is not None:
            # Extract ONLY VALIDATED PVSystem parameters from frontend data
            # These parameters are confirmed to work in OpenDSS
            
            # Basic required parameters
            irradiance_raw = element_data.get('irradiance')
            pmpp_raw = element_data.get('pmpp')
            temperature_raw = element_data.get('temperature')
            phases_raw = element_data.get('phases')
            kv_raw = element_data.get('kv')
            
            # Power parameters
            pf_raw = element_data.get('pf')
            kvar_raw = element_data.get('kvar')
            kva_raw = element_data.get('kva')
            
            # Cut-in/Cut-out parameters (frontend sends as per-unit 0.1, needs to be converted to percentage 10%)
            cutin_raw = element_data.get('cutin')
            cutout_raw = element_data.get('cutout')

            # Convert basic parameters with defaults
            irradiance = float(irradiance_raw) if irradiance_raw is not None else 1.0
            pmpp = float(pmpp_raw) if pmpp_raw is not None else 100.0  # kW
            temperature = float(temperature_raw) if temperature_raw is not None else 25.0
            phases = int(phases_raw) if phases_raw is not None else 3
            kv = float(kv_raw) if kv_raw is not None else float(bus_voltage)
            pf = float(pf_raw) if pf_raw is not None else 1.0
            kvar = float(kvar_raw) if kvar_raw is not None else 0.0
            kva = float(kva_raw) if kva_raw is not None else pmpp * 1.2  # Default 20% above Pmpp

            try:
                # Create PVSystem command string with ONLY VALIDATED OpenDSS parameters
                # Based on OpenDSS documentation and user validation
                pv_cmd = f"New PVSystem.{element_name} phases={phases} Bus1={bus_name} kV={kv} irradiance={irradiance} Pmpp={pmpp} Temperature={temperature}"
                
     
                
                # Add power parameters (VALIDATED - these work in OpenDSS)
                if pf_raw is not None:
                    pv_cmd += f" pf={pf}"
                if kvar_raw is not None:
                    pv_cmd += f" kvar={kvar}"
                if kva_raw is not None:
                    pv_cmd += f" kVA={kva}"
                
                # Add cut-in/cut-out (VALIDATED - frontend sends as per-unit, OpenDSS expects percentage)
                if cutin_raw is not None:
                    cutin_percent = float(cutin_raw) * 100  # Convert 0.1 to 10%
                    pv_cmd += f" %Cutin={cutin_percent}"
                if cutout_raw is not None:
                    cutout_percent = float(cutout_raw) * 100  # Convert 0.1 to 10%
                    pv_cmd += f" %Cutout={cutout_percent}"

                # Safe advanced OpenDSS PVSystem parameters
                kvarmax_raw = element_data.get('kvarmax')
                kvarmaxabs_raw = element_data.get('kvarmaxabs')
                pct_pmpp_raw = element_data.get('pmpp_percent')
                if kvarmax_raw is not None:
                    try:
                        pv_cmd += f" kvarMax={float(kvarmax_raw)}"
                    except (TypeError, ValueError):
                        pass
                if kvarmaxabs_raw is not None:
                    try:
                        pv_cmd += f" kvarMaxAbs={float(kvarmaxabs_raw)}"
                    except (TypeError, ValueError):
                        pass
                if pct_pmpp_raw is not None:
                    try:
                        pct_pmpp = float(pct_pmpp_raw)
                        # Frontend may send 0-1 or 0-100
                        if pct_pmpp <= 1.0:
                            pct_pmpp *= 100.0
                        pv_cmd += f" %Pmpp={pct_pmpp}"
                    except (TypeError, ValueError):
                        pass

                # Harmonic analysis property
                spec_name = _sanitize_opendss_name(f"harm_pv_{element_name}")
                spectrum_resolved = _resolve_named_spectrum_for_element(
                    dss, element_data, 'default', spec_name, execute_dss_command)
                if spectrum_resolved:
                    pv_cmd += f" spectrum={spectrum_resolved}"

                execute_dss_command(pv_cmd)

                # InvControl for PVSystem (Volt-VAR / Volt-Watt / Watt-PF / ...)
                try:
                    create_invcontrol_for_der(
                        dss, 'PVSystem', element_name, element_data, execute_dss_command)
                except Exception as inv_err:
                    print(f"[OpenDSS] InvControl for PVSystem {element_name} failed: {inv_err}")

                # Handle in_service status AFTER creating the element
                in_service = element_data.get('in_service', True)
                
                # Convert to boolean for comparison
                is_in_service = True
                if isinstance(in_service, bool):
                    is_in_service = in_service
                elif isinstance(in_service, str):
                    is_in_service = in_service.lower() not in ['false', 'no', '0']
                elif in_service in [0, None]:
                    is_in_service = False
                
                if not is_in_service:
                    cmd = f'PVSystem.{element_name}.enabled=no'
                    print(f"[OpenDSS] {cmd}")
                    dss.Text.Command(cmd)

                PVSystemsDict[element_name] = element_name
                PVSystemsDictId[element_name] = element_id
                created_elements.add(element_name)

            except Exception as e:
                pass
        else:
            pass
    else:
        pass
def create_external_grid_element(dss, element_data, element_name, element_id, BusbarsDictVoltage, BusbarsDictConnectionToName, created_elements, execute_dss_command=None):
    """Create an external grid element in OpenDSS"""
    
    # Check for duplicates - skip if already created
    if element_name in created_elements:
        return
    
    bus_connection = element_data.get('bus')
    if bus_connection:
        # Frontend now sends bus names in the correct format (mxCell_126)
        bus_connection_backend = bus_connection
        if bus_connection_backend in BusbarsDictConnectionToName:
            bus_name = BusbarsDictConnectionToName[bus_connection_backend]
        else:
            bus_name = _sanitize_opendss_name(bus_connection_backend)
        bus_voltage = BusbarsDictVoltage.get(bus_name)        
     
        # Validate voltage is available
        if bus_voltage is None:
            error_msg = (
                f"Missing voltage information for bus '{bus_name}' connected to external grid '{element_name}'.\n\n"
                f"Please set the 'vn_kv' (nominal voltage) attribute for the bus element.\n\n"
                f"Available buses with voltage: {list(BusbarsDictVoltage.keys())}"
            )
            raise ValueError(error_msg)
     
        # Get external grid parameters
        vm_pu_raw = element_data.get('vm_pu')
        
        # Convert to float
        vm_pu = float(vm_pu_raw)
        
        # Validate and auto-correct vm_pu (OpenDSS Vsource 'pu' parameter)
        if vm_pu == 0:
            vm_pu = 1.0
            print(f"WARNING: External Grid '{element_name}' had vm_pu=0, auto-corrected to 1.0 p.u.")
        elif vm_pu > 1.5 and bus_voltage is not None and float(bus_voltage) > 0:
            corrected_vm_pu = vm_pu / float(bus_voltage)
            print(f"WARNING: External Grid '{element_name}' has vm_pu={vm_pu}, "
                  f"which is unreasonably high. Auto-correcting to {corrected_vm_pu:.4f} p.u.")
            vm_pu = corrected_vm_pu
        
        mode, imp_suffix, mvasc3 = _ext_grid_vsource_impedance(element_data, bus_voltage)
        
        try:
            # Build spectrum parameter if provided (named spectrum or custom CSV -> New Spectrum.*)
            spec_name = _sanitize_opendss_name(f"harm_vsrc_{element_name}")
            spectrum_resolved = _resolve_named_spectrum_for_element(
                dss, element_data, 'defaultvsource', spec_name, execute_dss_command)
            spectrum_suffix = ''
            if spectrum_resolved:
                spectrum_suffix = f" spectrum={spectrum_resolved}"

            imp_part = imp_suffix if imp_suffix else (f" mvasc3={mvasc3}" if mvasc3 else '')
            
            if 'circuit_source_configured' not in created_elements:
                # First external grid: configure the default Circuit source directly.
                # When 'New Circuit' is called, OpenDSS creates a default Vsource named
                # "source" at bus "sourcebus". Instead of disabling it and creating a
                # separate Vsource, we edit it with the first external grid's parameters.
                # This is cleaner and follows the standard OpenDSS pattern where the
                # Circuit source IS the main grid connection.
                edit_cmd = (f"Edit Vsource.source Bus1={bus_name} basekv={bus_voltage} "
                            f"pu={vm_pu} Phases=3 angle=0{imp_part}{spectrum_suffix}")
                execute_dss_command(edit_cmd)
                created_elements.add('circuit_source_configured')
                # Track which element name maps to the circuit source for result retrieval
                created_elements.add(f'circuit_source_element:{element_name}')
            else:
                # Additional external grids: create a new Vsource element
                external_grid_cmd = (f"New Vsource.{element_name} Bus1={bus_name} basekv={bus_voltage} "
                                     f"pu={vm_pu} Phases=3 angle=0{imp_part}{spectrum_suffix}")
                execute_dss_command(external_grid_cmd)
            
            # Handle in_service status AFTER creating the element
            in_service = element_data.get('in_service', True)
            
            # Convert to boolean for comparison
            is_in_service = True
            if isinstance(in_service, bool):
                is_in_service = in_service
            elif isinstance(in_service, str):
                is_in_service = in_service.lower() not in ['false', 'no', '0']
            elif in_service in [0, None]:
                is_in_service = False
            
            if not is_in_service:
                # For the first external grid (mapped to source), we edit it
                if 'circuit_source_element:' + element_name in created_elements:
                    cmd = 'Vsource.source.enabled=no'
                    print(f"[OpenDSS] {cmd}")
                    dss.Text.Command(cmd)
                else:
                    # For additional external grids
                    cmd = f'Vsource.{element_name}.enabled=no'
                    print(f"[OpenDSS] {cmd}")
                    dss.Text.Command(cmd)
            
            created_elements.add(element_name)
            
        except Exception as e:
            pass
    else:
        pass


def _opendss_seq_mean_abs(arr):
    """Mean magnitude from OpenDSS Isc()/Voc() (flat re/im, complex seq, or numpy)."""
    if arr is None:
        return 0.0
    try:
        seq = list(arr)
    except TypeError:
        return 0.0
    if not seq:
        return 0.0
    mags = []
    first = seq[0]
    if hasattr(first, 'real') and hasattr(first, 'imag') and not isinstance(first, (int, float)):
        for x in seq:
            try:
                mags.append(abs(complex(float(x.real), float(x.imag))))
            except (TypeError, ValueError):
                break
    elif hasattr(first, '__len__') and not isinstance(first, (str, bytes)):
        for x in seq:
            try:
                mags.append(abs(complex(float(x[0]), float(x[1]))))
            except (TypeError, ValueError, IndexError):
                break
    else:
        for i in range(0, len(seq) - 1, 2):
            try:
                mags.append(abs(complex(float(seq[i]), float(seq[i + 1]))))
            except (TypeError, ValueError):
                break
    if not mags:
        return 0.0
    return sum(mags) / len(mags)


def _opendss_parse_zsc1(zsc1):
    rk_ohm, xk_ohm = 0.0, 0.0
    if zsc1 is None:
        return rk_ohm, xk_ohm
    try:
        if hasattr(zsc1, 'real') and hasattr(zsc1, 'imag') and not hasattr(zsc1, '__len__'):
            return float(zsc1.real), float(zsc1.imag)
        if hasattr(zsc1, '__len__') and len(zsc1) >= 1:
            a0 = zsc1[0]
            if hasattr(a0, 'real') and hasattr(a0, 'imag') and not isinstance(a0, (int, float)):
                return float(a0.real), float(a0.imag)
            if len(zsc1) >= 2:
                return float(a0), float(zsc1[1])
        if hasattr(zsc1, 'real') and hasattr(zsc1, 'imag'):
            return float(zsc1.real), float(zsc1.imag)
    except (TypeError, ValueError, IndexError):
        pass
    return rk_ohm, xk_ohm


def _opendss_run_fault_study_solves(execute_dss_command):
    """Snapshot (Normal) then FaultStudy. A second FaultStudy solve is required on many
    OpenDSSDirect builds: the first Solve after Clear / another study leaves Isc/Zsc empty.
    """
    try:
        execute_dss_command('set ControlMode=OFF')
        execute_dss_command('set Algorithm=Normal')
        execute_dss_command('set MaxIterations=100')
        execute_dss_command('set Mode=Snapshot')
        execute_dss_command('solve')
        print(f"[OpenDSS SC] Snapshot Converged={getattr(dss.Solution, 'Converged', lambda: None)()}")
        try:
            execute_dss_command('calcv')
        except Exception:
            pass
    except Exception as e:
        print(f"[OpenDSS SC] Snapshot solve exception: {e}")
    try:
        execute_dss_command('set Mode=FaultStudy')
        execute_dss_command('solve')
        # Second solve: after Clear / another study, the first FaultStudy often
        # leaves Isc()/Zsc1() empty; the next Solve populates them.
        execute_dss_command('solve')
        print(f"[OpenDSS SC] FaultStudy Mode={dss.Solution.Mode()} "
              f"Converged={getattr(dss.Solution, 'Converged', lambda: None)()}")
    except Exception as e1:
        try:
            dss.Solution.Mode(4)
            dss.Solution.Solve()
            dss.Solution.Solve()
        except Exception as e2:
            raise RuntimeError(f"Fault study solve failed: {e1}; {e2}") from e2


def _opendss_read_bus_sc(dss_mod, kappa=1.8, vn_kv_ll=None):
    """ikss_ka, ip_ka, ith_ka, rk_ohm, xk_ohm for the active bus.

    Cold OpenDSS FaultStudy often returns Isc≈0 (Voc≈0) and the wrong kVBase on
    LV buses. Prefer Isc when it is at least 1 A; otherwise Ikss = Vln / |Zsc1|
    using the diagram Un when OpenDSS kVBase is missing or on the wrong winding.
    """
    ikss_ka = 0.0
    try:
        ikss_ka = _opendss_seq_mean_abs(dss_mod.Bus.Isc()) / 1000.0
    except Exception:
        pass
    if not math.isfinite(ikss_ka) or ikss_ka < _ISC_KA_FLOOR:
        ikss_ka = 0.0
        if hasattr(dss_mod.Bus, 'ZscRefresh'):
            try:
                dss_mod.Bus.ZscRefresh()
                ikss_ka = _opendss_seq_mean_abs(dss_mod.Bus.Isc()) / 1000.0
            except Exception:
                ikss_ka = 0.0
        if not math.isfinite(ikss_ka) or ikss_ka < _ISC_KA_FLOOR:
            ikss_ka = 0.0

    rk_ohm, xk_ohm = 0.0, 0.0
    try:
        rk_ohm, xk_ohm = _opendss_parse_zsc1(dss_mod.Bus.Zsc1())
    except Exception:
        pass
    if not math.isfinite(rk_ohm):
        rk_ohm = 0.0
    if not math.isfinite(xk_ohm):
        xk_ohm = 0.0

    kv_ln = 0.0
    try:
        kv_ln = float(dss_mod.Bus.kVBase() or 0)
    except Exception:
        kv_ln = 0.0
    if not math.isfinite(kv_ln):
        kv_ln = 0.0
    expected_ln = 0.0
    try:
        if vn_kv_ll is not None and float(vn_kv_ll) > 0:
            expected_ln = float(vn_kv_ll) / math.sqrt(3.0)
    except (TypeError, ValueError):
        expected_ln = 0.0
    if expected_ln > 0 and (kv_ln <= 0 or abs(kv_ln - expected_ln) / expected_ln > 0.25):
        kv_ln = expected_ln

    z_mag = math.sqrt(rk_ohm * rk_ohm + xk_ohm * xk_ohm)
    if ikss_ka < _ISC_KA_FLOOR and z_mag > 0:
        v_ln = 0.0
        try:
            v_ln = _opendss_seq_mean_abs(dss_mod.Bus.Voc())
        except Exception:
            pass
        if not math.isfinite(v_ln) or v_ln < 1.0:
            v_ln = kv_ln * 1000.0 if kv_ln > 0 else 0.0
        if v_ln > 0:
            ikss_ka = (v_ln / z_mag) / 1000.0
            if not math.isfinite(ikss_ka):
                ikss_ka = 0.0

    ip_ka = kappa * math.sqrt(2) * ikss_ka if ikss_ka else 0.0
    return ikss_ka, ip_ka, ikss_ka, rk_ohm, xk_ohm


def _opendss_complex_list(arr):
    """An OpenDSS complex array (flat re, im, re, im ... or complex) as complex numbers."""
    try:
        seq = list(arr) if arr is not None else []
    except TypeError:
        return []
    if seq and isinstance(seq[0], complex):
        return [complex(v) for v in seq]
    return [complex(float(seq[i]), float(seq[i + 1])) for i in range(0, len(seq) - 1, 2)]


def _opendss_unbalanced_fault_ka(dss_mod, fault_type, vn_kv_ll):
    """
    The active bus's bolted two-phase ('2ph', clear of earth) or single-phase to earth ('1ph') fault current in kA,
    from its open-circuit voltages and short-circuit impedance matrix, on the phase or pair that draws most. A bus
    without the phases for it draws none. The study returned the three-phase current for both.
    """
    def read():
        nodes = [int(k) for k in (dss_mod.Bus.Nodes() or [])]
        return nodes, _opendss_complex_list(dss_mod.Bus.ZscMatrix()), _opendss_complex_list(dss_mod.Bus.Voc())

    nodes, z, v = read()
    if len(z) != len(nodes) ** 2 or not any(abs(k) > 0 for k in z):
        dss_mod.Bus.ZscRefresh()
        nodes, z, v = read()
    n = len(nodes)
    if not n or len(z) != n * n:
        return 0.0
    try:
        v_ln = float(vn_kv_ll) * 1000.0 / math.sqrt(3.0)
    except (TypeError, ValueError):
        v_ln = 0.0
    if v_ln <= 0:
        v_ln = float(dss_mod.Bus.kVBase() or 0) * 1000.0
    if len(v) != n or max(abs(k) for k in v) < 1.0:      # a cold fault study leaves Voc empty
        v = [cmath.rect(v_ln, -2 * math.pi / 3 * (node - 1)) for node in nodes]
    phases = [i for i, node in enumerate(nodes) if node in (1, 2, 3)]
    if fault_type == '1ph':
        loops = [(abs(v[i]), abs(z[i * n + i])) for i in phases]
    else:
        loops = [(abs(v[i] - v[j]), abs(z[i * n + i] + z[j * n + j] - z[i * n + j] - z[j * n + i]))
                 for k, i in enumerate(phases) for j in phases[k + 1:]]
    amps = [u / zz for u, zz in loops if zz > 0 and math.isfinite(u) and math.isfinite(zz)]
    return max(amps) / 1000.0 if amps else 0.0


def _opendss_set_grid_zero_sequence(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName, circuit_source,
                                    execute_dss_command):
    """
    Each external grid's zero-sequence impedance from the X0/X and R0/X0 entered on it, as the IEC study takes it,
    for an earth fault. The load flow's own is Un^2 / s_sc_min_mva, whatever X0/X is.
    """
    for elem in in_data.values():
        if not isinstance(elem, dict) or not str(elem.get('typ', '')).startswith('External Grid'):
            continue
        x0x, r0x0 = _opendss_float(elem.get('x0x_max')), _opendss_float(elem.get('r0x0_max'))
        name = _sanitize_opendss_name(elem.get('name', ''))
        bus = BusbarsDictConnectionToName.get(elem.get('bus')) or _sanitize_opendss_name(elem.get('bus', ''))
        thev = _thevenin_impedance_ohm(BusbarsDictVoltage.get(bus) or 0, _opendss_float(elem.get('s_sc_max_mva')) or 10000.0,
                                       _opendss_float(elem.get('rx_max')))
        if x0x <= 0 or thev is None:
            continue
        r1, x1 = thev[:2]
        x0 = x0x * x1
        source = 'source' if name == circuit_source else name
        execute_dss_command(f'Edit Vsource.{source} R1={r1:.6f} X1={x1:.6f} R0={r0x0 * x0:.6f} X0={x0:.6f}')


def _opendss_line_z0_note(in_data):
    """The note naming the lines with no zero-sequence data of their own, as in the IEC and ANSI studies, or None."""
    from pandapower_electrisim import line_z0_placeholder_note
    rows = []
    for elem in in_data.values():
        if (not isinstance(elem, dict) or not re.fullmatch(r'Line\d*', str(elem.get('typ', '')).strip())
                or str(elem.get('in_service', True)).strip().lower() in ('false', 'no', '0')):
            continue
        given = [str(elem.get(k) if elem.get(k) is not None else '').strip() for k in ('r0_ohm_per_km', 'x0_ohm_per_km')]
        rows.append((str(elem.get('userFriendlyName') or elem.get('name', '')),
                     _opendss_float(elem.get('r_ohm_per_km')), _opendss_float(elem.get('x_ohm_per_km')),
                     _opendss_float(given[0]), _opendss_float(given[1]), '' in given))
    return line_z0_placeholder_note(rows, "OpenDSS's own default")


def _opendss_any_bus_isc_ready(dss_mod, min_amp=1.0):
    """True when FaultStudy actually filled Isc (not milliamps from Voc≈0)."""
    try:
        names = dss_mod.Circuit.AllBusNames() or []
    except Exception:
        return False
    for name in names:
        if str(name).lower() in ('sourcebus', 'source'):
            continue
        try:
            dss_mod.Circuit.SetActiveBus(name)
            mag = _opendss_seq_mean_abs(dss_mod.Bus.Isc())
            if math.isfinite(mag) and mag >= min_amp:
                return True
        except Exception:
            continue
    return False


def shortcircuit(in_data, frequency=50, fault_type='3ph', export_open_dss_results=False, export_commands=False,
                 fault_bus_mode='all', fault_bus_ids=None, fault_bus_names=None):
    """OpenDSS fault study / short circuit analysis.

    Builds the circuit from in_data (same as powerflow), sets Solution.Mode to FaultStudy,
    solves, and returns bus short circuit results in the same format as Pandapower
    (busbars with ikss_ka, ip_ka, ith_ka, rk_ohm, xk_ohm) for frontend compatibility.

    Reference: https://opendss.epri.com/OpenDSSFaultStudyMode.html
    OpenDSSDirect.py: dss.Solution.Mode(4) for FaultStudy, dss.Bus.Isc(), dss.Bus.Zsc1()
    """
    opendss_commands = []

    def execute_dss_command(command):
        print(f"[OpenDSS] {command}")  # Log all commands
        dss.Text.Command(command)
        if export_open_dss_results or export_commands:
            opendss_commands.append(command)

    fault_type = fault_type if fault_type in ('3ph', '2ph', '1ph') else '3ph'
    _reset_opendss_warnings()
    f = int(frequency) if frequency else 50
    ext_scan = _prescan_external_grid(in_data)
    kappa = 1.8  # Peak current factor for ip_ka = kappa * sqrt(2) * ikss_ka

    bus_name_to_graph_id = {}
    for key in in_data:
        try:
            elem = in_data[key]
            if elem and isinstance(elem, dict) and _opendss_is_ac_bus_typ(elem.get('typ', '')) and elem.get('name') and elem.get('id') is not None:
                bus_name_to_graph_id[str(elem.get('name')).replace('#', '_')] = str(elem.get('id'))
        except (TypeError, AttributeError):
            continue

    BusbarsDict = {}
    BusbarsDictVoltage = {}
    BusbarsDictConnectionToName = {}

    def _collect_bus_sc():
        collected = []
        processed_buses = set()
        try:
            all_bus_names = dss.Circuit.AllBusNames()
            print(f"[OpenDSS SC] Total buses in circuit: {len(all_bus_names) if all_bus_names else 0}")
            for bus_name_from_list in all_bus_names or []:
                dss.Circuit.SetActiveBus(bus_name_from_list)
                actual_bus_name = dss.Bus.Name()
                if actual_bus_name.lower() in ['sourcebus', 'source'] or bus_name_from_list.lower() in ['sourcebus', 'source']:
                    continue

                matched_bus_id = None
                bus_number = None
                for key, value in BusbarsDict.items():
                    if key.lower() == actual_bus_name.lower():
                        matched_bus_id = key
                        bus_number = value
                        break
                if not matched_bus_id or bus_number in processed_buses:
                    continue
                processed_buses.add(bus_number)

                frontend_bus_id = bus_name_to_graph_id.get(matched_bus_id) or matched_bus_id.replace('_', '#')
                frontend_bus_name = BusbarsDictConnectionToName.get(matched_bus_id, matched_bus_id).replace('_', '#')
                try:
                    vn_kv_ll = BusbarsDictVoltage.get(matched_bus_id)
                    ikss_ka, ip_ka, ith_ka, rk_ohm, xk_ohm = _opendss_read_bus_sc(
                        dss, kappa, vn_kv_ll)
                    if fault_type != '3ph':
                        ikss_ka = _opendss_unbalanced_fault_ka(dss, fault_type, vn_kv_ll)
                        ip_ka, ith_ka = kappa * math.sqrt(2) * ikss_ka, ikss_ka
                    print(f"[OpenDSS SC] Bus {actual_bus_name}: ikss_ka={ikss_ka:.6f} "
                          f"rk={rk_ohm:.6f} xk={xk_ohm:.6f}")
                    collected.append(BusbarScOut(
                        name=frontend_bus_name,
                        id=frontend_bus_id,
                        ikss_ka=round(ikss_ka, 6),
                        ip_ka=round(ip_ka, 6),
                        ith_ka=round(ith_ka, 6),
                        rk_ohm=round(rk_ohm, 6),
                        xk_ohm=round(xk_ohm, 6)
                    ))
                except Exception as e:
                    print(f"[OpenDSS SC] Bus {actual_bus_name} read failed: {e}")
                    collected.append(BusbarScOut(
                        name=frontend_bus_name,
                        id=frontend_bus_id,
                        ikss_ka=0.0,
                        ip_ka=0.0,
                        ith_ka=0.0,
                        rk_ohm=0.0,
                        xk_ohm=0.0
                    ))
        except Exception as e:
            print(f"[OpenDSS SC] Bus collection failed: {e}")
            for bus_name in BusbarsDictConnectionToName.keys():
                frontend_bus_name = bus_name.replace('_', '#')
                frontend_bus_id = bus_name_to_graph_id.get(bus_name) or bus_name.replace('_', '#')
                collected.append(BusbarScOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    ikss_ka=0.0,
                    ip_ka=0.0,
                    ith_ka=0.0,
                    rk_ohm=0.0,
                    xk_ohm=0.0
                ))
        return collected

    with _opendss_engine_lock:
        busbarList = []
        for attempt in (1, 2):
            opendss_commands.clear()
            try:
                dss.Basic.ClearAll()
            except Exception:
                pass
            execute_dss_command('clear')
            # Before the circuit, whose source takes the frequency set then: after it, the first run gave 0 V.
            execute_dss_command(f'set DefaultBaseFrequency={f}')
            execute_dss_command(_new_circuit_command(ext_scan))

            try:
                BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(
                    in_data, dss, export_commands, opendss_commands)
                (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
                 Transformers3WDict, Transformers3WDictId,
                 ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
                 StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
                 _circuit_source) = create_other_elements(
                    in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName,
                    export_commands, opendss_commands, execute_dss_command, generator_conn='wye')
                if fault_type == '1ph':
                    _opendss_set_grid_zero_sequence(in_data, BusbarsDictVoltage, BusbarsDictConnectionToName,
                                                    _circuit_source, execute_dss_command)
            except ValueError as ve:
                return json.dumps({"error": str(ve)})
            except Exception as e:
                return json.dumps({"error": f"Error creating network elements: {str(e)}"})

            try:
                vb_list = _collect_voltage_bases_from_in_data(in_data, BusbarsDictVoltage)
                if vb_list:
                    execute_dss_command('set voltagebases=[' + ','.join(str(v) for v in vb_list) + ']')
                print("[OpenDSS] calcv")
                dss.Text.Command('calcv')
            except Exception:
                pass

            # Snapshot then FaultStudy twice. A cold multi-winding circuit still leaves
            # Voc=0 / Isc≈0; the next full rebuild in this process fills them.
            try:
                _opendss_run_fault_study_solves(execute_dss_command)
            except RuntimeError as e:
                return json.dumps({"error": str(e)})

            BusbarsDict = {}
            nBusbar = 0
            for bus_id in BusbarsDictConnectionToName.keys():
                BusbarsDict[bus_id] = nBusbar
                nBusbar += 1

            isc_ready = _opendss_any_bus_isc_ready(dss)
            print(f"[OpenDSS SC] attempt {attempt} Isc populated={isc_ready}")
            if not isc_ready and attempt == 1:
                print("[OpenDSS SC] Cold FaultStudy left Voc/Isc empty — rebuilding circuit")
                continue

            busbarList = _collect_bus_sc()
            break

    sc_params = {
        "fault_bus_mode": fault_bus_mode,
        "fault_bus_ids": fault_bus_ids or [],
        "fault_bus_names": fault_bus_names or [],
    }
    mode = normalize_fault_bus_mode(sc_params)
    bus_rows = [vars(b) for b in busbarList]
    if mode == "selection":
        if not collect_fault_bus_refs(sc_params):
            raise ValueError(
                "Fault location is User Selection, but no busbars were selected. "
                "Select one or more busbars on the diagram or in the Short Circuit dialog."
            )
        bus_rows = filter_bus_result_rows(bus_rows, sc_params)
        if not bus_rows:
            raise ValueError(
                "Fault location is User Selection, but none of the selected busbars "
                "could be matched to the OpenDSS circuit."
            )

    result = {
        "busbars": bus_rows,
        "study": "shortcircuit",
        "engine": "opendss",
        "study_params": {
            "fault_type": fault_type,
            "fault_bus_mode": mode,
            "fault_bus_ids": collect_fault_bus_refs(sc_params) if mode == "selection" else [],
            "fault_bus_names": list(sc_params.get("fault_bus_names") or []) if mode == "selection" else [],
            "frequency_hz": f,
            "standard": "opendss_fault_study",
        },
    }
    z0_note = _opendss_line_z0_note(in_data) if fault_type == '1ph' else None
    if z0_note:
        _opendss_warn(z0_note)
    if _opendss_warnings:
        result["warnings"] = list(_opendss_warnings)
    if export_commands and opendss_commands:
        result["opendss_commands"] = '\n'.join(opendss_commands)
    return json.dumps(result, separators=(',', ':'))


def _opendss_has_power_injections(LoadsDict, GeneratorsDict, StoragesDict, PVSystemsDict):
    """Return True when the model has loads, generators, storage, or PV that should draw/inject power."""
    return bool(LoadsDict or GeneratorsDict or StoragesDict or PVSystemsDict)


def _opendss_total_power_is_zero(total_power, threshold_kw=0.01):
    """Return True when circuit total power is effectively zero (OpenDSS first-solve quirk)."""
    try:
        p_kw = float(total_power[0])
        q_kvar = float(total_power[1])
    except (TypeError, IndexError, ValueError):
        return True
    return abs(p_kw) < threshold_kw and abs(q_kvar) < threshold_kw


def _monte_carlo_percentile(values, percentile):
    """Return a linear-interpolated percentile without adding a NumPy dependency."""
    values = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _monte_carlo_labels(in_data):
    """Element name (as OpenDSS knows it, lower case) -> the diagram's label."""
    labels = {}
    for element in in_data.values():
        if isinstance(element, dict) and element.get('name') and element.get('userFriendlyName'):
            labels[_sanitize_opendss_name(element['name']).lower()] = str(element['userFriendlyName'])
            labels[str(element['name']).lower()] = str(element['userFriendlyName'])
    return labels


class _MonteCarloSnapshotFailed(Exception):
    """The snapshot Monte Carlo sampling starts from did not converge; try the next plan."""


def _capture_monte_carlo_sample(BusbarsDictConnectionToName, LinesDict, LinesDictId, in_data):
    """Capture one native OpenDSS Monte Carlo solve result."""
    buses = {}
    lines = {}
    # Reported by the diagram's labels; they read "mxCell_426".
    labels = _monte_carlo_labels(in_data)
    try:
        for bus_name in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(bus_name)
            actual_name = dss.Bus.Name()
            bus_id = next((key for key in BusbarsDictConnectionToName
                           if key.lower() == actual_name.lower()), None)
            if not bus_id:
                continue
            pu_values = dss.Bus.puVmagAngle()
            magnitudes = [float(pu_values[index]) for index in range(0, len(pu_values), 2)
                          if math.isfinite(float(pu_values[index]))]
            if magnitudes:
                cell = BusbarsDictConnectionToName[bus_id]
                buses[bus_id] = {
                    'id': bus_id,
                    'name': labels.get(str(cell).lower(), cell),
                    'vm_pu': sum(magnitudes) / len(magnitudes),
                }
    except Exception as error:
        print(f"[OpenDSS] Monte Carlo bus capture failed: {error}")

    line_ratings = {}
    for element in in_data.values():
        if isinstance(element, dict) and 'Line' in str(element.get('typ', '')):
            line_ratings[_sanitize_opendss_name(element.get('name', ''))] = _line_rated_ka(element)
    for key, line_name in LinesDict.items():
        try:
            dss.Circuit.SetActiveElement(f"Line.{line_name}")
            currents = dss.CktElement.Currents()
            n_conductors = dss.CktElement.NumConductors()
            n_phases = dss.CktElement.NumPhases()
            # The worse end, as in the load-flow results.
            current_ka = max(_opendss_terminal_i_ka(currents, 0, n_conductors, n_phases),
                             _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases)) if currents else 0.0
            rating_ka = float(line_ratings.get(key) or 0)
            lines[key] = {
                'id': LinesDictId.get(key, key),
                'name': labels.get(str(key).lower(), key),
                'loading_percent': (current_ka / rating_ka * 100.0) if rating_ka > 0 else 0.0,
                'current_ka': current_ka,
            }
        except Exception:
            continue
    return buses, lines


def _default_daily_shape_stats():
    """Mean and standard deviation of OpenDSS's built-in daily load curve - what M2 and M3 draw a Gaussian factor from."""
    dss.LoadShape.Name('default')
    values = list(dss.LoadShape.PMult())
    return statistics.mean(values), statistics.pstdev(values)


def _monte_carlo_solves(mode, number, random_distribution):
    """
    Solve the Monte Carlo samples one at a time; yield after each whether it converged.

    M1 and M3 solve one native sample per call. A native M2 solve is a whole
    day - 24 hourly steps of which only the last could be read - so M2 runs
    each day hour by hour itself, as OpenDSS does: one load factor for the
    day (Uniform 0-1, or Gaussian on the default daily curve's mean and
    standard deviation), the hours solved in Daily mode. Storage starts every
    day as drawn: carried over, a discharging battery was empty from the
    first day on.
    """
    if mode.upper() != 'M2':
        dss.Text.Command('set Number=1')
        for _ in range(number):
            dss.Text.Command('solve')
            yield dss.Solution.Converged()
        return
    storage = {}
    for name in dss.Storages.AllNames():
        if name and name.lower() != 'none':
            storage[name] = {}
            for prop in ('%stored', 'State', 'kW'):
                dss.Text.Command(f'? Storage.{name}.{prop}')
                storage[name][prop] = dss.Text.Result()
    if random_distribution == 'Gaussian':
        mean, stddev = _default_daily_shape_stats()
        draw = lambda: random.gauss(mean, stddev)
    else:
        draw = random.random
    for _ in range(number):
        for name, props in storage.items():
            for prop, value in props.items():
                dss.Text.Command(f'Storage.{name}.{prop}={value}')
        for command in ('set Mode=Daily', 'set Stepsize=1h', 'set Number=1', 'set Hour=0',
                        'set Sec=0', f'set LoadMult={draw()}'):
            dss.Text.Command(command)
        for _ in range(24):
            dss.Text.Command('solve')
            yield dss.Solution.Converged()


def _monte_carlo_random_description(mode, random_distribution):
    """How the load factors were drawn, which differs between M1 and M2/M3."""
    per_load = mode.upper() == 'M1'
    if random_distribution != 'Gaussian':
        text = 'Uniform 0-1'
    elif per_load:
        settings = set()
        for name in dss.Loads.AllNames():
            if name and name.lower() != 'none':
                values = []
                for prop in ('%mean', '%stddev'):
                    dss.Text.Command(f'? Load.{name}.{prop}')
                    values.append(dss.Text.Result())
                settings.add(tuple(values))
        if len(settings) == 1:
            mean, stddev = next(iter(settings))
            text = f"Gaussian, mean {float(mean):g} %, \u03c3 {float(stddev):g} % (each load's %mean and %stddev)"
        else:
            text = "Gaussian on each load's %mean and %stddev"
    else:
        mean, stddev = _default_daily_shape_stats()
        text = (f"Gaussian, mean {100 * mean:.1f} %, \u03c3 {100 * stddev:.1f} % "
                "(OpenDSS's default daily load curve)")
    return text + (', drawn for each load separately' if per_load else ', one factor for all loads together')


def _build_monte_carlo_result(mode, number, random_distribution, bus_samples, line_samples, converged_count,
                              n_samples=None, random_description=None, notes=None):
    """Aggregate captured Monte Carlo samples into the frontend response schema."""
    n_samples = number if n_samples is None else n_samples
    bus_stats = []
    for bus_id, entry in bus_samples.items():
        values = entry['values']
        bus_stats.append({
            'id': bus_id, 'name': entry['name'], 'vmin': min(values), 'vmean': sum(values) / len(values),
            'vmax': max(values), 'p5': _monte_carlo_percentile(values, 5),
            'p50': _monte_carlo_percentile(values, 50), 'p95': _monte_carlo_percentile(values, 95),
        })
    line_stats = []
    for line_id, entry in line_samples.items():
        values = entry['values']
        line_stats.append({
            'id': entry['id'], 'name': entry['name'], 'loading_mean': sum(values) / len(values),
            'loading_max': max(values), 'p95': _monte_carlo_percentile(values, 95),
        })
    histogram_buses = [
        {'id': bus_id, 'name': entry['name'], 'values': entry['values']}
        for bus_id, entry in list(bus_samples.items())[:20]
    ]
    return {
        'mode': mode, 'number': number, 'random': random_distribution,
        'random_description': random_description or random_distribution,
        'notes': list(notes or []),
        'bus_stats': bus_stats, 'line_stats': line_stats,
        'samples': {'bus_voltage_pu': histogram_buses},
        'summary': {'n_samples': n_samples, 'converged_count': converged_count,
                    'failed_count': n_samples - converged_count},
    }


def powerflow(in_data, frequency, mode, algorithm, loadmodel, max_iterations, tolerance, controlmode,
              export_commands=False, monte_carlo_number=100, monte_carlo_random='Uniform',
              monte_carlo_hour=None, converter_stand_ins=None):
    """Main powerflow function for OpenDSS
    
    Parameters based on OpenDSS documentation: https://opendss.epri.com/PowerFlow.html
    
    Args:
        in_data: Network element data
        frequency: Base frequency in Hz (e.g. 50, 60, 75)
        mode: Solution mode (Snapshot, Daily, Dutycycle, Yearly, etc.)
        algorithm: Solution algorithm (Normal, Newton, NCIM)
        loadmodel: Load model (Powerflow=iterative with power injections, Admittance=direct solution)
        export_commands: Boolean flag to export OpenDSS commands to file
        max_iterations: Maximum number of iterations
        tolerance: Convergence tolerance
        controlmode: Control mode (Static, Event, Time)
    """
    
    # OpenDSSDirect.py is already imported as dss at the module level

    # Initialize list to collect OpenDSS commands if export is requested
    opendss_commands = []
    _reset_opendss_warnings()
    if converter_stand_ins is None:
        converter_stand_ins = _opendss_converter_stand_ins(in_data, frequency)
    else:
        _opendss_warn_dc_left_out(in_data, stand_ins=converter_stand_ins)

    def execute_dss_command(command):
        """Execute DSS command and optionally collect it for export"""
        print(f"[OpenDSS] {command}")  # Log all commands
        dss.Text.Command(command)
        try:
            err = dss.Error.Description()
            if err:
                print(f"[OpenDSS ERROR] after '{command}': {err}")
        except Exception:
            pass
        if export_commands:
            opendss_commands.append(command)
    
    # Native OpenDSS Monte Carlo modes.  The individual Solve calls below are
    # intentional: OpenDSS exposes only the last solution after `Solve Number=N`,
    # so collecting sample-level statistics requires one native M1/M2/M3 solve per sample.
    mode = str(mode or 'Snapshot')
    monte_carlo_mode = mode.upper() in ('M1', 'M2', 'M3')
    try:
        monte_carlo_number = max(1, int(monte_carlo_number or 100))
    except (TypeError, ValueError):
        monte_carlo_number = 100
    monte_carlo_random = str(monte_carlo_random or 'Uniform').capitalize()
    if monte_carlo_random not in ('Uniform', 'Gaussian'):
        monte_carlo_random = 'Uniform'
    monte_carlo_bus_samples = {}
    monte_carlo_line_samples = {}
    monte_carlo_converged_count = 0
    # M2 samples every hour of each day.
    monte_carlo_samples_total = monte_carlo_number * (24 if mode.upper() == 'M2' else 1)
    monte_carlo_random_description = None
    monte_carlo_notes = []

    # Set OpenDSS circuit parameters
    f = frequency
    
    # Auto-enable Time control when Storage uses InvControl (Volt-VAR, Watt-PF, etc.)
    effective_controlmode = controlmode
    if _in_data_needs_time_control(in_data):
        if str(controlmode).lower() == 'static':
            effective_controlmode = 'Time'
            print("[OpenDSS] InvControl detected - upgrading ControlMode Static -> Time")
    
    # Pre-scan in_data for the first External Grid to embed its Vsource parameters
    # directly into "New Circuit". This avoids relying on "Edit Vsource.source" which
    # can silently fail in some opendssdirect versions, leaving zero voltage everywhere.
    ext_scan = _prescan_external_grid(in_data)
    
    element_dicts = None
    # Monte Carlo too: its sampling starts from a snapshot of the circuit, which
    # needs the same fallbacks - the transmission grid's does not converge with
    # Normal from a flat start, only with Newton.
    plan_queue = _opendss_snapshot_solve_plans(algorithm, max_iterations)
    # Monte Carlo moves the loads away from the operating point the generators would be set to.
    drawn_data = None if monte_carlo_mode else copy.deepcopy(in_data)
    seed_result = None
    monte_carlo_snapshot_failed = False
    build_attempt = 0
    zero_power_rebuild_done = False
    usable_plan = None
    usable_plan_replayed = False

    while build_attempt < len(plan_queue):
        plan = plan_queue[build_attempt]
        if build_attempt > 0:
            print(f"[OpenDSS] Rebuilding circuit and solving again: {plan['label']}")
            if monte_carlo_mode:
                monte_carlo_bus_samples.clear()
                monte_carlo_line_samples.clear()
                monte_carlo_converged_count = 0

        execute_dss_command('clear')
        # Before the circuit, whose source takes the frequency set then: after it, the first run gave 0 V.
        execute_dss_command(f'set DefaultBaseFrequency={f}')
        execute_dss_command(_new_circuit_command(ext_scan))
        execute_dss_command(f'set Mode={mode}')
        execute_dss_command(f"set Algorithm={plan['algorithm']}")
        execute_dss_command(f'set LoadModel={loadmodel}')
        execute_dss_command(f'set ControlMode={effective_controlmode}')
        execute_dss_command(f"set MaxIterations={plan['max_iterations']}")
        execute_dss_command(f'set Tolerance={tolerance}')
        if monte_carlo_mode:
            execute_dss_command(f'set Number={monte_carlo_number}')
            execute_dss_command(f'set Random={monte_carlo_random}')
            if mode.upper() == 'M3' and monte_carlo_hour not in (None, ''):
                execute_dss_command(f'set Hour={monte_carlo_hour}')

        # Create busbars and other elements using helper functions
        # Wrap in try-except to catch validation errors and return them to frontend
        try:
            BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(
                in_data, dss, export_commands, opendss_commands)

            element_dicts = create_other_elements(
                in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName,
                export_commands, opendss_commands, execute_dss_command,
                converter_stand_ins=converter_stand_ins)
        except ValueError as ve:
            error_response = {"error": str(ve)}
            return json.dumps(error_response)
        except Exception as e:
            error_response = {"error": f"Error creating network elements: {str(e)}"}
            return json.dumps(error_response)

        try:
            print("[OpenDSS] solve")
            gens_for_solve = element_dicts[12] if element_dicts and len(element_dicts) > 12 else {}
            if monte_carlo_mode:
                # A snapshot first: Monte Carlo solves start from the voltages
                # OpenDSS holds, and nothing initialised them - all zero in a
                # fresh backend, where every sample failed to converge, and
                # whatever the previous study left otherwise, which moved the
                # statistics with it.
                execute_dss_command('set Mode=Snapshot')
                monte_carlo_snapshot_failed = not _opendss_solve_snapshot_plan(
                    dss, execute_dss_command, plan, gens_for_solve)
                _opendss_queue_unheld_plan(plan_queue, plan)
                if monte_carlo_snapshot_failed and build_attempt + 1 < len(plan_queue):
                    raise _MonteCarloSnapshotFailed()
                execute_dss_command(f'set Mode={mode}')
                execute_dss_command(f'set Random={monte_carlo_random}')
                if mode.upper() == 'M3' and monte_carlo_hour not in (None, ''):
                    execute_dss_command(f'set Hour={monte_carlo_hour}')
                # Retain the requested Number setting in the exported model, then
                # use one solve at a time to preserve each random realization.
                execute_dss_command('set Number=1')
                monte_carlo_random_description = _monte_carlo_random_description(mode, monte_carlo_random)
                for sample_index, sample_converged in enumerate(
                        _monte_carlo_solves(mode, monte_carlo_number, monte_carlo_random)):
                    if not sample_converged:
                        print(f"[OpenDSS] Monte Carlo sample {sample_index + 1} did not converge")
                        continue
                    monte_carlo_converged_count += 1
                    sample_buses, sample_lines = _capture_monte_carlo_sample(
                        BusbarsDictConnectionToName, element_dicts[0], element_dicts[1], in_data)
                    for bus_id, sample in sample_buses.items():
                        entry = monte_carlo_bus_samples.setdefault(
                            bus_id, {'name': sample['name'], 'values': []})
                        entry['values'].append(sample['vm_pu'])
                    for line_key, sample in sample_lines.items():
                        entry = monte_carlo_line_samples.setdefault(
                            line_key, {'id': sample['id'], 'name': sample['name'], 'values': []})
                        entry['values'].append(sample['loading_percent'])
            elif plan.get('seed_from_pandapower'):
                seed_result = _opendss_solve_seeded(dss, execute_dss_command, drawn_data, frequency, gens_for_solve, loadmodel)
            else:
                _opendss_solve_snapshot_plan(dss, execute_dss_command, plan, gens_for_solve)
                _opendss_queue_unheld_plan(plan_queue, plan)
        except _MonteCarloSnapshotFailed:
            print(f"[OpenDSS] Monte Carlo initial snapshot did not converge: {plan['label']}")
        except Exception as e:
            print(f"[OpenDSS] Solve EXCEPTION: {e}")

        try:
            converged = dss.Solution.Converged()
            iterations = dss.Solution.Iterations()
            print(f"[OpenDSS] Converged: {converged}, Iterations: {iterations}")
            all_buses = dss.Circuit.AllBusNames()
            print(f"[OpenDSS] AllBusNames: {all_buses}")
            total_power = dss.Circuit.TotalPower()
            print(f"[OpenDSS] TotalPower (kW, kvar): {total_power}")
            for bname in all_buses[:6]:
                dss.Circuit.SetActiveBus(bname)
                v = dss.Bus.Voltages()
                print(f"[OpenDSS] Bus '{bname}' voltages (V): {v[:6] if len(v) >= 6 else v}")

            (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
             Transformers3WDict, Transformers3WDictId,
             ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
             StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
             circuit_source_element_name) = element_dicts

            if (not zero_power_rebuild_done
                    and _opendss_has_power_injections(LoadsDict, GeneratorsDict, StoragesDict, PVSystemsDict)
                    and _opendss_total_power_is_zero(total_power)):
                print("[OpenDSS] Zero-power solve with active injections; rebuilding circuit")
                zero_power_rebuild_done = True
                plan_queue.insert(build_attempt + 1, dict(plan))
                build_attempt += 1
                continue

            if monte_carlo_mode:
                if monte_carlo_snapshot_failed and build_attempt + 1 < len(plan_queue):
                    build_attempt += 1
                    continue
                break

            solution_usable = _opendss_circuit_has_usable_solution(dss)
            if plan.get('seed_from_pandapower'):
                if seed_result is not None:
                    break
                solution_usable = False
            elif converged and solution_usable and not (plan.get('unheld') or plan.get('loop_lost')):
                break
            elif plan.get('pv_q_loop') and drawn_data is not None and GeneratorsDict:
                # OpenDSS has no solution of its own that holds the set-points: Electrisim's, for it to confirm or not.
                plan_queue.insert(build_attempt + 1, {
                    'label': SEEDED_LABEL, 'algorithm': 'Normal', 'max_iterations': max(200, plan['max_iterations']),
                    'gen_vminpu': None, 'seed_from_pandapower': True})
            if solution_usable and usable_plan is None:
                usable_plan = dict(plan)

            build_attempt += 1
            if (build_attempt >= len(plan_queue) and usable_plan is not None
                    and not solution_usable and not usable_plan_replayed):
                # Every later plan diverged; go back to the one that produced real voltages.
                usable_plan_replayed = True
                plan_queue.append(usable_plan)
        except Exception as e:
            print(f"[OpenDSS] Post-solve diagnostics EXCEPTION: {e}")
            if element_dicts is not None:
                (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
                 Transformers3WDict, Transformers3WDictId,
                 ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
                 StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
                 circuit_source_element_name) = element_dicts
            break

    if element_dicts is None:
        return json.dumps({"error": "Error creating network elements: circuit build failed"})
    (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
     Transformers3WDict, Transformers3WDictId,
     ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
     StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
     circuit_source_element_name) = element_dicts

    if seed_result is not None and plan.get('seed_from_pandapower'):
        off, bus = (seed_result['worst'] or (0.0, ''))[:2]
        name = _monte_carlo_labels(in_data).get(str(bus), bus)
        _opendss_warn(SEEDED_NOTE.format(off, f' (bus {name}), so the two models of the network differ a little' if off > 0.005 else ''))
    elif plan.get('set_points_free'):
        _opendss_warn(SET_POINTS_FREE_NOTE)
    elif plan.get('loop_lost') and dss.Solution.Converged():
        _opendss_warn("OpenDSS found no solution that holds the generators' voltage set-points: these results are "
                      "its last attempt, at another operating point, and may be far from the network's. Compare "
                      "with the load flow (pandapower).")
    if not monte_carlo_mode:
        if not _opendss_circuit_converged(dss):
            iters = 0
            try:
                iters = dss.Solution.Iterations()
            except Exception:
                pass
            return json.dumps({
                "error": (
                    "OpenDSS load flow did not converge "
                    f"(iterations={iters}). Check generator P/Q, transformer ratings, "
                    "and slack short-circuit power. Try Algorithm=Newton in the OpenDSS "
                    "load-flow dialog, or compare with pandapower on the same case."
                )
            })
        # Finite but not converged is the last iterate, not a solution: it was
        # reported as one, the gas turbines of the AI campus reference absorbing
        # 17 Mvar each at 0.98 pu after 200 iterations. Say so with the result.
        try:
            if not dss.Solution.Converged():
                _opendss_warn(
                    f"The load flow did not converge ({plan['label']}, {dss.Solution.Iterations()} "
                    "iterations, every fallback tried): these results are OpenDSS's last iterate, "
                    "not a solution, and may be far from it. Check the generators' setpoints and "
                    "limits, or compare with pandapower on the same case."
                )
        except Exception:
            pass
        try:
            _opendss_apply_discrete_shunt_control(dss, execute_dss_command, BusbarsDictVoltage)
        except Exception as e:
            print(f"[OpenDSS] Discrete shunt control failed: {e}")
        try:
            _opendss_apply_line_flow_shunt_control(dss, execute_dss_command, LinesDict, LinesDictId)
        except Exception as e:
            print(f"[OpenDSS] Line-flow shunt control failed: {e}")
        if not _opendss_circuit_converged(dss):
            iters = 0
            try:
                iters = dss.Solution.Iterations()
            except Exception:
                pass
            return json.dumps({
                "error": (
                    "OpenDSS load flow lost convergence after shunt control "
                    f"(iterations={iters})."
                )
            })

    # Process results using the new output classes
    
    # Initialize result lists
    busbarList = []
    linesList = []
    loadsList = []
    transformersList = []
    transformers3wList = []
    shuntsList = []
    capacitorsList = []
    generatorsList = []
    storagesList = []
    pvsystemsList = []
    externalGridsList = []

    # Lookup inv_control_mode per Storage / PVSystem id from input data
    storage_inv_mode_by_id = {}
    pv_inv_mode_by_id = {}
    for _k, _elem in in_data.items():
        try:
            typ = str(_elem.get('typ', ''))
            eid = _elem.get('id')
            if not eid:
                continue
            # Not "mode": that is the study's (M1 ...), which this overwrote -
            # the Monte Carlo results came back as mode "NONE".
            inv_mode = str(_elem.get('inv_control_mode', 'NONE')).upper()
            if typ.startswith('Storage'):
                storage_inv_mode_by_id[str(eid)] = inv_mode
            elif typ.startswith('PVSystem'):
                pv_inv_mode_by_id[str(eid)] = inv_mode
        except Exception:
            pass
    
    # Aggregate P and Q per bus from CktElement powers
    bus_pq_kw = {}  # bus_name_lower -> (p_kw, q_kvar)
    try:
        for is_pc in [False, True]:  # PDElements then PCElements
            idx = dss.Circuit.FirstPCElement() if is_pc else dss.Circuit.FirstPDElement()
            while idx > 0:
                try:
                    bus_names = dss.CktElement.BusNames()
                    powers = dss.CktElement.Powers()
                    if not bus_names or not powers:
                        idx = dss.Circuit.NextPCElement() if is_pc else dss.Circuit.NextPDElement()
                        continue
                    n_phases = dss.CktElement.NumPhases()
                    n_conductors = dss.CktElement.NumConductors()
                    n_terminals = dss.CktElement.NumTerminals()
                    # Powers() is [P1, Q1, P2, Q2, ...] per conductor (kW, kvar)
                    n_per_terminal = (n_conductors * 2) if n_conductors else (n_phases * 2)
                    for t in range(min(n_terminals, len(bus_names))):
                        bus_ref = bus_names[t]
                        bus_name_lower = bus_ref.split('.')[0].lower() if bus_ref else ''
                        if not bus_name_lower:
                            continue
                        p_kw = 0.0
                        q_kvar = 0.0
                        start = t * n_per_terminal
                        for i in range(0, min(n_per_terminal, len(powers) - start), 2):
                            p_kw += float(powers[start + i]) if start + i < len(powers) else 0.0
                            q_kvar += float(powers[start + i + 1]) if start + i + 1 < len(powers) else 0.0
                        if bus_name_lower not in bus_pq_kw:
                            bus_pq_kw[bus_name_lower] = [0.0, 0.0]
                        bus_pq_kw[bus_name_lower][0] += p_kw
                        bus_pq_kw[bus_name_lower][1] += q_kvar
                except Exception:
                    pass
                idx = dss.Circuit.NextPCElement() if is_pc else dss.Circuit.NextPDElement()
        # The sources standing in for generators, which OpenDSS does not list among them.
        for gen_name in GeneratorsDict.values() if seed_result is not None else ():
            if dss.Circuit.SetActiveElement(f'Vsource.{gen_name}_emf') < 0:
                continue
            p_mw, q_mvar = _opendss_ckt_pq_mw(dss.CktElement.Powers(), 0)
            total = bus_pq_kw.setdefault(dss.CktElement.BusNames()[0].split('.')[0].lower(), [0.0, 0.0])
            total[0] += p_mw * 1000.0
            total[1] += q_mvar * 1000.0
    except Exception:
        pass

    # Process bus results using actual OpenDSS data with proper symmetrical component calculation
    
    # Build a mapping from OpenDSS bus numbers to our bus IDs
    # OpenDSS internally uses numeric bus IDs, we need to map them back
    BusbarsDict = {}
    nBusbar = 0
    for bus_id in BusbarsDictConnectionToName.keys():
        BusbarsDict[bus_id] = nBusbar
        nBusbar += 1
    
    
    
    # Track which buses have been processed to avoid duplicates
    processed_buses = set()
    
    try:
        all_bus_names = dss.Circuit.AllBusNames()

        
        # Process all buses from OpenDSS circuit
        for bus_name_from_list in all_bus_names:
            # Set active bus using the name from the list
            dss.Circuit.SetActiveBus(bus_name_from_list)
            
            # Get the actual bus name (might be different from list name)
            actual_bus_name = dss.Bus.Name()
            
            # Debug: Print bus names to identify source buses (commented out for less verbose logging)
            # print(f"  Processing bus from list: '{bus_name_from_list}', actual name: '{actual_bus_name}'")
            
            # Skip sourcebus and source - OpenDSS's internal voltage source buses created by "New Circuit"
            # These are NOT the user's buses where External Grid VSources connect
            if (actual_bus_name.lower() in ['sourcebus', 'source'] or 
                bus_name_from_list.lower() in ['sourcebus', 'source']):
                continue
            
            # OpenDSS converts names to lowercase, so try to match against our expected buses (case-insensitive)
            matched_bus_id = None
            matched_bus_name = None
            
            # Try case-insensitive matching against our bus IDs
            for key, value in BusbarsDict.items():
                # OpenDSS lowercases names, so compare lowercase versions
                if key.lower() == actual_bus_name.lower():
                    matched_bus_id = key
                    matched_bus_name = BusbarsDictConnectionToName[key]
                    bus_number = value
                    # print(f"    ? Matched to user bus: {matched_bus_name}")  # Reduced logging
                    break
            
            if not matched_bus_id:
                continue
            
            # Skip if we've already processed this bus number
            if bus_number in processed_buses:
                continue
            
            processed_buses.add(bus_number)
            
            try:
                # Calculate positive sequence voltage using symmetrical components
                # This matches the notebook approach exactly
                voltages = dss.Bus.Voltages()  # in Volts: [Va_real, Va_imag, Vb_real, Vb_imag, Vc_real, Vc_imag]
                
                # Convert to kV and create complex numbers
                Va = complex(voltages[0]/1000, voltages[1]/1000)
                Vb = complex(voltages[2]/1000, voltages[3]/1000)
                Vc = complex(voltages[4]/1000, voltages[5]/1000)
                
                # Symmetrical component operator: a = e^(j*2?/3)
                a = complex(-0.5, math.sqrt(3)/2)
                a2 = complex(-0.5, -math.sqrt(3)/2)  # a^2 = e^(j*4*pi/3)
                
                # Positive sequence voltage: V1 = (Va + a*Vb + a^2*Vc) / 3
                V1 = (Va + a * Vb + a2 * Vc) / 3
                V1_mag_ln_kv = abs(V1)  # Magnitude in kV (line-to-neutral)
                
                # Convert to line-to-line voltage
                V1_mag_ll_kv = V1_mag_ln_kv * math.sqrt(3)
                
                # Per-unit on OpenDSS calcv base (avoids e.g. bus4 at 10.6 kV with 10.0 kV trafo nameplate)
                vm_pu = _bus_vm_pu_from_opendss(V1_mag_ll_kv, BusbarsDictVoltage, matched_bus_id)
                
                # Get angle from vmag_angle_pu
                va_degree = dss.Bus.puVmagAngle()[1] if len(dss.Bus.puVmagAngle()) > 1 else 0.0
                
                # P, Q, PF, Q/P for bus result box (from aggregated bus power)
                p_mw = None
                q_mvar = None
                pf = None
                q_p = None
                pq = bus_pq_kw.get(matched_bus_id.lower())
                if pq is not None:
                    p_kw, q_kvar = pq[0], pq[1]
                    p_mw = p_kw / 1000.0
                    q_mvar = q_kvar / 1000.0
                    s = math.sqrt(p_kw * p_kw + q_kvar * q_kvar)
                    pf = (p_kw / s) if s > 0 else None
                    q_p = (q_kvar / p_kw) if p_kw != 0 else None
                
                # Use name/id as stored (underscore format to match pandapower/frontend)
                frontend_bus_id = matched_bus_id
                frontend_bus_name = matched_bus_name
                busbar = BusbarOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    vm_pu=vm_pu,
                    va_degree=va_degree,
                    p_mw=p_mw,
                    q_mvar=q_mvar,
                    pf=pf,
                    q_p=q_p,
                    vm_kv=V1_mag_ll_kv if V1_mag_ll_kv == V1_mag_ll_kv else None,
                )
                busbarList.append(busbar)
                # print(f"    ? Added to results: {frontend_bus_name} (vm_pu={vm_pu:.6f}, va_degree={va_degree:.6f})")  # Reduced logging
                
            except Exception as e:
                # Add with default values - use name/id as stored
                frontend_bus_id = matched_bus_id
                frontend_bus_name = matched_bus_name
                _fb_kv = float(BusbarsDictVoltage.get(matched_bus_id, 0) or 0)
                busbar = BusbarOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    vm_pu=1.0,
                    va_degree=0.0,
                    p_mw=None,
                    q_mvar=None,
                    pf=None,
                    q_p=None,
                    vm_kv=_fb_kv if _fb_kv > 0 else None,
                )
                busbarList.append(busbar)
                
    except Exception as e:
        # Fallback to default processing if OpenDSS bus access fails
        for bus_name in BusbarsDictConnectionToName.keys():
            try:
                vm_pu = 1.0
                va_degree = 0.0
                pq = bus_pq_kw.get(bus_name.lower()) if bus_pq_kw else None
                p_mw = (pq[0] / 1000.0) if pq else None
                q_mvar = (pq[1] / 1000.0) if pq else None
                pf = None
                q_p = None
                if pq and (pq[0] != 0 or pq[1] != 0):
                    s = math.sqrt(pq[0] * pq[0] + pq[1] * pq[1])
                    pf = (pq[0] / s) if s > 0 else None
                    q_p = (pq[1] / pq[0]) if pq[0] != 0 else None
                # Use name/id as stored (underscore format to match pandapower/frontend)
                frontend_bus_name = bus_name
                frontend_bus_id = bus_name
                _fb_vn = float(BusbarsDictVoltage.get(bus_name, 0) or 0)
                busbar = BusbarOut(
                    name=frontend_bus_name,
                    id=frontend_bus_id,
                    vm_pu=vm_pu,
                    va_degree=va_degree,
                    p_mw=p_mw,
                    q_mvar=q_mvar,
                    pf=pf,
                    q_p=q_p,
                    vm_kv=_fb_vn if _fb_vn > 0 else None,
                )
                busbarList.append(busbar)
                
            except Exception as e2:
                continue
    
    # Process line results - iterate through ALL lines we created (not just OpenDSS's active ones)
    # This ensures we get results for disabled lines too (with zero values)
    
    for key, line_name in LinesDict.items():
        try:
            # Set the active element
            dss.Circuit.SetActiveElement(f"Line.{line_name}")
            
            # Check if the line is enabled
            is_enabled = dss.CktElement.Enabled()
            
            if is_enabled:
                powers = dss.CktElement.Powers()
                if len(powers) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    p_from_kw, q_from_kvar = _opendss_terminal_pq_kw(powers, 0, n_conductors, n_phases)
                    p_to_kw, q_to_kvar = _opendss_terminal_pq_kw(powers, 1, n_conductors, n_phases)
                    p_from_mw = p_from_kw / 1000.0
                    q_from_mvar = q_from_kvar / 1000.0
                    p_to_mw = p_to_kw / 1000.0
                    q_to_mvar = q_to_kvar / 1000.0
                else:
                    p_from_mw = p_to_mw = q_from_mvar = q_to_mvar = 0.0

                # Get currents (in A), as (re, im) pairs
                currents = dss.CktElement.Currents()
                if len(currents) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    i_from_ka = _opendss_terminal_i_ka(currents, 0, n_conductors, n_phases)
                    i_to_ka = _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases)
                else:
                    i_from_ka = i_to_ka = 0.0
            else:
                # Line is disabled - report zero values
                p_from_mw = p_to_mw = q_from_mvar = q_to_mvar = 0.0
                i_from_ka = i_to_ka = 0.0

            # Calculate loading percentage using max_i_ka from input data
            loading_percent = 0.0
            # Find the line in input data to get max_i_ka
            max_i_ka = None
            for data_key, data_value in in_data.items():
                if _sanitize_opendss_name(data_value.get('name', '')) == key and 'Line' in data_value.get('typ', ''):
                    # max_i_ka x df x parallel, as pandapower rates it.
                    max_i_ka = _line_rated_ka(data_value)
                    break
            
            if max_i_ka and max_i_ka > 0 and is_enabled:
                # The worse end: the from end alone read a charged cable low
                # (LA2 3.42 % for 3.54 %).
                loading_percent = (max(i_from_ka, i_to_ka) / max_i_ka) * 100
            else:
                # Fallback if max_i_ka not available or line is disabled
                loading_percent = 0.0

            # Convert IDs back to hash format for frontend
            frontend_name = key
            frontend_id = LinesDictId[key]
            
            line = LineOut(
                name=frontend_name, 
                id=frontend_id, 
                p_from_mw=p_from_mw, 
                q_from_mvar=q_from_mvar, 
                p_to_mw=p_to_mw, 
                q_to_mvar=q_to_mvar, 
                i_from_ka=i_from_ka, 
                i_to_ka=i_to_ka, 
                loading_percent=loading_percent
            )
            linesList.append(line)
            
        except Exception as e:
            # Still add the line to results with zero values
            try:
                frontend_name = key
                frontend_id = LinesDictId[key]
                line = LineOut(
                    name=frontend_name, 
                    id=frontend_id, 
                    p_from_mw=0.0, 
                    q_from_mvar=0.0, 
                    p_to_mw=0.0, 
                    q_to_mvar=0.0, 
                    i_from_ka=0.0, 
                    i_to_ka=0.0, 
                    loading_percent=0.0
                )
                linesList.append(line)
            except:
                pass
    
    
    # Process load results - iterate through ALL loads we created
    
    for key, load_name in LoadsDict.items():
        try:
            # Set the active element
            dss.Circuit.SetActiveElement(f"Load.{load_name}")
            
            # Check if the load is enabled
            is_enabled = dss.CktElement.Enabled()
            
            if is_enabled:
                powers = dss.CktElement.Powers()
                p_mw, q_mvar = _opendss_ckt_pq_mw(powers, 0)
            else:
                # Load is disabled - report zero values
                p_mw = q_mvar = 0.0
            phase_pq = _opendss_phase_pq_mw(dss, 'Load', key)
            if phase_pq:
                p_mw, q_mvar = (sum(pq[i] for pq in phase_pq.values()) for i in (0, 1))

            p_set_mw = None
            vm_pu = None
            load_label = key
            if in_data:
                for elem in in_data.values():
                    if not isinstance(elem, dict):
                        continue
                    if not elem.get('typ', '').startswith(('Load', 'Asymmetric Load')):
                        continue
                    if _sanitize_opendss_name(elem.get('name', '')) != key:
                        continue
                    # The diagram's label, not the canvas cell name.
                    load_label = elem.get('userFriendlyName') or key
                    if phase_pq:
                        p_set_mw = sum(p for p, _ in _asymmetric_phase_powers(elem).values()) / 1000.0
                    elif elem.get('p_kw') not in (None, ''):
                        p_set_mw = float(elem.get('p_kw') or 0) / 1000.0
                    else:
                        p_set_mw = float(elem.get('p_mw', 0) or 0) * _element_scaling(elem)
                    break
            try:
                bus_names = dss.CktElement.BusNames()
                load_bus = bus_names[0].split('.')[0] if bus_names else None
                if load_bus:
                    for bname in dss.Circuit.AllBusNames():
                        if bname.lower() == load_bus.lower():
                            dss.Circuit.SetActiveBus(bname)
                            bus_pu = dss.Bus.puVmagAngle()
                            if bus_pu and len(bus_pu) >= 1 and not math.isnan(bus_pu[0]):
                                vm_pu = float(bus_pu[0])
                            break
            except Exception:
                pass
            # Not in Monte Carlo: there a load draws its random share of the
            # set power, and every load was said to be at a low voltage.
            if (
                not monte_carlo_mode
                and p_set_mw is not None and p_set_mw > 0.001
                and is_enabled and abs(p_mw) < 0.9 * abs(p_set_mw)
            ):
                vm_txt = f'{vm_pu:.3f} pu' if vm_pu is not None else 'low'
                _opendss_warn(
                    f"Load '{load_label}' draws {abs(p_mw) * 1000:.1f} kW vs {abs(p_set_mw) * 1000:.1f} kW set - "
                    f"bus voltage {vm_txt}. Check line length, transformer kVA, or use constant-P load (%SeriesRL=0)."
                )

            # Convert IDs back to hash format
            frontend_name = key
            frontend_id = LoadsDictId[key]

            load = LoadOut(
                name=frontend_name, id=frontend_id, p_mw=p_mw, q_mvar=q_mvar,
                p_set_mw=p_set_mw, vm_pu=vm_pu,
            )
            for ph, (p, q) in (phase_pq or {}).items():
                setattr(load, f'p_{ph}_mw', p)
                setattr(load, f'q_{ph}_mvar', q)
            loadsList.append(load)
                            
        except Exception as e:
            # Still add the load to results with zero values
            try:
                frontend_name = key
                frontend_id = LoadsDictId[key]
                load = LoadOut(name=frontend_name, id=frontend_id, p_mw=0.0, q_mvar=0.0)
                loadsList.append(load)
            except:
                pass
    
    
    # Process static generators (created as Generator elements) - iterate through ALL generators we created
    
    for key, gen_name in GeneratorsDict.items():
        try:
            # Set this Generator as the active circuit element (static generators are created as Generator, not PVSystem)
            dss.Circuit.SetActiveElement(f"Generator.{gen_name}")
            
            # Check if the generator is enabled
            is_enabled = dss.CktElement.Enabled()
            if not is_enabled and seed_result is not None:
                # Set to Electrisim's operating point: a source stands in its place.
                is_enabled = dss.Circuit.SetActiveElement(f"Vsource.{gen_name}_emf") >= 0 and dss.CktElement.Enabled()
            
            if is_enabled:
                # Get generator powers (solution values; Model 1 = constant P,Q so these match setpoint)
                powers = dss.CktElement.Powers()
                if len(powers) >= 6:
                    # Sum all three phases (powers come in pairs: P1,Q1,P2,Q2,P3,Q3)
                    p_raw = powers[0] + powers[2] + powers[4]
                    q_raw = powers[1] + powers[3] + powers[5]
                else:
                    p_mw_raw, q_mvar_raw = _opendss_ckt_pq_mw(powers, 0)
                    p_raw = p_mw_raw * 1000.0
                    q_raw = q_mvar_raw * 1000.0
                phase_pq = _opendss_phase_pq_mw(dss, 'Generator', key)
                if phase_pq:
                    p_raw, q_raw = (sum(pq[i] for pq in phase_pq.values()) * 1000.0 for i in (0, 1))
                # Generator reports power flowing OUT as NEGATIVE (generation into grid)
                # Negate to show positive generation in results
                p_mw = -(p_raw / 1000.0) if not math.isnan(p_raw) else 0.0
                q_mvar = -(q_raw / 1000.0) if not math.isnan(q_raw) else 0.0

                vm_pu, va_degree = _opendss_active_element_voltage(dss)
            else:
                # Generator is disabled - report zero values
                p_mw = q_mvar = 0.0
                vm_pu = 1.0
                va_degree = 0.0

            # Convert IDs back to hash format
            frontend_name = key
            frontend_id = GeneratorsDictId[key]
            
            generator = GeneratorOut(
                name=frontend_name, 
                id=frontend_id, 
                p_mw=p_mw, 
                q_mvar=q_mvar, 
                va_degree=va_degree, 
                vm_pu=vm_pu
            )
            generatorsList.append(generator)
            # print(f"    ? Added Generator (static generator): {frontend_name}, P={p_mw:.3f} MW, Q={q_mvar:.3f} MVAr, V={vm_pu:.3f} pu")  # Reduced logging
                        
        except Exception as e:
            # Still add the generator to results with zero values
            try:
                frontend_name = key
                frontend_id = GeneratorsDictId[key]
                generator = GeneratorOut(
                    name=frontend_name, 
                    id=frontend_id, 
                    p_mw=0.0, 
                    q_mvar=0.0, 
                    va_degree=0.0, 
                    vm_pu=1.0
                )
                generatorsList.append(generator)
            except:
                pass
    
    
    # Process transformer results - iterate through ALL transformers we created
   
    
    for key, trafo_name in TransformersDict.items():
        try:
            # Set the active element
            dss.Circuit.SetActiveElement(f"Transformer.{trafo_name}")
            
            # Check if the transformer is enabled
            is_enabled = dss.CktElement.Enabled()
            
            if is_enabled:
                # Get powers (in kW and kvar) for transformer
                powers = dss.CktElement.Powers()
                # Initialize power values
                p_hv_mw = q_hv_mvar = p_lv_mw = q_lv_mvar = pl_mw = ql_mvar = 0.0
                
                if len(powers) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    p_hv_kw, q_hv_kvar = _opendss_terminal_pq_kw(powers, 0, n_conductors, n_phases)
                    p_lv_kw, q_lv_kvar = _opendss_terminal_pq_kw(powers, 1, n_conductors, n_phases)
                    
                    # Convert to MW/MVAr
                    p_hv_mw = p_hv_kw / 1000.0 if not math.isnan(p_hv_kw) else 0.0
                    q_hv_mvar = q_hv_kvar / 1000.0 if not math.isnan(q_hv_kvar) else 0.0
                    p_lv_mw = p_lv_kw / 1000.0 if not math.isnan(p_lv_kw) else 0.0
                    q_lv_mvar = q_lv_kvar / 1000.0 if not math.isnan(q_lv_kvar) else 0.0
                    
                    # Try to get losses directly from OpenDSS
                    try:
                        losses_direct = dss.CktElement.Losses()
                        if len(losses_direct) >= 2:
                            # OpenDSS returns losses in Watts (W), not kW
                            pl_direct_w = losses_direct[0]
                            ql_direct_var = losses_direct[1]
                       
                            # Convert from Watts to MW (divide by 1,000,000)
                            pl_mw = pl_direct_w / 1e6
                            ql_mvar = ql_direct_var / 1e6
                         
                        else:
                            raise ValueError("Losses array too short")
                    except Exception as e:
                        # Fallback: Calculate losses using power balance
                        # With OpenDSS convention: positive = into terminal, negative = out of terminal
                        # Losses = P_terminal1 + P_terminal2 (algebraic sum)
                        pl_mw = p_hv_mw + p_lv_mw
                        ql_mvar = q_hv_mvar + q_lv_mvar
                    
                
                # Get complex currents [I1_real, I1_imag, I2_real, I2_imag, I3_real, I3_imag, ...] in Amperes
                currents = dss.CktElement.Currents()
                
                if len(currents) >= 2:
                    n_conductors = dss.CktElement.NumConductors()
                    n_phases = dss.CktElement.NumPhases()
                    i_hv_ka = _opendss_terminal_i_ka(currents, 0, n_conductors, n_phases)
                    i_lv_ka = _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases)
                else:
                    i_hv_ka = i_lv_ka = 0.0

                # Calculate loading percentage based on rated current
                # Get transformer rating - prefer original input data over OpenDSS reported value
                try:
                    # First, try to get the original rating from input data (most reliable)
                    sn_mva = None
                    if in_data:
                        element_data = None
                        # Search through all elements in in_data
                        # in_data structure: keys are arbitrary, elements have 'typ' and 'name' fields
                        for elem_key, elem_data in in_data.items():
                            if isinstance(elem_data, dict):
                                elem_type = elem_data.get('typ', '')  # Note: 'typ' not 'element_type'
                                elem_name = elem_data.get('name', '')
                                elem_id = elem_data.get('id', '')
                                
                                # Match transformer by type and name/id (typ is usually "Transformer0", etc.)
                                if (elem_type.startswith("Transformer") or elem_type.startswith("Two Winding Transformer")) and not elem_type.startswith("Three Winding Transformer"):
                                    # Match by name (most reliable) - sanitize for comparison
                                    if _sanitize_opendss_name(elem_name) == trafo_name or _sanitize_opendss_name(elem_name) == key:
                                        element_data = elem_data
                                        break
                                    # Also try matching by ID
                                    elif elem_id == TransformersDictId.get(key, ''):
                                        element_data = elem_data
                                        break
                        
                        if element_data:
                            # n units in parallel carry n x the rating.
                            n_par = _element_parallel(element_data)
                            sn_mva_raw = element_data.get('sn_mva')
                            if sn_mva_raw is not None:
                                sn_mva = float(sn_mva_raw) * n_par
                            else:
                                sn_kva_raw = element_data.get('sn_kva')
                                if sn_kva_raw is not None:
                                    sn_mva = float(sn_kva_raw) / 1000.0 * n_par
                        else:
                            # Debug: show what transformers ARE in in_data
                            transformer_keys_found = []
                            for elem_key, elem_data in in_data.items():
                                if isinstance(elem_data, dict) and (elem_data.get('typ', '').startswith("Transformer") or elem_data.get('typ', '').startswith("Two Winding Transformer")) and not elem_data.get('typ', '').startswith("Three Winding Transformer"):
                                    transformer_keys_found.append(f"{elem_key}: name={elem_data.get('name', 'N/A')}, id={elem_data.get('id', 'N/A')}")
                            if transformer_keys_found:
                                pass
                    # Fallback to OpenDSS reported value if original not available
                    if sn_mva is None:
                        sn_kva_reported = dss.Transformers.kVA()
                        sn_mva = sn_kva_reported / 1000.0
                    
                    # Get HV voltage from first winding
                    dss.Transformers.Wdg(1)
                    vn_hv_kv = dss.Transformers.kV()
                    
                    
                    # Get number of phases from transformer properties
                    try:
                        num_phases = dss.Transformers.Phases()
                    except:
                        # Fallback: assume 3-phase if not available
                        num_phases = 3
                    
                    
                    # Calculate loading using two methods and use the most reasonable one
                    
                    # METHOD 1: Current-based loading
                    # I_rated = S / (sqrt(3) * V_LL) for 3-phase
                    # For single-phase: I_rated = S / V
                    if num_phases == 3:
                        i_rated_hv_ka = sn_mva / (math.sqrt(3) * vn_hv_kv)
                    else:
                        i_rated_hv_ka = sn_mva / vn_hv_kv
                    
                    loading_by_current = (i_hv_ka / i_rated_hv_ka * 100.0) if i_rated_hv_ka > 0 else 0.0
                    
                    # METHOD 2: Power-based loading (MVA method)
                    # Calculate actual apparent power from HV side (use absolute values for magnitude)
                    # P and Q can be negative (power flow direction), but for loading we need magnitude
                    p_hv_abs = abs(p_hv_mw)
                    q_hv_abs = abs(q_hv_mvar)
                    s_actual_mva = math.sqrt(p_hv_abs**2 + q_hv_abs**2)
                    loading_by_power = (s_actual_mva / sn_mva * 100.0) if sn_mva > 0 else 0.0
                    
                    
                    # Use power-based loading (more reliable for transformers)
                    loading_percent = loading_by_power
                except Exception as e:
                    loading_percent = 0.0
            else:
                # Transformer is disabled - report zero values
                p_hv_mw = q_hv_mvar = p_lv_mw = q_lv_mvar = pl_mw = ql_mvar = 0.0
                i_hv_ka = i_lv_ka = 0.0
                loading_percent = 0.0

            # Convert IDs back to hash format for frontend
            frontend_name = key
            frontend_id = TransformersDictId[key]
            
            transformer = TransformerOut(
                name=frontend_name, 
                id=frontend_id, 
                i_hv_ka=i_hv_ka, 
                i_lv_ka=i_lv_ka, 
                loading_percent=loading_percent,
                p_hv_mw=p_hv_mw,
                q_hv_mvar=q_hv_mvar,
                p_lv_mw=p_lv_mw,
                q_lv_mvar=q_lv_mvar,
                pl_mw=pl_mw,
                ql_mvar=ql_mvar
            )
            transformersList.append(transformer)
                        
        except Exception as e:
            # Still add the transformer to results with zero values
            try:
                frontend_name = key
                frontend_id = TransformersDictId[key]
                transformer = TransformerOut(
                    name=frontend_name, 
                    id=frontend_id, 
                    i_hv_ka=0.0, 
                    i_lv_ka=0.0, 
                    loading_percent=0.0,
                    p_hv_mw=0.0,
                    q_hv_mvar=0.0,
                    p_lv_mw=0.0,
                    q_lv_mvar=0.0,
                    pl_mw=0.0,
                    ql_mvar=0.0
                )
                transformersList.append(transformer)
            except:
                pass

    # Process 3-winding transformer results
    for key, trafo_name in Transformers3WDict.items():
        try:
            dss.Circuit.SetActiveElement(f"Transformer.{trafo_name}")
            is_enabled = dss.CktElement.Enabled()
            p_hv_mw = q_hv_mvar = p_mv_mw = q_mv_mvar = p_lv_mw = q_lv_mvar = 0.0
            i_hv_ka = i_mv_ka = i_lv_ka = 0.0
            loading_percent = 0.0
            if is_enabled:
                powers = dss.CktElement.Powers()
                currents = dss.CktElement.Currents()
                n_conductors = dss.CktElement.NumConductors()
                n_phases = dss.CktElement.NumPhases()
                n_terminals = dss.CktElement.NumTerminals()
                if len(powers) >= 6 and n_terminals >= 3:
                    p_hv_kw, q_hv_kvar = _opendss_terminal_pq_kw(powers, 0, n_conductors, n_phases)
                    p_mv_kw, q_mv_kvar = _opendss_terminal_pq_kw(powers, 1, n_conductors, n_phases)
                    p_lv_kw, q_lv_kvar = _opendss_terminal_pq_kw(powers, 2, n_conductors, n_phases)
                    p_hv_mw = p_hv_kw / 1000.0
                    q_hv_mvar = q_hv_kvar / 1000.0
                    p_mv_mw = p_mv_kw / 1000.0
                    q_mv_mvar = q_mv_kvar / 1000.0
                    p_lv_mw = p_lv_kw / 1000.0
                    q_lv_mvar = q_lv_kvar / 1000.0
                if len(currents) >= 6 and n_terminals >= 3:
                    i_hv_ka = _opendss_terminal_i_ka(currents, 0, n_conductors, n_phases)
                    i_mv_ka = _opendss_terminal_i_ka(currents, 1, n_conductors, n_phases)
                    i_lv_ka = _opendss_terminal_i_ka(currents, 2, n_conductors, n_phases)
                # The worst winding, each against its own rating: the HV side
                # alone read the transmission grid's main transformer at 14.6 %
                # (5.8 MVA of 40) while its 15 MVA tertiary carried 19.7 %.
                sn = {'hv': 100.0, 'mv': 100.0, 'lv': 100.0}
                for elem_key, elem_data in in_data.items():
                    if isinstance(elem_data, dict) and elem_data.get('typ', '').startswith('Three Winding'):
                        if _sanitize_opendss_name(elem_data.get('name', '')) == trafo_name:
                            for side in sn:
                                try:
                                    sn[side] = float(elem_data.get(f'sn_{side}_mva', 100))
                                except (TypeError, ValueError):
                                    pass
                            break
                loading_percent = max(
                    (math.hypot(p, q) / sn[side] * 100.0) if sn[side] > 0 else 0.0
                    for side, p, q in (('hv', p_hv_mw, q_hv_mvar), ('mv', p_mv_mw, q_mv_mvar),
                                       ('lv', p_lv_mw, q_lv_mvar)))
            frontend_id = Transformers3WDictId.get(key, key)
            t3w = Transformer3WOut(name=key, id=frontend_id, i_hv_ka=i_hv_ka, i_mv_ka=i_mv_ka, i_lv_ka=i_lv_ka,
                                   loading_percent=loading_percent, p_hv_mw=p_hv_mw, q_hv_mvar=q_hv_mvar,
                                   p_mv_mw=p_mv_mw, q_mv_mvar=q_mv_mvar, p_lv_mw=p_lv_mw, q_lv_mvar=q_lv_mvar)
            transformers3wList.append(t3w)
        except Exception:
            try:
                transformers3wList.append(Transformer3WOut(name=key, id=Transformers3WDictId.get(key, key),
                                                         i_hv_ka=0.0, i_mv_ka=0.0, i_lv_ka=0.0, loading_percent=0.0))
            except:
                pass

    # Process capacitor results
    if dss.Capacitors.Count() > 0:
        dss.Capacitors.First()
        for _ in range(dss.Capacitors.Count()):
            try:
                cap_name = dss.Capacitors.Name()
                for key, value in CapacitorsDict.items():
                    # OpenDSS lowercases names, so compare case-insensitively
                    if value.lower() == cap_name.lower() or key.lower() == cap_name.lower():
                        try:
                            powers = dss.CktElement.Powers()
                            if len(powers) >= 6:
                                p_raw = powers[0] + powers[2] + powers[4]
                                q_raw = powers[1] + powers[3] + powers[5]
                                p_mw = p_raw / 1000.0 if not math.isnan(p_raw) else 0.0
                                q_mvar = q_raw / 1000.0 if not math.isnan(q_raw) else 0.0
                            else:
                                p_mw = q_mvar = 0.0

                            vm_pu, _ = _opendss_active_element_voltage(dss)
                            # Convert IDs back to hash format for frontend
                            frontend_name = key
                            frontend_id = CapacitorsDictId[key]
                            
                            capacitor = CapacitorOut(
                                name=frontend_name, 
                                id=frontend_id, 
                                p_mw=p_mw, 
                                q_mvar=q_mvar, 
                                vm_pu=vm_pu
                            )
                            capacitorsList.append(capacitor)
                            break
                        except Exception as e:
                            continue
            except Exception as e:
                pass
            dss.Capacitors.Next()
    
    # Process shunt results (reactors in OpenDSS)
    # Use alternative method if dss.reactors is not available
    
    try:
        # Process each expected shunt directly by setting it as active element
        if ShuntsDict:
            for key, value in ShuntsDict.items():
                # value is OpenDSS element name (ShuntReactor_xxx for Reactor element)
                dss_elem_name = value
                try:
                    # A Reactor, or a Capacitor where its q_mvar is negative: under the wrong class, whichever element
                    # was active before was reported as this one. Then legacy Generator.
                    dss_class = (_opendss_shunt_meta.get(key) or {}).get('dss_class', 'Reactor')
                    try:
                        dss.Circuit.SetActiveElement(f"{dss_class}.{dss_elem_name}")
                    except Exception:
                        try:
                            dss.Circuit.SetActiveElement(f"Reactor.{dss_elem_name.lower()}")
                        except Exception:
                            try:
                                dss.Circuit.SetActiveElement(f"Generator.{dss_elem_name}")
                            except Exception:
                                try:
                                    dss.Circuit.SetActiveElement(f"Generator.{dss_elem_name.lower()}")
                                except Exception:
                                    try:
                                        dss.Circuit.SetActiveElement(f"Load.{dss_elem_name}")
                                    except Exception:
                                        pass
                    
                    # Get element info
                    element_name = dss.CktElement.Name()
                    
                    # Get powers
                    powers = dss.CktElement.Powers()
                    
                    # Reactors can be single-phase or three-phase
                    if len(powers) >= 6:
                        # Three-phase reactor
                        p_raw = powers[0] + powers[2] + powers[4]
                        q_raw = powers[1] + powers[3] + powers[5]
                    elif len(powers) >= 2:
                        # Single-phase reactor
                        p_raw = powers[0]
                        q_raw = powers[1]
                    else:
                        p_raw = 0.0
                        q_raw = 0.0
                    
                    # Convert to MW/MVar and handle NaN
                    p_mw = (p_raw / 1000.0) if (not math.isnan(p_raw) and not math.isinf(p_raw)) else 0.0
                    q_mvar = (q_raw / 1000.0) if (not math.isnan(q_raw) and not math.isinf(q_raw)) else 0.0
                    

                    # Get voltage value from the shunt's bus using user-specified base voltage
                    vm_pu = 1.0
                    try:
                        # Get the bus that this shunt is connected to
                        bus_names = dss.CktElement.BusNames()
                        if len(bus_names) > 0:
                            bus_name = bus_names[0].split('.')[0]  # Remove phase info
                            dss.Circuit.SetActiveBus(bus_name)
                            # Get actual voltage in kV (line-to-line)
                            voltages = dss.Bus.Voltages()  # in Volts
                            if len(voltages) >= 6:
                                Va = complex(voltages[0]/1000, voltages[1]/1000)
                                Vb = complex(voltages[2]/1000, voltages[3]/1000)
                                Vc = complex(voltages[4]/1000, voltages[5]/1000)
                                # Positive sequence L-L voltage
                                a = complex(-0.5, math.sqrt(3)/2)
                                a2 = complex(-0.5, -math.sqrt(3)/2)
                                V1 = (Va + a * Vb + a2 * Vc) / 3
                                V1_ll_kv = abs(V1) * math.sqrt(3)
                                try:
                                    base_ln = float(dss.Bus.kVBase())
                                    if base_ln > 0:
                                        vm_pu = V1_ll_kv / (base_ln * math.sqrt(3))
                                except (TypeError, ValueError):
                                    base_ln = 0
                                if not base_ln:
                                    base_kv = _opendss_busbar_vn_kv(BusbarsDictVoltage, bus_name)
                                    if base_kv:
                                        vm_pu = V1_ll_kv / float(base_kv)
                    except Exception as e:
                        pass

                    # Convert IDs back to hash format for frontend
                    frontend_name = key
                    frontend_id = ShuntsDictId[key]
                    
                    shunt = ShuntOut(
                        name=frontend_name, 
                        id=frontend_id, 
                        p_mw=p_mw, 
                        q_mvar=q_mvar, 
                        vm_pu=vm_pu
                    )
                    shuntsList.append(shunt)
                    
                except Exception as e:
                    continue
        else:
            pass
    except Exception as e:
        pass
    # Process storage results
    if hasattr(dss, 'Storages') and dss.Storages.Count() > 0:
        dss.Storages.First()
        for _ in range(dss.Storages.Count()):
            try:
                storage_name = dss.Storages.Name()
                for key, value in StoragesDict.items():
                    # OpenDSS lowercases names, so compare case-insensitively
                    if value.lower() == storage_name.lower() or key.lower() == storage_name.lower():
                        try:
                            powers = dss.CktElement.Powers()
                            if len(powers) >= 6:
                                p_raw = powers[0] + powers[2] + powers[4]
                                q_raw = powers[1] + powers[3] + powers[5]
                                p_mw = p_raw / 1000.0 if not math.isnan(p_raw) else 0.0
                                q_mvar = q_raw / 1000.0 if not math.isnan(q_raw) else 0.0
                            else:
                                p_mw = q_mvar = 0.0

                            # Convert IDs back to hash format for frontend
                            frontend_name = key
                            frontend_id = StoragesDictId[key]
                            
                            inv_mode = storage_inv_mode_by_id.get(str(frontend_id), '')
                            vm_pu_val = None
                            try:
                                dss.Circuit.SetActiveElement(f'Storage.{storage_name}')
                                bus_names = dss.CktElement.BusNames()
                                if bus_names:
                                    dss.Circuit.SetActiveBus(bus_names[0].split('.')[0])
                                    v_mag = dss.Bus.puVmagAngle()
                                    if v_mag and len(v_mag) >= 1:
                                        vm_pu_val = float(v_mag[0])
                            except Exception:
                                pass

                            storage_note = ''
                            req = None
                            for _dname, _dreq in _opendss_storage_dispatch.items():
                                if str(_dname).lower() == str(storage_name).lower() or str(_dname).lower() == str(key).lower():
                                    req = _dreq
                                    break
                            if req is not None:
                                storage_note = _storage_idle_note(req, p_mw)
                                if storage_note:
                                    _opendss_warn(f"Storage '{req.get('user_name') or storage_name}': {storage_note}")

                            storage = StorageOut(
                                name=frontend_name, 
                                id=frontend_id, 
                                p_mw=p_mw, 
                                q_mvar=q_mvar,
                                inv_control_mode=inv_mode,
                                vm_pu=vm_pu_val,
                                note=storage_note
                            )
                            storagesList.append(storage)
                            break
                        except Exception as e:
                            continue
                    else:
                        pass
            except Exception as e:
                pass
            dss.Storages.Next()

    # Process PVSystem results (matching notebook approach)
    if hasattr(dss, 'PVsystems'):
        if dss.PVsystems.Count() > 0:
            dss.PVsystems.First()
            for _ in range(dss.PVsystems.Count()):
                try:
                    pvsystem_name = dss.PVsystems.Name()
                    
                    for key, value in PVSystemsDict.items():
                        # OpenDSS lowercases names, so compare case-insensitively
                        if value.lower() == pvsystem_name.lower() or key.lower() == pvsystem_name.lower():
                            try:
                                # Get powers (in kW and kvar) - sum all three phases
                                powers = dss.CktElement.Powers()
                                if len(powers) >= 6:
                                    p_raw = powers[0] + powers[2] + powers[4]
                                    q_raw = powers[1] + powers[3] + powers[5]
                                    # PVSystem reports generation as negative (power OUT of element).
                                    # Negate to match Electrisim/pandapower convention (+ = injection).
                                    p_mw = -(p_raw / 1000.0) if not math.isnan(p_raw) else 0.0
                                    q_mvar = -(q_raw / 1000.0) if not math.isnan(q_raw) else 0.0
                                else:
                                    p_mw = q_mvar = 0.0

                                vm_pu, va_degree = _opendss_active_element_voltage(dss)
                                irradiance = 1.0
                                temperature = 25.0
                                
                                try:
                                    # Get irradiance and temperature from PVSystem properties
                                    if hasattr(dss.PVsystems, 'Irradiance'):
                                        irradiance = dss.PVsystems.Irradiance()
                                    if hasattr(dss.PVsystems, 'Pmpp'):
                                        temperature = 25  # Default temperature if not available
                                except Exception as e:
                                    pass

                                # Convert IDs back to hash format for frontend
                                frontend_name = key
                                frontend_id = PVSystemsDictId[key]
                                inv_mode = pv_inv_mode_by_id.get(str(frontend_id), '')

                                pvsystem = PVSystemOut(
                                    name=frontend_name,
                                    id=frontend_id,
                                    p_mw=p_mw,
                                    q_mvar=q_mvar,
                                    vm_pu=vm_pu,
                                    va_degree=va_degree,
                                    irradiance=irradiance,
                                    temperature=temperature,
                                    inv_control_mode=inv_mode
                                )
                                pvsystemsList.append(pvsystem)
                                break
                            except Exception as e:
                                continue
                except Exception as e:
                    pass
                dss.PVsystems.Next()
        
    else:
        pass
    # Process external grid results (deduplicate by matched_key so each grid appears once)
    added_external_grid_keys = set()
    if hasattr(dss, 'Vsources') and dss.Vsources.Count() > 0:
        dss.Vsources.First()
        for _ in range(dss.Vsources.Count()):
            try:
                vsource_name = dss.Vsources.Name()

                matched_key = None
                if vsource_name.lower() in ['source', 'sourcebus']:
                    # The default circuit source was configured with the first external
                    # grid's parameters via "Edit Vsource.source". Map it back.
                    if circuit_source_element_name:
                        matched_key = circuit_source_element_name
                    else:
                        # No external grid mapped to circuit source; skip
                        dss.Vsources.Next()
                        continue
                else:
                    # Try to find matching external grid by checking various name formats (case-insensitive)
                    for key, value in ExternalGridsDict.items():
                        # OpenDSS lowercases names, so compare case-insensitively
                        if (value.lower() == vsource_name.lower() or key.lower() == vsource_name.lower()):
                            matched_key = key
                            break

                if matched_key and matched_key not in added_external_grid_keys:
                    added_external_grid_keys.add(matched_key)
                    try:
                        dss.Circuit.SetActiveElement(f"Vsource.{vsource_name}")
                        powers = dss.CktElement.Powers()
                        p_raw, q_raw = _opendss_ckt_pq_mw(powers, 0)
                        # OpenDSS: positive = power INTO source; frontend: positive = supply FROM source
                        p_mw = -p_raw if not math.isnan(p_raw) else 0.0
                        q_mvar = -q_raw if not math.isnan(q_raw) else 0.0

                        # Calculate power factor (use absolute values for magnitude)
                        pf = 1.0
                        if p_mw != 0 or q_mvar != 0:
                            s_mva = math.sqrt(p_mw**2 + q_mvar**2)
                            if s_mva > 0:
                                pf = abs(p_mw) / s_mva

                        # Calculate Q/P ratio
                        q_p = 0.0
                        if p_mw != 0:
                            q_p = q_mvar / p_mw

                        # Use name/id as stored (underscore format to match pandapower/frontend)
                        frontend_name = matched_key
                        frontend_id = ExternalGridsDictId[matched_key]
                        
                        externalGrid = ExternalGridOut(
                            name=frontend_name,
                            id=frontend_id,
                            p_mw=p_mw,
                            q_mvar=q_mvar,
                            pf=pf,
                            q_p=q_p
                        )
                        externalGridsList.append(externalGrid)
                    except Exception as e:
                        pass
            except Exception as e:
                pass
            dss.Vsources.Next()
    
    # Build final result using simplified structure (no output classes)
    result = {}
    
    if busbarList:
        result['busbars'] = busbarList
    if linesList:
        result['lines'] = linesList
    if loadsList:
        result['loads'] = loadsList
    if transformersList:
        result['transformers'] = transformersList
    if transformers3wList:
        result['transformers3w'] = transformers3wList
    if shuntsList:
        result['shunts'] = shuntsList
    if capacitorsList:
        result['capacitors'] = capacitorsList
    if generatorsList:
        result['generators'] = generatorsList
    if storagesList:
        result['storages'] = storagesList
    if pvsystemsList:
        result['pvsystems'] = pvsystemsList
    if externalGridsList:
        result['externalgrids'] = externalGridsList
    if _opendss_warnings:
        result['warnings'] = list(_opendss_warnings)
    if monte_carlo_mode:
        # The model gives no element a daily or yearly profile, so M2's days
        # and M3's hour vary nothing but storage.
        if mode.upper() == 'M2':
            monte_carlo_notes.append(
                f'Each day is solved hour by hour: {monte_carlo_number} days x 24 h = '
                f'{monte_carlo_samples_total} samples. The loads carry no daily profile, so a '
                "day's load factor holds all day; storage starts each day as drawn and follows "
                'its dispatch through the day.')
        elif mode.upper() == 'M3':
            hour = monte_carlo_hour if monte_carlo_hour not in (None, '') else 0
            monte_carlo_notes.append(
                f'The hour ({hour}) has no effect: the loads carry no yearly profile.')
        result['monte_carlo'] = _build_monte_carlo_result(
            mode.upper(), monte_carlo_number, monte_carlo_random, monte_carlo_bus_samples,
            monte_carlo_line_samples, monte_carlo_converged_count,
            n_samples=monte_carlo_samples_total,
            random_description=monte_carlo_random_description, notes=monte_carlo_notes)

    # Add OpenDSS commands to result if export was requested
    if export_commands and opendss_commands:
        commands_text = '\n'.join(opendss_commands)
        result['opendss_commands'] = commands_text

    # Custom JSON encoder to handle NaN values
    def safe_json_serializer(obj):
        if hasattr(obj, '__dict__'):
            result_dict = {}
            for key, value in obj.__dict__.items():
                if isinstance(value, float) and math.isnan(value):
                    result_dict[key] = 0.0
                elif isinstance(value, list):
                    result_dict[key] = [safe_json_serializer(item) for item in value]
                else:
                    result_dict[key] = safe_json_serializer(value) if hasattr(value, '__dict__') else value
            return result_dict
        elif isinstance(obj, float) and math.isnan(obj):
            return 0.0
        elif isinstance(obj, list):
            return [safe_json_serializer(item) for item in obj]
        else:
            return obj

    try:
        # Optimized: Remove indent=4 to reduce payload size by ~40%
        response = json.dumps(result, default=safe_json_serializer, separators=(',', ':'))
        
        return response
    except Exception as json_error:
        return json.dumps({"error": "JSON serialization failed", "message": str(json_error)}, separators=(',', ':'))
        
        #U[pu],angle[degree]
        #print(dss.Bus.puVmagAngle())    
        #dss.Circuit.SetActiveElement(dss.bus.name)
        #print(dss.CktElement.Powers())
        #print(dss.circuit.total_power)
    #P[MW]
    #Q[MVar]
    #PF
        
        
# The share of a transformer's winding resistance that is eddy loss at the fundamental, %: it grows with h^2. 20 % is
# what ETAP's results show on the benchmark's radial grid, on a 40 and a 0.8 MVA transformer (24 Dec 2026).
HARMONIC_TRANSFORMER_EDDY_PERCENT = 20.0


def _harmonic_line_r(h, cable):
    """
    A line's resistance at harmonic h over its own at the fundamental: IEEE
    Std 399's skin effect, 1 + 0.646 h^2 / (192 + 0.518 h^2) for an overhead
    line and 0.187 + 0.532 sqrt(h) for a cable (no less than 1), both of the
    d.c. resistance.
    """
    if cable:
        return max(1.0, 0.187 + 0.532 * math.sqrt(h))
    dc = lambda n: 1.0 + 0.646 * n * n / (192.0 + 0.518 * n * n)
    return dc(h) / dc(1.0)


def _harmonic_transformer_r(h, eddy_percent):
    """A transformer's resistance at harmonic h over its own at the fundamental: its eddy-loss share grows with h^2."""
    p = eddy_percent / 100.0
    return 1.0 - p + p * h * h


def _harmonic_resistances(dss, in_data, lines, transformers):
    """
    What the skin effect changes, as OpenDSS holds it at the fundamental:
    ([(line, R1, R0, is a cable)], [(transformer, its windings' %R)]). Not an
    impedance element, whose R is entered as it is; nor a transformer drawn
    with XRConst, whose R OpenDSS raises itself.
    """
    drawn = {str(el.get('name')): el for el in in_data.values()
             if isinstance(el, dict) and str(el.get('typ', '')).startswith('Line')}
    line_rows, trafo_rows = [], []
    for key, name in lines.items():
        if str(key) in drawn:
            dss.Lines.Name(name)
            line_rows.append((name, dss.Lines.R1(), dss.Lines.R0(), str(drawn[str(key)].get('type') or '').strip().lower() == 'cs'))
    for name in transformers:
        dss.Transformers.Name(name)
        if str(dss.Properties.Value('XRConst')).strip().lower() in ('yes', 'true'):
            continue
        percent = []
        for w in range(1, dss.Transformers.NumWindings() + 1):
            dss.Transformers.Wdg(w)
            percent.append(dss.Transformers.R())
        trafo_rows.append((name, percent))
    return line_rows, trafo_rows


def _set_harmonic_resistances(execute_dss_command, rows, h, eddy_percent):
    """Each line's and transformer's resistance at harmonic h."""
    line_rows, trafo_rows = rows
    for name, r1, r0, cable in line_rows:
        k = _harmonic_line_r(h, cable)
        execute_dss_command(f'Edit Line.{name} R1={r1 * k:.9g} R0={r0 * k:.9g}')
    k = _harmonic_transformer_r(h, eddy_percent)
    for name, percent in trafo_rows:
        execute_dss_command(f"Edit Transformer.{name} %Rs=[{' '.join(f'{r * k:.9g}' for r in percent)}]")


def _harmonic_charging(dss, transformers):
    """[(transformer, its %imag)] of those with charging: a negative %imag."""
    rows = []
    for name in transformers:
        dss.Transformers.Name(name)
        imag = float(dss.Properties.Value('%imag') or 0.0)
        if imag < 0:
            rows.append((name, imag))
    return rows


def _set_harmonic_charging(execute_dss_command, rows, h):
    """
    Each transformer's charging at harmonic h. OpenDSS divides %imag's
    susceptance by h, as an inductor's; charging is a capacitor, whose
    susceptance grows with h.
    """
    for name, imag in rows:
        execute_dss_command(f'Edit Transformer.{name} %imag={imag * h * h:.9g}')


# An order counts as near a resonance where its voltage is this large, % of the fundamental, and changes by this share when
# every line's and transformer's reactance is 5 % larger. Away from one it follows the reactances, by 5 % at most.
HARMONIC_RESONANCE_PERCENT = 1.0
HARMONIC_RESONANCE_SHIFT = 1.05
HARMONIC_RESONANCE_CHANGE = 0.2


def _harmonic_reactances(dss, lines, transformers):
    """What HARMONIC_RESONANCE_SHIFT changes: ([(line, X1, X0)], [(transformer, {Xhl, Xht, Xlt})])."""
    line_rows, trafo_rows = [], []
    for name in lines:
        dss.Lines.Name(name)
        line_rows.append((name, dss.Lines.X1(), dss.Lines.X0()))
    for name in transformers:
        dss.Transformers.Name(name)
        keys = ('Xhl', 'Xht', 'Xlt') if dss.Transformers.NumWindings() == 3 else ('Xhl',)
        trafo_rows.append((name, {k: float(dss.Properties.Value(k)) for k in keys}))
    return line_rows, trafo_rows


def _harmonic_resonances(dss, execute_dss_command, orders, bus_v, fund_v, reactances, set_order, monitors):
    """
    The orders near a resonance: each solved once more with every reactance a
    little larger. [{order, bus, percent, shifted_percent}], one bus an order, the
    one that moves most. ``set_order(h)`` sets what else depends on the order.
    """
    k = HARMONIC_RESONANCE_SHIFT
    for name, x1, x0 in reactances[0]:
        execute_dss_command(f'Edit Line.{name} X1={x1 * k:.9g} X0={x0 * k:.9g}')
    for name, values in reactances[1]:
        execute_dss_command(f'Edit Transformer.{name} ' + ' '.join(f'{key}={x * k:.9g}' for key, x in values.items()))
    dss.Monitors.ResetAll()
    for h in orders:
        set_order(h)
        execute_dss_command(f'set harmonics=[{h}]')
        execute_dss_command('solve')
    dss.Monitors.SaveAll()
    other = {}
    for monitor, bus in monitors:
        dss.Monitors.Name(monitor)
        if dss.Monitors.SampleCount() != 2 * len(orders):
            continue
        for h, v in zip(orders, list(dss.Monitors.Channel(1))[1::2]):
            v = abs(v) * math.sqrt(3) / 1000.0
            if v > other.get((bus, h), 0.0):
                other[(bus, h)] = v
    out = []
    for h in orders:
        worst = None
        for bus, by_order in bus_v.items():
            v1, v, w = fund_v.get(bus, 0.0), by_order.get(h, 0.0), other.get((bus, h))
            if v1 < 0.001 or w is None or max(v, w) / v1 * 100.0 < HARMONIC_RESONANCE_PERCENT:
                continue
            change = abs(v - w) / max(v, w)
            if change >= HARMONIC_RESONANCE_CHANGE and (worst is None or abs(v - w) / v1 > worst[0]):
                worst = (abs(v - w) / v1, {'order': h, 'bus': bus, 'percent': round(v / v1 * 100.0, 3),
                                           'shifted_percent': round(w / v1 * 100.0, 3)})
        if worst:
            out.append(worst[1])
    return out


def harmonic_analysis(in_data, frequency, mode, algorithm, loadmodel, max_iterations,
                      tolerance, controlmode, harmonics, neglect_load_y=False,
                      export_commands=False, skin_effect=False, transformer_eddy_percent=None):
    """
    Perform OpenDSS harmonic analysis with full per-bus / per-line results.

    Workflow (per OpenDSS docs):
    1. Build the circuit, run a snapshot power flow to initialise.
    2. Read fundamental (h=1) bus voltages as baseline for per-unit.
    3. For each requested harmonic order, set frequency, solve in Direct
       mode, and read bus voltages + line currents.
    4. Compute VTHD per bus and ITHD per line.
    5. Return everything in the same JSON envelope that the frontend
       already knows (busbars, lines, etc.) plus a new
       ``harmonic_analysis`` block with per-element detail.

    ``skin_effect``: the lines' and transformers' resistance rises with
    frequency (_harmonic_line_r, _harmonic_transformer_r), each order solved
    with its own; off, OpenDSS holds it constant, which reads high at a
    resonance. ``transformer_eddy_percent``: the transformers' eddy-loss share
    (HARMONIC_TRANSFORMER_EDDY_PERCENT by default).
    """
    eddy = HARMONIC_TRANSFORMER_EDDY_PERCENT
    if transformer_eddy_percent not in (None, ''):
        try:
            eddy = float(transformer_eddy_percent)
        except (TypeError, ValueError):
            eddy = float('nan')
        if skin_effect and not 0.0 <= eddy <= 100.0:
            return json.dumps({"error": "The transformers' eddy-loss share must be a number from 0 to 100 %."})
    # ---- Parse harmonic orders ------------------------------------------------
    harmonic_orders = []
    if isinstance(harmonics, str):
        for token in harmonics.replace(';', ',').split(','):
            token = token.strip()
            if not token:
                continue
            try:
                h = int(token)
                if h > 0:
                    harmonic_orders.append(h)
            except ValueError:
                continue
    elif isinstance(harmonics, (list, tuple)):
        for h in harmonics:
            try:
                h_int = int(h)
                if h_int > 0:
                    harmonic_orders.append(h_int)
            except (TypeError, ValueError):
                continue
    if not harmonic_orders:
        harmonic_orders = [3, 5, 7, 11, 13]

    # The request as drawn, for Electrisim's own load flow should OpenDSS find no fundamental:
    # building the OpenDSS circuit adds stand-in elements to it.
    import copy as _copy
    drawn_data = _copy.deepcopy(in_data)

    # ---- Step 1: run fundamental power flow for base results -------------------
    # The converters' AC sides once, for both circuits.
    converter_stand_ins = _opendss_converter_stand_ins(in_data, frequency)
    base_result_json = powerflow(
        in_data, frequency, mode, algorithm, loadmodel,
        max_iterations, tolerance, controlmode, export_commands,
        converter_stand_ins=converter_stand_ins
    )
    try:
        base_result = json.loads(base_result_json)
    except Exception:
        return base_result_json
    if "error" in base_result:
        return base_result_json

    # ---- Step 2: Rebuild circuit from scratch for harmonics -------------------
    # The powerflow() call above returns base results but leaves the DSS engine
    # in a state that cannot be reliably re-solved.  We rebuild the circuit
    # completely, add monitors, solve once, and proceed to harmonics.
    opendss_commands = []

    def execute_dss_command(command):
        print(f"[OpenDSS][HARMONICS] {command}")
        dss.Text.Command(command)
        if export_commands:
            opendss_commands.append(command)

    f = frequency
    ext_scan = _prescan_external_grid(in_data)
    # The fundamental solve takes the load flow's fallbacks, each on a freshly
    # built circuit: OpenDSS enters harmonics mode only from a converged
    # solution, and failed with "#487 Circuit must be solved in a fundamental
    # frequency power flow" - a server error - when it had none.
    converged = False
    plan = None
    seed_note = ''
    seed_result = None
    harmonic_plans = _opendss_snapshot_solve_plans(algorithm, max_iterations) + [{
        'label': "generators as sources at Electrisim's load-flow operating point",
        'algorithm': 'Normal', 'max_iterations': max(int(max_iterations or 100), 100),
        'gen_vminpu': None, 'seed_from_pandapower': True}]
    for plan in harmonic_plans:
        opendss_commands.clear()
        execute_dss_command('clear')
        # Before the circuit, whose source takes the frequency set then: after it, the first run gave 0 V.
        execute_dss_command(f'set DefaultBaseFrequency={f}')
        execute_dss_command(_new_circuit_command(ext_scan))
        execute_dss_command(f'set Mode={mode}')
        execute_dss_command(f"set Algorithm={plan['algorithm']}")
        execute_dss_command(f'set LoadModel={loadmodel}')
        execute_dss_command(f'set ControlMode={controlmode}')
        execute_dss_command(f"set MaxIterations={plan['max_iterations']}")
        execute_dss_command(f'set Tolerance={tolerance}')

        try:
            BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(
                in_data, dss, export_commands, opendss_commands)

            (LinesDict, LinesDictId, LoadsDict, LoadsDictId,
             TransformersDict, TransformersDictId,
             Transformers3WDict, Transformers3WDictId,
             ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId,
             GeneratorsDict, GeneratorsDictId,
             StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId,
             ExternalGridsDict, ExternalGridsDictId,
             circuit_source_element_name) = create_other_elements(
                in_data, dss, BusbarsDictVoltage, BusbarsDictConnectionToName,
                export_commands, opendss_commands, execute_dss_command,
                converter_stand_ins=converter_stand_ins)
        except Exception as e:
            return json.dumps({"error": f"Error creating harmonic circuit: {str(e)}"})

        # Add monitors BEFORE solving so they are part of the initial circuit
        def _find_line_buses(line_key):
            for x_key in in_data:
                ed = in_data[x_key]
                typ = ed.get('typ', '')
                # 'Line0', 'Line1', ... as well: a diagram numbers its lines.
                if ((typ.startswith('Line') or typ.startswith('Impedance')) and not _opendss_is_dc_typ(typ)
                        and (ed.get('name', '') == line_key or ed.get('id', '') == LinesDictId.get(line_key, ''))):
                    return ed.get('busFrom', ''), ed.get('busTo', '')
            return '', ''

        def _find_trafo_buses(trafo_key):
            for x_key in in_data:
                ed = in_data[x_key]
                _t = ed.get('typ', '')
                if (_t.startswith("Transformer") or _t.startswith("Two Winding Transformer")) and not _t.startswith("Three Winding Transformer") and (ed.get('name', '') == trafo_key or ed.get('id', '') == TransformersDictId.get(trafo_key, '')):
                    # hv_bus / lv_bus as create_transformer_element reads them:
                    # without, no bus behind a transformer had a monitor (0 % THD).
                    return (ed.get('busFrom') or ed.get('hv_bus') or '',
                            ed.get('busTo') or ed.get('lv_bus') or '')
            return '', ''

        elem_terminal_to_bus = []

        for line_key, dss_line_name in LinesDict.items():
            execute_dss_command(f'New Monitor.mon_{dss_line_name} element=Line.{dss_line_name} terminal=1 mode=0')
            execute_dss_command(f'New Monitor.mon_{dss_line_name}_t2 element=Line.{dss_line_name} terminal=2 mode=0')
            bf, bt = _find_line_buses(line_key)
            if bf and bf in BusbarsDictConnectionToName:
                bus_key = BusbarsDictConnectionToName.get(bf, bf).lower()
                elem_terminal_to_bus.append(('Line', dss_line_name, 1, bus_key))
            if bt and bt in BusbarsDictConnectionToName:
                bus_key = BusbarsDictConnectionToName.get(bt, bt).lower()
                elem_terminal_to_bus.append(('Line', dss_line_name, 2, bus_key))

        for trafo_key, dss_trafo_name in TransformersDict.items():
            execute_dss_command(f'New Monitor.mon_{dss_trafo_name}_t1 element=Transformer.{dss_trafo_name} terminal=1 mode=0')
            execute_dss_command(f'New Monitor.mon_{dss_trafo_name}_t2 element=Transformer.{dss_trafo_name} terminal=2 mode=0')
            bf, bt = _find_trafo_buses(trafo_key)
            if bf and bf in BusbarsDictConnectionToName:
                bus_key = BusbarsDictConnectionToName.get(bf, bf).lower()
                elem_terminal_to_bus.append(('Transformer', dss_trafo_name, 1, bus_key))
            if bt and bt in BusbarsDictConnectionToName:
                bus_key = BusbarsDictConnectionToName.get(bt, bt).lower()
                elem_terminal_to_bus.append(('Transformer', dss_trafo_name, 2, bus_key))

        # Three-winding transformers too: a bus reached only through one (a
        # tertiary, say) otherwise had no monitor and reported 0 % THD.
        for trafo_key, dss_trafo_name in Transformers3WDict.items():
            ed = next((in_data[k] for k in in_data
                       if isinstance(in_data[k], dict)
                       and str(in_data[k].get('typ', '')).startswith('Three Winding Transformer')
                       and (in_data[k].get('name', '') == trafo_key
                            or in_data[k].get('id', '') == Transformers3WDictId.get(trafo_key, ''))), None)
            if ed is None:
                continue
            for terminal, field in ((1, 'hv_bus'), (2, 'mv_bus'), (3, 'lv_bus')):
                execute_dss_command(f'New Monitor.mon_{dss_trafo_name}_t{terminal} '
                                    f'element=Transformer.{dss_trafo_name} terminal={terminal} mode=0')
                ref = ed.get(field, '')
                if ref and ref in BusbarsDictConnectionToName:
                    elem_terminal_to_bus.append(('Transformer', dss_trafo_name, terminal,
                                                 BusbarsDictConnectionToName.get(ref, ref).lower()))

        # ---- Step 3: Solve fundamental power flow on the fresh circuit --------
        if neglect_load_y:
            execute_dss_command('set NeglectLoadY=Yes')

        try:
            if plan.get('seed_from_pandapower'):
                seeded, why, seed_result = _opendss_seed_generators_from_pandapower(
                    dss, execute_dss_command, drawn_data, frequency, GeneratorsDict)
                print(f"[OpenDSS][HARMONICS] Generators seeded from Electrisim's load flow: {seeded} {why}")
                if not seeded:
                    plan = dict(plan, label=f"{plan['label']}: {why}")
                    if any(p.get('set_points_free') for p in harmonic_plans):
                        continue
                    break
                # From a start near the operating point: loads as constant impedance first (a linear
                # solve, its voltages close to Electrisim's), then as set. From the no-load start
                # OpenDSS found the high-voltage solution on GB reduced (1.45 pu at 1.0 pu buses).
                execute_dss_command('set LoadModel=Admittance')
                execute_dss_command('solve')
                execute_dss_command(f'set LoadModel={loadmodel}')
                execute_dss_command('solve')
                converged = _opendss_circuit_converged(dss) and dss.Solution.Converged()
                seed_note = ("OpenDSS's own load flow found no solution for this grid (its voltage-controlled "
                             "generators), so the fundamental is Electrisim's load flow: each voltage-controlled "
                             "generator is the source behind its subtransient reactance that OpenDSS uses for it "
                             "at harmonic frequencies, set to deliver the P and Q Electrisim's load flow gives it.")
                worst = _opendss_seed_mismatch(dss, seed_result) if converged else None
                if worst and worst[0] > 0.01:
                    seed_note += (f" OpenDSS's network does not reproduce that load flow: bus {worst[1]} is at "
                                  f"{worst[2]:.3f} pu against {worst[3]:.3f} pu ({worst[0]:.3f} pu apart), so "
                                  "the two models of the grid differ - for example delta-wye transformers, which "
                                  "OpenDSS shifts by 30 degrees and pandapower by their shift_degree, closing a "
                                  "loop with a net phase shift. Treat these harmonic results with care.")
            else:
                converged = (_opendss_solve_snapshot_plan(dss, execute_dss_command, plan, GeneratorsDict)
                             and dss.Solution.Converged())
                _opendss_queue_unheld_plan(harmonic_plans, plan)
                if converged and plan.get('set_points_free'):
                    _opendss_warn(SET_POINTS_FREE_NOTE)
        except Exception as e:
            print(f"[OpenDSS][HARMONICS] Fundamental solve failed ({plan['label']}): {e}")
            converged = False
        print(f"[OpenDSS][HARMONICS] Fresh circuit solve converged: {converged} ({plan['label']})")
        if converged:
            break

    if not converged:
        return json.dumps({"error": (
            "Harmonic analysis needs a converged fundamental-frequency load flow, and OpenDSS's did "
            f"not converge ({plan['label'] if plan else algorithm}, every fallback tried). Run the "
            "OpenDSS load flow on its own to see its last iterate, or compare with pandapower.")})

    # Read fundamental voltages and currents for THD base computation
    user_bus_names = list(set(BusbarsDictConnectionToName.values()))

    def _read_bus_voltages_ll_kv():
        """Return dict  bus_key(lower) -> V_ll_kV  for user buses."""
        result_map = {}
        for bus_key in user_bus_names:
            try:
                dss.Circuit.SetActiveBus(bus_key)
                voltages = dss.Bus.Voltages()
                if len(voltages) >= 6:
                    Va = complex(voltages[0], voltages[1]) / 1000.0
                    Vb = complex(voltages[2], voltages[3]) / 1000.0
                    Vc = complex(voltages[4], voltages[5]) / 1000.0
                    a_op = complex(-0.5, math.sqrt(3) / 2)
                    a2 = complex(-0.5, -math.sqrt(3) / 2)
                    V1 = (Va + a_op * Vb + a2 * Vc) / 3.0
                    val = abs(V1) * math.sqrt(3)
                    result_map[bus_key.lower()] = val if not math.isnan(val) else 0.0
                else:
                    Va = complex(voltages[0], voltages[1]) / 1000.0
                    val = abs(Va) * math.sqrt(3)
                    result_map[bus_key.lower()] = val if not math.isnan(val) else 0.0
            except Exception:
                result_map[bus_key.lower()] = 0.0
        return result_map

    def _read_line_currents_a():
        """Return dict  line_key -> I_from_A  for user lines."""
        result_map = {}
        for key in LinesDict:
            try:
                dss.Circuit.SetActiveElement(f"Line.{LinesDict[key]}")
                currents = dss.CktElement.CurrentsMagAng()
                if len(currents) >= 2:
                    result_map[key] = currents[0]
                else:
                    result_map[key] = 0.0
            except Exception:
                result_map[key] = 0.0
        return result_map

    fund_bus_v = _read_bus_voltages_ll_kv()
    fund_line_i = _read_line_currents_a()

    print(f"[OpenDSS][HARMONICS] Fundamental bus voltages (first 5): { {k: v for k, v in list(fund_bus_v.items())[:5]} }")
    print(f"[OpenDSS][HARMONICS] Fundamental line currents (first 3): { {k: v for k, v in list(fund_line_i.items())[:3]} }")

    # ---- Step 4: Enter harmonics mode ----------------------------------------
    all_harmonics = sorted(set([1] + harmonic_orders))
    h_str = '[' + ','.join(str(h) for h in all_harmonics) + ']'
    execute_dss_command(f'set harmonics={h_str}')
    # Entering harmonics mode writes the circuit's saved voltages to a file; on Windows the file
    # just written can be held a moment (a virus scan, the last run's handle) and the study failed
    # with "being used by another process" - the next run passed. A few short retries.
    import time as _time
    for attempt in range(4):
        try:
            execute_dss_command('set mode=harmonics')
            break
        except Exception as e:
            if attempt < 3 and 'used by another process' in str(e):
                _time.sleep(0.5 * (attempt + 1))
                continue
            return json.dumps({"error": f"OpenDSS could not enter harmonics mode: {e}"})

    # ---- Step 5: Apply harmonic-specific modifications and solve harmonics ----
    if _opendss_add_harmonic_damping(converter_stand_ins, BusbarsDictVoltage, BusbarsDictConnectionToName,
                                     execute_dss_command):
        print("[OpenDSS][HARMONICS] Grid-forming PCS active damping added across their terminals")

    def _bus_num(s):
        if not s:
            return None
        m = re.match(r'^(\d+)_', str(s))
        return int(m.group(1)) if m else None

    hvdc_trafos = {}
    for x_key in in_data:
        ed = in_data[x_key]
        if ed.get('typ') != 'Transformer':
            continue
        bf = BusbarsDictConnectionToName.get(ed.get('busFrom', ''), ed.get('busFrom', ''))
        bt = BusbarsDictConnectionToName.get(ed.get('busTo', ''), ed.get('busTo', ''))
        bf_num = _bus_num(bf)
        bt_num = _bus_num(bt)
        if bf_num != 3 or bt_num not in (301, 302):
            continue
        trafo_name = TransformersDict.get(ed.get('name', '')) or ed.get('name', '')
        if trafo_name:
            hvdc_trafos[bt_num] = trafo_name

    if 301 in hvdc_trafos and 302 in hvdc_trafos:
        # The HVDC benchmark's own setting. On any other circuit a delta
        # winding with nothing grounded beyond it - a PCS transformer whose
        # PCS OpenDSS leaves out, a generator step-up - floats without the
        # antifloat shunt, and every harmonic solve came out NaN (0 % THD).
        execute_dss_command('batchedit transformer..* ppm_antifloat=0')
        execute_dss_command(f"Edit Transformer.{hvdc_trafos[301]} conns=[wye wye]")
        execute_dss_command(f"Edit Transformer.{hvdc_trafos[302]} conns=[wye delta] leadlag=lead")
        print("[OpenDSS][HARMONICS] Applied HVDC harmonics cancelling: 3->301 wye-wye, 3->302 wye-delta leadlag=lead")

    sampled_orders = all_harmonics
    try:
        trafo_names = list(TransformersDict.values()) + list(Transformers3WDict.values())
        charging = _harmonic_charging(dss, trafo_names)
        rows = _harmonic_resistances(dss, in_data, LinesDict, trafo_names) if skin_effect else ([], [])

        def set_order(h):
            _set_harmonic_resistances(execute_dss_command, rows, h, eddy)
            _set_harmonic_charging(execute_dss_command, charging, h)

        if skin_effect or charging:
            # Each order on its own, its resistances and charging set first. Every solve samples the fundamental's
            # saved voltages before its own order.
            sampled_orders = [n for h in all_harmonics if h > 1 for n in (1, h)]
            for h in sampled_orders[1::2]:
                set_order(h)
                execute_dss_command(f'set harmonics=[{h}]')
                execute_dss_command('solve')
        else:
            execute_dss_command('solve')
    except Exception as e:
        return json.dumps({"error": f"OpenDSS harmonic solve failed: {e}"})

    # ---- Step 7: Read per-harmonic data from monitors -------------------------
    # After mode=harmonics solve, monitors have one sample per harmonic step.
    # With VIPolar=True (default), channels are: V1_mag, V1_ang, V2_mag, V2_ang, ...
    # Channel(1) returns an array of V_a magnitudes, one per harmonic in all_harmonics order.
    # Monitors must be saved before reading channel data.
    try:
        dss.Monitors.SaveAll()
        print(f"[OpenDSS][HARMONICS] Monitors saved. all_harmonics={all_harmonics}")
    except Exception as e:
        print(f"[OpenDSS][HARMONICS] SaveAll failed: {e}")

    bus_harmonic_v = {bk.lower(): {} for bk in user_bus_names}
    line_harmonic_i = {lk: {} for lk in LinesDict}
    
    def _monitor_name(elem_type, elem_name, terminal):
        if elem_type == 'Line':
            return f'mon_{elem_name}' if terminal == 1 else f'mon_{elem_name}_t2'
        return f'mon_{elem_name}_t{terminal}'
    
    for elem_type, elem_name, terminal, bus_key in elem_terminal_to_bus:
        try:
            mon_name = _monitor_name(elem_type, elem_name, terminal)
            dss.Monitors.Name(mon_name)
            
            num_channels = dss.Monitors.NumChannels()
            sample_count = dss.Monitors.SampleCount()
            
            if sample_count == 0 or num_channels == 0:
                print(f"[OpenDSS][HARMONICS] Monitor {mon_name}: no data (channels={num_channels}, samples={sample_count})")
                continue
            
            print(f"[OpenDSS][HARMONICS] Monitor {mon_name}: channels={num_channels}, samples={sample_count}, bus_key={bus_key}")
            
            try:
                v_data = list(dss.Monitors.Channel(1))
                print(f"[OpenDSS][HARMONICS]   Channel(1) data ({len(v_data)} values): {v_data}")
            except Exception as ch_e:
                print(f"[OpenDSS][HARMONICS]   Channel(1) error: {ch_e}")
                v_data = []
            
            for idx, h in enumerate(sampled_orders):
                if h == 1 or h not in harmonic_orders:
                    continue
                if bus_key not in bus_harmonic_v:
                    continue
                if idx < len(v_data):
                    v_ll_kv = abs(v_data[idx]) * math.sqrt(3) / 1000.0
                    existing = bus_harmonic_v[bus_key].get(h, 0.0)
                    if v_ll_kv > existing:
                        bus_harmonic_v[bus_key][h] = v_ll_kv
        except Exception as e:
            print(f"[OpenDSS][HARMONICS] Error reading monitor: {e}")
    
    for line_key, dss_line_name in LinesDict.items():
        try:
            mon_name = f'mon_{dss_line_name}'
            dss.Monitors.Name(mon_name)
            
            num_channels = dss.Monitors.NumChannels()
            sample_count = dss.Monitors.SampleCount()
            
            if sample_count == 0 or num_channels == 0:
                print(f"[OpenDSS][HARMONICS] Line monitor {mon_name}: no data (channels={num_channels}, samples={sample_count})")
                continue
            
            i_channel = min(7, num_channels)
            try:
                i_data = list(dss.Monitors.Channel(i_channel))
                if line_key == list(LinesDict.keys())[0]:
                    print(f"[OpenDSS][HARMONICS] Line monitor {mon_name}: Channel({i_channel}) data ({len(i_data)} values): {i_data}")
            except Exception:
                i_data = []
            
            for idx, h in enumerate(sampled_orders):
                if h == 1 or h not in harmonic_orders:
                    continue
                if idx < len(i_data):
                    line_harmonic_i[line_key][h] = abs(i_data[idx])
                else:
                    line_harmonic_i[line_key][h] = 0.0
        except Exception as e:
            print(f"[OpenDSS][HARMONICS] Error reading line current monitor for {dss_line_name}: {e}")

    resonant = []
    try:
        resonant = _harmonic_resonances(
            dss, execute_dss_command, [h for h in harmonic_orders if h > 1], bus_harmonic_v, fund_bus_v,
            _harmonic_reactances(dss, LinesDict.values(), trafo_names), set_order,
            [(f'mon_{name}' if kind == 'Line' and terminal == 1 else f'mon_{name}_t{terminal}', bus)
             for kind, name, terminal, bus in elem_terminal_to_bus])
    except Exception as e:
        print(f"[OpenDSS][HARMONICS] Resonance check left out: {type(e).__name__}: {e}")

    # Debug: print collected harmonic data
    for bk in list(bus_harmonic_v.keys())[:3]:
        print(f"[OpenDSS][HARMONICS] bus_harmonic_v[{bk}] = {bus_harmonic_v[bk]}")
    for lk in list(line_harmonic_i.keys())[:3]:
        print(f"[OpenDSS][HARMONICS] line_harmonic_i[{lk}] = {line_harmonic_i[lk]}")
    print(f"[OpenDSS][HARMONICS] fund_bus_v (first 3): { {k: v for k, v in list(fund_bus_v.items())[:3]} }")
    print(f"[OpenDSS][HARMONICS] fund_line_i (first 3): { {k: v for k, v in list(fund_line_i.items())[:3]} }")

    # ---- Step 7: compute THD --------------------------------------------------
    # Minimum fundamental voltage (kV) to avoid division-by-near-zero inflating THD to 100%
    V1_MIN_KV = 0.001
    bus_thd = {}
    for bk in bus_harmonic_v:
        v1 = fund_bus_v.get(bk, 0.0)
        if v1 >= V1_MIN_KV:
            sum_sq = sum(bus_harmonic_v[bk].get(h, 0.0) ** 2 for h in harmonic_orders)
            bus_thd[bk] = (math.sqrt(sum_sq) / v1) * 100.0
        else:
            bus_thd[bk] = 0.0

    line_thd = {}
    for lk in line_harmonic_i:
        i1 = fund_line_i.get(lk, 0.0)
        if i1 > 0:
            sum_sq = sum(line_harmonic_i[lk].get(h, 0.0) ** 2 for h in harmonic_orders)
            line_thd[lk] = (math.sqrt(sum_sq) / i1) * 100.0
        else:
            line_thd[lk] = 0.0

    if seed_note and seed_result:
        _opendss_take_seed_load_flow(base_result, seed_result, drawn_data, seed_note)

    # ---- Step 8: enrich base_result with harmonic data -------------------------
    if "busbars" in base_result:
        for bus_entry in base_result["busbars"]:
            raw_id = bus_entry.get("id") or bus_entry.get("name", "")
            bus_key = BusbarsDictConnectionToName.get(raw_id, raw_id)
            if bus_key:
                bus_key = bus_key.lower()
            else:
                bus_key = (raw_id or "").lower()
            bus_entry["vthd_percent"] = round(bus_thd.get(bus_key, 0.0), 3)
            v1 = fund_bus_v.get(bus_key, 0.0)
            if v1 > 0:
                bus_entry["fundamental_voltage_kv"] = round(v1, 6)
            per_h = {}
            for h in harmonic_orders:
                per_h[str(h)] = round(bus_harmonic_v.get(bus_key, {}).get(h, 0.0), 6)
            bus_entry["harmonic_voltages_kv"] = per_h
            # IEEE 519-2022's voltage limits for the bus's class, against its THD and its
            # largest single harmonic.
            kv_nom = next((float(v) for k, v in BusbarsDictVoltage.items() if str(k).lower() == bus_key), None)
            if kv_nom and v1 > 0:
                single_lim, thd_lim = ieee519_voltage_limits(kv_nom)
                worst = float(max((100.0 * float(bus_harmonic_v.get(bus_key, {}).get(h, 0.0)) / v1
                                   for h in harmonic_orders), default=0.0))
                bus_entry["ieee519"] = {"thd_limit_percent": thd_lim, "individual_limit_percent": single_lim,
                                        "max_individual_percent": round(worst, 3),
                                        "ok": bool(bus_entry["vthd_percent"] <= thd_lim and worst <= single_lim)}

    if "lines" in base_result:
        for line_entry in base_result["lines"]:
            line_key = line_entry.get("name", "")
            line_entry["ithd_percent"] = round(line_thd.get(line_key, 0.0), 3)
            i1 = fund_line_i.get(line_key, 0.0)
            if i1 > 0:
                line_entry["fundamental_current_a"] = round(i1, 6)
            per_h = {}
            for h in harmonic_orders:
                per_h[str(h)] = round(line_harmonic_i.get(line_key, {}).get(h, 0.0), 6)
            line_entry["harmonic_currents_a"] = per_h

    # Overall metadata
    base_result["harmonic_analysis"] = {
        "executed": True,
        "frequency_hz": frequency,
        "harmonic_orders": harmonic_orders,
        "neglectLoadY": bool(neglect_load_y),
        "skinEffect": bool(skin_effect),
    }
    if skin_effect:
        base_result["harmonic_analysis"]["transformerEddyPercent"] = eddy
    base_result["harmonic_analysis"]["resonances"] = resonant
    if resonant:
        labels = _monte_carlo_labels(in_data)
        said = '; '.join(f"order {r['order']} at bus {labels.get(r['bus'], r['bus'])}, {r['percent']:.3g} % as entered and "
                         f"{r['shifted_percent']:.3g} % with 5 % more reactance" for r in resonant[:5])
        more = f" and {len(resonant) - 5} more order{'s' if len(resonant) > 6 else ''}" if len(resonant) > 5 else ''
        base_result['warnings'] = list(base_result.get('warnings') or []) + [
            f'Near a resonance: {said}{more}. There the voltage hangs on small differences in the network data and on how '
            "resistance rises with frequency, and another program's can differ as much. Take those orders, and the THD they "
            'dominate, as indicative; check the capacitor banks, cable capacitances and transformer data entered.']
    if export_commands:
        existing_text = base_result.get("opendss_commands", "")
        harmonic_text = "\n".join(["# --- HARMONIC ANALYSIS ---"] + opendss_commands) if opendss_commands else ""
        if existing_text and harmonic_text:
            base_result["opendss_commands"] = existing_text + "\n" + harmonic_text
        elif harmonic_text:
            base_result["opendss_commands"] = harmonic_text

    def _to_native_json(obj):
        """Convert numpy types to native Python for JSON serialization."""
        try:
            import numpy as np
            if isinstance(obj, (np.floating, np.float32, np.float64, np.float16)):
                return float(obj)
            if isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
        except ImportError:
            pass
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    def _sanitize_nan(obj):
        """Replace NaN/Inf with null so JSON is parseable by strict parsers (e.g. JSON.parse)."""
        if isinstance(obj, dict):
            return {k: _sanitize_nan(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_nan(v) for v in obj]
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        try:
            import numpy as np
            if isinstance(obj, (np.floating, np.float32, np.float64, np.float16)):
                v = float(obj)
                return None if (math.isnan(v) or math.isinf(v)) else v
        except ImportError:
            pass
        return obj

    try:
        sanitized = _sanitize_nan(base_result)
        return json.dumps(sanitized, default=_to_native_json, allow_nan=False, separators=(',', ':'))
    except Exception as json_error:
        return json.dumps(
            {
                "error": "Harmonic JSON serialization failed",
                "message": str(json_error),
            },
            separators=(',', ':'),
        )


# --- DG Interconnection Screening (OpenDSS) ---------------------------------

def _dg_collect_metrics(dss, BusbarsDictConnectionToName, LinesDict, LinesDictId, ExternalGridsDict):
    """Collect bus voltages (pu), line loadings (%), and source P after a solve."""
    bus_metrics = []
    try:
        for bus_name in dss.Circuit.AllBusNames():
            try:
                dss.Circuit.SetActiveBus(bus_name)
                vmag = dss.Bus.VMagAngle()
                if not vmag:
                    continue
                kv_base = dss.Bus.kVBase()
                if not kv_base or kv_base <= 0:
                    continue
                phases = max(1, int(len(vmag) / 2))
                mags = [vmag[i * 2] for i in range(phases) if i * 2 < len(vmag)]
                if not mags:
                    continue
                v_pu = (sum(mags) / len(mags)) / (kv_base * 1000.0)
                if v_pu < 1e-3:        # cut off by an open switch, not at a low voltage
                    continue
                bus_metrics.append({'name': bus_name, 'vm_pu': float(v_pu)})
            except Exception:
                continue
    except Exception:
        pass

    line_metrics = []
    try:
        for line_name, line_id in (LinesDictId or {}).items():
            try:
                dss.Circuit.SetActiveElement(f'Line.{line_name}')
                norms = dss.CktElement.NormalAmps()
                currents = dss.CktElement.CurrentsMagAng()
                if not currents:
                    continue
                i_mags = [currents[i] for i in range(0, len(currents), 2)]
                i_max = max(i_mags) if i_mags else 0.0
                norm = float(norms) if norms not in (None, 0, 0.0) else 0.0
                if isinstance(norms, (list, tuple)) and norms:
                    norm = float(norms[0] or 0.0)
                loading = (i_max / norm * 100.0) if norm > 0 else 0.0
                line_metrics.append({
                    'name': line_name,
                    'id': line_id,
                    'loading_percent': float(loading),
                    'i_a': float(i_max),
                })
            except Exception:
                continue
    except Exception:
        pass

    # Power the grid supplies: positive importing, negative exporting.
    # OpenDSS reports a source's terminal power as negative while it supplies,
    # and the source is Vsource.source, not the External Grid's cell name -
    # activating that name failed silently and read whatever element was
    # active last, so every screening flagged reverse power.
    # Transformers too, by their windings' current against rated current (as
    # pandapower loads them): only lines were checked, and PV behind a 1 MVA
    # transformer screened clear up to 5 MW with the transformer at 445 %.
    try:
        for trafo_name in dss.Transformers.AllNames() or []:
            if not trafo_name or trafo_name.lower() == 'none':
                continue
            try:
                dss.Circuit.SetActiveElement(f'Transformer.{trafo_name}')
                currents = dss.CktElement.CurrentsMagAng()
                n_cond = dss.CktElement.NumConductors()
                n_phases = dss.CktElement.NumPhases()
                n_term = dss.CktElement.NumTerminals()
                dss.Transformers.Name(trafo_name)
                worst = 0.0
                for w in range(n_term):
                    dss.Transformers.Wdg(w + 1)
                    kva, kv = float(dss.Transformers.kVA()), float(dss.Transformers.kV())
                    if kva <= 0 or kv <= 0:
                        continue
                    rated = kva / (math.sqrt(3) * kv) if n_phases > 1 else kva / kv
                    mags = [currents[2 * (w * n_cond + c)] for c in range(n_phases)
                            if 2 * (w * n_cond + c) < len(currents)]
                    if mags and rated > 0:
                        worst = max(worst, max(mags) / rated * 100.0)
                line_metrics.append({'name': trafo_name, 'id': trafo_name, 'loading_percent': float(worst),
                                     'kind': 'transformer'})
            except Exception:
                continue
    except Exception:
        pass

    source_p_kw = 0.0
    try:
        total = dss.Circuit.TotalPower()
        if total:
            source_p_kw = -float(total[0])
    except Exception:
        pass

    return bus_metrics, line_metrics, float(source_p_kw)


def _dg_evaluate_checks(bus_metrics, line_metrics, source_p_kw, vmin_pu, vmax_pu, max_loading_percent):
    """Return pass/fail checks and limiting constraint description."""
    checks = []
    limiting = None

    vmax_bus = max(bus_metrics, key=lambda b: b['vm_pu']) if bus_metrics else None
    vmin_bus = min(bus_metrics, key=lambda b: b['vm_pu']) if bus_metrics else None
    if vmax_bus is not None:
        ok = vmax_bus['vm_pu'] <= vmax_pu + 1e-9
        checks.append({
            'id': 'voltage_max',
            'name': 'Maximum voltage',
            'status': 'pass' if ok else 'fail',
            'value': round(vmax_bus['vm_pu'], 4),
            'limit': vmax_pu,
            'location': vmax_bus['name'],
            'unit': 'pu',
        })
        if not ok and limiting is None:
            limiting = f"Voltage rise at {vmax_bus['name']} ({vmax_bus['vm_pu']:.3f} pu > {vmax_pu} pu)"
    if vmin_bus is not None:
        ok = vmin_bus['vm_pu'] >= vmin_pu - 1e-9
        checks.append({
            'id': 'voltage_min',
            'name': 'Minimum voltage',
            'status': 'pass' if ok else 'fail',
            'value': round(vmin_bus['vm_pu'], 4),
            'limit': vmin_pu,
            'location': vmin_bus['name'],
            'unit': 'pu',
        })
        if not ok and limiting is None:
            limiting = f"Low voltage at {vmin_bus['name']} ({vmin_bus['vm_pu']:.3f} pu < {vmin_pu} pu)"

    worst_line = max(line_metrics, key=lambda L: L['loading_percent']) if line_metrics else None
    if worst_line is not None:
        ok = worst_line['loading_percent'] <= max_loading_percent + 1e-9
        checks.append({
            'id': 'thermal',
            'name': 'Thermal loading (lines and transformers)',
            'status': 'pass' if ok else 'fail',
            'value': round(worst_line['loading_percent'], 2),
            'limit': max_loading_percent,
            'location': worst_line['name'],
            'unit': '%',
        })
        if not ok and limiting is None:
            limiting = (
                f"Thermal overload on {worst_line['name']} "
                f"({worst_line['loading_percent']:.1f}% > {max_loading_percent}%)"
            )

    # Reverse power at source: OpenDSS Vsource P > 0 means power into the grid from the circuit
    # Convention varies; treat large negative circuit TotalPower export as reverse through source.
    # Informational, not a limit: a warning, never the limiting constraint. It
    # read "fail" and was named as what limited a screening that passed - on
    # the radial grid, which exports before any change.
    reverse = source_p_kw < -1.0  # kW into grid / reverse through POC source
    checks.append({
        'id': 'reverse_power',
        'name': 'Reverse power at source',
        'status': 'warning' if reverse else 'pass',
        'value': round(source_p_kw, 3),
        'limit': 0.0,
        'location': 'source',
        'unit': 'kW',
        'note': 'Negative source P indicates export / reverse power through the grid source',
    })

    hard_fail = any(c['status'] == 'fail' for c in checks)
    overall = 'fail' if hard_fail else 'pass'
    return checks, overall, limiting


def _dg_find_der_element(in_data, der_id, der_type):
    """Locate DER element dict by id or name."""
    der_type = str(der_type or '').lower()
    for _k, el in in_data.items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ', ''))
        eid = str(el.get('id', ''))
        ename = str(el.get('name', ''))
        if der_id and eid != str(der_id) and ename != str(der_id) and _sanitize_opendss_name(ename) != _sanitize_opendss_name(der_id):
            continue
        if der_type in ('pvsystem', 'pv') and typ.startswith('PVSystem'):
            return el
        if der_type in ('storage', 'bess') and typ.startswith('Storage'):
            return el
        if der_type in ('generator', 'static', 'staticgenerator', 'wind', 'windturbine') and (
            typ.startswith('Generator') or typ.startswith('Static Generator') or typ.startswith('Wind Turbine')
        ):
            return el
        if not der_type and der_id and (eid == str(der_id) or ename == str(der_id)):
            return el
    return None


def _dg_scale_der(el, kw, kva=None):
    """Scale a DER element's power rating in-place for screening."""
    typ = str(el.get('typ', ''))
    kw = float(kw)
    el['scaling'] = 1.0         # the size asked for is the size screened
    if typ.startswith('PVSystem'):
        el['pmpp'] = kw
        el['kva'] = float(kva) if kva is not None else max(kw * 1.1, kw)
    elif typ.startswith('Storage'):
        # Electrisim Storage uses MW; negative = discharging/export
        el['p_mw'] = -abs(kw) / 1000.0
        if kva is not None:
            el['sn_mva'] = abs(float(kva)) / 1000.0
    elif typ.startswith('Generator') or typ.startswith('Static Generator') or typ.startswith('Wind Turbine'):
        el['p_mw'] = abs(kw) / 1000.0
        if kva is not None:
            el['sn_mva'] = abs(float(kva)) / 1000.0
    return el


def _dg_build_and_solve(in_data, frequency, controlmode='Time'):
    """Build OpenDSS circuit from in_data and solve Snapshot. Returns metrics tuple or error dict."""
    import copy
    work = copy.deepcopy(in_data)
    opendss_commands = []
    _reset_opendss_warnings()

    def execute_dss_command(command):
        print(f"[OpenDSS DG] {command}")
        dss.Text.Command(command)
        opendss_commands.append(command)

    f = float(frequency or 50)
    # The circuit source as the load flow builds it. The raw External Grid
    # element lacks basekv/pu/angle, so every screening failed with 'basekv'.
    ext_scan = _prescan_external_grid(
        {k: el for k, el in work.items() if isinstance(el, dict)})
    try:
        # The load flow's ladder of attempts: a diverged solve leaves NaN that
        # only a rebuild clears, and the first (Normal) one diverges on some
        # networks Newton solves - this screening used to stop there, all NaN.
        plans = _opendss_snapshot_solve_plans('Normal', 100)
        for plan in plans:
            work = copy.deepcopy(in_data)
            try:
                dss.Basic.ClearAll()
            except Exception:
                pass
            # Before the circuit, whose source takes the frequency set then: after it, the first run gave 0 V.
            execute_dss_command(f'set DefaultBaseFrequency={f}')
            execute_dss_command(_new_circuit_command(ext_scan) if ext_scan else 'New Circuit.ElectrisimDG basefreq={}'.format(f))
            BusbarsDictVoltage, BusbarsDictConnectionToName = create_busbars(work, dss, False, opendss_commands)
            element_dicts = create_other_elements(
                work, dss, BusbarsDictVoltage, BusbarsDictConnectionToName, False, opendss_commands, execute_dss_command)
            (LinesDict, LinesDictId, LoadsDict, LoadsDictId, TransformersDict, TransformersDictId,
             Transformers3WDict, Transformers3WDictId,
             ShuntsDict, ShuntsDictId, CapacitorsDict, CapacitorsDictId, GeneratorsDict, GeneratorsDictId,
             StoragesDict, StoragesDictId, PVSystemsDict, PVSystemsDictId, ExternalGridsDict, ExternalGridsDictId,
             circuit_source_element_name) = element_dicts
            execute_dss_command('set Mode=Snapshot')
            execute_dss_command(f"set Algorithm={plan['algorithm']}")
            ctrl = 'Time' if (_in_data_needs_time_control(work) or str(controlmode).lower() == 'time') else str(controlmode or 'Static')
            execute_dss_command(f'set ControlMode={ctrl}')
            execute_dss_command(f"set MaxIterations={plan['max_iterations']}")
            execute_dss_command('set tolerance=0.0001')
            converged = _opendss_solve_snapshot_plan(dss, execute_dss_command, plan, GeneratorsDict)
            _opendss_queue_unheld_plan(plans, plan)
            if converged and _opendss_circuit_has_usable_solution(dss):
                break
        bus_metrics, line_metrics, source_p_kw = _dg_collect_metrics(
            dss, BusbarsDictConnectionToName, LinesDict, LinesDictId, ExternalGridsDict)
        for name, req in _opendss_storage_dispatch.items() if converged else ():
            dss.Circuit.SetActiveElement(f'Storage.{name}')
            if dss.CktElement.Enabled():
                note = _storage_idle_note(req, sum(dss.CktElement.TotalPowers()[0::2]) / 1000.0)
                if note:
                    _opendss_warn(f"Storage '{req['user_name']}': {note}")
        return {
            'ok': True,
            'converged': converged,
            'bus_metrics': bus_metrics,
            'line_metrics': line_metrics,
            'source_p_kw': source_p_kw,
            'work': work,
        }
    except Exception as e:
        return {'ok': False, 'error': str(e)}


def dg_interconnection_screening(in_data, params):
    """OpenDSS DG interconnection screening + optional hosting-capacity binary search.

    params keys:
      poc_bus_id, der_id, der_type (PVSystem|Storage|Generator),
      proposed_kw, proposed_kva, frequency,
      vmin_pu, vmax_pu, max_loading_percent,
      run_hosting_capacity (bool), hc_max_kw, hc_tol_kw,
      compare_invcontrol (bool)
    """
    import copy

    poc_bus_id = params.get('poc_bus_id') or params.get('pocBusId') or ''
    der_id = params.get('der_id') or params.get('derId') or ''
    der_type = params.get('der_type') or params.get('derType') or 'PVSystem'
    try:
        proposed_kw = float(params.get('proposed_kw') or params.get('proposedKw') or 100.0)
    except (TypeError, ValueError):
        proposed_kw = 100.0
    proposed_kva = params.get('proposed_kva') or params.get('proposedKva')
    try:
        proposed_kva = float(proposed_kva) if proposed_kva not in (None, '') else None
    except (TypeError, ValueError):
        proposed_kva = None
    frequency = float(params.get('frequency') or 50)
    vmin_pu = float(params.get('vmin_pu') or params.get('vminPu') or 0.95)
    vmax_pu = float(params.get('vmax_pu') or params.get('vmaxPu') or 1.05)
    max_loading = float(params.get('max_loading_percent') or params.get('maxLoadingPercent') or 100.0)
    run_hc = str(params.get('run_hosting_capacity', params.get('runHostingCapacity', False))).lower() in ('1', 'true', 'yes')
    compare_inv = str(params.get('compare_invcontrol', params.get('compareInvControl', True))).lower() in ('1', 'true', 'yes')
    try:
        hc_max_kw = float(params.get('hc_max_kw') or params.get('hcMaxKw') or max(proposed_kw * 5, 1000.0))
    except (TypeError, ValueError):
        hc_max_kw = max(proposed_kw * 5, 1000.0)
    try:
        hc_tol_kw = float(params.get('hc_tol_kw') or params.get('hcTolKw') or max(proposed_kw * 0.02, 1.0))
    except (TypeError, ValueError):
        hc_tol_kw = max(proposed_kw * 0.02, 1.0)

    base_data = copy.deepcopy(in_data)
    # Strip study param entries from network payload
    clean = {}
    for k, v in base_data.items():
        if isinstance(v, dict) and 'DgInterconnection' in str(v.get('typ', '')):
            continue
        clean[k] = v

    der = _dg_find_der_element(clean, der_id, der_type)
    if der is None:
        return json.dumps({
            'error': True,
            'message': f'DER element not found (id={der_id}, type={der_type}). Select an existing PVSystem, Storage, or Generator on the canvas.',
        })
    # The screening resizes the DER where it is connected: that bus is the
    # point of coupling. The POC chosen was only a label - the default, the
    # first bus, put a 20 kV CHP plant "at" the 110 kV busbar.
    warnings = []
    der_bus = str(der.get('bus') or '')
    if der_bus and poc_bus_id and str(poc_bus_id) != der_bus:
        warnings.append(f'The DER connects at {{{der_bus}}}, not at the POC chosen, {{{poc_bus_id}}}; '
                        'it is screened where it is connected.')
    if der_bus:
        poc_bus_id = der_bus
    # Volt-VAR is an OpenDSS InvControl, which acts on PVSystem and Storage
    # elements only: for a generator the "comparison" repeated the base case.
    der_typ = str(der.get('typ', ''))
    inverter = der_typ.startswith(('PVSystem', 'Storage'))

    # The grid's power with the DER as drawn, so the change the proposed size
    # makes to any export can be seen.
    as_drawn = _dg_build_and_solve(copy.deepcopy(clean), frequency, controlmode='Static')
    as_drawn_kw = as_drawn.get('source_p_kw') if as_drawn.get('ok') and as_drawn.get('converged') else None

    # Baseline proposed size
    _dg_scale_der(der, proposed_kw, proposed_kva)
    # Optionally disable InvControl for baseline
    original_inv = der.get('inv_control_mode', 'NONE')
    der['inv_control_mode'] = 'NONE'

    result_base = _dg_build_and_solve(clean, frequency, controlmode='Static')
    if not result_base.get('ok'):
        return json.dumps({'error': True, 'message': result_base.get('error', 'Circuit build failed')})
    warnings += _opendss_warnings

    checks, overall, limiting = _dg_evaluate_checks(
        result_base['bus_metrics'], result_base['line_metrics'], result_base['source_p_kw'],
        vmin_pu, vmax_pu, max_loading)
    for check in checks:
        if check['id'] == 'reverse_power' and as_drawn_kw is not None:
            check['as_drawn_kw'] = round(as_drawn_kw, 3)
            if as_drawn_kw < -1.0:
                check['note'] = (f'The grid already exports {-as_drawn_kw:.1f} kW with the DER as drawn; '
                                 f'at the proposed size the source carries {check["value"]:.1f} kW.')

    mitigations = []
    inv_compare = None
    if compare_inv and not inverter:
        inv_compare = {
            'applicable': False,
            'note': f'Volt-VAR InvControl acts on PVSystem and Storage inverters; {{{der_id}}} is a '
                    f'{der_typ.rstrip("0123456789") or "generator"}, so there is nothing to compare.',
        }
    elif compare_inv:
        clean_inv = copy.deepcopy(clean)
        der_inv = _dg_find_der_element(clean_inv, der_id, der_type)
        if der_inv is not None:
            _dg_scale_der(der_inv, proposed_kw, proposed_kva)
            der_inv['inv_control_mode'] = 'VOLTVAR'
            der_inv['vv_curve_preset'] = der_inv.get('vv_curve_preset') or 'IEEE_1547'
            res_inv = _dg_build_and_solve(clean_inv, frequency, controlmode='Time')
            if res_inv.get('ok'):
                c2, o2, lim2 = _dg_evaluate_checks(
                    res_inv['bus_metrics'], res_inv['line_metrics'], res_inv['source_p_kw'],
                    vmin_pu, vmax_pu, max_loading)
                inv_compare = {
                    'applicable': True,
                    'overall': o2,
                    'checks': c2,
                    'limiting_constraint': lim2,
                    'inv_control_mode': 'VOLTVAR',
                }
                if overall == 'fail' and o2 == 'pass':
                    mitigations.append('Enable Volt-VAR InvControl on the DER (IEEE 1547-style Q-V droop).')
                elif overall == 'fail' and o2 == 'fail':
                    mitigations.append('Volt-VAR alone may be insufficient; reduce DER size or add RegControl/CapControl.')

    if overall == 'fail':
        mitigations.append('Reduce proposed DER kW until voltage/thermal limits are satisfied (use hosting capacity search).')
        mitigations.append('Consider feeder RegControl or CapControl near the POC.')
    if not mitigations and overall == 'pass':
        mitigations.append('Proposed interconnection passes screening limits at the selected size.')

    hosting = None
    if run_hc:
        use_inv = bool(inv_compare and inv_compare.get('applicable') and inv_compare.get('overall') == 'pass')

        def screen_at(kw):
            clean_hc = copy.deepcopy(clean)
            der_hc = _dg_find_der_element(clean_hc, der_id, der_type)
            if der_hc is None:
                return None, 'DER not found'
            _dg_scale_der(der_hc, kw, proposed_kva)
            # Volt-VAR, where it is an inverter and it helped.
            der_hc['inv_control_mode'] = 'VOLTVAR' if use_inv else 'NONE'
            res_hc = _dg_build_and_solve(clean_hc, frequency, controlmode='Time' if use_inv else 'Static')
            if not res_hc.get('ok') or not res_hc.get('converged'):
                return False, 'Did not converge'
            _c, o_hc, lim_hc = _dg_evaluate_checks(
                res_hc['bus_metrics'], res_hc['line_metrics'], res_hc['source_p_kw'],
                vmin_pu, vmax_pu, max_loading)
            return o_hc == 'pass', lim_hc

        top = max(hc_max_kw, proposed_kw)
        # The top first: a search that never failed reported the last midpoint
        # below it - "4990 kW" for "no limit up to 5000 kW".
        top_ok, top_lim = screen_at(top)
        iters = 1
        best = 0.0
        last_lim = top_lim
        if top_ok:
            best = top
        else:
            lo, hi = 0.0, top
            while (hi - lo) > hc_tol_kw and iters < 24:
                mid = 0.5 * (lo + hi)
                ok, lim = screen_at(mid)
                iters += 1
                if ok is None:
                    break
                if ok:
                    best = lo = mid
                else:
                    hi = mid
                    last_lim = lim
        hosting = {
            'hosting_capacity_kw': round(best, 2),
            'at_least': bool(top_ok),
            'iterations': iters,
            'search_max_kw': top,
            'tolerance_kw': hc_tol_kw,
            'limiting_constraint_at_upper': None if top_ok else last_lim,
        }
        if top_ok:
            warnings.append(f'No limit was reached up to the search maximum, {top:g} kW: the hosting '
                            'capacity is at least that.')

    # Name places as the diagram labels them; OpenDSS knows only cell ids
    # (bus names lower-cased), which the user cannot find on the drawing.
    labels = {str(el.get('name')).lower(): str(el['userFriendlyName'])
              for el in clean.values() if isinstance(el, dict) and el.get('userFriendlyName')}

    def label(text):
        if text is None:
            return None
        return re.sub(r'mxcell_\d+', lambda m: labels.get(m.group(0).lower(), m.group(0)),
                      str(text), flags=re.IGNORECASE)

    def label_braced(text):
        return re.sub(r'\{([^{}]*)\}', lambda m: labels.get(m.group(1).lower(), m.group(1)), str(text))

    warnings = [label_braced(w) for w in warnings]
    if inv_compare and inv_compare.get('note'):
        inv_compare['note'] = label_braced(inv_compare['note'])
    for check in list(checks or []) + list((inv_compare or {}).get('checks') or []):
        check['location'] = label(check.get('location'))
    if inv_compare and inv_compare.get('limiting_constraint'):
        inv_compare['limiting_constraint'] = label(inv_compare['limiting_constraint'])
    if hosting and hosting.get('limiting_constraint_at_upper'):
        hosting['limiting_constraint_at_upper'] = label(hosting['limiting_constraint_at_upper'])

    # Restore note about original inv mode
    out = {
        'error': False,
        'summary': {
            'overall': overall,
            'proposed_kw': proposed_kw,
            'der_id': der_id,
            'der_label': label(der_id),
            'der_type': der_type,
            'poc_bus_id': poc_bus_id,
            'poc_bus_label': label(poc_bus_id),
            'converged': result_base.get('converged'),
            'limiting_constraint': label(limiting),
            'original_inv_control_mode': original_inv,
        },
        'checks': checks,
        'invcontrol_compare': inv_compare,
        'mitigations': mitigations,
        'hosting_capacity': hosting,
        'warnings': warnings,
        'related': {
            'bess_sizing': 'Pandapower BESS sizing study can size storage to POC P/Q targets.',
            'rpc': 'Pandapower Grid Code Compliance (P-Q & U-Q) checks reactive capability envelopes.',
        },
    }
    return json.dumps(out, default=str, separators=(',', ':'))
