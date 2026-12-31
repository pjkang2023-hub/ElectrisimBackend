"""
EMT study of the AC and DC networks: their voltages and currents in time
through a fault or a load step, from the load-flow state. The AC network is
built by emt_ac (three-phase, from the circuit's own AC steady state); this
module builds the DC networks and the converters between them.

The circuit (emt_solver.Circuit):
- DC cables as one or more pi sections (R, L, C), so a long cable carries its
  travelling waves as a ladder;
- DC-link capacitors with ESR and ESL; DC sources behind an internal R and L;
- DC loads by their load-flow model in time - shares of constant power,
  current and resistance, the constant-power part drawing constant current
  below its minimum voltage - behind their input filters, so a
  constant-power load's stability shows;
- DC breakers: their current-limiting inductor, and a switch in parallel
  with a surge arrester. A breaker trips when its current passes its trip
  current, opens after its opening time, and its arrester clamps the voltage
  that forces the current to zero, absorbing the energy;
- VSCs, until the converter models of the next phase: on the DC side a
  stiff source at their load-flow DC voltage, on the AC side a current at
  their load-flow power - both stopping when their DC voltage falls below a
  threshold and they block. Their diodes then rectify the AC network into
  the DC side, through an isolating converter transformer whose leakage is
  the VSC's reactor (the AC network's ground and the DC negative pole are the
  same reference node; the transformer keeps them apart). DC/DC converters'
  and SSTs' output stages are stiff sources that block the same way; their
  inputs, constant-power loads.

DC faults pole to pole; AC faults of any kind.
"""

import copy
import json
import math
import warnings

import numpy as np

import load_profiles_electrisim as lp
import pandapower_electrisim as pe
from dc_fault_electrisim import _ac_thevenin, _f, _label, _row_id, _waveform
import grid_voltage_profile as gvp
from emt_ac import AcBuilder
import emt_der
import emt_double_conversion
import emt_harmonics
import emt_impedance_scan
import emt_machine
import emt_mmc
import emt_series_ups
from emt_converters import DcDc, GridFormingVsc, Vsc
from emt_solver import DEFAULT_INPUT_WARNING, R_BIAS, Circuit, dc_load_current, default_input_capacitance


# A constant-power load with no minimum voltage set draws constant current below this.
_DEFAULT_V_MIN = 0.8


def _round(x, nd=6):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


class _EmtBuilder:
    in_data = None           # the diagram's rows: a generator's rotor, governor and exciter data

    def __init__(self, net, params, warnings_out, profiles=None):
        self.net, self.params, self.warnings = net, params, warnings_out
        self.profiles = profiles or {}   # (table, index) -> the load's profile plan (_plan_profiles)
        self.ckt = Circuit()
        self.f_hz = float(getattr(net, 'f_hz', 50.0) or 50.0)
        self.bus_node, self.v_bus, self.vn = {}, {}, {}
        self.visible_buses = []
        self.series = []        # (kind, name, id, label, (array, index), sign)
        self.loads = []         # (label, id, bus, node, func-array, nominal V)
        self.breakers = []      # dict per breaker
        self.blockers = []      # (label, switch index, node, threshold V)
        self.vscs = []          # VSCs on the AC network (an SST's rectifier and inverter among them), with their controls
        self.dcdcs = []         # DC/DC converters (an SST's DC/DC stage among them): dual active bridges
        self.skip = set()       # (table, index): load-flow elements a converter's EMT model stands for
        self.ders = []          # (load-flow record, its EMT model): batteries, supercapacitors, flywheels, SOFCs, PV
        self.smoothers = []     # (DC/DC converter, its smoothing controller)
        self.upss = []          # emt_series_ups.SeriesUps: a drawn reactor and grid-forming PCS run as one UPS
        self.doubles = []       # emt_double_conversion.DoubleConversion: a rectifier and grid-forming PCS on one DC link
        self._breakers_by_target = {}
        self.default_filters = []

    # --- the network ------------------------------------------------------------

    def build(self):
        net, ckt = self.net, self.ckt
        res = net.res_bus_dc
        for b in net.bus_dc.index:
            if not bool(net.bus_dc.at[b, 'in_service']) or b not in res.index or not np.isfinite(res.at[b, 'vm_pu']):
                continue
            if 'electrisim_hidden' in net.bus_dc.columns and net.bus_dc.at[b, 'electrisim_hidden'] == True:
                continue   # a battery's cells: its EMT model stands for them
            self.vn[b] = float(net.bus_dc.at[b, 'vn_kv']) * 1e3
            self.v_bus[b] = float(res.at[b, 'vm_pu']) * self.vn[b]
            self.bus_node[b] = ckt.node(_label(net, 'bus_dc', b), self.v_bus[b])
            if not ('electrisim_aux' in net.bus_dc.columns and net.bus_dc.at[b, 'electrisim_aux'] == True)                     and not ('electrisim_hidden' in net.bus_dc.columns and net.bus_dc.at[b, 'electrisim_hidden'] == True):
                self.visible_buses.append(b)
        for rec in getattr(net, 'electrisim_dc_breakers', None) or []:
            if rec['closed'] and rec['target'] is not None:
                self._breakers_by_target.setdefault(rec['target'], []).append(rec)
        self._plan_converters()
        rect_load = emt_double_conversion.plan_load(net, self.params)
        if rect_load is not None:
            self.skip.add(('load', rect_load))     # the rectifier stands for it
        self.rect_load = rect_load
        ac = AcBuilder(ckt, net, self.params, self.warnings, self.f_hz)
        ac.skip = self.skip
        ac.gen_rows = {str(r.get('name')): r for r in (self.in_data or {}).values()
                       if isinstance(r, dict) and str(r.get('typ', '')).startswith('Generator')}
        ac.line_rows = {str(r.get('name')): r for r in (self.in_data or {}).values()
                        if isinstance(r, dict) and str(r.get('typ', '')).startswith('Line')}
        ac.profiles = {i: plan for (table, i), plan in self.profiles.items() if table == 'load'}
        # Loads that change through the run: behind a UPS, at constant power, or switched by an event.
        self.timed = _timed_events(self.params, self.warnings)
        ac.load_rows = {}
        for r in (self.in_data or {}).values():
            if isinstance(r, dict) and str(r.get('typ', '')).startswith('Load') and not str(r.get('typ', '')).startswith('Load DC'):
                for key in (r.get('name'), r.get('userFriendlyName')):
                    if key:
                        ac.load_rows[str(key)] = r
        ac.event_loads = {ev['element'] for ev in self.timed}
        ac.event_switches = {ev['element'] for ev in self.timed if ev['action'] in ('trip', 'close')}
        ac.event_closes = {ev['element'] for ev in self.timed if ev['action'] == 'close'}
        self.ac = ac.build()
        self._cables()
        self._capacitors()
        self._sources()
        self._loads()
        self._ders()
        self._converters()
        self._pcs()
        self._series_ups()
        self._double_conversion()
        self._dc_dc_converters()
        self._ssts()
        if 'b2b_vsc' in net and len(net.b2b_vsc):
            self.warnings.append('The B2B VSCs are left out of the EMT study: their two-pole DC side is not modelled yet.')
        return self

    def _plan_converters(self):
        """
        The DC/DC converters and SSTs modelled as such, and the load-flow
        elements they stand for (their stages' inputs, auxiliary VSCs, an SST's
        MV load and its grid-following inverter's current), left out.
        """
        net = self.net
        self.dcdc_plan, self.sst_plan = [], []

        def dc_ok(b):
            return b is not None and b in self.bus_node

        def ac_ok(b):
            if b is None or b not in net.bus.index or not bool(net.bus.at[b, 'in_service']) or b not in net.res_bus.index:
                return False
            return np.isfinite(net.res_bus.at[b, 'vm_pu'])

        for rec in getattr(net, 'electrisim_dc_dc_converters', None) or []:
            parts = [('load_dc', rec['input']), ('vsc', rec['vsc']), ('load_dc', rec['output_load'])]
            if not rec['in_service'] or not dc_ok(rec['bus_in']) or not dc_ok(rec['bus_out']):
                continue
            if rec['input'] is None or rec['input'] not in net.load_dc.index or not bool(net.load_dc.at[rec['input'], 'in_service']):
                continue
            self.dcdc_plan.append(rec)
            self.skip.update(p for p in parts if p[1] is not None)
        # The PCS: their load-flow generators left out, their EMT models standing for them.
        for rec in getattr(net, 'electrisim_pcs', None) or []:
            if rec['in_service'] and rec['index'] is not None:
                self.skip.add((rec['table'], rec['index']))
                if rec.get('dc_load') is not None:
                    self.skip.add(('load_dc', rec['dc_load']))     # on a DC network: its converter draws it
        # The sources and stores: their load-flow stand-ins left out.
        for rec in getattr(net, 'electrisim_ders', None) or []:
            parts = rec['parts']
            for table, key in (('vsc', 'vsc'), ('vsc', 'cells'), ('line_dc', 'line'), ('load_dc', 'load')):
                if parts.get(key) is not None:
                    self.skip.add((table, parts[key]))
        for rec in getattr(net, 'electrisim_ssts', None) or []:
            stages = {s['stage']: s for s in rec['stages']}
            rect, dcdc = stages.get('rectifier'), stages.get('dcdc')
            if not rec['in_service'] or rect is None or dcdc is None:
                continue
            if not ac_ok(rec['bus_mv']) or not dc_ok(rect['link']) or not dc_ok(rec['bus_lvdc']):
                continue
            self.sst_plan.append(rec)
            self.skip.update([rect['input'], rect['output'], dcdc['input'], dcdc['output']])
            inv = stages.get('inverter')
            if inv is not None and rec['inverter_mode'] == 'grid_following' and ac_ok(rec['bus_lvac']):
                self.skip.update([inv['input'], inv['output']])

    def _terminal(self, table, idx, bus, i0):
        """The node an element connects at: its bus, or beyond a breaker in front of it."""
        recs = [r for r in self._breakers_by_target.get((table, idx), []) if r['bus_dc'] == bus]
        if not recs:
            return self.bus_node[bus]
        return self._breaker(recs[0], self.bus_node[bus], None, i0)

    def _breaker(self, rec, a, b, i0):
        """A breaker from node a (to node b, or a new node): its limiting inductor, then a switch and its arrester."""
        ckt = self.ckt
        v0 = self.v_bus.get(rec['bus_dc'], 0.0)
        mid = ckt.node(f"{rec['label']} contacts", v0)
        b = ckt.node(f"{rec['label']} terminal", v0) if b is None else b
        k_l = ckt.add_rl(a, mid, 0.0, rec['limiting_inductance_mh'] * 1e-3, i0=i0)
        k_sw = ckt.add_switch(mid, b, closed=True)
        vn = self.vn.get(rec['bus_dc'], 800.0)
        clamp = rec['arrester_clamp_kv'] * 1e3 if rec['arrester_clamp_kv'] > 0 else 1.5 * vn
        k_arr = ckt.add_arrester(mid, b, clamp)
        trip = rec.get('trip_current_ka') or 0.0
        if trip <= 0:
            trip = 2.0 * rec['rated_current_ka'] if rec['rated_current_ka'] > 0 else 0.0
        self.breakers.append({'rec': rec, 'rl': k_l, 'sw': k_sw, 'arr': k_arr, 'mid': mid, 'b': b,
                              'trip_a': trip * 1e3, 't_trip': None, 't_open': None})
        self.series.append(('DC breaker', rec['label'], rec['id'], rec['label'], ('i_rl', k_l), 1.0))
        return b

    def _diode(self, li):
        """
        A DC diode: its forward voltage behind its on-resistance. One blocking
        in the load flow is built too, to conduct when its anode rises v_f
        above its cathode - a catcher's diode, when its shelf's own bus fails.
        """
        net, ckt = self.net, self.ckt
        rec = next((d for d in getattr(net, 'electrisim_dc_diodes', None) or [] if d.get('line') == li), None)
        fb, tb = int(net.line_dc.at[li, 'from_bus_dc']), int(net.line_dc.at[li, 'to_bus_dc'])
        if rec is None or not rec['in_service'] or fb not in self.bus_node or tb not in self.bus_node:
            return
        i0 = pe._electrisim_dc_diode_amps(net, rec)
        i0 = i0 if np.isfinite(i0) and i0 > 0 else 0.0
        # Through the breakers in front of it, as a cable is: a shelf feeder's breaker trips, then its diode.
        anode = self._terminal('line_dc', li, fb, i0)
        cathode = self._terminal('line_dc', li, tb, -i0)
        junction = ckt.node(f"{rec['label']} junction", self.v_bus[tb] + i0 * rec['r_on_ohm'])
        ckt.add_diode(anode, junction, rec['v_f_v'])
        k = ckt.add_rl(junction, cathode, rec['r_on_ohm'], 0.0, i0=i0)
        self.series.append(('DC diode', rec['label'], rec['id'], rec['label'], ('i_rl', k), 1.0))

    def _cables(self):
        net, ckt = self.net, self.ckt
        max_km = max(_f(self.params.get('max_section_km'), 1.0), 1e-3)
        for li in net.line_dc.index:
            if pe._electrisim_is_dc_diode(net, li):
                self._diode(li)
                continue
            if not bool(net.line_dc.at[li, 'in_service']) or ('line_dc', li) in self.skip:
                continue
            fb, tb = int(net.line_dc.at[li, 'from_bus_dc']), int(net.line_dc.at[li, 'to_bus_dc'])
            if fb not in self.bus_node or tb not in self.bus_node:
                continue
            i_from = _f(net.res_line_dc.at[li, 'i_from_ka']) * 1e3 if li in net.res_line_dc.index else 0.0
            i_to = _f(net.res_line_dc.at[li, 'i_to_ka']) * 1e3 if li in net.res_line_dc.index else -i_from
            if 'electrisim_dc_breaker' in net.line_dc.columns and net.line_dc.at[li, 'electrisim_dc_breaker'] == True:
                rec = next((r for recs in self._breakers_by_target.values() for r in recs if r['target'] == ('line_dc', li)), None)
                if rec:
                    self._breaker(rec, self.bus_node[fb], self.bus_node[tb], i_from)
                else:
                    ckt.add_rl(self.bus_node[fb], self.bus_node[tb], 0.0, 0.0, i0=i_from)
                continue
            km = _f(net.line_dc.at[li, 'length_km'], 1.0)
            r = _f(net.line_dc.at[li, 'r_ohm_per_km']) * km
            l = _f(net.line_dc.at[li, 'l_mh_per_km']) * 1e-3 * km if 'l_mh_per_km' in net.line_dc.columns else 0.0
            c = _f(net.line_dc.at[li, 'c_uf_per_km']) * 1e-6 * km if 'c_uf_per_km' in net.line_dc.columns else 0.0
            end_f = self._terminal('line_dc', li, fb, i_from)
            end_t = self._terminal('line_dc', li, tb, i_to)
            n_sec = max(1, int(math.ceil(km / max_km - 1e-9)))
            label = _label(net, 'line_dc', li)
            v_f, v_t = self.v_bus[fb], self.v_bus[tb]
            nodes = [end_f] + [ckt.node(f'{label} section {k}', v_f + (v_t - v_f) * k / n_sec)
                               for k in range(1, n_sec)] + [end_t]
            first = None
            for k in range(n_sec):
                kk = ckt.add_rl(nodes[k], nodes[k + 1], r / n_sec, l / n_sec, i0=i_from)
                first = kk if first is None else first
            if c > 0:
                for k, node in enumerate(nodes):
                    share = 0.5 if k in (0, n_sec) else 1.0
                    v0 = v_f + (v_t - v_f) * k / n_sec
                    ckt.add_c(0, node, share * c / n_sec, w0=-v0)
            self.series.append(('DC cable', label, _row_id(net, 'line_dc', li), f'{label} (from end)', ('i_rl', first), 1.0))

    def _capacitors(self):
        ckt = self.ckt
        names = getattr(self.net, 'user_friendly_names', {}) or {}
        for cap in getattr(self.net, 'electrisim_dc_capacitors', None) or []:
            if cap.get('electrisim_der'):
                continue   # a supercapacitor: its own model, with its leakage
            bus = cap['bus_dc']
            if not cap.get('in_service', True) or bus not in self.bus_node or cap['c_mf'] <= 0:
                continue
            label = names.get(cap['name'], cap['name'])
            inner = ckt.node(f'{label} capacitor', self.v_bus[bus])
            ckt.add_c(0, inner, cap['c_mf'] * 1e-3, w0=-self.v_bus[bus])
            k = ckt.add_rl(inner, self.bus_node[bus], cap['esr_mohm'] * 1e-3, cap['esl_uh'] * 1e-6)
            self.series.append(('DC capacitor', label, cap.get('id', ''), label, ('i_rl', k), 1.0))

    def _sources(self):
        net, ckt = self.net, self.ckt
        if 'source_dc' not in net:
            return
        for si in net.source_dc.index:
            bus = int(net.source_dc.at[si, 'bus_dc'])
            if not bool(net.source_dc.at[si, 'in_service']) or bus not in self.bus_node:
                continue
            label = _label(net, 'source_dc', si)
            # Injected: from what its bus draws (pandapower's res_source_dc does not give it).
            i0 = pe._electrisim_source_dc_currents_ka(net).get(si, 0.0) * 1e3
            r = _f(net.source_dc.at[si, 'electrisim_r_sc_mohm']) * 1e-3 if 'electrisim_r_sc_mohm' in net.source_dc.columns else 0.0
            l = _f(net.source_dc.at[si, 'electrisim_l_sc_uh']) * 1e-6 if 'electrisim_l_sc_uh' in net.source_dc.columns else 0.0
            term = self._terminal('source_dc', si, bus, -i0)
            k = ckt.add_rl(0, term, r, l, i0=i0, e0=self.v_bus[bus] + r * i0)
            self.series.append(('DC source', label, _row_id(net, 'source_dc', si), label, ('i_rl', k), 1.0))

    def _loads(self):
        net, ckt = self.net, self.ckt
        ld = net.load_dc
        for li in ld.index:
            bus = int(ld.at[li, 'bus_dc'])
            if not bool(ld.at[li, 'in_service']) or bus not in self.bus_node or ('load_dc', li) in self.skip:
                continue
            p = _f(net.res_load_dc.at[li, 'p_dc_mw']) if li in net.res_load_dc.index else _f(ld.at[li, 'p_dc_mw'])
            vn = self.vn[bus]
            role = ld.at[li, 'electrisim_dcdc_role'] if 'electrisim_dcdc_role' in ld.columns else None
            aux = 'electrisim_aux' in ld.columns and ld.at[li, 'electrisim_aux'] == True
            if aux:
                # A converter stage's input (a constant-power load) or a power-mode output (an injection).
                shares, v_min = (1.0, 0.0, 0.0), 0.8
                p_model = p
            else:
                shares = tuple(_f(ld.at[li, c], d) for c, d in (('electrisim_share_p', 1.0), ('electrisim_share_i', 0.0),
                                                               ('electrisim_share_r', 0.0))) if 'electrisim_share_p' in ld.columns else (1.0, 0.0, 0.0)
                v_min = _f(ld.at[li, 'electrisim_v_min_pu'], 0.0) if 'electrisim_v_min_pu' in ld.columns else 0.0
                if shares[0] > 0 and v_min <= 0:
                    v_min = _DEFAULT_V_MIN   # P / v grows without bound as a fault takes v to zero
                p_model = _f(ld.at[li, 'electrisim_p_rated_mw'], p) if 'electrisim_p_rated_mw' in ld.columns else p
            pw = [p_model]
            plan = self.profiles.get(('load_dc', li))
            scale = [1.0]                # a load step's factor on its profile
            power = None
            if plan is not None:
                # Its power follows its profile, at each solve's own time.
                def power(t, plan=plan, scale=scale):
                    return plan['p_set'] * plan['follower'](t) * scale[0]
            func = dc_load_current(pw, vn / 1e3, *shares, v_min, power=power)
            if plan is not None:
                plan['measure'] = ('dc', None, None, None)      # its node and current, below
            i_load = p * 1e6 / self.v_bus[bus]
            term = self._terminal('load_dc', li, bus, i_load)
            c = _f(ld.at[li, 'filter_c_uf']) * 1e-6 if 'filter_c_uf' in ld.columns else 0.0
            l = _f(ld.at[li, 'filter_l_mh']) * 1e-3 if 'filter_l_mh' in ld.columns else 0.0
            r = max(_f(ld.at[li, 'filter_r_mohm']), 0.0) * 1e-3 if 'filter_r_mohm' in ld.columns else 0.0
            if c <= 0:
                # A converter-fed load has a DC-link capacitor (emt_solver.default_input_capacitance).
                c = default_input_capacitance(shares[0], p * 1e6, self.v_bus[bus])
                if c > 0:
                    self.default_filters.append(_label(net, 'load_dc', li))
            node = term
            if c > 0 or l > 0:
                # Its filter: R and L to its input, the capacitor there, at the drop its current leaves.
                v_in = self.v_bus[bus] - r * i_load
                node = ckt.node(f'{_label(net, "load_dc", li)} input', v_in)
                ckt.add_rl(term, node, r, l, i0=i_load)
                if c > 0:
                    ckt.add_c(0, node, c, w0=-v_in)
            k = ckt.add_nonlinear(node, 0, func)
            if plan is not None:
                plan['measure'] = ('dc', node, k, None)
            label = _label(net, 'load_dc', li)
            if not aux:
                self.loads.append({'label': label, 'id': _row_id(net, 'load_dc', li), 'node': node, 'p': pw, 'func': func,
                                   'bus': bus, 'vn': vn, 'constant_power': shares[0] > 0,
                                   'scale': scale if plan is not None else None})
                self.series.append(('DC load', label, _row_id(net, 'load_dc', li), label, ('i_nl', k), 1.0))
            elif role == 'input':
                self.series.append(('Converter input', label, '', label, ('i_nl', k), 1.0))

    def _ders(self):
        """Each source and store, its EMT model at its bus, from its load-flow state."""
        net = self.net
        for rec in getattr(net, 'electrisim_ders', None) or []:
            bus = rec['bus']
            if not rec['obj'].in_service or bus not in self.bus_node:
                continue
            v, p = pe._electrisim_der_power(net, rec)
            # Through its own breaker, when it has one: the bus's current into the store is -p / v.
            node = self._terminal('der', rec['name'], bus, -p / max(v, 1e-6))
            model = emt_der.build(self.ckt, rec['obj'], rec['label'], node, v, p / max(v, 1e-6))
            model.id = rec['id']
            self.ders.append((rec, model))

    def _pcs(self):
        """
        Each PCS: its source's EMT model on its DC link, and the VSC between
        that link and its AC bus - grid-forming, or grid-following in power
        mode (a PV array's on its DC voltage, which its MPPT moves) - rated as
        the PCS, its reactor 0.15 pu, its current limit its own.
        """
        net = self.net
        block = _f(self.params.get('vsc_block_pu'), 0.8)
        for rec in getattr(net, 'electrisim_pcs', None) or []:
            if not rec['in_service'] or rec['bus'] not in self.ac.nodes:
                continue
            res = net[f"res_{rec['table']}"]
            if rec['index'] not in res.index:
                continue
            p_ac, q_ac = _f(res.at[rec['index'], 'p_mw']), _f(res.at[rec['index'], 'q_mvar'])
            src = rec['source']
            obj = src['obj']
            p_dc = pe._electrisim_dc_dc_input_power(p_ac, rec['eta'], rec['p_nl_mw'])
            if src['kind'] == 'DC bus':
                # On a DC network: its DC link on that network's bus, which the network holds.
                if rec['dc_bus'] not in self.bus_node:
                    self.warnings.append(f"PCS {rec['label']}: its DC bus is not in the EMT study, so it is left out.")
                    continue
                key, term = rec['dc_bus'], self.bus_node[rec['dc_bus']]
                obj = None
            else:
                v_dc, _ = pe._electrisim_der_dc_point(obj, p_dc * 1e6)
                key = ('pcs', rec['name'])
                self.vn[key], self.v_bus[key] = obj.v_nominal(), v_dc
                term = self.ckt.node(f"{rec['label']} DC terminals", v_dc)
                model = emt_der.build(self.ckt, obj, src['label'], term, v_dc, p_dc * 1e6 / max(v_dc, 1e-6))
                model.id = src['id']
                self.ders.append(({'id': src['id'], 'coupling': 'pcs', 'bus': None, 'label': src['label']}, model))
            z = self.ac.vn[rec['bus']] ** 2 / (rec['s_rated'] * 1e6)
            kw = dict(p=-p_ac, q=-q_ac, p_dc=p_dc, rated_mva=rec['s_rated'], limit_pu=rec['k'], r_ohm=0.01 * z,
                      x_ohm=0.15 * z, mode_ac='q_mvar', model='average', eta=rec['eta'], p_nl_mw=rec['p_nl_mw'],
                      input_side='dc', current_loop_hz=rec.get('current_loop_hz', 500.0),
                      c_link_mf=rec.get('dc_link_mf', 0.0), c_link_esr_mohm=rec.get('dc_link_esr_mohm', 0.0),
                      c_link_esl_uh=rec.get('dc_link_esl_uh', 0.0))
            # Named in gfm_voltage_loop_pcs: a filter capacitor and a fast voltage loop, on a faster sampling.
            names = {x.strip() for x in str(self.params.get('gfm_voltage_loop_pcs') or '').split(',') if x.strip()}
            looped = rec['table'] == 'gen' and bool(names & {str(rec['name']), str(rec['label'])})
            if looped:
                kw.update(filter_c_pu=_f(self.params.get('gfm_filter_c_pu'), 0.1),
                          current_loop_hz=_f(self.params.get('gfm_current_loop_hz'), 2000.0),
                          switching_khz=_f(self.params.get('gfm_switching_khz'), 20.0))
            if rec['table'] == 'gen':
                conv = GridFormingVsc(self, rec['label'], rec['bus'], key, term, 1e-4, block, mode_dc='p_mw',
                                      droop_pf=rec['droop_pf'], droop_qv=rec['droop_qv'],
                                      unbalance_control=rec.get('unbalance_control', False),
                                      i2_limit_pu=rec.get('i2_limit_pu', 0.3), **kw)
                conv.control_mode = 'grid_forming'
                if looped:
                    conv.use_voltage_loop(_f(self.params.get('gfm_voltage_loop_hz'), 1000.0), _f(self.params.get('gfm_voltage_loop_ff'), 0.7))
                if _f(self.params.get('gfm_voltage_ramp_s'), 0.0) > 0:
                    # Its voltage ramped from the load flow's (a black start's: set low) to the target.
                    conv.v_ramp = (_f(self.params.get('gfm_voltage_ramp_s')),
                                   _f(self.params.get('gfm_voltage_ramp_to_pu'), 1.0))
            else:
                pv = obj is not None and obj.kind == 'PV Array'
                conv = Vsc(self, rec['label'], rec['bus'], key, term, 1e-4, block,
                           mode_dc='vm_pu' if pv else 'p_mw', **kw)
                if pv:
                    conv.v_dc_ref_fn = emt_der.VscMppt(model, v_dc)
                    conv.mppt = conv.v_dc_ref_fn
                elif _f(self.params.get('gfl_lfsm_droop_pct'), 0.0) > 0:
                    # Over-frequency curtailment (LFSM-O, EN 50549): its power cut along its droop above the start.
                    conv.lfsm = (_f(self.params.get('gfl_lfsm_droop_pct')) / 100.0,
                                 _f(self.params.get('gfl_lfsm_f_start_hz'), 50.2), max(_f(self.params.get('gfl_lfsm_tau_s'), 0.05), 1e-4))
                    conv.lfsm_hold_s = _f(self.params.get('gfl_lfsm_resume_hold_s'), 0.0)
                conv.control_mode = 'grid_following'
            conv.pcs = True
            conv.pcs_name = rec['name']
            conv.ac_bus, conv.dc_key, conv.dc_term = rec['bus'], key, term
            self._add_vsc(conv, rec['id'])

    def _series_ups(self):
        """The reactor series_ups_line names and the grid-forming PCS series_ups_pcs names, as one UPS."""
        for plan in self.ac.series_ups.values():
            name = str(self.params.get('series_ups_pcs') or '').strip()
            conv = next((c for c in self.vscs if getattr(c, 'pcs', False) and name
                         and name in (str(c.label), str(c.pcs_name))), None)
            if conv is None or getattr(conv, 'control_mode', None) != 'grid_forming':
                self.warnings.append(f"Series-reactor UPS on {plan['label']}: no grid-forming PCS '{name}'; "
                                     'its reactor runs as a plain line, its disconnect closed.')
                continue
            if conv.v_dc_nom / math.sqrt(3.0) < conv.v_nom_peak:
                self.warnings.append(f"Series-reactor UPS on {plan['label']}: {conv.label}'s DC link "
                                     f'({conv.v_dc_nom / 1e3:.3g} kV) cannot reach the critical bus, which needs at least '
                                     f'{conv.v_nom_peak * math.sqrt(3.0) / 1e3:.3g} kV. Put the PCS behind a step-up transformer.')
            crit = plan['critical_bus']
            self.upss.append(emt_series_ups.SeriesUps(
                f"{plan['label']} + {conv.label}", plan, self.ac.nodes[plan['source_bus']], self.ac.nodes[crit],
                self.ac.vn[crit], conv, self.f_hz, _f(self.net.res_bus.at[crit, 'vm_pu'], 1.0),
                emt_series_ups.settings(self.params)))

    def _double_conversion(self):
        """The grid-forming PCS double_conversion_pcs names and a rectifier in place of its stand-in load, as one UPS."""
        name = str(self.params.get('double_conversion_pcs') or '').strip()
        if not name or name == 'none':
            return
        net = self.net
        inv = next((c for c in self.vscs if getattr(c, 'pcs', False) and name in (str(c.label), str(c.pcs_name))), None)
        bus_of = lambda key: next((b for b in net.bus.index if str(net.bus.at[b, 'name']) == str(self.params.get(key) or '')), None)
        source, critical = bus_of('double_conversion_source_bus'), bus_of('double_conversion_critical_bus')
        if inv is None or getattr(inv, 'control_mode', None) != 'grid_forming' or self.rect_load is None \
                or source not in self.ac.nodes or critical not in self.ac.nodes or getattr(inv, 'dc_term', None) is None:
            self.warnings.append(f"Double-conversion UPS: it needs a grid-forming PCS '{name}' with its own store, its rectifier's "
                                 'stand-in load, and its source and critical buses; the study runs without it.')
            return
        i = self.rect_load
        bus = int(net.load.at[i, 'bus'])
        p, q = _f(net.res_load.at[i, 'p_mw']), _f(net.res_load.at[i, 'q_mvar'])
        z = self.ac.vn[bus] ** 2 / (inv.s_rated)
        rect = Vsc(self, f'{inv.label} rectifier', bus, inv.dc_key, inv.dc_term, 1e-4, _f(self.params.get('vsc_block_pu'), 0.8), p=p, q=q, p_dc=-p,
                   rated_mva=inv.s_rated / 1e6, limit_pu=inv.i_max / (math.sqrt(2.0) * inv.s_rated / (math.sqrt(3.0) * self.ac.vn[inv.ac_bus])),
                   r_ohm=0.01 * z, x_ohm=0.15 * z, mode_dc='p_mw', mode_ac='q_mvar', model='average', input_side='ac',
                   current_loop_hz=_f(self.params.get('double_conversion_current_loop_hz'), 150.0),
                   switching_khz=_f(self.params.get('double_conversion_switching_khz'), 10.0))
        self._add_vsc(rect, _row_id(net, 'load', i))
        self.doubles.append(emt_double_conversion.DoubleConversion(
            f'{inv.label} double conversion', rect, inv, self.ac.nodes[source], self.ac.nodes[critical], self.ac.vn[critical],
            self.ac.vn[bus] / self.ac.vn[source], self.f_hz, _f(net.res_bus.at[critical, 'vm_pu'], 1.0),
            emt_double_conversion.settings(self.params)))

    def _der_on(self, bus):
        return next((m for r, m in self.ders if r['bus'] == bus and r['coupling'] == 'converter'), None)

    def _converters(self):
        net, ckt = self.net, self.ckt
        if 'vsc' not in net or not len(net.vsc):
            return
        block = _f(self.params.get('vsc_block_pu'), 0.8)
        thevenin = None
        w = 2.0 * math.pi * self.f_hz
        for vi in net.vsc.index:
            bus = int(net.vsc.at[vi, 'bus_dc'])
            if not bool(net.vsc.at[vi, 'in_service']) or bus not in self.bus_node or ('vsc', vi) in self.skip:
                continue
            aux = 'electrisim_aux' in net.vsc.columns and net.vsc.at[vi, 'electrisim_aux'] == True
            label = _label(net, 'vsc', vi)
            p = _f(net.res_vsc.at[vi, 'p_dc_mw']) if vi in net.res_vsc.index else 0.0
            i0 = -p * 1e6 / self.v_bus[bus]
            r_dc = max(_f(net.vsc.at[vi, 'r_dc_ohm']), 1e-6)
            term = self._terminal('vsc', vi, bus, -i0)
            if not aux and int(net.vsc.at[vi, 'bus']) in self.ac.nodes:
                # On the AC network: its average-value model, with its controls; or modular multilevel.
                if 'emt_model' in net.vsc.columns and str(net.vsc.at[vi, 'emt_model']) == 'mmc':
                    self._add_mmc(vi, label, bus, term, r_dc)
                    continue
                self._add_vsc(Vsc.from_net(self, vi, label, bus, term, r_dc, block), _row_id(net, 'vsc', vi))
                continue
            # Its controlled stage: a stiff source at its DC voltage, until it blocks.
            src = ckt.node(f'{label} source', self.v_bus[bus])
            ckt.add_rl(0, src, r_dc, 0.0, e0=self.v_bus[bus] + r_dc * i0)
            k_sw = ckt.add_switch(src, term, closed=True)
            blocker = {'label': label, 'sw': k_sw, 'node': term, 'v_block': block * self.vn[bus], 't': None, 'sources': []}
            self.blockers.append(blocker)
            self.series.append(('Converter output' if aux else 'VSC', label, '' if aux else _row_id(net, 'vsc', vi),
                                label, ('i_sw', k_sw), 1.0))
            if aux:
                continue
            ac_bus = int(net.vsc.at[vi, 'bus'])
            if ac_bus in self.ac.nodes:
                self._vsc_on_ac_network(vi, label, bus, term, r_dc, blocker)
                continue
            # Blocked, its diodes rectify the AC grid into the DC side.
            if thevenin is None:
                thevenin = _ac_thevenin(net, self.warnings)
            ac_bus = int(net.vsc.at[vi, 'bus'])
            rk, xk = thevenin.get(ac_bus, (0.0, 0.0))
            r_ac, x_ac = rk + _f(net.vsc.at[vi, 'r_ohm']), xk + _f(net.vsc.at[vi, 'x_ohm'])
            vm = _f(net.res_bus.at[ac_bus, 'vm_pu'], 1.0) if ac_bus in net.res_bus.index else 1.0
            v_ll = vm * float(net.bus.at[ac_bus, 'vn_kv']) * 1e3
            p_node, neutral = ckt.node(f'{label} DC+', self.v_bus[bus]), ckt.node(f'{label} AC neutral', self.v_bus[bus] / 2)
            ckt.add_r(neutral, p_node, R_BIAS)
            ckt.add_r(neutral, 0, R_BIAS)
            for k_ph in range(3):
                x = ckt.node(f'{label} phase {"abc"[k_ph]}', self.v_bus[bus] / 2)
                ckt.add_rl(neutral, x, r_ac, x_ac / w, ac=(math.sqrt(2.0 / 3.0) * v_ll, w, -k_ph * 2.0 * math.pi / 3.0))
                ckt.add_diode(x, p_node)
                ckt.add_diode(0, x)
            ckt.add_rl(p_node, term, r_dc, 0.0)

    def _dc_dc_converters(self):
        """Each DC/DC converter: a dual active bridge between its buses, with its controls."""
        net = self.net
        block = _f(self.params.get('vsc_block_pu'), 0.8)
        for rec in self.dcdc_plan:
            res_in = net.res_load_dc
            p_in = _f(res_in.at[rec['input'], 'p_dc_mw']) if rec['input'] in res_in.index else 0.0
            if rec['vsc'] is not None:
                p_out = _f(pe._electrisim_dc_dc_delivered_mw(net, rec))      # in droop, past its virtual resistance
                out = ('vsc', rec['vsc'])
            else:
                p_out = rec['p_set_mw']
                out = ('load_dc', rec['output_load'])
            b_in, b_out = rec['bus_in'], rec['bus_out']
            term_in = self._terminal('load_dc', rec['input'], b_in, p_in * 1e6 / self.v_bus[b_in])
            term_out = self._terminal(out[0], out[1], b_out, -p_out * 1e6 / self.v_bus[b_out])
            e = rec.get('emt') or {}
            control = rec.get('control', rec['mode'])
            conv = DcDc(self, rec['label'], b_in, b_out, term_in, term_out, p_in_mw=p_in, p_out_mw=p_out,
                        mode=rec['mode'], vm_out_pu=rec['vm_out_pu'], p_set_mw=rec['p_set_mw'], rated_mw=rec['rated_mw'],
                        eta=rec['eta'], p_nl_mw=rec['p_nl_mw'], bidirectional=rec['bidirectional'] or control == 'smoothing',
                        limit_pu=e.get('current_limit_pu', 1.2), model=e.get('model', 'average'),
                        switching_khz=e.get('switching_khz', 20.0), c_out_mf=e.get('c_out_mf', 0.0),
                        c_out_esr_mohm=e.get('c_out_esr_mohm', 0.0), c_out_esl_uh=e.get('c_out_esl_uh', 0.0),
                        c_in_esr_mohm=e.get('c_in_esr_mohm', 0.0), c_in_esl_uh=e.get('c_in_esl_uh', 0.0), block_pu=block,
                        droop_pu=rec.get('droop_percent', 0.0) / 100.0 if control == 'droop' else 0.0)
            conv.control_mode = control
            conv.bus_out = b_out
            store = self._der_on(b_in)
            if store is not None and store.kind == 'Supercapacitor':
                # A supercapacitor works down to its own minimum voltage: at 80 % of its nominal, the
                # converter of a rack buffer charged to 79 % blocked at its first step.
                conv.block_in = min(conv.block_in, 0.9 * store.obj.v_min)
            if control == 'mppt' and store is not None and store.kind == 'PV Array':
                # Perturb and observe on its PV array's voltage, from the load flow's maximum power point.
                conv.mppt = emt_der.Mppt(store, conv, self.v_bus[b_in])
                conv.p_in_ref = conv.mppt
            elif control == 'smoothing' and store is not None and store.kind in ('Battery', 'Supercapacitor', 'Flywheel'):
                sm = rec['smoothing']
                loads = [(ld['node'], ld['func']) for ld in self.loads if ld['bus'] == b_out]
                mates = [r for r in self.dcdc_plan if r.get('control') == 'smoothing' and r['bus_out'] == b_out]
                total = sum(max(r['rated_mw'], 1e-9) for r in mates)
                smoother = emt_der.Smoothing(store, loads, max(sm['tau_s'], 1e-6), sm['soc_ref_percent'], sm['soc_gain'],
                                             conv.rated, max(rec['rated_mw'], 1e-9) / total,
                                             hold_up_v=e.get('hold_up_pu', 0.0) * self.vn[b_out])
                conv.p_ref = lambda t, state, f=smoother: f(t, state)
                self.smoothers.append((conv, smoother))
            self._add_dcdc(conv, rec['id'])

    def _add_dcdc(self, conv, row_id):
        conv.id = row_id
        self.dcdcs.append(conv)
        self.series.append(('DC/DC converter', conv.label, row_id, f'{conv.label} (input)', ('i_rl', conv.k_in), 1.0))
        self.series.append(('DC/DC converter', conv.label, row_id, f'{conv.label} (output)', ('i_rl', conv.k_out), 1.0))

    def _ssts(self):
        """
        Each SST: its rectifier, a VSC on its MV bus holding its DC link; its
        DC/DC stage, a dual active bridge holding its LV DC port; and its
        grid-following inverter, a VSC delivering its set power to its LV AC
        port. A grid-forming inverter stays a source behind its impedance, its
        input a constant-power load.
        """
        net = self.net
        block = _f(self.params.get('vsc_block_pu'), 0.8)
        for rec in self.sst_plan:
            e = rec.get('emt') or {}
            stages = {s['stage']: s for s in rec['stages']}
            rect, dcdc, inv = stages['rectifier'], stages['dcdc'], stages.get('inverter')
            limit, model = e.get('current_limit_pu', 1.2), e.get('model', 'average')
            link = rect['link']

            def stage_loss(inp):
                table, i = inp
                df = net[table]
                return (_f(df.at[i, 'electrisim_dcdc_eta'], 1.0) if 'electrisim_dcdc_eta' in df.columns else 1.0,
                        _f(df.at[i, 'electrisim_dcdc_p_nl_mw'], 0.0) if 'electrisim_dcdc_p_nl_mw' in df.columns else 0.0)

            def reactor(bus, rated):
                z = (float(net.bus.at[bus, 'vn_kv']) * 1e3) ** 2 / (max(rated, 1e-3) * 1e6)
                return 0.005 * z, 0.15 * z

            # Its rectifier.
            mv_load, r_vsc = rect['input'][1], rect['output'][1]
            p, q = (_f(net.res_load.at[mv_load, 'p_mw']), _f(net.res_load.at[mv_load, 'q_mvar'])) \
                if mv_load in net.res_load.index else (0.0, 0.0)
            p_dc = _f(net.res_vsc.at[r_vsc, 'p_dc_mw']) if r_vsc in net.res_vsc.index else -p
            eta, p_nl = stage_loss(rect['input'])
            r_ohm, x_ohm = reactor(rec['bus_mv'], rect['rated_mw'])
            label = f"{rec['label']} rectifier"
            ride = e.get('ride_through_pu', 0.0)
            ease = rec.get('ease') or {}
            # Riding through, its rectifier holds on to a sagging link, to 30 %, as its DC/DC stage does.
            conv = Vsc(self, label, rec['bus_mv'], link, self.bus_node[link], 1e-6, min(block, 0.3) if ride > 0 else block,
                       p=p, q=q, p_dc=p_dc,
                       rated_mva=rect['rated_mw'], limit_pu=limit, r_ohm=r_ohm, x_ohm=x_ohm, mode_dc='vm_pu',
                       mode_ac='q_mvar', model=model, switching_khz=e.get('switching_khz', 5.0),
                       eta=eta, p_nl_mw=p_nl, input_side='ac', current_loop_hz=e.get('current_loop_hz', 500.0),
                       c_link_esr_mohm=e.get('rect_dc_link_esr_mohm', 0.0), c_link_esl_uh=e.get('rect_dc_link_esl_uh', 0.0),
                       **{k: ease.get(k, d) for k, d in (('ease_f_start_hz', 0.0), ('ease_f_end_hz', 0.0), ('uv_ease_pu', 0.0),
                                                         ('uv_floor_pu', 0.5), ('uv_restore_s', 5.0))})
            # Easing, its rectifier still holds its link: it reads its MV side, its DC/DC stage eases.
            conv.ease_self = False
            rect_conv = conv
            if ride > 0:
                # Riding through, it takes the inrush of the backbone's return - its current to between 2.5
                # and 3.75 times its limit as the reference's voltage came back - blocking at 4 times it.
                conv.block_i = 4.0 * conv.i_max
            self._add_vsc(conv, rec['id'])

            # Its DC/DC stage.
            d_in, d_vsc = dcdc['input'][1], dcdc['output'][1]
            p_in = _f(net.res_load_dc.at[d_in, 'p_dc_mw']) if d_in in net.res_load_dc.index else 0.0
            p_out = -_f(net.res_vsc.at[d_vsc, 'p_dc_mw']) if d_vsc in net.res_vsc.index else 0.0
            eta, p_nl = stage_loss(dcdc['input'])
            lv = rec['bus_lvdc']
            term_out = self._terminal('vsc', d_vsc, lv, -p_out * 1e6 / self.v_bus[lv])
            vm_out = _f(net.vsc.at[d_vsc, 'control_value_dc'], 1.0) if 'control_value_dc' in net.vsc.columns else 1.0
            conv = DcDc(self, f"{rec['label']} DC/DC", link, lv, self.bus_node[link], term_out, p_in_mw=p_in,
                        p_out_mw=p_out, mode='voltage', vm_out_pu=vm_out, rated_mw=dcdc['rated_mw'], eta=eta,
                        p_nl_mw=p_nl, bidirectional=True, limit_pu=limit, model=model,
                        switching_khz=e.get('dcdc_switching_khz', 20.0), block_pu=block,
                        c_in_esr_mohm=e.get('dcdc_c_in_esr_mohm', 0.0), c_in_esl_uh=e.get('dcdc_c_in_esl_uh', 0.0),
                        c_out_esr_mohm=e.get('dcdc_c_out_esr_mohm', 0.0), c_out_esl_uh=e.get('dcdc_c_out_esl_uh', 0.0),
                        ride_through_pu=ride,
                        ease_from=rect_conv if (rect_conv.ease is not None or rect_conv.uv is not None) else None)
            self._add_dcdc(conv, rec['id'])

            # Its grid-following inverter.
            if inv is None or inv['input'] not in self.skip:
                continue
            i_in, sgen = inv['input'][1], inv['output'][1]
            p_s, q_s = (_f(net.res_sgen.at[sgen, 'p_mw']), _f(net.res_sgen.at[sgen, 'q_mvar'])) \
                if sgen in net.res_sgen.index else (0.0, 0.0)
            p_dc = _f(net.res_load_dc.at[i_in, 'p_dc_mw']) if i_in in net.res_load_dc.index else p_s
            eta, p_nl = stage_loss(inv['input'])
            r_ohm, x_ohm = reactor(rec['bus_lvac'], inv['rated_mw'])
            term = self._terminal('load_dc', i_in, lv, p_dc * 1e6 / self.v_bus[lv])
            conv = Vsc(self, f"{rec['label']} inverter", rec['bus_lvac'], lv, term, 1e-6, block, p=-p_s, q=-q_s,
                       p_dc=p_dc, rated_mva=inv['rated_mw'], limit_pu=limit, r_ohm=r_ohm, x_ohm=x_ohm, mode_dc='p_mw',
                       mode_ac='q_mvar', model=model, switching_khz=e.get('switching_khz', 5.0),
                       eta=eta, p_nl_mw=p_nl, input_side='dc', current_loop_hz=e.get('current_loop_hz', 500.0),
                       c_link_esr_mohm=e.get('inv_dc_link_esr_mohm', 0.0), c_link_esl_uh=e.get('inv_dc_link_esl_uh', 0.0))
            self._add_vsc(conv, rec['id'])

    def _add_vsc(self, conv, row_id):
        conv.id = row_id
        self.vscs.append(conv)
        self.series.append(('VSC', conv.label, row_id, f'{conv.label} (DC side)', ('i_rl', conv.k_dc_out), -1.0))
        self.ac.series.append(('VSC', conv.label, row_id, f'{conv.label} (AC side)',
                               [[('i_rl', k, None, 1.0)] for k in conv.k_e]))

    def _add_mmc(self, vi, label, bus, term, r_dc):
        """A VSC as a modular multilevel converter (emt_mmc): between its AC bus and its DC terminal, from its load-flow state."""
        net, ckt, ac = self.net, self.ckt, self.ac
        col = lambda c, d: _f(net.vsc.at[vi, c], d) if c in net.vsc.columns else d
        ac_bus = int(net.vsc.at[vi, 'bus'])
        p, q = (_f(net.res_vsc.at[vi, 'p_mw']), _f(net.res_vsc.at[vi, 'q_mvar'])) if vi in net.res_vsc.index else (0.0, 0.0)
        rated = col('rated_mva', 0.0)
        rated = rated if rated > 0 else max(math.hypot(p, q), 1e-3) * 1.2
        vn = ac.vn[ac_bus]
        z = vn * vn / (rated * 1e6)
        v_dc = self.v_bus[bus]
        p_node = ckt.node(f'{label} DC+', v_dc)
        k_dc = ckt.add_rl(p_node, term, r_dc, 0.0)
        holds_dc = str(net.vsc.at[vi, 'control_mode_dc'] if 'control_mode_dc' in net.vsc.columns else 'vm_pu') == 'vm_pu'
        conv = emt_mmc.Mmc(ckt, label, ac.nodes[ac_bus], p_node, ac.w, ac._v_phasor(ac_bus), ac._injection_phasor(ac_bus, -p, -q), rated * 1e6, vn, v_dc,
                           x_t_pu=col('x_ohm', 0.0) / z if col('x_ohm', 0.0) > 0 else 0.15, r_t_pu=col('r_ohm', 0.0) / z if col('r_ohm', 0.0) > 0 else 0.005,
                           x_arm_pu=col('mmc_x_arm_pu', 0.0) or 0.15, energy_kj_per_mva=col('mmc_energy_kj_per_mva', 0.0) or 30.0, levels=int(col('mmc_levels', 0.0)),
                           mode='vdc' if holds_dc else 'p', limit_pu=col('current_limit_pu', 1.2),
                           cell=str(net.vsc.at[vi, 'mmc_cell']) if 'mmc_cell' in net.vsc.columns and str(net.vsc.at[vi, 'mmc_cell']) == 'full' else 'half',
                           submodules=int(col('mmc_submodules', 0.0)),
                           balancing=str(net.vsc.at[vi, 'mmc_balancing'] if 'mmc_balancing' in net.vsc.columns else 'true').strip().lower() not in ('false', '0', 'no'))
        if holds_dc:
            # Its DC bus is held across a capacitor: as much as its arms' own in series, unless drawn.
            c_dc = col('dc_link_mf', 0.0) * 1e-3 or 2.0 * conv.c_arm
            ckt.add_c(p_node, 0, c_dc, v_dc)
            conv.set_dc_capacitance(c_dc)
        conv.id = _row_id(net, 'vsc', vi)
        conv.k_dc_out = k_dc
        self.vscs.append(conv)
        self.series.append(('VSC', label, conv.id, f'{label} (DC side)', ('i_rl', k_dc), -1.0))
        self.ac.series.append(('VSC', label, conv.id, f'{label} (AC side)',
                               [[('i_rl', u, None, 1.0), ('i_rl', d, None, -1.0)] for u, d in zip(conv.k_u, conv.k_l)]))
        if conv.full:
            self.warnings.append(f'VSC {label} is modular multilevel with full-bridge submodules: it blocks on arm overcurrent or a trip, '
                                 'and blocked, its arms stand against a DC fault\'s current both ways.')
        else:
            self.warnings.append(f'VSC {label} is modular multilevel with half-bridge submodules: it blocks on arm overcurrent or a trip, '
                                 'and a DC fault is still fed from its AC side through the bypass diodes.')

    def _vsc_on_ac_network(self, vi, label, bus, term, r_dc, blocker):
        """
        A VSC whose AC bus is in the model: on the AC side, its load-flow power
        as a current; its diodes on that bus through an isolating converter
        transformer - 1:1, its leakage the VSC's reactor - the bridge's side
        floating about the DC link's midpoint.
        """
        net, ckt, ac = self.net, self.ckt, self.ac
        w = ac.w
        ac_bus = int(net.vsc.at[vi, 'bus'])
        p, q = (_f(net.res_vsc.at[vi, 'p_mw']), _f(net.res_vsc.at[vi, 'q_mvar'])) if vi in net.res_vsc.index else (0.0, 0.0)
        amp, ph = ac._three(ac._injection_phasor(ac_bus, -p, -q))     # its results use the load convention
        for k in range(3):
            blocker['sources'].append(ckt.add_isrc(0, ac.nodes[ac_bus][k], ac=(amp[k], w, ph[k])))
        r_ac, x_ac = max(_f(net.vsc.at[vi, 'r_ohm']), 1e-6), max(_f(net.vsc.at[vi, 'x_ohm']), 1e-6)
        l_leak = x_ac / w
        l_mag = 1000.0 * l_leak
        r_m = np.diag([0.0, r_ac])
        l_m = np.array([[l_mag, l_mag], [l_mag, l_mag + l_leak]])
        p_node = ckt.node(f'{label} DC+', self.v_bus[bus])
        mid = ckt.node(f'{label} bridge star point', self.v_bus[bus] / 2)
        ckt.add_r(mid, p_node, R_BIAS)
        ckt.add_r(mid, 0, R_BIAS)
        for k in range(3):
            x = ckt.node(f'{label} bridge {"abc"[k]}', self.v_bus[bus] / 2)
            ckt.add_coupled([ac.nodes[ac_bus][k], x], [0, mid], r_m, l_m)
            ckt.add_diode(x, p_node)
            ckt.add_diode(0, x)
        ckt.add_rl(p_node, term, r_dc, 0.0)

    # --- events and protection ----------------------------------------------------

    def _apply_events(self, t, state):
        """The run's timed events due by t: a converter blocked ("trip") or resumed ("close"); a load tripped,
        put back, or scaled to "value" of its load-flow power ("scale")."""
        changed = False
        for ev in self.timed:
            if ev['done'] or t < ev['t'] - 1e-12:
                continue
            ev['done'] = True
            name = ev['element']
            conv = next((c for c in self.vscs if c.label == name or str(c.label).split(' ')[0] == name), None)
            if conv is not None:
                if ev['action'] == 'trip' and conv.blocked_at is None:
                    conv._block(t, state)
                    changed = True
                elif ev['action'] == 'close':
                    changed = conv.resume(t, state, float(ev.get('ramp_s') or 0.0)) or changed
                continue
            ld = self.ac.dyn_load(name)
            if ld is not None:
                ld['event'] = {'trip': 0.0, 'close': 1.0}.get(ev['action'], ev.get('value', 1.0))
                continue
            brk = self.ac.find_breaker(name)
            if brk is not None and ev['action'] in ('trip', 'close'):
                changed = self.ac.operate_breaker(brk, ev['action'], t, state) or changed
                continue
            if brk is None and name in self.ac.not_operated:
                continue            # a switch of this network that the study cannot operate: said, with why, as it was built
            self.warnings.append(f"Event at {ev['t']:g} s: {self._no_target(name, ev['action'])}; not applied.")
        return changed

    def _no_target(self, name, action):
        """Why an event finds nothing to act on: its element is in the network but not in the run, or there is none."""
        if self.ac.find_breaker(name) is not None:
            return f"switch '{name}' can be tripped or closed, not '{action}'"
        for table, kind in (('switch', 'switch'), ('load', 'load'), ('motor', 'motor'), ('shunt', 'shunt'), ('line', 'line'),
                            ('trafo', 'transformer'), ('trafo3w', 'transformer'), ('gen', 'generator'), ('sgen', 'static generator'),
                            ('storage', 'storage'), ('ext_grid', 'external grid'), ('vsc', 'converter')):
            for i in self.net[table].index if table in self.net else ():
                if name not in (str(self.net[table].at[i, 'name']), str(_row_id(self.net, table, i)), _label(self.net, table, i)):
                    continue
                if table in ('switch', 'load', 'vsc'):
                    return f"{kind} '{name}' is in the network but not in the EMT study (out of service, or without supply at the start)"
                return f"'{name}' is a {kind}, and events operate converters, loads and switches: name the switch in front of it"
        return f"no converter, load or switch '{name}'"

    def controller(self, t, state):
        changed = bool(self.timed) and self._apply_events(t, state)
        if self.ac.dyn_loads:
            self.ac.load_control(t, state)
        # AC loads following a profile: their impedance's change for the next step.
        if self.ac.profiled:
            self.ac.follow_profiles(t, state)
        if self.ac.island is not None and self.ac.island_control(t, state):
            changed = True
        if self.ac.line_trips and self.ac.line_trip_control(t, state):
            changed = True
        if self.ac.breakers and self.ac.breaker_control(t, state):
            changed = True
        for _, model in self.ders:
            model.control(t, state)
        for ups in self.upss + self.doubles:
            if ups.control(t, state):
                changed = True
        for conv in self.vscs + self.dcdcs:
            r = conv.control(t, state)
            if r == 'soft':
                changed = changed or 'soft'
            elif r:
                changed = True
        for blk in self.blockers:
            if blk['t'] is None and state.v[blk['node']] < blk['v_block']:
                blk['t'] = t
                state.set_switch(blk['sw'], False)
                for k in blk.get('sources', []):
                    state.set_source(k, False)
                changed = True
        for brk in self.breakers:
            if brk['t_open'] is not None:
                continue
            if brk['t_trip'] is None and brk['trip_a'] > 0 and abs(state.i_rl[brk['rl']]) > brk['trip_a']:
                brk['t_trip'] = t
            if brk['t_trip'] is not None and t >= brk['t_trip'] + brk['rec']['opening_time_ms'] * 1e-3 - 1e-12:
                brk['t_open'] = t
                brk['i_open'] = abs(state.i_rl[brk['rl']])
                state.set_switch(brk['sw'], False)
                changed = True
        return changed


def _timed_events(params, warnings_out):
    """params["events"]: a list (or its JSON) of {"t": s, "action": "trip" | "close" | "scale", "element": name,
    "value": share, "ramp_s": s} - converters blocked and resumed (a resuming converter's power back over
    ramp_s), loads switched or scaled, AC breakers (bus couplers, switches at a line's end) opened at each pole's
    current zero and closed, at their times."""
    raw = params.get('events') or []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError:
            warnings_out.append('Events: not a JSON list; none applied.')
            return []
    out = []
    for ev in raw:
        action = str(ev.get('action') or 'trip').lower()
        if action not in ('trip', 'close', 'scale'):
            warnings_out.append(f"Event on '{ev.get('element')}': action '{action}' is not trip, close or scale; not applied.")
            continue
        out.append({'t': _f(ev.get('t'), 0.0), 'action': action, 'element': str(ev.get('element') or ''),
                    'value': _f(ev.get('value'), 1.0), 'ramp_s': _f(ev.get('ramp_s'), 0.0), 'done': False})
    return sorted(out, key=lambda e: e['t'])


def _oscillation_verdict(t, v, t_from, vn, min_span=1e-3):
    """
    Whether a load's voltage settles after the last event, keeps swinging,
    swings ever wider - or is lost. ``min_span``: the run after the last event
    it needs to tell - a few periods of the slowest control loop there.
    """
    T = t[-1]
    if T - t_from < 1e-3:
        return None
    span = T - t_from
    early = (t >= t_from + 0.25 * span) & (t < t_from + 0.5 * span)
    late = t >= t_from + 0.75 * span
    if not early.any() or not late.any():
        return None
    if abs(float(v[-1])) < 0.5 * vn:
        return 'lost supply'      # cut off, or on the faulted bus: its swing says nothing of its stability
    if span < min_span:
        return 'too short to tell'
    a_early, a_late = float(np.ptp(v[early])), float(np.ptp(v[late]))
    if a_late < 1e-4 * vn or a_late < 0.9 * a_early:
        return 'settles'
    if a_late > 1.1 * a_early:
        return 'oscillates, growing'
    if a_late < RIPPLE_PU * vn:
        # Held, and small: the AC network's ripple through its converters (six times its frequency from a
        # rectifier), not a swing of its own. The campus's islanded racks read 'oscillates' at 0.25 V on 800 V.
        return 'steady ripple'
    return 'oscillates'


METHOD = ("A time-domain simulation of the AC and DC networks from their load-flow state. AC: three-phase, grids behind their positive- and zero-sequence impedance, lines as coupled pi sections, transformers by their vector group, loads as constant impedance, inverter-based generation as constant current, generators behind their subtransient reactance, started in their own steady state; an AC fault clears at each phase's current zero. DC: cables as pi sections, "
          "DC loads by their load-flow model behind their input filters, breakers that trip on overcurrent and "
          "open into their surge arresters. A VSC on the AC network is an average-value model behind its reactor "
          "and isolating transformer, with its DC link, under its controls - PLL, dq current control, its DC "
          "voltage or power, its reactive power or AC voltage - limited to its current limit, and blocking, its "
          "diodes left, on DC undervoltage or overcurrent. A DC/DC converter is a dual active bridge holding its "
          "output voltage or delivering its set power within its current limit, blocking on undervoltage; an SST "
          "is a VSC rectifier holding its DC link, a dual active bridge holding its LV DC port, and a grid-following "
          "inverter VSC (a grid-forming one stays a source behind its impedance). Each converter is an average-value "
          "or a switching model; a switching one switches at exact instants, its controller sampling twice per "
          "period. A constant-power load with no minimum voltage set "
          "draws constant current below 0.8 pu; one with no input capacitance is given 4 ms x P / V^2. "
          "Pole-to-pole faults.")


def _plan_profiles(net, params, in_data, warnings_out):
    """
    The loads that follow a profile from the diagram's library, AC and DC:
    each set, for the load flow the run starts from, to its profile's value
    profile_start_s into it, so the run starts in steady state. Returns
    {(table, index): plan} - its set power, its profile as a function of the
    run's time, its name.
    """
    library, problems = lp.library_from_params(params)
    warnings_out.extend(problems)
    if not library:
        return {}
    t0 = max(_f(params.get('profile_start_s'), 0.0), 0.0)
    repeat = params.get('profile_repeat', True) not in (False, 'false', 'False', 0, '0')
    plan = {}
    for table, assignments in (('load', lp.load_assignments(in_data)), ('load_dc', lp.dc_load_assignments(in_data))):
        if table not in net or not len(net[table]):
            continue
        df = net[table]
        for name, a in assignments.items():
            prof = library.get(a['profile_id'])
            if prof is None:
                warnings_out.append(f"{a['display_name']}: its load profile is not in the library, so it does not follow one.")
                continue
            hit = df.index[df['name'].astype(str) == name]
            if not len(hit):
                continue
            i = int(hit[0])
            follower = lp.Follower(prof['t'], prof['p'], t0, repeat)
            f0 = follower(0.0)
            if table == 'load':
                p_set, q_set = _f(df.at[i, 'p_mw']), _f(df.at[i, 'q_mvar'])
                df.at[i, 'p_mw'] = p_set * f0
                df.at[i, 'q_mvar'] = q_set * f0 if a['q_mode'] == 'pf' else q_set
                item = {'p_set': p_set, 'q_set': q_set, 'q_mode': a['q_mode']}
            else:
                rated = 'electrisim_p_rated_mw' in df.columns and np.isfinite(_f(df.at[i, 'electrisim_p_rated_mw'], np.nan))
                p_set = _f(df.at[i, 'electrisim_p_rated_mw']) if rated else _f(df.at[i, 'p_dc_mw'])
                df.at[i, 'p_dc_mw'] = p_set * f0
                if rated:
                    df.at[i, 'electrisim_p_rated_mw'] = p_set * f0
                item = {'p_set': p_set}
            item.update(follower=follower, profile=prof['name'], label=a['display_name'], f0=f0)
            plan[(table, i)] = item
    if plan:
        warnings_out.append(f'Loads following a profile start {t0:g} s into it, at its value there; '
                            + ('it repeats after its end.' if repeat else 'it holds its last value after its end.'))
    return plan


def _start_load_flow(net):
    """
    The load flow the run starts from, with the Load Flow study's fallbacks
    (more iterations, then a flat start): (the solved network, None), or
    (net, why not). Each plan from the network as built: a failed one leaves its
    DC loads where it gave up. pandapower's Newton-Raphson leaves a load's
    voltage dependence out of its Jacobian, so a constant-impedance load settles
    slowly: 100 MW down 200 km of 230 kV line takes 13 iterations, its default
    allows 10. Heavier still it can converge on the other root of the same
    equations, which no run can start from: that one is refused here.
    """
    built = copy.deepcopy(net)
    why = false_solution = ''
    for k, plan in enumerate(({}, {'max_iteration': 50}, {'init': 'flat', 'max_iteration': 100})):
        attempt = net if k == 0 else copy.deepcopy(built)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pe._electrisim_runpp(attempt, algorithm='nr', calculate_voltage_angles=True, **{'init': 'auto', **plan})
        except Exception as exc:   # noqa: BLE001
            why = str(exc)
            continue
        false_here = pe._electrisim_false_zero_volt(attempt)
        if not false_here:
            _hold_slack_angles(attempt)
            return attempt, None
        false_solution = false_here
    return net, false_solution or why


def _hold_slack_angles(net):
    """
    Each External Grid's bus at the grid's own angle, and what is joined to it turned with it. pandapower solves a
    network with no branch in service - an External Grid's bus alone, as when the transformer it feeds is energised
    in the run (ac_energise_trafo) - at 0 degrees whatever the grid's va_degree, so every source the EMT started from
    it was off by that angle; a network with branches comes back at the grid's angle and is left as it is.
    """
    if not len(net.ext_grid) or not len(net.res_bus):
        return
    import pandapower.topology as top
    graph = None
    for gi in net.ext_grid.index:
        if not bool(net.ext_grid.at[gi, 'in_service']):
            continue
        b = int(net.ext_grid.at[gi, 'bus'])
        if b not in net.res_bus.index or not np.isfinite(net.res_bus.at[b, 'va_degree']):
            continue
        d = _f(net.ext_grid.at[gi, 'va_degree'], 0.0) - float(net.res_bus.at[b, 'va_degree'])
        if abs(d) < 1e-6:
            continue
        if graph is None:
            graph = top.create_nxgraph(net, respect_switches=True)
        for k in top.connected_component(graph, b):
            if k in net.res_bus.index and np.isfinite(net.res_bus.at[k, 'va_degree']):
                net.res_bus.at[k, 'va_degree'] = float(net.res_bus.at[k, 'va_degree']) + d


# How long an island's grid-forming converters may sit at their current limit before the outcome is taken as sensitive.
# From the AI factory's campus on its own stores: at their limit for 11 ms, the runs agreed whatever was changed; for
# 180-210 ms, a store's rating changed by a few parts in 10^9 moved the 800 V dips and the order of the trips.
ISLAND_LIMIT_WARN_S = 0.05
# The same where converters draw constant power from the island: the lower its voltage, the more current they take. From
# the PCS3750C-MV plant with solid-state transformers losing one of its 12 inverters at full load: at the limit for 11 ms
# with the controls sampled every 100 us it rode through; every 50 or 20 us, and in PSCAD, it lost the island in 20 ms.
ISLAND_LIMIT_WARN_CPL_S = 0.01


def _island_at_limit_warning(vscs, islanded, machines):
    """
    A warning where an island without a generator had its grid-forming
    converters at their current limit for longer than ISLAND_LIMIT_WARN_S
    (ISLAND_LIMIT_WARN_CPL_S with constant-power rectifiers on it), or None: nothing holds the AC voltage firmly then, and what trips first can
    turn on differences as small as rounding.
    """
    if not islanded or machines:
        return None
    # A rectifier holding its DC bus draws the DC side's power whatever the AC voltage.
    fed = any(getattr(c, 'control_mode', None) is None and getattr(c, 'mode_dc', None) == 'vm_pu' for c in vscs)
    after = ISLAND_LIMIT_WARN_CPL_S if fed else ISLAND_LIMIT_WARN_S
    held = [c for c in vscs if getattr(c, 'control_mode', None) == 'grid_forming' and c.limited_time > after]
    if not held:
        return None
    longest = max(c.limited_time for c in held) * 1e3
    return (f"Island: {', '.join(c.label for c in held)} at the current limit for up to {longest:.0f} ms, with no generator to "
            'hold the AC voltage. The result may be on a knife-edge: very small changes in the inputs or the time step can '
            'change how deep the voltages dip and which converter or load trips first, and when. Take those as indicative: '
            'repeat the study with a slightly different rating or time step'
            + (', and with a higher converter switching frequency, which samples the controls more often: its rectifiers draw '
               'constant power, and a ride-through seen at one control step can be a collapse at another' if fed else '')
            + '. Look for a design that keeps the '
            'grid-forming converters off their limit.')


def emt_study(net, params, in_data=None):
    params = params or {}
    warnings_out = []
    profiles = _plan_profiles(net, params, in_data, warnings_out)
    # A shunt energised during the run: out of the load flow it starts from.
    energise = str(params.get('ac_energise_shunt') or 'none').strip()
    if energise not in ('none', ''):
        hit = [i for i in net.shunt.index
               if energise in (str(net.shunt.at[i, 'name']), str(_row_id(net, 'shunt', i)))] if len(net.shunt) else []
        if not hit:
            warnings_out.append(f'No shunt {energise} to energise: the study runs without it.')
        elif not bool(net.shunt.at[hit[0], 'in_service']):
            warnings_out.append(f'Shunt {energise} is out of service: the study runs without energising it.')
        else:
            net.shunt.at[hit[0], 'in_service'] = False
            net['_electrisim_energise_shunt'] = hit[0]
    # A transformer energised during the run: out of the load flow it starts from too.
    energise_tx = str(params.get('ac_energise_trafo') or 'none').strip()
    if energise_tx not in ('none', ''):
        hit = [i for i in net.trafo.index
               if energise_tx in (str(net.trafo.at[i, 'name']), str(_row_id(net, 'trafo', i)))] if len(net.trafo) else []
        if not hit:
            warnings_out.append(f'No transformer {energise_tx} to energise: the study runs without it.')
        elif not bool(net.trafo.at[hit[0], 'in_service']):
            warnings_out.append(f'Transformer {energise_tx} is out of service: the study runs without energising it.')
        else:
            net.trafo.at[hit[0], 'in_service'] = False
            net['_electrisim_energise_trafo'] = hit[0]
    net, why = _start_load_flow(net)
    if why:
        return json.dumps({'error': True, 'message': f'The load flow the EMT study starts from did not solve: {why}'})
    warnings_out.extend(getattr(net, 'warnings', []) or [])
    if not len(net.bus) and ('bus_dc' not in net or not len(net.bus_dc)):
        return json.dumps({'error': True, 'message': 'There is no network to study.', 'warnings': warnings_out})
    builder = _EmtBuilder(net, params, warnings_out, profiles)
    builder.in_data = in_data
    b = builder.build()
    ckt = b.ckt
    if b.ac.nodes:
        b.ac.ground_floating_buses()
        ckt.start_in_ac_steady_state(b.ac.w)
    dt = max(_f(params.get('time_step_us'), 1.0), 0.01) * 1e-6
    t_end = max(_f(params.get('duration_ms'), 50.0), 0.5) * 1e-3
    event_times = []

    # A fault on a DC bus.
    fault = None
    fault_bus = str(params.get('fault_bus') or 'none')
    if fault_bus not in ('none', ''):
        hit = [k for k in b.visible_buses if fault_bus in (str(net.bus_dc.at[k, 'name']), str(_row_id(net, 'bus_dc', k)))]
        if not hit:
            warnings_out.append(f'No DC bus {fault_bus} to fault: the study runs without a fault.')
        else:
            t_f = _f(params.get('fault_time_ms'), 5.0) * 1e-3
            r_f = max(_f(params.get('fault_resistance_mohm'), 0.0) * 1e-3, 1e-6)
            mid = ckt.node('fault')
            k_sw = ckt.add_switch(b.bus_node[hit[0]], mid, closed=False)
            ckt.add_r(mid, 0, r_f)
            ckt.at(t_f, lambda st, k=k_sw: st.set_switch(k, True))
            fault = {'bus': hit[0], 'sw': k_sw, 't': t_f, 'r': r_f}
            event_times.append(t_f)
            b.series.append(('Fault', 'Fault', '', f'Fault at {_label(net, "bus_dc", hit[0])}', ('i_sw', k_sw), 1.0))

    # A step in a DC load's power.
    step_load = str(params.get('step_load') or 'none')
    if step_load not in ('none', ''):
        load = next((l for l in b.loads if step_load in (l['id'], l['label'])), None)
        if load is None:
            hit = [i for i in net.load_dc.index if str(net.load_dc.at[i, 'name']) == step_load]
            load = next((l for l in b.loads if hit and l['id'] == _row_id(net, 'load_dc', hit[0])), None)
        if load is None:
            warnings_out.append(f'No DC load {step_load} to step: the study runs without a load step.')
        else:
            t_s = _f(params.get('step_time_ms'), 5.0) * 1e-3
            factor = 1.0 + _f(params.get('step_percent'), 10.0) / 100.0
            if load.get('scale') is not None:
                # Following a profile: the step scales it.
                ckt.at(t_s, lambda st, sc=load['scale'], f=factor: sc.__setitem__(0, sc[0] * f))
            else:
                ckt.at(t_s, lambda st, pw=load['p'], f=factor: pw.__setitem__(0, pw[0] * f))
            event_times.append(t_s)

    # A step in the PV arrays' irradiance.
    if str(params.get('pv_step_wm2') or '').strip() not in ('', 'none'):
        pvs = [m for _, m in b.ders if m.kind == 'PV Array']
        if not pvs:
            warnings_out.append('There is no PV array for the irradiance step.')
        else:
            t_pv = _f(params.get('pv_step_time_ms'), 5.0) * 1e-3
            g = _f(params.get('pv_step_wm2'), 1000.0)
            ckt.at(t_pv, lambda st, ms=pvs, g=g: [m.step_irradiance(g) for m in ms])
            event_times.append(t_pv)

    # Islanding: the external grids' breakers open, each phase at its current's zero.
    if b.ac.island is not None:
        event_times.append(b.ac.island['t'])

    # A fault on an AC bus.
    ac_fault = None
    ac_bus = str(params.get('ac_fault_bus') or 'none')
    if ac_bus not in ('none', ''):
        hit = [k for k in b.ac.nodes if ac_bus in (str(net.bus.at[k, 'name']), str(_row_id(net, 'bus', k)))]
        kind = str(params.get('ac_fault_type') or 'abcg').lower()
        if not hit:
            warnings_out.append(f'No AC bus {ac_bus} to fault: the study runs without an AC fault.')
        elif kind not in ('ag', 'bg', 'cg', 'ab', 'bc', 'ca', 'abg', 'bcg', 'cag', 'abc', 'abcg'):
            warnings_out.append(f'No AC fault of kind {kind}: the study runs without one.')
        else:
            t_on = _f(params.get('ac_fault_time_ms'), 20.0) * 1e-3
            dur = _f(params.get('ac_fault_duration_ms'), 0.0) * 1e-3
            r_f = max(_f(params.get('ac_fault_resistance_ohm'), 0.0), 1e-4)
            ac_fault = b.ac.fault(hit[0], kind, r_f, r_f, t_on, t_on + dur if dur > 0 else None)
            ac_fault.update(bus=hit[0], kind=kind, t=t_on, t_off=t_on + dur if dur > 0 else None)
            event_times.append(t_on + (dur if dur > 0 else 0.0))
    elif b.ac.fault_point is not None:
        # A fault along a line: at its point, the line built in two parts either side.
        kind = str(params.get('ac_fault_type') or 'abcg').lower()
        if kind not in ('ag', 'bg', 'cg', 'ab', 'bc', 'ca', 'abg', 'bcg', 'cag', 'abc', 'abcg'):
            warnings_out.append(f'No AC fault of kind {kind}: the study runs without one.')
        else:
            t_on = _f(params.get('ac_fault_time_ms'), 20.0) * 1e-3
            dur = _f(params.get('ac_fault_duration_ms'), 0.0) * 1e-3
            r_f = max(_f(params.get('ac_fault_resistance_ohm'), 0.0), 1e-4)
            li, frac = b.ac.fault_line
            ac_fault = b.ac.fault(None, kind, r_f, r_f, t_on, t_on + dur if dur > 0 else None, nodes=b.ac.fault_point)
            ac_fault.update(bus=None, line=li, label=f"{_label(net, 'line', li)}, {frac * 100:g} %",
                            id=_row_id(net, 'line', li), kind=kind, t=t_on, t_off=t_on + dur if dur > 0 else None)
            event_times.append(t_on + (dur if dur > 0 else 0.0))
    if b.ac.line_trips:
        event_times.append(b.ac.t_trip)
    if b.ac.breakers:
        event_times.extend(ev['t'] for ev in b.timed if b.ac.find_breaker(ev['element']) is not None)
    if b.ac.energise is not None:
        event_times.append(b.ac.energise['t'])
    if b.ac.energise_trafo is not None:
        event_times.append(b.ac.energise_trafo['t'])

    # The grid's voltage following a profile (IEEE 2800's ride-through envelope, or a table): its
    # source's electromotive force stepped, a share of its own, behind its short-circuit impedance.
    points, problems = gvp.profile_points(params)
    warnings_out.extend(problems)
    if points:
        target = str(params.get('grid_voltage_target') or '').strip()
        grids = [(gi, g, label) for gi, g, label in b.ac.grid_groups
                 if not target or target in (label, str(net.ext_grid.at[gi, 'name']))]
        if target and not grids:
            warnings_out.append(f"Grid voltage profile: no External Grid '{target}'; every one follows it.")
            grids = list(b.ac.grid_groups)
        t0 = _f(params.get('grid_voltage_start_ms'), 20.0) * 1e-3
        for _, g, _ in grids:
            for t_rel, v in points:
                ckt.at(t0 + t_rel, lambda st, g=g, v=v: st.scale_coupled(g, v))
        if grids:
            event_times.extend(t0 + t_rel for t_rel, _ in points if t0 + t_rel < t_end)
            warnings_out.append(gvp.describe(points, t0))
        else:
            warnings_out.append('Grid voltage profile: the network has no External Grid to apply it to.')

    ckt.add_controller(b.controller)
    # An impedance scan at a bus: its sources, and the run's length from its lowest frequency.
    scan = None
    scan_bus = str(params.get('scan_bus') or '').strip()
    if scan_bus and scan_bus != 'none':
        hit = [k for k in b.ac.nodes if scan_bus in (str(net.bus.at[k, 'name']), str(_row_id(net, 'bus', k)))]
        if not hit:
            warnings_out.append(f'No AC bus {scan_bus} to scan: the study runs without a scan.')
        else:
            scan = emt_impedance_scan.ImpedanceScan(ckt, b.ac.nodes[hit[0]], b.ac.vn[hit[0]], params, b.f_hz, dt, _label(net, 'bus', hit[0]))
            t_end = max(t_end, scan.t_end + dt)
            ckt.add_controller(scan.control)
    # Middlebrook's criterion: its series scan in the named line, built with the lines.
    series_scan = None
    if b.ac.middlebrook is not None:
        mb = b.ac.middlebrook
        series_scan = emt_impedance_scan.SeriesScan(mb['bus_nodes'], mb['line_nodes'], mb['ks'], mb['vn'], params, b.f_hz, dt, mb['label'])
        t_end = max(t_end, series_scan.t_end + dt)
        ckt.add_controller(series_scan.control)
    elif str(params.get('middlebrook_line') or '').strip():
        warnings_out.append(f"No line {params.get('middlebrook_line')} for Middlebrook's criterion: the study runs without it.")
    t_fine = min(t_end, (max(event_times) if event_times else 0.0) + 0.01)
    with np.errstate(all='ignore'):
        # A switching converter keeps its fine step throughout: fifty to its switching period at most.
        t_sw = min((1.0 / c.f_sw for c in b.vscs + b.dcdcs if c.model == "switching"), default=None)
        dt_coarse = min(10 * dt, 2e-5) if t_sw is None else max(dt, min(10 * dt, 2e-5, t_sw / 50))
        if scan is not None or series_scan is not None or b.ac.fd_lines or any(hasattr(c, 'i_from') for c in b.ac.cable_sheaths):
            dt_coarse = dt                  # its tones are read at one step; a travelling wave's history is kept at one
        record_every = max(1, int(_f(params.get('record_every'), max(1.0, 2e-4 / dt) if t_end > 2.0 else 1.0)))
        sim = ckt.simulate(t_end, dt, dt_coarse=dt_coarse, t_fine=t_fine, record_every=record_every)
    t = sim['t']
    t_last = max(event_times) if event_times else 0.0

    buses = []
    for k in b.visible_buses:
        v = sim['v'][:, b.bus_node[k]]
        j = int(np.argmin(v))
        buses.append({'name': str(net.bus_dc.at[k, 'name']), 'id': _row_id(net, 'bus_dc', k),
                      'label': _label(net, 'bus_dc', k), 'vn_kv': b.vn[k] / 1e3,
                      'v_min_pu': _round(v[j] / b.vn[k]), 't_min_ms': _round(t[j] * 1e3),
                      'v_max_pu': _round(float(np.max(v)) / b.vn[k]), 'v_final_pu': _round(v[-1] / b.vn[k]),
                      'waveform': _volts(_waveform(t, v, j, t_fine))})
    branches = []
    for kind, name, cid, label, (arr, k), sign in b.series:
        i = sign * sim[arr][:, k]
        j = int(np.argmax(np.abs(i)))
        branches.append({'kind': kind, 'name': name, 'id': cid, 'label': label,
                         'i_peak_ka': _round(abs(i[j]) * 1e-3), 't_peak_ms': _round(t[j] * 1e3),
                         'waveform': _waveform(t, i, j, t_fine)})
    result = {'method': METHOD, 'buses': buses, 'branches': branches, 'breakers': [], 'loads': [], 'fault': None,
              'converters_blocked': [{'label': blk['label'], 't_ms': _round(blk['t'] * 1e3)} for blk in b.blockers if blk['t'] is not None]
              + [{'label': c.label, 't_ms': _round(c.blocked_at * 1e3)} for c in b.vscs + b.dcdcs if c.blocked_at is not None],
              'profiled_loads': [_profile_result(plan, sim, net, key, b.ac.w) for key, plan in profiles.items()],
              'events': [{k: ev[k] for k in ('t', 'action', 'element', 'value', 'done')} for ev in b.timed],
              'changing_loads': [{'label': ld['label'], 'ups_from_ms': _round(ld['ups_at'] * 1e3) if ld['ups_at'] is not None else None,
                                  'ups_min': _round(ld['min_ups']), 'ups_end': _round(ld['ups']), 'share_end': _round(ld['scale']),
                                  'v_end_pu': _round(ld['v_f'])} for ld in b.ac.dyn_loads],
              'resumed': [{'label': c.label, 'blocks_ms': [[_round(a * 1e3), _round(z * 1e3)] for a, z in c.blocks]}
                          for c in b.vscs if getattr(c, 'blocks', None)],
              'impedance_scan': scan.result() if scan is not None else None,
              'middlebrook': series_scan.result() if series_scan is not None else None,
              'series_ups': [ups.result() for ups in b.upss],
              'double_conversion': [ups.result() for ups in b.doubles],
              'converters': [_converter_result(c, min(event_times, default=t_end)) for c in b.vscs]
              + [_dcdc_result(c, min(event_times, default=t_end)) for c in b.dcdcs],
              'settings': {'time_step_us': dt * 1e6, 'duration_ms': t_end * 1e3,
                           'max_section_km': _f(params.get('max_section_km'), 1.0),
                           'vsc_block_pu': _f(params.get('vsc_block_pu'), 0.8)}}
    if fault:
        i = sim['i_sw'][:, fault['sw']]
        j = int(np.argmax(i))
        after = t >= fault['t']
        di = np.diff(i[after]) / np.maximum(np.diff(t[after]), 1e-15) if after.sum() > 1 else np.array([0.0])
        # Ik as the DC fault study takes it: the mean over the run's last AC period (a VSC's diodes ripple at 6 f).
        last = t >= t[-1] - 1.0 / b.f_hz
        ik = float(np.trapezoid(i[last], t[last]) / max(t[last][-1] - t[last][0], 1e-12)) if last.sum() > 1 else float(i[-1])
        result['fault'] = {'bus': _label(net, 'bus_dc', fault['bus']), 'id': _row_id(net, 'bus_dc', fault['bus']),
                           't_ms': fault['t'] * 1e3, 'ip_ka': _round(i[j] * 1e-3), 'tp_ms': _round(t[j] * 1e3),
                           'didt_max_ka_per_ms': _round(float(np.max(di)) * 1e-6), 'i_final_ka': _round(i[-1] * 1e-3),
                           'ik_ka': _round(ik * 1e-3)}
    for brk in b.breakers:
        rec = brk['rec']
        va = sim['v'][:, brk['mid']] - sim['v'][:, brk['b']]
        ia = sim['i_arr'][:, brk['arr']]
        energy = float(np.trapezoid(va * ia, t))
        i = np.abs(sim['i_rl'][:, brk['rl']])
        cleared = None
        if brk['t_open'] is not None:
            done = np.nonzero((t > brk['t_open']) & (i <= max(1.0, 0.01 * brk.get('i_open', 0.0))))[0]
            cleared = float(t[done[0]]) if len(done) else None
        out = {'name': rec['name'], 'id': rec['id'], 'label': rec['label'], 'breaker_type': rec.get('breaker_type'),
               'trip_current_ka': _round(brk['trip_a'] / 1e3),
               'tripped_ms': _round(brk['t_trip'] * 1e3) if brk['t_trip'] is not None else None,
               'opened_ms': _round(brk['t_open'] * 1e3) if brk['t_open'] is not None else None,
               'i_open_ka': _round(brk.get('i_open', 0.0) * 1e-3) if brk['t_open'] is not None else None,
               'cleared_ms': _round(cleared * 1e3) if cleared is not None else None,
               'i_peak_ka': _round(float(np.max(i)) * 1e-3),
               'arrester_energy_kj': _round(energy / 1e3), 'arrester_v_peak_kv': _round(float(np.max(np.abs(va))) / 1e3),
               'breaking_capacity_ka': rec['breaking_capacity_ka'], 'arrester_energy_rating_kj': rec['arrester_energy_kj']}
        out['exceeds_capacity'] = bool(out['i_open_ka'] is not None and rec['breaking_capacity_ka'] > 0
                                       and out['i_open_ka'] > rec['breaking_capacity_ka'])
        out['exceeds_energy'] = bool(rec['arrester_energy_kj'] > 0 and energy / 1e3 > rec['arrester_energy_kj'])
        if out['exceeds_capacity']:
            warnings_out.append(f"DC breaker {rec['label']} interrupts {out['i_open_ka']:.3g} kA, above its "
                                f"{rec['breaking_capacity_ka']:g} kA breaking capacity.")
        if out['exceeds_energy']:
            warnings_out.append(f"DC breaker {rec['label']}: its arrester absorbs {energy / 1e3:.3g} kJ, above its "
                                f"{rec['arrester_energy_kj']:g} kJ rating.")
        if brk['t_open'] is not None and cleared is None:
            warnings_out.append(f"DC breaker {rec['label']} opened but its current had not reached zero by the end of the run.")
        result['breakers'].append(out)
    result['ac'] = _ac_results(sim, b.ac, net, t_fine, ac_fault)
    cycles = int(_f(params.get('harmonics_cycles'), 0.0))
    if cycles > 0 and b.ac.nodes:
        result['harmonics'] = _ac_harmonics(sim, b.ac, net, cycles, int(_f(params.get('harmonics_h_max'), 50.0)))
        window_from = t_end - cycles / b.ac.f_hz
        if any(window_from < x <= t_end for x in event_times):
            warnings_out.append(f'Harmonics: an event falls inside the last {cycles} cycles, so the window is not settled: '
                                'lengthen the run or shorten harmonics_cycles.')
    if b.ac.machines:
        result['machines'] = [_machine_result(m) for m in b.ac.machines]
    if b.ac.cable_sheaths:
        result['cable_sheaths'] = [_cable_sheath_result(sim, c, b.ac.f_hz) for c in b.ac.cable_sheaths]
    if b.ac.fd_lines:
        result['fd_lines'] = [{'label': x.label, 'travel_ground_ms': _round(x.tau_ms[0]), 'travel_aerial_ms': _round(x.tau_ms[1])} for x in b.ac.fd_lines]
    result['ders'] = [_der_result(rec, m) for rec, m in b.ders]
    if b.ac.energise is not None:
        result['energise'] = _energise_result(sim, b.ac, net)
    if b.ac.energise_trafo is not None:
        result['energise_trafo'] = _energise_trafo_result(sim, b.ac)
    if b.ac.sat_cores:
        # Every transformer's cores (trafo_saturation=all): the highest flux each reached, how long it saturated,
        # and when it last was.
        by_tx = {}
        for c in b.ac.sat_cores:
            by_tx.setdefault(c['label'], []).append(c)
        result['transformer_cores'] = [{'transformer': lb, 'psi_max_pu': [_round(c['psi_max'] / c['psi_n']) for c in cs],
                                        'saturated_ms': _round(max(c['saturated_ms'] for c in cs)),
                                        # the last instant any of its cores was past its knee: when it had re-centred
                                        'last_saturated_ms': _round(max(c.get('last_saturated_t') or 0.0 for c in cs) * 1e3)
                                        if any(c.get('last_saturated_t') is not None for c in cs) else None}
                                       for lb, cs in by_tx.items()]
    if b.ac.island is not None:
        result['island'] = {'t_ms': _round(b.ac.island['t'] * 1e3),
                            'opened_ms': [_round(x * 1e3) if x is not None else None for x in b.ac.island['opened']]}
    if b.ac.line_trips:
        # Each tripped line's breakers: from-end phases a, b, c, then the to-end's, as each opened.
        result['line_trips'] = [{'line': tr['label'], 'id': _row_id(net, 'line', tr['line']),
                                 't_trip_ms': _round(b.ac.t_trip * 1e3),
                                 'opened_ms': [_round(x * 1e3) if x is not None else None for x in tr['opened']]}
                                for tr in b.ac.line_trips]
    if b.ac.dead:
        result['energised_sections'] = _dead_result(sim, b.ac, net)
    if b.ac.breakers:
        # Each AC breaker a timed event operated: each operation, when commanded and when each pole (a, b, c) moved.
        result['ac_breakers'] = [{'label': rec['label'], 'id': _row_id(net, 'switch', rec['switch']),
                                  'operations': [{'action': op['action'], 't_ms': _round(op['t'] * 1e3),
                                                  'poles_ms': [_round(x * 1e3) if x is not None else None for x in op['poles']]}
                                                 for op in rec['operations']]}
                                 for rec in b.ac.breakers]
    for conv, sm in b.smoothers:
        tr = np.array(sm.trace) if sm.trace else np.zeros((0, 3))
        row = next(r for r in result['converters'] if r['label'] == conv.label)
        if len(tr) > 1:
            dt = np.maximum(np.diff(tr[:, 0]), 1e-12)
            # The feed: the racks less every smoothing store on their bus (they sample together).
            mates = [m for c, m in b.smoothers if c.bus_out == conv.bus_out and len(m.trace) == len(sm.trace)]
            feed = tr[:, 1] - sum(np.array(m.trace)[:, 2] for m in mates)
            row['smoothing'] = {'rack_peak_mw': _round(float(np.max(tr[:, 1])) / 1e6),
                                'feed_peak_mw': _round(float(np.max(feed)) / 1e6),
                                'rack_ramp_mw_s': _round(float(np.max(np.abs(np.diff(tr[:, 1])) / dt)) / 1e6),
                                'feed_ramp_mw_s': _round(float(np.max(np.abs(np.diff(feed)) / dt)) / 1e6),
                                'store_peak_mw': _round(float(np.max(np.abs(tr[:, 2]))) / 1e6),
                                'limited_ms': _round(sm.limited_time * 1e3),
                                'held_up_ms': _round(sm.held_time * 1e3)}
    # A VSC's DC voltage loop, some 30 Hz, swings slower than the network: two of its periods to tell.
    min_span = VSC_VERDICT_SPAN if b.vscs else 1e-3
    # Loads following a profile keep the voltages moving: whether a swing settles cannot be told from them.
    judge = not profiles
    if profiles and any(load['constant_power'] for load in b.loads):
        warnings_out.append('Constant-power loads: no stability verdict while loads follow a profile, which keeps '
                            'their voltages moving; run without profiles, with a load step, to see whether they settle.')
    for load in b.loads:
        v = sim['v'][:, load['node']]
        # When it lost its supply, if it did: its voltage under half its own, as the verdict takes it.
        lost = np.flatnonzero(np.abs(v) < 0.5 * load['vn'])
        result['loads'].append({'label': load['label'], 'id': load['id'], 'constant_power': load['constant_power'],
                                'v_min_pu': _round(float(np.min(v)) / load['vn']),
                                't_lost_ms': _round(float(t[lost[0]]) * 1e3) if len(lost) else None,
                                'verdict': _oscillation_verdict(t, v, t_last, load['vn'], min_span)
                                if load['constant_power'] and judge else None})
        if load['constant_power'] and result['loads'][-1]['verdict'] == 'oscillates, growing':
            warnings_out.append(f"DC load {load['label']}: its voltage swings ever wider - a constant-power load "
                                "beyond its stability limit; more DC-link capacitance or a stiffer supply steadies it.")
    if any(l['verdict'] == 'too short to tell' for l in result['loads']):
        warnings_out.append(f'Constant-power loads: run at least {VSC_VERDICT_SPAN * 1e3:.0f} ms after the last event to tell '
                            "whether they settle - the VSCs' DC voltage loops swing at some 30 Hz.")
    if b.default_filters:
        warnings_out.append(DEFAULT_INPUT_WARNING.format(', '.join(b.default_filters)))
    if b.blockers and any(blk['t'] is not None for blk in b.blockers):
        names = ', '.join(blk['label'] for blk in b.blockers if blk['t'] is not None)
        warnings_out.append(f'Blocked on undervoltage: {names}.')
    opened = b.ac.island is not None and any(x is not None for x in b.ac.island['opened'])
    islanded = opened or not (len(net.ext_grid) and net.ext_grid['in_service'].astype(bool).any())
    generators = bool(len(net.gen)) and any(bool(net.gen.at[i, 'in_service']) and ('gen', i) not in b.ac.skip for i in net.gen.index)
    at_limit = _island_at_limit_warning(b.vscs, islanded, generators)
    if at_limit:
        warnings_out.append(at_limit)
    return json.dumps({'emt': result, 'warnings': warnings_out})


def _rms(t, y, period):
    """The rms over the last period at each time (nan for the first)."""
    sq = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] ** 2 + y[:-1] ** 2) * np.diff(t))])
    back = np.interp(t - period, t, sq, left=np.nan)
    return np.sqrt(np.maximum((sq - back) / period, 0.0))


def _fundamental_end(t, y, f_hz):
    """y's 50 Hz component over the run's last cycle, rms (its DC offset aside); 0 for a short run."""
    period = 1.0 / f_hz
    last = t >= t[-1] - period
    if last.sum() < 8 or t[last][-1] - t[last][0] < 0.9 * period:
        return 0.0
    x = np.column_stack([np.cos(2 * math.pi * f_hz * t[last]), np.sin(2 * math.pi * f_hz * t[last]), np.ones(last.sum())])
    coef, *_ = np.linalg.lstsq(x, y[last], rcond=None)
    return math.hypot(coef[0], coef[1]) / math.sqrt(2.0)


def _vuf_end(t, v, f_hz):
    """
    A bus's voltage unbalance factor over the run's last cycle (%): its
    negative- over its positive-sequence voltage, each phase's fundamental
    fitted by least squares (its DC offset aside). None for a short run.
    """
    period = 1.0 / f_hz
    last = t >= t[-1] - period
    if last.sum() < 16 or t[last][-1] - t[last][0] < 0.9 * period:
        return None
    w = 2 * math.pi * f_hz
    x = np.column_stack([np.cos(w * t[last]), np.sin(w * t[last]), np.ones(last.sum())])
    ph = []
    for k in range(3):
        coef, *_ = np.linalg.lstsq(x, v[last, k], rcond=None)
        ph.append(complex(coef[0], -coef[1]))        # a cos + b sin = Re((a - j b) e^{jwt})
    a = complex(math.cos(2 * math.pi / 3), math.sin(2 * math.pi / 3))
    v1 = (ph[0] + a * ph[1] + a * a * ph[2]) / 3.0
    v2 = (ph[0] + a * a * ph[1] + a * ph[2]) / 3.0
    return _round(100.0 * abs(v2) / abs(v1)) if abs(v1) > 1e-9 else None


def _ac_harmonics(sim, ac, net, cycles, h_max):
    """Each bus's phase voltage and each branch's current over the run's last cycles (emt_harmonics): kV and kA rms."""
    t = sim['t']
    buses = [{'name': str(net.bus.at[b, 'name']), 'id': _row_id(net, 'bus', b), 'label': _label(net, 'bus', b),
              **(emt_harmonics.worst_phase(t, [sim['v'][:, n] for n in nodes], ac.f_hz, cycles, h_max, 1e-3) or {})}
             for b, nodes in ac.nodes.items()]
    branches = []
    for kind, name, cid, label, phases in ac.series:
        waves = []
        for terms in phases:
            terms = terms if isinstance(terms, list) else [terms]
            i = np.zeros(len(t))
            for arr, g, col, sign in terms:
                i = i + sign * (sim[arr][g][:, col] if arr == 'i_cp' else sim[arr][:, g])
            waves.append(i)
        branches.append({'kind': kind, 'name': name, 'id': cid, 'label': label, **(emt_harmonics.worst_phase(t, waves, ac.f_hz, cycles, h_max, 1e-3) or {})})
    return {'cycles': cycles, 'buses': buses, 'branches': branches}


def _rms_final(t, v3, f_nominal):
    """
    Each phase's rms over the bus's own last period, the lowest, and that frequency: read from its voltage space vector's
    turning over the last nominal cycle. Over a fixed nominal period, a voltage 2 Hz off reads 2 % wrong.
    """
    sel = t >= t[-1] - 1.0 / f_nominal
    if sel.sum() < 4:
        return None, None
    a = np.exp(2j * math.pi / 3.0)
    sv = v3[sel, 0] + a * v3[sel, 1] + a * a * v3[sel, 2]
    if np.min(np.abs(sv)) <= 0:
        return None, None
    turn = np.unwrap(np.angle(sv))
    f = float((turn[-1] - turn[0]) / (t[sel][-1] - t[sel][0]) / (2.0 * math.pi))
    if not 0.5 * f_nominal < f < 1.5 * f_nominal:
        return None, None
    # A whole number of steps, the nearest to its period: a window a step short reads 5e-4 off at 50 Hz.
    dt = float(np.mean(np.diff(t[sel])))
    n = max(int(round(1.0 / f / dt)), 2)
    return min(float(np.sqrt(np.mean(v3[-n:, k] ** 2))) for k in range(3)), f


def _ac_results(sim, ac, net, t_fine, fault):
    """Three-phase bus voltages with their lowest rms over a cycle, phase currents, the fault's."""
    if not ac.nodes:
        return None
    t = sim['t']
    period = 1.0 / ac.f_hz
    buses = []
    for b, nodes in ac.nodes.items():
        v_ph = ac.vn[b] / math.sqrt(3.0)
        waves, rms_min, t_min, rms_end = {}, np.inf, None, []
        for k, p in enumerate('abc'):
            v = sim['v'][:, nodes[k]]
            waves[f'v_{p}_kv'] = _waveform(t, v, None, t_fine)['i_ka']
            waves['t_ms'] = _waveform(t, v, None, t_fine)['t_ms']
            r = _rms(t, v, period)
            ok = np.isfinite(r)
            if ok.any():
                j = int(np.nanargmin(np.where(ok, r, np.nan)))
                if r[j] < rms_min:
                    rms_min, t_min = float(r[j]), float(t[j])
                rms_end.append(float(r[-1]))
        own, f_end = _rms_final(t, sim['v'][:, nodes], ac.f_hz)
        if own is not None:
            rms_end = [own]
        buses.append({'name': str(net.bus.at[b, 'name']), 'id': _row_id(net, 'bus', b), 'label': _label(net, 'bus', b),
                      'f_end_hz': _round(f_end) if f_end is not None else None,
                      'vn_kv': ac.vn[b] / 1e3, 'vuf_end_percent': _vuf_end(t, sim['v'][:, nodes], ac.f_hz),
                      # its zero-sequence voltage over the last cycle (a 59N's displacement), per unit of the phase's
                      'v0_end_pu': _round(_fundamental_end(t, sim['v'][:, nodes].sum(axis=1) / 3.0, ac.f_hz) / v_ph),
                      'v_rms_min_pu': _round(rms_min / v_ph) if np.isfinite(rms_min) else None,
                      't_min_ms': _round(t_min * 1e3) if t_min is not None else None,
                      'v_rms_final_pu': _round(min(rms_end) / v_ph) if rms_end else None,
                      'waveform': waves})
    branches = []
    for kind, name, cid, label, phases in ac.series:
        out = {'kind': kind, 'name': name, 'id': cid, 'label': label}
        peak, end = 0.0, []
        for k, terms in enumerate(phases):
            terms = terms if isinstance(terms, list) else [terms]
            i = np.zeros(len(t))
            for arr, g, col, sign in terms:
                i = i + sign * (sim[arr][g][:, col] if arr == 'i_cp' else sim[arr][:, g])
            end.append(_fundamental_end(t, i, ac.f_hz))
            w = _waveform(t, i, None, t_fine)
            out['t_ms'] = w['t_ms']
            out[f'i_{"abc"[k]}_ka'] = w['i_ka']
            peak = max(peak, float(np.max(np.abs(i))))
        out['i_peak_ka'] = _round(peak * 1e-3)
        out['i_end_ka'] = _round(max(end) * 1e-3) if end else None     # its highest phase's 50 Hz rms, last cycle
        branches.append(out)
    fault_out = None
    if fault:
        on_line = fault.get('line') is not None
        fault_out = {'bus': fault['label'] if on_line else _label(net, 'bus', fault['bus']),
                     'id': fault['id'] if on_line else _row_id(net, 'bus', fault['bus']), 'kind': fault['kind'],
                     **({'line': fault['label']} if on_line else {}),
                     't_ms': fault['t'] * 1e3, 't_off_ms': fault['t_off'] * 1e3 if fault['t_off'] else None, 'phases': []}
        during = (t >= fault['t']) & (t <= (fault['t_off'] or t[-1]))
        for ph, k in zip(fault['phases'], fault['switches']):
            i = sim['i_sw'][:, k]
            r = _rms(t, i, period)
            sel = during & np.isfinite(r) & (t >= fault['t'] + period)
            # Its symmetrical current: the 50 Hz component over the fault's last cycle, the DC offset aside.
            last = during & (t >= (fault['t_off'] or t[-1]) - period)
            i_sym = None
            if last.sum() > 8 and t[last][-1] - t[last][0] > 0.9 * period:
                x = np.column_stack([np.cos(2 * math.pi * ac.f_hz * t[last]), np.sin(2 * math.pi * ac.f_hz * t[last]),
                                     np.ones(last.sum())])
                coef, *_ = np.linalg.lstsq(x, i[last], rcond=None)
                i_sym = math.hypot(coef[0], coef[1]) / math.sqrt(2.0)
            fault_out['phases'].append({'phase': 'abc'[ph], 'i_peak_ka': _round(float(np.max(np.abs(i[during]))) * 1e-3) if during.any() else None,
                                        'i_rms_ka': _round(float(r[sel][-1]) * 1e-3) if sel.any() else None,
                                        'i_sym_ka': _round(i_sym * 1e-3) if i_sym is not None else None,
                                        'waveform': _waveform(t, i, None, t_fine)})
    return {'buses': buses, 'branches': branches, 'fault': fault_out}


def _dead_result(sim, ac, net):
    """
    What was dead at the start and energised by the run's closing events: each
    bus's, and each open line end's, highest instantaneous phase voltage (per
    unit of the nominal phase voltage's peak) and when.
    """
    t = sim['t']

    def peak(nodes, vn):
        v = np.abs(sim['v'][:, nodes])
        j, k = np.unravel_index(int(np.argmax(v)), v.shape)
        return {'v_peak_pu': _round(float(v[j, k]) / (vn * math.sqrt(2.0 / 3.0))), 't_peak_ms': _round(float(t[j]) * 1e3)}
    out = {'buses': [{'name': str(net.bus.at[b, 'name']), 'id': _row_id(net, 'bus', b), 'label': _label(net, 'bus', b),
                      **peak(ac.nodes[b], ac.vn[b])} for b in ac.dead.buses], 'line_ends': []}
    for (li, side), nodes in ac.line_ends.items():
        bus = int(net.line.at[li, f'{side}_bus'])
        out['line_ends'].append({'line': _label(net, 'line', li), 'id': _row_id(net, 'line', li), 'end': side,
                                 'bus': _label(net, 'bus', bus), **peak(nodes, float(net.bus.at[bus, 'vn_kv']) * 1e3)})
    return out


def _energise_trafo_result(sim, ac, cycles=6):
    """
    A transformer energised during the run: when its breaker closed; its inrush on each HV phase - its peak
    (kA, and as a multiple of its rated current's peak), and cycle by cycle from the closing its fundamental
    and its second harmonic's share of it (what an 87T's restraint sees: the lowest share over the cycles
    whose fundamental is above 10 % of rated, phase by phase, and the highest of the phases' in each cycle -
    cross-blocking); each core's highest flux (per unit of its rated peak) and how long any core was
    saturated; and its bus's lowest rms voltage over a cycle after the closing.
    """
    en = ac.energise_trafo
    out = {'transformer': en['label'], 'bus': _label(ac.net, 'bus', en['bus']), 'closed_ms': _round(en['closed_ms']),
           'pole_closed_ms': [_round(x) for x in en['pole_closed_ms']],
           'rated_a': _round(en['rated_a']), 'remanence_pu': en['rem'], 'knee_pu': en['knee'],
           'air_core_pu': _round(en['x_air']), 'saturated_ms': _round(en['saturated_ms']),
           'psi_max_pu': [_round(c['psi_max'] / en['psi_n']) for c in en['cores']]}
    if en['closed_ms'] is None:
        out['phases'] = []
        return out
    t = sim['t']
    period = 1.0 / ac.f_hz
    tc = en['closed_ms'] * 1e-3
    n = 200                                          # samples a cycle, resampled uniformly
    rated_pk = en['rated_a'] * SQ2
    phases, ratio_cycles = [], []
    for k, sw in zip('abc', en['switches']):
        i = sim['i_sw'][:, sw]
        after = t >= tc
        peak = float(np.max(np.abs(i[after]))) if after.any() else 0.0
        h1s, ratios = [], []
        for c in range(cycles):
            t0 = tc + c * period
            if t0 + period > t[-1]:
                break
            ts = t0 + np.arange(n) * period / n
            y = np.interp(ts, t, i)
            spec = np.fft.rfft(y) / n * 2.0
            h1, h2 = abs(spec[1]), abs(spec[2])
            h1s.append(h1)
            ratios.append(h2 / h1 if h1 > 1e-9 else None)
        ratio_cycles.append(ratios)
        big = [r for r, h in zip(ratios, h1s) if r is not None and h > 0.1 * rated_pk]
        phases.append({'phase': k, 'i_peak_ka': _round(peak * 1e-3), 'i_peak_x_rated': _round(peak / rated_pk),
                       'i1_ka': [_round(h * 1e-3) for h in h1s],
                       'h2_ratio': [_round(r) if r is not None else None for r in ratios],
                       'h2_ratio_min': _round(min(big)) if big else None})
    out['phases'] = phases
    cross = [max(r[c] for r in ratio_cycles if c < len(r) and r[c] is not None)
             for c in range(min(len(r) for r in ratio_cycles))] if ratio_cycles and all(ratio_cycles) else []
    out['h2_ratio_cross_min'] = _round(min(cross)) if cross else None
    # Its bus's voltage after the closing: the lowest rms over a cycle, per unit of nominal.
    b = en['bus']
    v_ph = ac.vn[b] / math.sqrt(3.0)
    rms_min = np.inf
    for k in range(3):
        r = _rms(t, sim['v'][:, ac.nodes[b][k]], period)
        sel = (t >= tc + period) & np.isfinite(r)
        if sel.any():
            rms_min = min(rms_min, float(np.min(r[sel])))
    out['bus_v_rms_min_pu'] = _round(rms_min / v_ph) if np.isfinite(rms_min) else None
    return out


def _energise_result(sim, ac, net):
    """
    A shunt energised during the run: its inrush, phase by phase (its peak,
    and its rms over the run's last cycle), and its bus's voltage after the
    closing - its highest instant and its lowest and highest rms over a cycle,
    per unit of the nominal phase voltage's peak and rms.
    """
    en = ac.energise
    t = sim['t']
    period = 1.0 / ac.f_hz
    after = t >= en['t']
    last = t >= t[-1] - period
    phases = []
    for k, sw in zip('abc', en['switches']):
        i = sim['i_sw'][:, sw]
        r = _rms(t, i, period)
        phases.append({'phase': k, 'i_peak_ka': _round(float(np.max(np.abs(i[after]))) * 1e-3) if after.any() else None,
                       'i_rms_final_ka': _round(float(np.sqrt(np.mean(i[last] ** 2))) * 1e-3) if last.any() else None,
                       'i_rms_max_ka': _round(float(np.nanmax(np.where(after, r, np.nan))) * 1e-3) if after.any() else None})
    b = en['bus']
    v_ph = ac.vn[b] / math.sqrt(3.0)
    v_peak, rms_min, rms_max = 0.0, np.inf, 0.0
    for k in range(3):
        v = sim['v'][:, ac.nodes[b][k]]
        v_peak = max(v_peak, float(np.max(np.abs(v[after]))) if after.any() else 0.0)
        r = _rms(t, v, period)
        sel = after & np.isfinite(r) & (t >= en['t'] + period)
        if sel.any():
            rms_min, rms_max = min(rms_min, float(np.min(r[sel]))), max(rms_max, float(np.max(r[sel])))
    return {'shunt': en['label'], 'id': _row_id(net, 'shunt', en['shunt']), 'bus': _label(net, 'bus', b),
            't_ms': _round(en['t'] * 1e3), 'controlled': en['controlled'],
            'closed_ms': [_round(x) if x is not None else None for x in en['closed_ms']], 'phases': phases,
            'i_peak_ka': max((p['i_peak_ka'] or 0.0) for p in phases),
            'v_peak_pu': _round(v_peak / (v_ph * math.sqrt(2.0))),
            'v_rms_min_pu': _round(rms_min / v_ph) if np.isfinite(rms_min) else None,
            'v_rms_max_pu': _round(rms_max / v_ph) if rms_max > 0 else None}


def _cable_sheath_result(sim, cable, f_hz):
    """
    A cable's sheaths: the highest voltage any sheath reached through the run, and over its last cycle each sheath's
    highest standing voltage along it (rms) and its current at the from end, against its core's.
    """
    t = sim['t']
    last = t >= t[-1] - 1.0 / f_hz
    nodes = sorted({n for ring in cable.sheath_nodes + cable.joints for n in ring})
    v_peak = float(np.max(np.abs(sim['v'][:, nodes]))) if nodes else 0.0
    standing = max((float(np.sqrt(np.mean(sim['v'][last, n] ** 2))) for n in nodes), default=0.0)
    if hasattr(cable, 'i_from'):
        # The wideband model: its from end's conductor currents, step by step.
        i = np.array(cable.i_from)
        n = max(1, int(round(1.0 / f_hz / max(t[-1] / max(len(i), 1), 1e-12))))
        rms = [float(np.sqrt(np.mean(i[-n:, k] ** 2))) for k in range(6)]
    else:
        i = sim['i_cp'][cable.groups[0]]
        rms = [float(np.sqrt(np.mean(i[last, k] ** 2))) for k in range(6)]
    return {'label': cable.label, 'bonding': cable.bonding, 'formation': getattr(cable, 'formation', 'trefoil'),
            'model': 'wideband' if hasattr(cable, 'i_from') else 'fundamental',
            'sheath_v_peak_kv': _round(v_peak * 1e-3), 'sheath_v_standing_kv': _round(standing * 1e-3),
            'core_i_a': [_round(x) for x in rms[:3]], 'sheath_i_a': [_round(x) for x in rms[3:]]}


def _machine_result(m):
    """A synchronous machine: its power, frequency, rotor angle, internal voltage and mechanical power."""
    tr = np.array(m.trace) if m.trace else np.zeros((0, 7))
    out = {'label': m.label, 'id': m.row_id, 'governor': bool(m.gov), 'exciter': bool(m.exc)}
    if isinstance(m, emt_machine.ParkMachine):
        out.update(model='detailed', efd_start_pu=_round(m.efd0), efd_end_pu=_round(m.efd),
                   exciter_model=m.exc_name, governor_model=m.gov_name, pss_model=m.pss_name)
        if m.limiters is not None:
            out.update(ifd_end_pu=_round(getattr(m, 'ifd', None)) if getattr(m, 'ifd', None) is not None else None,
                       oel_acted_s=m.limiters.oel_picked_s, uel_acted_s=m.limiters.uel_acted_s)
        if m.shaft is not None:
            out['shaft'] = {'modes_hz': [_round(x) for x in m.shaft.frequencies()], 'torque_start_pu': [_round(x) for x in m.shaft.torque0],
                            'torque_max_pu': [_round(x) for x in m.shaft.torque_max]}
        if m.exc_name:
            out['exciter'] = True
        if m.gov_name:
            out['governor'] = True
    if not len(tr):
        return out
    out.update(p_start_mw=_round(tr[0, 1]), p_end_mw=_round(tr[-1, 1]), q_end_mvar=_round(tr[-1, 2]),
               f_end_hz=_round(tr[-1, 3]), f_min_hz=_round(float(np.min(tr[:, 3]))), f_max_hz=_round(float(np.max(tr[:, 3]))),
               delta_end_deg=_round(math.degrees(tr[-1, 4] - tr[0, 4])), e_end_pu=_round(tr[-1, 5]),
               pm_start_mw=_round(tr[0, 6]), pm_end_mw=_round(tr[-1, 6]),
               trace={'t_ms': [_round(x * 1e3) for x in tr[::max(1, len(tr) // 400), 0]],
                      'p_mw': [_round(x) for x in tr[::max(1, len(tr) // 400), 1]],
                      'f_hz': [_round(x) for x in tr[::max(1, len(tr) // 400), 3]]})
    if tr.shape[1] >= 9:
        # The detailed machine's field voltage and terminal voltage, per unit.
        out['trace']['efd_pu'] = [_round(x) for x in tr[::max(1, len(tr) // 400), 7]]
        out['trace']['v_pu'] = [_round(x) for x in tr[::max(1, len(tr) // 400), 8]]
    return out


def _converter_result(conv, t_event):
    """
    A VSC's active and reactive power out, DC voltage and current through the
    run: its P and Q over its first cycle (before the first event) and its last.
    """
    tr = np.array(conv.trace) if conv.trace else np.zeros((0, 5))
    out = {'label': conv.label, 'id': getattr(conv, 'id', ''), 'kind': 'PCS' if getattr(conv, 'pcs', False) else 'VSC',
           'control': getattr(conv, 'control_mode', None), 'model': conv.model,
           'switching_khz': _round(conv.f_sw / 1e3) if getattr(conv, 'f_sw', None) else None,
           'rated_mva': _round(conv.s_rated / 1e6), 'current_limit_ka': _round(conv.i_max / SQ2 / 1e3),
           'blocked_ms': _round(conv.blocked_at * 1e3) if conv.blocked_at is not None else None,
           'limited_ms': _round(conv.limited_time * 1e3)}
    if conv.model == 'mmc':
        out['cell'] = 'full' if conv.full else 'half'
        sm = conv.sm_result(conv.t_last)
        if sm is not None:
            out['submodules'] = {k: (_round(v) if isinstance(v, float) else v) for k, v in sm.items()}
    if getattr(conv, 'ease', None) is not None or getattr(conv, 'uv', None) is not None:
        # A rectifier easing off as its island's frequency fell or its voltage dipped: how long, how far.
        out.update(eased_ms=_round(conv.eased_time * 1e3), ease_min_pu=_round(conv.ease_min),
                   pll_f_min_hz=_round(conv.f_min) if conv.ease is not None else None)
    if getattr(conv, 'v_ramp', None) is not None:
        # Ramping (a black start): its terminal's lowest share of the ramp's line, and when.
        out.update(ramp_track_min_pu=_round(conv.ramp_track[0]),
                   ramp_track_min_ms=_round(conv.ramp_track[1] * 1e3) if conv.ramp_track[1] is not None else None)
    if getattr(conv, 'lfsm', None) is not None:
        # Curtailing on over-frequency (LFSM-O): how long, how far, its PLL's filtered frequency's range.
        out.update(lfsm_ms=_round(conv.eased_time * 1e3), lfsm_min_pu=_round(conv.ease_min),
                   lfsm_min_at_ms=_round(conv.lfsm_min_at * 1e3) if conv.lfsm_min_at is not None else None, lfsm_end_pu=_round(conv.lfsm_k),
                   pll_f_min_hz=_round(conv.f_min), pll_f_max_hz=_round(conv.f_max))
    if getattr(conv, 'uv', None) is not None:
        out.update(uv_eased_at_ms=_round(conv.uv_at * 1e3) if conv.uv_at is not None else None,
                   uv_cap_end_pu=_round(conv.uv_cap), v_ac_min_pu=_round(conv.v_ac_min))
    if hasattr(conv, 'k_ph'):
        # A grid-forming VSC's phases held at its limit (an unbalanced fault's negative sequence): how long, how far.
        out['phase_limited_ms'] = _round(conv.phase_limited_time * 1e3)
        out['phase_limit_min'] = _round(conv.k_ph_min)
    if len(tr):
        # P and Q over its first and its last cycle: a switching model's samples carry its ripple.
        cycle = 2 * math.pi / conv.w0
        first = tr[:, 0] <= max(min(tr[0, 0] + cycle, t_event), tr[0, 0])
        last = tr[:, 0] >= tr[-1, 0] - cycle
        out.update(p_start_mw=_round(float(np.mean(tr[first, 1])) / 1e6),
                   p_end_mw=_round(float(np.mean(tr[last, 1])) / 1e6),
                   q_start_mvar=_round(float(np.mean(tr[first, 2])) / 1e6),
                   q_end_mvar=_round(float(np.mean(tr[last, 2])) / 1e6),
                   v_dc_min_kv=_round(float(np.min(tr[:, 3])) / 1e3), v_dc_end_kv=_round(tr[-1, 3] / 1e3),
                   i_peak_ka=_round(float(np.max(tr[:, 4])) / SQ2 / 1e3))
        # Its rms current over its last cycle: at a fault, its current limit.
        out['i_end_ka'] = _round(float(np.mean(tr[last, 4])) / SQ2 / 1e3)
        # Its DC voltage's ripple over its last cycle, peak to peak: an unbalance's 2f, a switching ripple.
        out['v_dc_ripple_end_v'] = _round(float(np.ptp(tr[last, 3])))
    if getattr(conv, 'unbalance_control', False) and conv.neg_trace:
        ng = np.array(conv.neg_trace)
        last = ng[:, 0] >= ng[-1, 0] - 2 * math.pi / conv.w0
        out.update(unbalance_control=True, vuf_end_percent=_round(100.0 * float(np.mean(ng[last, 1]))),
                   i2_end_ka=_round(float(np.mean(ng[last, 2])) / SQ2 / 1e3),
                   i2_limit_ka=_round(conv.i2_max / SQ2 / 1e3))
    if getattr(conv, 'freq_trace', None):
        f = np.array(conv.freq_trace)
        out.update(f_min_hz=_round(float(np.min(f[:, 1]))), f_max_hz=_round(float(np.max(f[:, 1]))),
                   f_end_hz=_round(float(f[-1, 1])))
        k = max(1, len(f) // 400)
        out['frequency'] = {'t_ms': [_round(x * 1e3) for x in f[::k, 0]], 'f_hz': [_round(x) for x in f[::k, 1]]}
    return out


def _profile_result(plan, sim, net, key, w):
    """
    A load following a profile: its profile's power at the run's start, its
    least and most through the run, and over the run's last cycle both its
    profile's mean and the power it drew.
    """
    table, i = key
    t = sim['t']
    last = t >= t[-1] - 2 * math.pi / w
    times = np.linspace(0.0, t[-1], 401)
    p = plan['p_set'] * np.array([plan['follower'](x) for x in times])
    p_last = plan['p_set'] * np.array([plan['follower'](x) for x in t[last]])
    out = {'label': plan['label'], 'id': _row_id(net, table, i), 'kind': 'DC load' if table == 'load_dc' else 'Load',
           'profile': plan['profile'], 'p_set_mw': _round(plan['p_set']), 'p_start_mw': _round(p[0]),
           'p_min_mw': _round(float(p.min())), 'p_max_mw': _round(float(p.max())),
           'p_end_mw': _round(_mean(t[last], p_last)), 'p_drawn_end_mw': None}
    kind, node, k, parts = plan.get('measure', (None, None, None, None))
    if kind == 'dc' and node is not None:
        drawn = sim['v'][:, node] * sim['i_nl'][:, k]
    elif kind == 'ac':
        phase = sim['v'][:, node] - sim['v'][:, [k]]
        current = np.zeros_like(phase)
        for arr, ks in parts.items():
            for j, kk in enumerate(ks):
                current[:, j] += sim[arr][:, kk]
        drawn = np.sum(phase * current, axis=1)
    else:
        return out
    out['p_drawn_end_mw'] = _round(_mean(t[last], drawn[last]) / 1e6)
    return out


def _mean(t, y):
    """y's time-weighted mean over t (its value, for a single sample)."""
    return float(np.trapezoid(y, t) / (t[-1] - t[0])) if len(t) > 1 and t[-1] > t[0] else float(y[-1])


_DER_STATE = {'Battery': ('soc_percent', 100.0), 'Supercapacitor': ('v_cap_v', 1.0), 'Flywheel': ('speed_percent', 100.0),
              'SOFC': ('p_h2_atm', 1.0), 'PV Array': ('irradiance_wm2', 1.0)}


def _der_result(rec, model):
    """A source's or store's power, voltage and state through the run."""
    tr = np.array(model.trace) if model.trace else np.zeros((0, 4))
    key, scale = _DER_STATE[model.kind]
    out = {'label': model.label, 'id': rec['id'], 'kind': model.kind, 'coupling': rec['coupling']}
    if len(tr):
        p = tr[:, 1] * tr[:, 2]
        # The energy it gave through the run (MJ; taken, negative): how far a store was drawn.
        given = float(np.trapezoid(p, tr[:, 0])) / 1e6 if len(tr) > 1 else 0.0
        out.update(p_start_mw=_round(p[0] / 1e6), p_end_mw=_round(p[-1] / 1e6), v_end_kv=_round(tr[-1, 1] / 1e3),
                   energy_given_mj=_round(given),
                   v_min_kv=_round(float(np.min(tr[:, 1])) / 1e3), **{f'{key}_start': _round(tr[0, 3] * scale),
                                                                       f'{key}_end': _round(tr[-1, 3] * scale)})
        rows = emt_der.waveform(model.trace)
        out['waveform'] = {'t_ms': [_round(r[0] * 1e3) for r in rows], 'p_mw': [_round(r[1] * r[2] / 1e6) for r in rows],
                           'v_kv': [_round(r[1] / 1e3) for r in rows], key: [_round(r[3] * scale) for r in rows]}
    if getattr(model, 'limited_time', 0.0):
        out['limited_ms'] = _round(model.limited_time * 1e3)
    return out


def _dcdc_result(conv, t_event):
    """
    A DC/DC converter's power out over its first cycle (before the first
    event) and its last, its output voltage and current through the run.
    """
    tr = np.array(conv.trace) if conv.trace else np.zeros((0, 6))
    out = {'label': conv.label, 'id': getattr(conv, 'id', ''), 'kind': 'DC/DC', 'model': conv.model,
           'control': getattr(conv, 'control_mode', conv.mode),
           'switching_khz': _round(conv.f_sw / 1e3), 'rated_mw': _round(conv.rated / 1e6),
           'current_limit_ka': _round(conv.i_max / 1e3),
           'blocked_ms': _round(conv.blocked_at * 1e3) if conv.blocked_at is not None else None,
           'limited_ms': _round(conv.limited_time * 1e3)}
    if getattr(conv, 'rt_pause', None) is not None:
        # Its fault ride-through: each pause, [start, end] (ms; end None: still paused at the end of the run).
        out['paused_ms'] = [[_round(a * 1e3), _round(b * 1e3) if b is not None else None] for a, b in conv.pauses]
    if getattr(conv, 'ease_from', None) is not None:
        # An SST's DC/DC stage easing off as its MV side dipped or its frequency fell: how long, how far.
        out.update(eased_ms=_round(conv.eased_time * 1e3), ease_min_pu=_round(conv.ease_min))
    if len(tr):
        cycle = 0.02
        first = tr[:, 0] <= max(min(tr[0, 0] + cycle, t_event), tr[0, 0])
        last = tr[:, 0] >= tr[-1, 0] - cycle
        out.update(p_start_mw=_round(float(np.mean(tr[first, 2])) / 1e6),
                   p_end_mw=_round(float(np.mean(tr[last, 2])) / 1e6),
                   v_dc_min_kv=_round(float(np.min(tr[:, 4])) / 1e3), v_dc_end_kv=_round(tr[-1, 4] / 1e3),
                   v_in_min_kv=_round(float(np.min(tr[:, 3])) / 1e3),
                   i_peak_ka=_round(float(np.max(np.abs(tr[:, 5]))) / 1e3))
    return out


SQ2 = math.sqrt(2.0)
VSC_VERDICT_SPAN = 0.06    # s: two periods of a VSC's DC voltage loop
RIPPLE_PU = 1e-3           # a held swing below this, peak to peak per unit of the load's voltage, is ripple


def _volts(w):
    """A voltage waveform in kV: the waveform helper scales by 1e-3, into 'i_ka'."""
    return {'t_ms': w['t_ms'], 'v_kv': w['i_ka']}
