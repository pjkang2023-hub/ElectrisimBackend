"""
The microgrid through a time series: each source's and store's state from
step to step, the profiles they follow, the smoothing controllers, and the
rule-based dispatch.

Each step, before its load flow:
  - DC loads follow their library profiles (AC loads already do); PV arrays
    their irradiance and temperature profiles;
  - each SOFC moves toward its target - its set power, or under the dispatch
    the slow part of the demand - no faster than its ramp rate, between its
    minimum load and its rating;
  - each smoothing converter sets its store's power from its output bus's
    loads, P_store = P_rack - LPF_tau(P_rack) + k (SoC - SoC_ref) P_rated,
    within the store's and converter's limits (shared between the smoothing
    converters on one bus by their ratings);
  - each battery (and flywheel) dispatched or set is held within its window
    and its C-rate.
After it - under the dispatch - the batteries take what the grid would
supply, until the grid's exchange is zero or they reach their limits;
islanded, when the grid-forming PCS's batteries cannot supply or absorb what
the island asks, load is shed, or PV curtailed and then the SOFCs turned down
toward their minimum load (their inverters' answer to the frequency rising as
the stores fill). With secondary control, the SOFCs also bring the grid-forming
stations' batteries back toward a set-point. Then each store's state is
advanced by what it delivered over the step: a battery's charge, a
supercapacitor's and a flywheel's energy, an SOFC's fuel.

Signs: a source's or store's power is positive delivering.
"""
import math

import numpy as np
import pandas as pd

import der_electrisim
import load_profiles_electrisim as lp

DISPATCH_ITERATIONS = 20
SOFC_DISPATCH_TAU_S = 900.0     # the SOFC follows the demand averaged over this, under the dispatch
LONG_STEP_TAUS = 5.0            # a smoothing filter over a step this many time constants long holds its store


def _f(value, default=0.0):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _real_rows(df):
    """A load table's rows that are the diagram's own: no converter-stage role, no stand-in."""
    keep = np.ones(len(df), dtype=bool)
    if 'electrisim_dcdc_role' in df.columns:
        keep &= df['electrisim_dcdc_role'].isna().values
    if 'electrisim_aux' in df.columns:
        keep &= (df['electrisim_aux'] != True).values
    return df.index[keep]


# --- Each store's state ---------------------------------------------------------------------

def soc_percent(obj):
    """A store's state of charge (%): a battery's own; a supercapacitor's or flywheel's usable energy left."""
    if obj.kind == 'Battery':
        return 100.0 * obj.soc0
    if obj.kind == 'Supercapacitor':
        span = obj.v_rated ** 2 - obj.v_min ** 2
        return 100.0 * (obj.v0 ** 2 - obj.v_min ** 2) / span if span > 0 else 0.0
    if obj.kind == 'Flywheel':
        span = 1.0 - obj.s_min ** 2
        return 100.0 * (obj.s0 ** 2 - obj.s_min ** 2) / span if span > 0 else 0.0
    return None


def usable_energy_j(obj):
    """A store's usable energy over its whole window (J)."""
    if obj.kind == 'Battery':
        return battery_energy_j(obj, obj.soc_max) - battery_energy_j(obj, obj.soc_min)
    if obj.kind == 'Supercapacitor':
        return 0.5 * obj.c * (obj.v_rated ** 2 - obj.v_min ** 2)
    if obj.kind == 'Flywheel':
        return obj.e_max * (1.0 - obj.s_min ** 2)
    return 0.0


def battery_energy_j(obj, soc):
    """A battery's energy from empty to ``soc`` (J): its open-circuit voltage integrated over its charge."""
    xs, ys = obj.ocv_soc, obj.ocv_pu
    pts = [0.0] + [x for x in xs if 0.0 < x < soc] + [soc]
    vals = [float(np.interp(x, xs, ys)) for x in pts]
    area = sum(0.5 * (vals[k] + vals[k + 1]) * (pts[k + 1] - pts[k]) for k in range(len(pts) - 1))
    return area * obj.vn * obj.ah * 3600.0


def energy_at_soc_j(obj, soc_pct):
    """What a store holds at a state of charge (%), as soc_percent counts it."""
    x = min(max(soc_pct / 100.0, 0.0), 1.0)
    if obj.kind == 'Battery':
        return battery_energy_j(obj, x)
    if obj.kind == 'Supercapacitor':
        return 0.5 * obj.c * (obj.v_min ** 2 + x * (obj.v_rated ** 2 - obj.v_min ** 2))
    if obj.kind == 'Flywheel':
        return obj.e_max * (obj.s_min ** 2 + x * (1.0 - obj.s_min ** 2))
    return 0.0


def stored_energy_j(obj):
    """What a store holds (J): a battery's energy over its OCV curve; a capacitor's or rotor's energy."""
    if obj.kind == 'Battery':
        return battery_energy_j(obj, obj.soc0)
    if obj.kind == 'Supercapacitor':
        return 0.5 * obj.c * obj.v0 ** 2
    if obj.kind == 'Flywheel':
        return obj.e_max * obj.s0 ** 2
    return 0.0


def available_w(obj, p, dt=None):
    """
    The power a store can deliver (p > 0) or take (p < 0) at its present state:
    ``p`` held to its limits and, over a step of ``dt`` (s), to what is left in
    its window - so a step ends at its window's edge, not past it.
    """
    if obj.kind == 'Battery':
        v = obj.ocv()
        if p > 0:
            lim = obj.c_rate_dis * obj.ah * v
            charge = (obj.soc0 - obj.soc_min) * obj.ah * 3600.0           # coulombs left to its window's edge
        else:
            lim = obj.c_rate_ch * obj.ah * v
            charge = (obj.soc_max - obj.soc0) * obj.ah * 3600.0 / obj.eta_charge
        left = charge * v
        if dt:
            # Its charge moves at p / v_terminal: the window's edge at its terminal voltage there.
            for _ in range(3):
                i = math.copysign(min(abs(p), lim, max(left, 0.0) / dt), p) / max(v, 1e-9)
                v = max(obj.v_terminal(i), 1e-9)
                left = charge * v
            lim = min(lim, max(left, 0.0) / dt)
        elif left <= 0:
            lim = 0.0
        return math.copysign(min(abs(p), lim), p)
    if obj.kind in ('Supercapacitor', 'Flywheel'):
        dis, ch = obj.p_limits()
        if dt:
            if obj.kind == 'Supercapacitor':
                stored, low, high = 0.5 * obj.c * obj.v0 ** 2, 0.5 * obj.c * obj.v_min ** 2, 0.5 * obj.c * obj.v_rated ** 2
            else:
                stored, low, high = obj.e_max * obj.s0 ** 2, obj.e_max * obj.s_min ** 2, obj.e_max
            dis = min(dis, max(stored - low, 0.0) / dt)
            ch = min(ch, max(high - stored, 0.0) / dt)
        return min(p, dis) if p > 0 else max(p, -ch)
    return p


def advance(obj, p_w, v, dt):
    """
    A store's or source's state after delivering ``p_w`` (W) at its terminal
    voltage ``v`` (V) for ``dt`` (s); returns the energy it drew from its
    store (J) - its terminal energy plus its own losses - for the bookkeeping.
    """
    i = p_w / max(v, 1e-9)
    if obj.kind == 'Battery':
        charge = i * dt if i >= 0 else i * obj.eta_charge * dt          # coulombs out of its cells
        before = battery_energy_j(obj, obj.soc0)
        obj.soc0 = min(max(obj.soc0 - charge / (obj.ah * 3600.0), 0.0), 1.0)
        return before - battery_energy_j(obj, obj.soc0)
    if obj.kind == 'Supercapacitor':
        e = 0.5 * obj.c * obj.v0 ** 2
        drawn = (p_w + obj.esr * i * i + obj.v0 ** 2 / obj.r_leak) * dt
        e = max(e - drawn, 0.0)
        obj.v0 = math.sqrt(2.0 * e / obj.c)
        return drawn
    if obj.kind == 'Flywheel':
        e = obj.e_max * obj.s0 ** 2
        mech = p_w / obj.eta if p_w >= 0 else p_w * obj.eta
        drawn = (mech + obj.standby * obj.e_max / 3600.0) * dt
        e = min(max(e - drawn, 0.0), obj.e_max)
        obj.s0 = math.sqrt(e / obj.e_max)
        return drawn
    if obj.kind == 'SOFC':
        st = obj.state(i, v)
        return (st.get('fuel_power_kw') or 0.0) * 1e3 * dt
    return p_w * dt


# --- The run --------------------------------------------------------------------------------

class MicrogridTs:
    """Created when a network has sources, stores, PCS or DC loads that follow profiles; None otherwise."""

    @classmethod
    def create(cls, net, params, step_s, time_steps):
        ders = getattr(net, 'electrisim_ders', None) or []
        pcs = getattr(net, 'electrisim_pcs', None) or []
        dc_profiles = params.get('dc_load_profile_assignments') or {}
        if not ders and not pcs and not dc_profiles:
            return None
        return cls(net, params, step_s, time_steps)

    def __init__(self, net, params, step_s, time_steps):
        import pandapower_electrisim as pe
        self.pe, self.net, self.dt, self.n = pe, net, float(step_s), int(time_steps)
        self.dispatch = params.get('microgrid_dispatch') in (True, 'true', 'True', 1, '1')
        self.sofc_tau = max(_f(params.get('sofc_tau_s'), SOFC_DISPATCH_TAU_S), 1e-6)
        # Secondary control (C003's R-9): under the dispatch the SOFCs also make up what the grid-forming
        # stations' batteries hold short of a set-point, over a restore time. Blank: off, the batteries drift.
        sp = params.get('secondary_soc_percent')
        self.secondary_soc = min(max(_f(sp, None), 0.0), 100.0) if sp not in (None, '') and _f(sp, None) is not None else None
        self.secondary_restore_s = max(_f(params.get('secondary_restore_h'), 1.0), 0.0) * 3600.0
        self.secondary_mw = []
        self.notes = []
        self.library, problems = lp.library_from_params(params)
        self.notes += problems
        self.repeat = params.get('profile_repeat', True) not in (False, 'false', 'False', 0, '0')
        self.ders = list(getattr(net, 'electrisim_ders', None) or [])
        self.pcs = list(getattr(net, 'electrisim_pcs', None) or [])
        self.convs = list(getattr(net, 'electrisim_dc_dc_converters', None) or [])
        # Every element's record, with its object: DC-coupled ones, and those behind a PCS.
        self.items = [{'rec': r, 'obj': r['obj'], 'via': 'dc'} for r in self.ders]
        # (A PCS on a DC network has no source of its own: its bus's stores are among the DC-coupled ones.)
        self.items += [{'rec': r, 'obj': r['source']['obj'], 'via': 'pcs'} for r in self.pcs
                       if r['source']['obj'] is not None]
        for it in self.items:
            it['e0'] = stored_energy_j(it['obj'])
            it['drawn_j'] = 0.0
            it['delivered_j'] = 0.0
            it['soc'] = []
        # DC loads following a library profile, and the loads' own powers.
        ld = net.load_dc
        real = ld.index if 'electrisim_dcdc_role' not in ld.columns else ld.index[ld['electrisim_dcdc_role'].isna()]
        self.dc_loads = {int(i): float(ld.at[i, 'p_dc_mw']) for i in real}
        # The diagram's own AC loads: not a converter stage's input (an SST's MV draw) or a stand-in.
        self.real_ac = [int(i) for i in _real_rows(net.load)]
        self.ac_loads = {i: (float(net.load.at[i, 'p_mw']), float(net.load.at[i, 'q_mvar'])) for i in self.real_ac}
        self.dc_profiles = {}
        for name, a in (params.get('dc_load_profile_assignments') or {}).items():
            idx = [i for i in self.dc_loads if str(ld.at[i, 'name']) == str(name)]
            values = self._profile_values(a['profile_id'], a['display_name'])
            if idx and values is not None:
                self.dc_profiles[idx[0]] = values
        # PV arrays' irradiance and temperature.
        for it in self.items:
            obj = it['obj']
            if obj.kind != 'PV Array':
                continue
            it['g'] = self._profile_values(obj.fields.get('irradiance_profile_id'), f'{obj.label} irradiance')
            it['t_amb'] = self._profile_values(obj.fields.get('temperature_profile_id'), f'{obj.label} temperature')
        # SOFC: its starting operating point is its target's.
        for it in self.items:
            if it['obj'].kind == 'SOFC':
                it['target_w'] = it['obj'].p_set
                it['obj'].p_set = it['obj'].p_operating()
        self.obj_notes = set()
        # Smoothing converters, by the bus they smooth.
        self.smoothing = []
        for c in self.convs:
            if c.get('control') != 'smoothing' or not c['in_service'] or c['output_load'] is None:
                continue
            store = next((it for it in self.items if it['via'] == 'dc' and it['rec']['bus'] == c['bus_in']), None)
            if store is None or store['obj'].kind not in ('Battery', 'Supercapacitor', 'Flywheel'):
                self.notes.append(f"DC/DC Converter '{c['label']}': smoothing needs a battery, supercapacitor or "
                                  "flywheel on its input; it delivers nothing.")
                continue
            sm = c['smoothing']
            self.smoothing.append({'conv': c, 'store': store, 'tau': max(sm['tau_s'], 1e-6),
                                   'soc_ref': sm['soc_ref_percent'], 'k': sm['soc_gain'], 'y': None,
                                   'rows': [], 'limited': 0})
        on_bus = {}
        for s in self.smoothing:
            on_bus.setdefault(s['conv']['bus_out'], []).append(s)
        for group in on_bus.values():
            total = sum(max(s['conv']['rated_mw'], 1e-9) for s in group)
            for s in group:
                s['share'] = max(s['conv']['rated_mw'], 1e-9) / total
        # The dispatch: batteries behind dispatch converters or grid-following PCS; SOFCs; the grid.
        self.batteries = []
        for it in self.items:
            if it['obj'].kind not in ('Battery', 'Flywheel'):
                continue
            rec = it['rec']
            if it['via'] == 'pcs' and rec['table'] == 'sgen':
                self.batteries.append({'item': it, 'kind': 'pcs', 'rated': rec['s_rated']})
            elif it['via'] == 'dc':
                conv = next((c for c in rec.get('converters') or [] if c['bus_in'] == rec['bus']
                             and c.get('control') in ('dispatch', 'power') and c['output_load'] is not None), None)
                if conv is not None:
                    self.batteries.append({'item': it, 'kind': 'conv', 'conv': conv,
                                           'rated': conv['rated_mw'] if conv['rated_mw'] > 0 else 1.0})
        for b in self.batteries:
            b['set_mw'] = b['conv']['p_set_mw'] if b['kind'] == 'conv' else b['item']['rec']['p_set_ac']
        # The grid-forming stations' batteries: what secondary control holds at its set-point.
        self.gfm_stores = [it for it in self.items if it['via'] == 'pcs' and it['rec']['table'] == 'gen'
                           and it['obj'].kind == 'Battery']
        # The hand-over: each store behind a converter in droop on an 800 V bus, and what feeds that
        # bus from the AC network - its rectifiers, its SSTs. In an island short of power the stores
        # take their buses' load from them before any is shed; held at their 800 V by the rectifiers
        # their droop gave nothing, and two-thirds of the back-up case's load was shed.
        self.handover = []
        for c in self.convs:
            if c.get('control') != 'droop' or not c['in_service'] or c.get('droop_line') is None:
                continue
            store = next((it for it in self.items if it['via'] == 'dc' and it['rec']['bus'] == c['bus_in']
                          and it['obj'].kind in ('Battery', 'Supercapacitor', 'Flywheel')), None)
            if store is not None:
                self.handover.append({'conv': c, 'store': store})
        self.feeders = {}
        vsc = net.vsc if 'vsc' in net and len(net.vsc) else None
        for h in self.handover:
            bus = h['conv']['bus_out']
            if bus in self.feeders:
                continue
            rect = [int(i) for i in vsc.index if int(vsc.at[i, 'bus_dc']) == bus
                    and not ('electrisim_aux' in vsc.columns and vsc.at[i, 'electrisim_aux'] == True)] if vsc is not None else []
            ssts = [rec['stages'][0]['input'][1] for rec in getattr(net, 'electrisim_ssts', None) or []
                    if rec.get('bus_lvdc') == bus and rec['in_service']]
            self.feeders[bus] = {'vsc': rect, 'sst_loads': ssts}
        self.handover_steps = {}
        # Rectifiers following their DC bus's load through a low-pass (a UPS's, ramp-limited to the
        # load's average): each step they deliver the filter's value, their bus's batteries the swing.
        self.rectifiers = []
        if vsc is not None and 'electrisim_follow_tau_s' in vsc.columns:
            for i in vsc.index:
                tau = vsc.at[i, 'electrisim_follow_tau_s']
                if bool(vsc.at[i, 'in_service']) and pd.notna(tau) and float(tau) > 0:
                    gain = vsc.at[i, 'electrisim_soc_balance_gain'] if 'electrisim_soc_balance_gain' in vsc.columns else 0.0
                    self.rectifiers.append({'vi': int(i), 'tau': float(tau), 'bus': int(vsc.at[i, 'bus_dc']),
                                            'charge': float(vsc.at[i, 'electrisim_follow_charge_mw']), 'y': None,
                                            'rows': [], 'gain': float(gain) if pd.notna(gain) else 0.0,
                                            'rated': float(vsc.at[i, 'rated_mva']) if 'rated_mva' in vsc.columns
                                            and pd.notna(vsc.at[i, 'rated_mva']) else 0.0, 'balance': 0.0})
        self.demand_lpf = None
        self.rows, self.pcs_rows, self.balance = [], [], []
        self.unserved_j = self.curtailed_j = 0.0
        self.unserved_steps = []
        self.failed_steps = []       # steps whose load flow did not converge: no result
        self.shed = 1.0
        self.curtail = 1.0
        # SOFCs turned down by a surplus the stores could not take: the share of their output above their
        # minimum load they keep this step, and what it came to over the run
        self.sofc_cut = 1.0
        self.turned_down_j = 0.0
        self.turned_down_steps = []
        self.surplus_steps = {}
        self.offline_steps = []
        self.offline_mw = 0.0
        self.no_standby = False
        self._t = 0

    def _profile_values(self, pid, what):
        """A library profile's value at each step (its mean over a step longer than its samples), or None."""
        if not pid:
            return None
        prof = self.library.get(str(pid))
        if prof is None:
            self.notes.append(f'{what}: its profile is not in the library, so it does not follow one.')
            return None
        t = prof['t'] - prof['t'][0]
        dt_prof = float(np.median(np.diff(t)))
        if self.dt > 2 * dt_prof:
            return [lp.average_profile(t, prof['p'], k * self.dt, (k + 1) * self.dt, self.repeat) for k in range(self.n)]
        return [float(v) for v in lp.sample_profile(t, prof['p'], np.arange(self.n) * self.dt, self.repeat)]

    # --- Before the load flow --------------------------------------------------------------

    def before_step(self, t):
        net, pe = self.net, self.pe
        for i, p in self.dc_loads.items():
            scale = self.dc_profiles[i][t] if i in self.dc_profiles else 1.0
            self._set_dc_load(i, p * scale)
        self.base_ac = {i: (float(net.load.at[i, 'p_mw']), float(net.load.at[i, 'q_mvar'])) for i in self.real_ac}
        self.base_dc = {i: float(net.load_dc.at[i, 'p_dc_mw']) for i in self.dc_loads}
        self.shed, self.curtail, self.sofc_cut = 1.0, 1.0, 1.0
        for h in self.handover:              # each step from its droop: handed over again if short
            self._release(h['conv'])
        for it in self.items:
            obj = it['obj']
            if obj.kind == 'PV Array' and (it.get('g') or it.get('t_amb')):
                g = it['g'][t] if it.get('g') else obj.g
                ta = it['t_amb'][t] if it.get('t_amb') else obj.t_amb
                obj.g, obj.t_amb = max(g, 0.0), ta
                obj._conditions(obj.g, obj.t_amb)
                it['rec'].pop('mpp', None)
            if obj.kind == 'SOFC':
                target = it['target_w']
                if self.dispatch and self.demand_lpf is not None:
                    target = self.demand_lpf.get(id(it), target)
                step = obj.ramp * obj.p_rated * self.dt
                p = obj.p_set + max(min(target - obj.p_set, step), -step)
                obj.p_set = p
                obj.p_set = obj.p_operating()          # its minimum load and rating
                it['target_now_w'] = target
        self._apply_sources()
        self._battery_ocvs()
        self._apply_smoothing(t)
        self._apply_rectifier_filters()
        self._hold_pcs_supercapacitors()
        self._pcs_soc_share()
        self._pcs_step_windows()
        for b in self.batteries:
            self._set_battery(b, b['set_mw'])

    def _pcs_soc_share(self):
        """
        Grid-forming PCS on DC networks sharing by charge: each one's droop set
        point its own plus gain x its rating per unit of its bus's batteries'
        charge above the sharing PCS's buses' average (below: less) - the
        offsets cancel, so the island's load only moves between them. A
        quadrant that lost its rectifier hands its load over as it drains,
        rather than carry its share to empty. Its output does not go below zero
        (_pcs_step_windows): its quadrant is not charged from the island
        through it.
        """
        sharing = [r for r in self.pcs if r.get('soc_share_gain', 0.0) > 0 and r.get('dc_bus') is not None
                   and r['table'] == 'gen' and r['in_service']]
        if not sharing:
            return
        socs = self._bus_soc()
        sharing = [r for r in sharing if r['dc_bus'] in socs]
        if not sharing:
            return
        mean = sum(socs[r['dc_bus']] for r in sharing) / len(sharing)
        for r in sharing:
            base = r.setdefault('p_set_base', r['p_set_ac'])
            r['soc_share_mw'] = r['soc_share_gain'] * r['s_rated'] * (socs[r['dc_bus']] - mean) / 100.0
            r['p_set_ac'] = base + r['soc_share_mw']
            r['soc_sharing'] = True

    def _pcs_step_windows(self):
        """
        Each grid-forming PCS's window for this step: what its store can give
        and take over it, within its own. An island shares its power within
        them: the eSTATCOM's 7.5 MW-s is 0.13 MW over a minute.
        """
        pe = self.pe
        for it in self.items:
            rec, obj = it['rec'], it['obj']
            if it['via'] != 'pcs' or rec['table'] != 'gen' or not rec['in_service']:
                continue
            dis, ch = obj.p_limits()
            hi = pe._electrisim_stage_output(available_w(obj, max(dis, 0.0), self.dt) / 1e6, rec['eta'], rec['p_nl_mw'])
            lo = pe._electrisim_stage_output(available_w(obj, -max(ch, 0.0), self.dt) / 1e6, rec['eta'], rec['p_nl_mw'])
            rec['p_max_step'] = min(max(hi, 0.0), rec['p_max_mw'])
            rec['p_min_step'] = max(min(lo, 0.0), rec['p_min_mw'])
        # On a DC network: what its bus's batteries can give over the step, with what its rectifiers can
        # still deliver (none without their AC supply), shared by the PCS on that bus. At its rating
        # alone, a UPS's GS1.1 pair went on supplying the island at 0 % for hours in a utility outage.
        net, vsc = self.net, self.net.vsc if 'vsc' in self.net and len(self.net.vsc) else None
        for rec in self.pcs:
            if rec.get('dc_bus') is None or rec['table'] != 'gen' or not rec['in_service']:
                continue
            bus = rec['dc_bus']
            give = take = 0.0
            for it in self.items:
                r, obj = it['rec'], it['obj']
                if it['via'] == 'dc' and r.get('coupling') == 'direct' and r['bus'] == bus and obj.kind == 'Battery':
                    dis, ch = obj.p_limits()
                    give += available_w(obj, max(dis, 0.0), self.dt) / 1e6
                    take += -available_w(obj, -max(ch, 0.0), self.dt) / 1e6
            if vsc is not None:
                for i in vsc.index:
                    if (int(vsc.at[i, 'bus_dc']) == bus and bool(vsc.at[i, 'in_service'])
                            and not pe._electrisim_is_aux(vsc, i)):
                        rated = float(vsc.at[i, 'rated_mva']) if 'rated_mva' in vsc.columns else 0.0
                        give += rated if rated > 0 else rec['s_rated']
                        take += rated if rated > 0 else rec['s_rated']
            mates = sum(1 for m in self.pcs if m.get('dc_bus') == bus and m['in_service'])
            hi = pe._electrisim_stage_output(give / max(mates, 1), rec['eta'], rec['p_nl_mw'])
            lo = pe._electrisim_stage_output(-take / max(mates, 1), rec['eta'], rec['p_nl_mw'])
            rec['p_max_step'] = min(max(hi, 0.0), rec['p_max_mw'])
            rec['p_min_step'] = max(min(lo, 0.0), rec['p_min_mw'])
            if rec.get('soc_sharing'):
                # Sharing by charge, it gives at least nothing: an empty quadrant's offset under the
                # island's droop had it charging from the others - energy shuffled at a loss.
                rec['p_min_step'] = 0.0

    def _hold_pcs_supercapacitors(self):
        """
        A grid-forming PCS on supercapacitors with no set power - an eSTATCOM -
        holds its store at its charge at the start: it draws from the network
        what its store leaks and what returns it there, as a smoothing
        converter does over a long step. At none, its supercapacitors leaked
        0.66 MJ an hour against 7.5 MJ and ended the day below their minimum.
        """
        net, pe = self.net, self.pe
        for it in self.items:
            rec, obj = it['rec'], it['obj']
            if (it['via'] != 'pcs' or rec['table'] != 'gen' or obj.kind != 'Supercapacitor' or not rec['in_service']
                    or abs(rec.get('p_set_ac') or 0.0) > 1e-12):
                continue
            e_ref = it.setdefault('e_ref_j', stored_energy_j(obj))
            p_dc = (stored_energy_j(obj) - e_ref) / self.dt / 1e6
            if getattr(obj, 'r_leak', 0) > 0:
                p_dc -= obj.v0 ** 2 / obj.r_leak / 1e6
            net.gen.at[rec['index'], 'p_mw'] = pe._electrisim_stage_output(p_dc, rec['eta'], rec['p_nl_mw'])

    def _apply_sources(self):
        """PV arrays and SOFCs at their present power: their converters' outputs, or their PCS's."""
        pe, net = self.pe, self.net
        for it in self.items:
            obj, rec = it['obj'], it['rec']
            if obj.kind not in ('PV Array', 'SOFC'):
                continue
            if it['via'] == 'dc':
                pe._electrisim_der_set_converters(net, rec)
                if obj.kind == 'PV Array' and self.curtail < 1.0:
                    for c in rec['converters']:
                        if c['bus_in'] == rec['bus'] and c['output_load'] is not None and c['control'] == 'mppt':
                            net.load_dc.at[c['output_load'], 'p_dc_mw'] *= self.curtail
            elif rec['table'] == 'sgen':
                p_dc = (obj.mpp()[2] if obj.kind == 'PV Array' else self._sofc_dc_w(obj)) / 1e6
                p_ac = min(pe._electrisim_stage_output(p_dc, rec['eta'], rec['p_nl_mw']), rec['s_rated'])
                if obj.kind == 'PV Array':
                    p_ac *= self.curtail
                net.sgen.at[rec['index'], 'p_mw'] = p_ac

    def _sofc_dc_w(self, obj):
        """
        An SOFC's output this step (W). sofc_cut from 1 to 0 turns each down from its operating point to its
        minimum load; below 0, to -1, that share of the fleet is off line (each at its minimum less the share,
        the fleet's equivalent of whole units shut down) - of the units that can go to hot standby; the others
        stay at their minimum.
        """
        p = obj.p_operating()
        p_min = min(obj.p_min_frac * obj.p_rated, p)
        if self.sofc_cut >= 0.0:
            return p_min + (p - p_min) * self.sofc_cut
        return p_min * (1.0 + self.sofc_cut) if obj.hot_standby else p_min

    def _sofc_spans_mw(self):
        """
        What the SOFCs behind PCS give above their minimum load, and at it (AC MW, at no cut) - at it, only those
        that can go to hot standby: the share of the fleet that can be taken off line.
        """
        pe, above, floor = self.pe, 0.0, 0.0
        for it in self.items:
            obj, rec = it['obj'], it['rec']
            if obj.kind != 'SOFC' or it['via'] != 'pcs' or rec['table'] != 'sgen' or not obj.in_service:
                continue
            hi = min(pe._electrisim_stage_output(obj.p_operating() / 1e6, rec['eta'], rec['p_nl_mw']), rec['s_rated'])
            lo = min(pe._electrisim_stage_output(min(obj.p_min_frac * obj.p_rated, obj.p_operating()) / 1e6,
                                                 rec['eta'], rec['p_nl_mw']), rec['s_rated'])
            above += max(0.0, hi - lo)
            if obj.hot_standby:
                floor += max(0.0, lo)
            else:
                self.no_standby = True
        return above, floor

    def _set_battery(self, b, p_mw):
        """A dispatched battery's output (AC side behind a PCS, its converter's output) held to what it can give."""
        pe, net = self.pe, self.net
        it = b['item']
        obj, rec = it['obj'], it['rec']
        p_mw = max(min(p_mw, b['rated']), -b['rated'])
        if b['kind'] == 'pcs':
            p_dc = pe._electrisim_dc_dc_input_power(p_mw, rec['eta'], rec['p_nl_mw'])
            avail = available_w(obj, p_dc * 1e6, self.dt) / 1e6
            if abs(avail - p_dc) > 1e-12:
                p_mw = pe._electrisim_stage_output(avail, rec['eta'], rec['p_nl_mw'])
                self._limited(it, 'at its window or C-rate, its PCS delivers less than asked')
            net.sgen.at[rec['index'], 'p_mw'] = p_mw
        else:
            c = b['conv']
            p_dc = pe._electrisim_dc_dc_input_power(p_mw, c['eta'], c['p_nl_mw'])
            avail = available_w(obj, p_dc * 1e6, self.dt) / 1e6
            if abs(avail - p_dc) > 1e-12:
                p_mw = pe._electrisim_stage_output(avail, c['eta'], c['p_nl_mw'])
                self._limited(it, 'at its window or C-rate, its converter delivers less than asked')
            c['p_set_mw'] = p_mw
            net.load_dc.at[c['output_load'], 'p_dc_mw'] = -p_mw
        b['applied_mw'] = p_mw
        return p_mw

    def _limited(self, it, why):
        key = (id(it), why)
        if key not in self.obj_notes:
            self.obj_notes.add(key)
            self.notes.append(f"{it['obj'].kind} '{it['obj'].label}': {why}.")

    def _battery_ocvs(self):
        """
        Each battery directly on a DC bus at its open-circuit voltage now, its
        state of charge's: built at its first, it held it through a run - a
        UPS's GS1.1 pair at 1,267 V from 75 % to empty, its energy counted at
        that voltage and its DC link never sagging towards the 815 V floor.
        """
        net = self.net
        for it in self.items:
            rec, obj = it['rec'], it['obj']
            if it['via'] == 'dc' and obj.kind == 'Battery' and rec.get('coupling') == 'direct':
                cells = rec['parts'].get('cells')
                if cells is not None and cells in net.vsc.index:
                    net.vsc.at[cells, 'control_value_dc'] = obj.ocv() / rec['vn']

    def _bus_soc(self):
        """Each DC bus's directly connected batteries' state of charge (%), by their energy."""
        e, cap = {}, {}
        for it in self.items:
            rec, obj = it['rec'], it['obj']
            if it['via'] == 'dc' and obj.kind == 'Battery' and rec.get('coupling') == 'direct' and obj.in_service:
                w = max(float(getattr(obj, 'ah', 0.0) or 0.0) * float(getattr(obj, 'vn', 0.0) or 0.0), 1.0)
                e[rec['bus']] = e.get(rec['bus'], 0.0) + w * soc_percent(obj)
                cap[rec['bus']] = cap.get(rec['bus'], 0.0) + w
        return {b: e[b] / cap[b] for b in e}

    def _apply_rectifier_filters(self):
        """
        Each filtered rectifier at its filter's value (plus its charge), its
        batteries taking the rest. Balancing: plus gain x its rating per unit
        of its bus's batteries' charge below the balancing rectifiers' buses'
        average - a quadrant behind on charge is fed more, one ahead less, the
        grid's draw unchanged - within its rating.
        """
        vsc = self.net.vsc
        socs = self._bus_soc()
        balancing = [r for r in self.rectifiers if r['gain'] > 0 and r['bus'] in socs]
        mean = sum(socs[r['bus']] for r in balancing) / len(balancing) if balancing else None
        for r in self.rectifiers:
            if r['y'] is None:
                continue                      # the first step: it follows at once, as in the load flow
            r['balance'] = 0.0
            if mean is not None and r in balancing:
                r['balance'] = r['gain'] * r['rated'] * (mean - socs[r['bus']]) / 100.0
            p = r['y'] + r['charge'] + r['balance']
            if r['rated'] > 0:
                p = min(max(p, -r['rated']), r['rated'])
            vsc.at[r['vi'], 'electrisim_follow_charge_mw'] = np.nan
            vsc.at[r['vi'], 'control_mode_dc'] = 'p_mw'
            vsc.at[r['vi'], 'control_value_dc'] = -p

    def _filter_rectifiers(self, t):
        """After a step: each filtered rectifier's bus's demand - what it and the bus's batteries delivered - into its filter."""
        net = self.net
        if not self.rectifiers or 'res_vsc' not in net:
            return
        bat = {}
        for it in self.items:
            rec = it['rec']
            if it['via'] == 'dc' and it['obj'].kind == 'Battery' and rec.get('coupling') == 'direct':
                li = rec['parts'].get('line')
                if li in net.res_line_dc.index and np.isfinite(net.res_line_dc.at[li, 'p_to_mw']):
                    bat[rec['bus']] = bat.get(rec['bus'], 0.0) - float(net.res_line_dc.at[li, 'p_to_mw'])
        for r in self.rectifiers:
            vi = r['vi']
            if vi not in net.res_vsc.index or not np.isfinite(net.res_vsc.at[vi, 'p_dc_mw']):
                continue
            fed = -float(net.res_vsc.at[vi, 'p_dc_mw'])
            demand = fed + bat.get(r['bus'], 0.0) - r['charge']
            a = 1.0 - math.exp(-self.dt / r['tau'])
            r['y'] = demand if r['y'] is None else r['y'] + (demand - r['y']) * a
            r['rows'].append({'time_step': t, 'demand_mw': demand, 'rectifier_mw': fed,
                              'batteries_mw': bat.get(r['bus'], 0.0), 'balance_mw': r.get('balance', 0.0),
                              'soc_percent': self._bus_soc().get(r['bus'])})

    def _apply_smoothing(self, t):
        net, pe = self.net, self.pe
        for s in self.smoothing:
            c = s['conv']
            p_rack = sum(float(net.load_dc.at[i, 'p_dc_mw']) for i in self.dc_loads
                         if int(net.load_dc.at[i, 'bus_dc']) == c['bus_out'])
            alpha = 1.0 - math.exp(-self.dt / s['tau'])
            s['y'] = p_rack if s['y'] is None else s['y'] + (p_rack - s['y']) * alpha
            obj = s['store']['obj']
            soc = soc_percent(obj)
            if self.dt > LONG_STEP_TAUS * s['tau']:
                # A step far longer than its filter: the swings it smooths are gone in the step's mean,
                # and its state-of-charge loop holds its store at its set point - its converter's
                # no-load loss taken from the bus. Its proportional term over a whole step would
                # empty the store: 0.04 MW for an hour is 130 MJ, against a supercapacitor's 2.
                p_dc = (stored_energy_j(obj) - energy_at_soc_j(obj, s['soc_ref'])) / self.dt / 1e6
                if obj.kind == 'Supercapacitor' and getattr(obj, 'r_leak', 0) > 0:
                    p_dc -= obj.v0 ** 2 / obj.r_leak / 1e6        # its own leakage, made up over the step
                want = pe._electrisim_stage_output(p_dc, c['eta'], c['p_nl_mw'])
            else:
                # Above its set point it discharges a little more, below it a little less.
                want = s['share'] * (p_rack - s['y']) + s['k'] * (soc - s['soc_ref']) / 100.0 * c['rated_mw']
            want = max(min(want, c['rated_mw']), -c['rated_mw']) if c['rated_mw'] > 0 else want
            p_dc = pe._electrisim_dc_dc_input_power(want, c['eta'], c['p_nl_mw'])
            avail = available_w(obj, p_dc * 1e6, self.dt) / 1e6
            p_out = want
            if abs(avail - p_dc) > 1e-12:
                p_out = pe._electrisim_stage_output(avail, c['eta'], c['p_nl_mw'])
                s['limited'] += 1
            c['p_set_mw'] = p_out
            net.load_dc.at[c['output_load'], 'p_dc_mw'] = -p_out
            s['rows'].append({'time_step': t, 'p_rack_mw': p_rack, 'p_store_mw': p_out, 'p_lpf_mw': s['y'],
                              'soc_percent': soc})

    # --- The load flow and the dispatch ------------------------------------------------------

    def solve(self, t, run_pf):
        """The step's load flow; under the dispatch, the batteries' powers and any shedding or curtailment settled."""
        self._t = t
        converged = run_pf()
        if not self.dispatch or not converged:
            return converged
        net = self.net
        grid = net.ext_grid.index[net.ext_grid['in_service'] == True] if len(net.ext_grid) else []
        grid = [g for g in grid if not ('electrisim_aux' in net.ext_grid.columns and net.ext_grid.at[g, 'electrisim_aux'] == True)]
        for _ in range(DISPATCH_ITERATIONS):
            if grid:
                # The batteries take what the grid supplies (or absorbs), shared by their ratings.
                exchange = sum(float(net.res_ext_grid.at[g, 'p_mw']) for g in grid)
                if abs(exchange) < 1e-7 or not self.batteries:
                    break
                total = sum(b['rated'] for b in self.batteries)
                moved = False
                for b in self.batteries:
                    before = b['applied_mw']
                    got = self._set_battery(b, before + exchange * b['rated'] / total)
                    b['set_mw'] = got
                    moved |= abs(got - before) > 1e-10
                if not moved:
                    break
            else:
                if not self._island_limits():
                    break
            converged = run_pf()
            if not converged:
                break
        return converged

    def _island_limits(self):
        """
        Islanded: the grid-forming PCS's batteries can give (or take) only so
        much this step. Over that, load is shed - the island's loads scaled
        together by what the PCS can deliver over what they deliver, which
        converges as the losses fall with the load; under it, shed load comes
        back first, then PV is curtailed. True when something changed.
        """
        net, pe = self.net, self.pe
        actual = target = room = give = 0.0
        for rec in self.pcs:
            if rec['table'] != 'gen' or not rec['in_service'] or rec['index'] not in net.res_gen.index:
                continue
            obj = rec['source']['obj']
            p_ac = float(net.res_gen.at[rec['index'], 'p_mw'])
            actual += p_ac
            if obj is None:
                # On a DC network: its window this step, its bus's batteries' and rectifiers' (_pcs_step_windows).
                target += rec.get('p_max_step', rec['p_max_mw']) if p_ac >= 0 else rec['p_max_mw']
                give += rec.get('p_max_step', rec['p_max_mw'])
                continue
            p_dc = pe._electrisim_dc_dc_input_power(p_ac, rec['eta'], rec['p_nl_mw'])
            avail = available_w(obj, p_dc * 1e6, self.dt) / 1e6
            # Discharging, what it can give this step is its window: what its store gives at its present
            # output was never more than that output, so no surplus showed and load once over-shed
            # stayed shed. Charging, what its store can take at its present output, as before.
            can = pe._electrisim_stage_output(avail, rec['eta'], rec['p_nl_mw'])
            target += rec['p_max_step'] if rec.get('p_max_step') is not None and p_ac >= 0 else can
            give += rec['p_max_step'] if rec.get('p_max_step') is not None else max(can, 0.0)
            # What its store could take this step at its rating: in a surplus, the island's limit. An idle
            # PCS (0 MW) counted its discharge window, so a full set of stations read as room to spare and
            # the slack PCS's battery took the surplus past its window.
            probe = pe._electrisim_dc_dc_input_power(-rec['p_max_mw'], rec['eta'], rec['p_nl_mw'])
            room += min(0.0, pe._electrisim_stage_output(available_w(obj, probe * 1e6, self.dt) / 1e6,
                                                         rec['eta'], rec['p_nl_mw']))
        if actual < 0 and all(r['source']['obj'] is not None for r in self.pcs
                              if r['table'] == 'gen' and r['in_service'] and r['index'] in net.res_gen.index):
            target = room
        # Settled just inside the window, between 3 and 1 tolerances under it: settled on it, within
        # a tolerance either side, a battery left at its floor ran some joules past it over a minute.
        tol = 1e-7
        # What the island can still give: its PCS's, and its generators' up to their limits. Without
        # the generators', load over-shed once the batteries were empty stayed shed beside turbines
        # with room to spare. Whatever the PCS's sign now: over-shed, one a hair into charging was
        # judged by what it could take, and the load stayed shed.
        margin = give - actual + self._machine_room_mw()
        if margin < tol and actual > 0:
            # Short: the 800 V stores take their buses' load from the rectifiers first; then shed load.
            if self.shed >= 1.0 and self._hand_over(2 * tol - margin):
                return True
            self.shed = max(self.shed - (2 * tol - margin) / self._sheddable_mw(), 0.0)
        elif margin > 3 * tol and self.shed < 1.0:
            self.shed = min(self.shed + (margin - 2 * tol) / self._sheddable_mw(), 1.0)
        elif margin > 3 * tol and self._hand_back(margin - 2 * tol):
            # Room again: the stores give back what the PCS can carry.
            return True
        elif actual < target - tol and target <= 0:
            # Surplus they cannot take: curtail PV, then turn the SOFCs down toward their minimum load. With
            # PV alone, an island of fuel cells whose stores were full had nothing to give, and the slack
            # PCS's battery took the surplus past its window.
            excess = target - actual
            pv = sum(self._pv_output_mw())
            if pv > 1e-12:
                self.curtail = max(min(self.curtail * (pv - excess) / pv, 1.0), 0.0)
                self._apply_sources()
                return True
            above, floor = self._sofc_spans_mw()
            cut = self.sofc_cut
            if cut > 0.0 and above > 1e-12:
                cut -= excess / above
                if cut < 0.0:           # past their minimum load: the rest from units off line
                    cut = -min(-cut * above / floor, 1.0) if floor > 1e-12 else 0.0
            elif cut > -1.0 and floor > 1e-12:
                # nothing above their minimum load: straight to units off line (a cut above 0 does nothing there)
                cut = max(min(cut, 0.0) - excess / floor, -1.0)
            else:
                self.surplus_steps[self._t] = excess
                return False
            self.sofc_cut = cut
            self.offline_mw = max(self.offline_mw, -cut * floor if cut < 0 else 0.0)
            self._apply_sources()
            return True
        else:
            return False
        for i, (p, q) in self.base_ac.items():
            net.load.at[i, 'p_mw'], net.load.at[i, 'q_mvar'] = p * self.shed, q * self.shed
        for i, p in self.base_dc.items():
            self._set_dc_load(i, p * self.shed)
        return True

    def _machine_room_mw(self):
        """
        What the island's generators can give above their present output: they share its power with the
        PCS by droop. None counted with several islands - the PCS's limits are summed over them, and one
        island's generator is no help to another.
        """
        islands = getattr(self.net, 'electrisim_island_gens', None) or {}
        if len(islands) != 1:
            return 0.0
        gen = self.net.res_gen
        return sum(max(g['p_max'] - float(gen.at[g['index'], 'p_mw']), 0.0)
                   for g in next(iter(islands.values())) if g['index'] in gen.index)

    def _sheddable_mw(self):
        """
        The loads shedding scales, at their full power: the shed factor moves by the shortfall over
        them. Scaled by the PCS's output over their limit instead, the load that is not shed - the
        chillers - made each step over-shed and the restoring creep back, unsettled after 20 load flows.
        """
        total = sum(p for p, _ in self.base_ac.values()) + sum(self.base_dc.values())
        return max(total, 1e-6)

    def _bus_feed_mw(self, bus):
        """What the AC network feeds an 800 V bus now: its rectifiers' AC draw and its SSTs' MV draw."""
        net = self.net
        f = self.feeders.get(bus) or {}
        feed = sum(float(net.res_vsc.at[i, 'p_mw']) for i in f.get('vsc', [])
                   if i in net.res_vsc.index and bool(net.vsc.at[i, 'in_service']) and np.isfinite(net.res_vsc.at[i, 'p_mw']))
        feed += sum(float(net.load.at[i, 'p_mw']) for i in f.get('sst_loads', [])
                    if i in net.load.index and bool(net.load.at[i, 'in_service']))
        return feed

    def _hand_over(self, short_mw):
        """
        The island short by ``short_mw``: each 800 V store takes more of its bus's load, by its
        spare - its converter's rating, what its store can give over the step - and no more than
        its bus's rectifiers and SSTs still carry (a store does not feed the island back through
        them). True when something was handed over.
        """
        pe = self.pe
        spare = []
        for h in self.handover:
            c, obj = h['conv'], h['store']['obj']
            if not obj.in_service:
                continue
            now = pe._electrisim_dc_dc_delivered_mw(self.net, c)
            now = now if math.isfinite(now) else 0.0
            rated = c['rated_mw'] if c['rated_mw'] > 0 else 0.0
            # What its store can give over the step at its converter's rating.
            p_dc = pe._electrisim_dc_dc_input_power(rated, c['eta'], c['p_nl_mw'])
            can = pe._electrisim_stage_output(available_w(obj, p_dc * 1e6, self.dt) / 1e6, c['eta'], c['p_nl_mw'])
            spare.append((h, now, max(min(rated, can) - now, 0.0)))
        # No more than its bus is fed from the AC side, shared among the bus's stores by their spare.
        by_bus = {}
        for h, now, s in spare:
            by_bus.setdefault(h['conv']['bus_out'], []).append([h, now, s])
        total = 0.0
        for bus, rows in by_bus.items():
            room = max(self._bus_feed_mw(bus), 0.0)
            want = sum(r[2] for r in rows)
            if want > room > 0:
                for r in rows:
                    r[2] *= room / want
            elif room <= 1e-9:
                for r in rows:
                    r[2] = 0.0
            total += sum(r[2] for r in rows)
        if total <= 1e-6:
            return False
        give = min(short_mw, total)
        for rows in by_bus.values():
            for h, now, s in rows:
                if s > 0:
                    h['conv']['handover_mw'] = now + give * s / total
        return True

    def _hand_back(self, surplus_mw):
        """The PCS with room again: the stores give back, in proportion, up to the surplus. True if any did."""
        held = [h['conv'] for h in self.handover if (h['conv'].get('handover_mw') or 0.0) > 1e-9]
        total = sum(c['handover_mw'] for c in held)
        if total <= 1e-9:
            return False
        take = min(surplus_mw, total)
        for c in held:
            c['handover_mw'] = max(c['handover_mw'] - take * c['handover_mw'] / total, 0.0)
        return True

    def _release(self, c):
        """A store back in droop: its source holds its set voltage behind its virtual resistance."""
        if c.get('handover_mw') is None:
            return
        c['handover_mw'] = None
        net = self.net
        if c.get('vsc') is not None and c['vsc'] in net.vsc.index:
            net.vsc.at[c['vsc'], 'control_mode_dc'] = 'vm_pu'
            net.vsc.at[c['vsc'], 'control_value_dc'] = c['vm_out_pu']

    def _set_dc_load(self, i, p_mw):
        """
        A DC load's power, and its rated power with it: a load with a model (or a
        minimum voltage) draws its rated power's share at its voltage each load
        flow, so its profile and any shedding were undone - the racks ran at
        their full 48 MW whatever their training cycle.
        """
        ld = self.net.load_dc
        ld.at[i, 'p_dc_mw'] = p_mw
        if 'electrisim_p_rated_mw' in ld.columns and np.isfinite(float(ld.at[i, 'electrisim_p_rated_mw'])):
            ld.at[i, 'electrisim_p_rated_mw'] = p_mw

    def _pv_output_mw(self):
        net = self.net
        for it in self.items:
            if it['obj'].kind != 'PV Array':
                continue
            rec = it['rec']
            if it['via'] == 'pcs' and rec['table'] == 'sgen':
                yield float(net.sgen.at[rec['index'], 'p_mw'])
            elif it['via'] == 'dc':
                for c in rec['converters']:
                    if c['bus_in'] == rec['bus'] and c['output_load'] is not None:
                        yield -float(net.load_dc.at[c['output_load'], 'p_dc_mw'])

    # --- After the load flow --------------------------------------------------------------

    def after_step(self, t, converged):
        net, pe, dt = self.net, self.pe, self.dt
        handed = sum(h['conv'].get('handover_mw') or 0.0 for h in self.handover)
        if handed > 1e-6:
            self.handover_steps[t] = handed
        if converged:
            self._filter_rectifiers(t)
        # The diagram's loads: an SST's MV draw counted too was its hall's load twice, and, moving as the
        # load flow settled it, read as load not served on a network on the grid.
        base = sum(p for p, _ in self.base_ac.values()) + sum(self.base_dc.values())
        loads = sum(float(net.load.at[i, 'p_mw']) for i in self.real_ac if bool(net.load.at[i, 'in_service']))
        loads += sum(float(net.load_dc.at[i, 'p_dc_mw']) for i in self.dc_loads if bool(net.load_dc.at[i, 'in_service']))
        unserved = max(base - loads, 0.0)
        if not converged:
            # A step whose load flow failed has no result: its loads are what the solver's fallbacks left
            # (voltage-dependent DC loads halved toward nothing). On an island whose stores ran empty that is
            # load truly lost; on a network whose converters did not settle (a grid-connected PCS3750 run
            # failing from step 3 read 62.6 MWh "not served") it is not. Counted as before, and named.
            self.failed_steps.append(t)
        self.unserved_j += unserved * 1e6 * dt
        if unserved > 1e-9:
            self.unserved_steps.append(t)
        pv_now = sum(self._pv_output_mw())
        curtailed = pv_now / self.curtail - pv_now if 0 < self.curtail < 1 else 0.0
        self.curtailed_j += curtailed * 1e6 * dt
        if self.sofc_cut < 1.0:
            self.turned_down_steps.append(t)
        if self.sofc_cut < 0.0:
            self.offline_steps.append(t)
        # PCS on a DC network (a UPS's inverters): their power and, sharing by charge, their offset.
        for rec in self.pcs:
            if rec.get('dc_bus') is None or rec['table'] != 'gen' or not rec['in_service'] \
                    or rec['index'] not in net.res_gen.index:
                continue
            self.pcs_rows.append({'time_step': t, 'name': rec['name'], 'id': rec['id'], 'label': rec['label'],
                                  'p_mw': float(net.res_gen.at[rec['index'], 'p_mw']),
                                  'q_mvar': float(net.res_gen.at[rec['index'], 'q_mvar']),
                                  'frequency_hz': float(getattr(net, 'f_hz', 50.0) or 50.0) * (1.0 + rec['df_pu']),
                                  'soc_share_mw': rec.get('soc_share_mw', 0.0)})
        demand = 0.0
        for it in self.items:
            obj, rec = it['obj'], it['rec']
            if not obj.in_service:
                continue
            if it['via'] == 'dc':
                if rec['bus'] not in net.res_bus_dc.index:
                    continue
                v, p = pe._electrisim_der_power(net, rec)
                if obj.kind == 'Supercapacitor' and obj.direct:
                    obj.v0 = v
            else:
                res = net[f"res_{rec['table']}"]
                if rec['index'] not in res.index:
                    continue
                p_ac = float(res.at[rec['index'], 'p_mw'])
                p = pe._electrisim_dc_dc_input_power(p_ac, rec['eta'], rec['p_nl_mw']) * 1e6
                v, _ = pe._electrisim_der_dc_point(obj, p)
                self.pcs_rows.append({'time_step': t, 'name': rec['name'], 'id': rec['id'], 'label': rec['label'],
                                      'p_mw': p_ac, 'q_mvar': float(res.at[rec['index'], 'q_mvar']),
                                      'frequency_hz': float(getattr(net, 'f_hz', 50.0) or 50.0) * (1.0 + rec['df_pu'])})
            if not (math.isfinite(p) and math.isfinite(v)):
                continue        # a step whose load flow failed: its state stays as it was
            state = {k: (float(x) if isinstance(x, (int, float)) and x is not None else x)
                     for k, x in obj.state(p / max(v, 1e-9), v).items()}
            obj.notes = []
            if obj.kind in ('Battery', 'SOFC') and it.get('target_now_w') is not None:
                state['target_kw'] = it['target_now_w'] / 1e3
            if obj.kind in ('Battery', 'Flywheel', 'SOFC'):
                demand += p / 1e6          # the dispatchable sources' share of the demand
            if obj.kind == 'SOFC' and self.sofc_cut < 1.0:
                given_up = max(0.0, obj.p_operating() - p)
                self.turned_down_j += given_up * dt
                obj.p_set = max(p, obj.p_min_frac * obj.p_rated)   # it turned down: the next step ramps from here
            drawn = advance(obj, p, v, dt)
            it['drawn_j'] += drawn
            it['delivered_j'] += p * dt
            row = {'time_step': t, 'name': it['rec']['name'] if it['via'] == 'dc' else rec['source']['name'],
                   'id': rec['id'] if it['via'] == 'dc' else rec['source']['id'],
                   'label': obj.label, 'kind': obj.kind, 'p_mw': p / 1e6, 'v_kv': v / 1e3,
                   'soc_percent_end': soc_percent(obj), **state}
            self.rows.append(row)
        # Under the dispatch the SOFCs follow the demand on the dispatchable sources, averaged - with the load
        # shed this step in it: following only what was served, they settled at the shed island's load and the
        # shedding never ended.
        if self.dispatch:
            grid = sum(float(net.res_ext_grid.at[g, 'p_mw']) for g in net.ext_grid.index
                       if g in net.res_ext_grid.index and bool(net.ext_grid.at[g, 'in_service'])
                       and not ('electrisim_aux' in net.ext_grid.columns and net.ext_grid.at[g, 'electrisim_aux'] == True))
            d_total = grid + demand + unserved
            # Secondary control: what the stations' batteries hold short of the set-point (over it: negative),
            # over the restore time - a step at the least - on top of the demand.
            secondary = 0.0
            if self.secondary_soc is not None and self.gfm_stores:
                short_j = sum(energy_at_soc_j(it['obj'], self.secondary_soc) - stored_energy_j(it['obj'])
                              for it in self.gfm_stores if it['obj'].in_service)
                secondary = short_j / max(self.secondary_restore_s, dt) / 1e6
                self.secondary_mw.append(secondary)
                d_total += secondary
            sofcs = [it for it in self.items if it['obj'].kind == 'SOFC']
            if sofcs:
                cap = sum(it['obj'].p_rated for it in sofcs)
                a = 1.0 - math.exp(-dt / self.sofc_tau)
                self.demand_lpf = self.demand_lpf or {}
                for it in sofcs:
                    target = d_total * 1e6 * it['obj'].p_rated / cap
                    prev = self.demand_lpf.get(id(it), it['obj'].p_set)
                    self.demand_lpf[id(it)] = prev + (target - prev) * a
        self.balance.append({'time_step': t, 'converged': bool(converged), 'unserved_mw': unserved,
                             'curtailed_mw': curtailed, 'load_mw': loads, 'demand_mw': base,
                             'secondary_mw': secondary if self.dispatch else 0.0})

    # --- Results --------------------------------------------------------------------------

    def results(self):
        dt = self.dt
        stores = []
        for it in self.items:
            obj = it['obj']
            out = {'name': it['rec']['name'] if it['via'] == 'dc' else it['rec']['source']['name'],
                   'label': obj.label, 'kind': obj.kind,
                   'delivered_mwh': it['delivered_j'] / 3.6e9, 'drawn_mwh': it['drawn_j'] / 3.6e9}
            if obj.kind in ('Battery', 'Supercapacitor', 'Flywheel'):
                e1 = stored_energy_j(obj)
                usable = usable_energy_j(obj)
                socs = [r['soc_percent_end'] for r in self.rows if r['label'] == obj.label]
                throughput = sum(abs(r['p_mw']) for r in self.rows if r['label'] == obj.label) * 1e6 * dt
                out.update(stored_start_mwh=it['e0'] / 3.6e9, stored_end_mwh=e1 / 3.6e9,
                           soc_min_percent=min(socs) if socs else None, soc_max_percent=max(socs) if socs else None,
                           equivalent_full_cycles=throughput / (2.0 * usable) if usable > 0 else None)
            stores.append(out)
        smoothing = []
        for s in self.smoothing:
            rows = s['rows']
            rack = np.array([r['p_rack_mw'] for r in rows])
            store = np.array([r['p_store_mw'] for r in rows])
            feed = rack - store
            ramp = lambda x: float(np.max(np.abs(np.diff(x))) / dt) if len(x) > 1 else 0.0
            smoothing.append({'name': s['conv']['name'], 'id': s['conv']['id'], 'label': s['conv']['label'],
                              'store': s['store']['obj'].label, 'tau_s': s['tau'],
                              'rack_peak_mw': float(rack.max()) if len(rack) else 0.0,
                              'feed_peak_mw': float(feed.max()) if len(feed) else 0.0,
                              'rack_ramp_mw_s': ramp(rack), 'feed_ramp_mw_s': ramp(feed),
                              'store_peak_mw': float(np.max(np.abs(store))) if len(store) else 0.0,
                              'limited_steps': s['limited'],
                              'series': [{'time_step': r['time_step'], 'p_rack_mw': r['p_rack_mw'],
                                          'p_feed_mw': r['p_rack_mw'] - r['p_store_mw'], 'p_store_mw': r['p_store_mw'],
                                          'soc_percent': r['soc_percent']} for r in rows]})
            if s['limited']:
                self.notes.append(f"DC/DC Converter '{s['conv']['label']}': its store's limits cut in at "
                                  f"{s['limited']} of {len(rows)} steps.")
        if self.handover_steps:
            self.notes.append(f'The island was short of power at {len(self.handover_steps)} steps: the 800 V stores '
                              f'took their buses\' load from the rectifiers, up to {max(self.handover_steps.values()):.3g} MW.')
        if self.secondary_soc is not None:
            if not self.dispatch or not self.gfm_stores:
                self.notes.append('Secondary control needs the microgrid dispatch and a battery behind a grid-forming '
                                  'PCS; it did nothing.')
            else:
                socs = [r['soc_percent_end'] for r in self.rows if r['kind'] == 'Battery'
                        and any(r['label'] == it['obj'].label for it in self.gfm_stores)]
                last = [soc_percent(it['obj']) for it in self.gfm_stores]
                self.notes.append(f'Secondary control held the grid-forming stations\' batteries toward '
                                  f'{self.secondary_soc:.3g} % over {self.secondary_restore_s / 3600.0:.3g} h: the SOFCs '
                                  f'gave up to {max(self.secondary_mw, default=0.0):.3g} MW more and '
                                  f'{-min(self.secondary_mw, default=0.0):.3g} MW less than the demand; the batteries ran '
                                  f'{min(socs, default=0.0):.3g} to {max(socs, default=0.0):.3g} % and ended at '
                                  f'{min(last):.3g} to {max(last):.3g} %.')
        if self.failed_steps:
            shown = ', '.join(str(t) for t in self.failed_steps[:10]) + (', ...' if len(self.failed_steps) > 10 else '')
            self.notes.append(f'The load flow did not converge at {len(self.failed_steps)} of {len(self.balance)} '
                              f'steps ({shown}): those steps have no valid result; the load their solver left '
                              'unsupplied is counted as not served.')
        if self.unserved_steps:
            self.notes.append(f'The island ran short at {len(self.unserved_steps)} steps: '
                              f'{self.unserved_j / 3.6e9:.4g} MWh of load was not served.')
        if self.turned_down_steps:
            self.notes.append(f'The grid-forming stores were full at {len(self.turned_down_steps)} steps: the SOFCs '
                              f'turned down toward their minimum load, {self.turned_down_j / 3.6e9:.4g} MWh less.')
        if self.offline_steps:
            self.notes.append(f'At {len(self.offline_steps)} of those steps the SOFCs at their minimum load still gave '
                              f'more than the island used: up to {self.offline_mw:.3g} MW of them was taken off line '
                              '(as an equal share of the fleet; a unit off line is taken to restart at once).')
        if self.surplus_steps:
            why = (' (SOFCs that cannot go to hot standby are never taken off line: this is a limit on the surplus '
                   'the plant can absorb, not a dispatch choice)' if self.no_standby else '')
            self.notes.append(f'At {len(self.surplus_steps)} steps the island had a surplus nothing could take - stores '
                              f'full, no PV, the SOFCs at their minimum load{why} - up to '
                              f"{max(self.surplus_steps.values()):.3g} MW: the grid-forming PCS's battery took it past its window.")
        rectifiers = []
        names = getattr(self.net, 'user_friendly_names', {}) or {}
        for r in self.rectifiers:
            rows = r['rows']
            d = np.array([x['demand_mw'] for x in rows])
            f = np.array([x['rectifier_mw'] for x in rows])
            b = np.array([x['batteries_mw'] for x in rows])
            ramp = lambda x: float(np.max(np.abs(np.diff(x))) / dt) if len(x) > 1 else 0.0   # noqa: E731
            name = str(self.net.vsc.at[r['vi'], 'name'])
            rectifiers.append({'name': name, 'label': names.get(name, name), 'tau_s': r['tau'],
                               'demand_mean_mw': float(d.mean()) if len(d) else None,
                               'demand_min_mw': float(d.min()) if len(d) else None,
                               'demand_max_mw': float(d.max()) if len(d) else None,
                               'rectifier_min_mw': float(f.min()) if len(f) else None,
                               'rectifier_max_mw': float(f.max()) if len(f) else None,
                               'batteries_min_mw': float(b.min()) if len(b) else None,
                               'batteries_max_mw': float(b.max()) if len(b) else None,
                               'demand_ramp_mw_s': ramp(d), 'rectifier_ramp_mw_s': ramp(f),
                               # Balancing: its gain, the most it added or took, its bus's charge first and last.
                               'soc_balance_gain': r['gain'],
                               'balance_max_mw': max((abs(x['balance_mw']) for x in rows), default=0.0),
                               'soc_start_percent': rows[0]['soc_percent'] if rows else None,
                               'soc_end_percent': rows[-1]['soc_percent'] if rows else None,
                               'series': rows})
        return {'dispatch': self.dispatch, 'time_step_s': dt, 'ders': self.rows, 'pcs': self.pcs_rows,
                'stores': stores, 'smoothing': smoothing, 'rectifiers': rectifiers, 'steps': self.balance,
                'unserved_mwh': self.unserved_j / 3.6e9, 'curtailed_mwh': self.curtailed_j / 3.6e9,
                'sofc_turned_down_mwh': self.turned_down_j / 3.6e9,
                'sofc_offline_steps': len(self.offline_steps), 'sofc_offline_mw_max': self.offline_mw,
                'surplus_steps': len(self.surplus_steps),
                'failed_steps': list(self.failed_steps),
                'secondary_soc_percent': self.secondary_soc,
                'notes': self.notes}
