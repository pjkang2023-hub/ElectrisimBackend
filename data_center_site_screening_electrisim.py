"""
Data-center site screening: MW sweep, headroom, N-1 and capped N-1-1 (pandapower).
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pandapower as pp
from pandapower import topology as top

from limit_check import above, below
from pandapower_electrisim import _contingency_friendly_name, _json_serialize_default

N11_MAX_CASES = 400
HEADROOM_SEARCH_MAX_MW = 5000.0
HEADROOM_STEPS = 22


class SiteScreeningCancelled(Exception):
    """Raised when the user stops a streaming site-screening run."""


def _progress(params: Dict[str, Any], message: str) -> None:
    if not isinstance(params, dict):
        return
    cancel = params.get("_cancel_event")
    if cancel is not None and getattr(cancel, "is_set", lambda: False)():
        raise SiteScreeningCancelled("Stopped by user")
    cb = params.get("_progress_callback")
    if callable(cb):
        cb(str(message))


def _parse_float_list(text: str, default: List[float]) -> List[float]:
    if not text or not str(text).strip():
        return default
    out = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            continue
    return out or default


def _parse_id_list(text: str) -> List[str]:
    if not text:
        return []
    if isinstance(text, list):
        return [str(x).strip() for x in text if str(x).strip()]
    return [p.strip() for p in str(text).replace(";", ",").split(",") if p.strip()]


def _load_indices_for_ids(net, load_ids: List[str]) -> List[int]:
    want = set(load_ids)
    found = []
    ufn = getattr(net, "user_friendly_names", None) or {}
    for idx in net.load.index:
        lid = str(net.load.loc[idx, "id"]) if "id" in net.load.columns else ""
        name = str(net.load.loc[idx, "name"])
        friendly = str(ufn.get(name, name))
        if lid in want or name in want or friendly in want:
            found.append(idx)
    return found


def _set_load_mw(net, load_idx: int, p_mw: float, power_factor: float) -> None:
    # The size asked about is what the site draws: the load's own scaling is not applied on top
    # (drawn with scaling 0.6, 1 MW was run as 0.6 and the headroom read 25.98 MW for 15.59).
    if "scaling" in net.load.columns:
        net.load.loc[load_idx, "scaling"] = 1.0
    pf = max(min(power_factor, 1.0), 0.01)
    q = p_mw * math.tan(math.acos(pf))
    net.load.loc[load_idx, "p_mw"] = max(p_mw, 0.0)
    net.load.loc[load_idx, "q_mvar"] = max(q, 0.0)


def _named(net, table, idx):
    raw = str(table.loc[idx, "name"]) if "name" in table.columns else str(idx)
    return raw, _contingency_friendly_name(net, raw)


def _count_violations(
    net,
    voltage_limits: bool,
    thermal_limits: bool,
    min_vm_pu: float,
    max_vm_pu: float,
    max_loading_percent: float,
) -> Tuple[int, List[Dict[str, Any]]]:
    violations = []
    # An outage that islands buses leaves them without a voltage (NaN), which
    # no limit catches - losing a radial feeder's supply counted as no
    # violation at all. Loss of supply is a violation whatever is checked.
    if hasattr(net, "res_bus") and not net.res_bus.empty:
        in_service = net.bus.index[net.bus.in_service]
        dead = net.res_bus.loc[net.res_bus.index.intersection(in_service)]
        for bus_idx, row in dead[dead.vm_pu.isna()].iterrows():
            raw, nm = _named(net, net.bus, bus_idx)
            violations.append({
                "kind": "Bus",
                "id": raw,
                "name": nm,
                "text": "de-energised",
                "limit": "supplied",
            })
    if voltage_limits and hasattr(net, "res_bus") and not net.res_bus.empty:
        bad = net.res_bus[below(net.res_bus.vm_pu, min_vm_pu) | above(net.res_bus.vm_pu, max_vm_pu)]
        for bus_idx, row in bad.iterrows():
            raw, nm = _named(net, net.bus, bus_idx)
            vm = float(row.vm_pu)
            violations.append({
                "kind": "Bus",
                "id": raw,
                "name": nm,
                "text": f"{vm:.3f} pu",
                "limit": f"{min_vm_pu:.2f}–{max_vm_pu:.2f} pu",
            })
    if thermal_limits:
        if hasattr(net, "res_line") and not net.res_line.empty:
            ol = net.res_line[above(net.res_line.loading_percent, max_loading_percent)]
            for li, row in ol.iterrows():
                raw, nm = _named(net, net.line, li)
                ld = float(row.loading_percent)
                violations.append({
                    "kind": "Line",
                    "id": raw,
                    "name": nm,
                    "text": f"{ld:.1f}% loaded",
                    "limit": f"{max_loading_percent:.0f}%",
                })
        for table, results in (("trafo", "res_trafo"), ("trafo3w", "res_trafo3w")):
            if not hasattr(net, results) or net[results].empty:
                continue
            ot = net[results][above(net[results].loading_percent, max_loading_percent)]
            for ti, row in ot.iterrows():
                raw, nm = _named(net, net[table], ti)
                ld = float(row.loading_percent)
                violations.append({
                    "kind": "Transformer",
                    "id": raw,
                    "name": nm,
                    "text": f"{ld:.1f}% loaded",
                    "limit": f"{max_loading_percent:.0f}%",
                })
    return len(violations), violations


def _site_marker(net, load_idx) -> Dict[str, Any]:
    raw, nm = _named(net, net.load, load_idx)
    p = float(net.load.at[load_idx, "p_mw"]) if "p_mw" in net.load.columns else 0.0
    q = float(net.load.at[load_idx, "q_mvar"]) if "q_mvar" in net.load.columns else 0.0
    return {"id": raw, "name": nm, "p_mw": round(p, 3), "q_mvar": round(q, 3)}


def _dashboard_snapshot(net, title: str, site_load: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compact load-flow payload for the Network Health Dashboard."""
    buses, lines, trafos, loads, gens = [], [], [], [], []

    def fnum(row, key):
        try:
            v = float(row[key])
        except Exception:
            return None
        if not math.isfinite(v):
            return None
        return round(v, 4)

    if hasattr(net, "res_bus") and not net.res_bus.empty:
        for idx, row in net.res_bus.iterrows():
            raw, nm = _named(net, net.bus, idx)
            buses.append({"id": raw, "name": nm, "vm_pu": fnum(row, "vm_pu"), "p_mw": fnum(row, "p_mw") or 0})
    if hasattr(net, "res_line") and not net.res_line.empty:
        for idx, row in net.res_line.iterrows():
            raw, nm = _named(net, net.line, idx)
            lines.append({
                "id": raw,
                "name": nm,
                "loading_percent": fnum(row, "loading_percent"),
                "p_from_mw": fnum(row, "p_from_mw"),
                "pl_mw": fnum(row, "pl_mw"),
            })
    if hasattr(net, "res_trafo") and not net.res_trafo.empty:
        for idx, row in net.res_trafo.iterrows():
            raw, nm = _named(net, net.trafo, idx)
            trafos.append({
                "id": raw,
                "name": nm,
                "loading_percent": fnum(row, "loading_percent"),
                "p_hv_mw": fnum(row, "p_hv_mw"),
                "pl_mw": fnum(row, "pl_mw"),
            })
    if hasattr(net, "res_load") and not net.res_load.empty:
        for idx, row in net.res_load.iterrows():
            raw, nm = _named(net, net.load, idx)
            loads.append({"id": raw, "name": nm, "p_mw": fnum(row, "p_mw") or 0, "q_mvar": fnum(row, "q_mvar") or 0})
    if hasattr(net, "res_gen") and not net.res_gen.empty:
        for idx, row in net.res_gen.iterrows():
            raw, nm = _named(net, net.gen, idx)
            gens.append({"id": raw, "name": nm, "p_mw": fnum(row, "p_mw") or 0})
    ext = []
    if hasattr(net, "res_ext_grid") and not net.res_ext_grid.empty:
        for idx, row in net.res_ext_grid.iterrows():
            raw, nm = _named(net, net.ext_grid, idx)
            ext.append({"id": raw, "name": nm, "p_mw": fnum(row, "p_mw") or 0})
    return {
        "study_label": title,
        "busbars": buses,
        "lines": lines,
        "transformers": trafos,
        "loads": loads,
        "generators": gens,
        "externalgrids": ext,
        "site_load": site_load,
    }


def _run_pf(net) -> bool:
    # Electrisim's load flow: it settles the converters and the sources behind them,
    # which pandapower's alone does not - every size then "did not converge" on a
    # network with a DC side or grid-forming PCS.
    # Each case is a copy of a solved network: started from its results, as the time
    # series starts each step from the last (a campus took 230 s for one size cold).
    from pandapower_electrisim import _electrisim_has_dc_load_models, _electrisim_runpp
    res = getattr(net, "res_bus", None)
    warm = res is not None and len(res) == len(net.bus) and bool(res["vm_pu"].notna().all())
    for init in (("results", "auto") if warm else ("auto",)):
        try:
            _electrisim_runpp(net, algorithm="nr", calculate_voltage_angles=True, init=init)
            if net.converged:
                return True
        except Exception:
            continue
        # Not solved, and no error: with voltage-dependent DC loads, the load flow that
        # failed was followed by ones started cold, the loads drawing less, then nothing -
        # one started cold at their full power will not solve (it doubled a failed size's
        # time when the cases were started warm).
        if _electrisim_has_dc_load_models(net):
            return False
    return False


def _apply_outage(net_cont, case: Dict[str, Any]) -> None:
    if case["type"] == "line":
        net_cont.line.loc[case["element_idx"], "in_service"] = False
    elif case["type"] == "trafo":
        net_cont.trafo.loc[case["element_idx"], "in_service"] = False
    elif case["type"] == "trafo3w":
        net_cont.trafo3w.loc[case["element_idx"], "in_service"] = False
    elif case["type"] == "gen":
        net_cont.gen.loc[case["element_idx"], "in_service"] = False


def _build_n1_cases(net, element_type: str) -> List[Dict[str, Any]]:
    cases = []
    if element_type in ("line", "all"):
        for line_idx in net.line.index:
            if net.line.loc[line_idx, "in_service"]:
                nm = _contingency_friendly_name(net, net.line.loc[line_idx, "name"])
                cases.append(
                    {"name": f"Line_{nm}", "type": "line", "element_idx": line_idx, "tier": "N-1"}
                )
    if element_type in ("transformer", "all"):
        for trafo_idx in net.trafo.index:
            if net.trafo.loc[trafo_idx, "in_service"]:
                nm = _contingency_friendly_name(net, net.trafo.loc[trafo_idx, "name"])
                cases.append(
                    {"name": f"Trafo_{nm}", "type": "trafo", "element_idx": trafo_idx, "tier": "N-1"}
                )
        # Three-winding units were never taken out, though one may be a
        # bus's only supply.
        for trafo_idx in net.trafo3w.index:
            if net.trafo3w.loc[trafo_idx, "in_service"]:
                nm = _contingency_friendly_name(net, net.trafo3w.loc[trafo_idx, "name"])
                cases.append(
                    {"name": f"Trafo_{nm}", "type": "trafo3w", "element_idx": trafo_idx, "tier": "N-1"}
                )
    if element_type in ("generator", "all"):
        for gen_idx in net.gen.index:
            if net.gen.loc[gen_idx, "in_service"]:
                nm = _contingency_friendly_name(net, net.gen.loc[gen_idx, "name"])
                cases.append(
                    {"name": f"Gen_{nm}", "type": "gen", "element_idx": gen_idx, "tier": "N-1"}
                )
    return cases


def _carried_mva(net) -> Dict[Tuple[str, int], float]:
    """What each line, transformer and generator carries (MVA) in the network's solved load flow."""
    out: Dict[Tuple[str, int], float] = {}
    for typ, p, q in (("line", "p_from_mw", "q_from_mvar"), ("trafo", "p_hv_mw", "q_hv_mvar"),
                      ("trafo3w", "p_hv_mw", "q_hv_mvar"), ("gen", "p_mw", "q_mvar")):
        res = net[f"res_{typ}"]
        for idx in res.index:
            mva = math.hypot(float(res.at[idx, p]), float(res.at[idx, q]))
            out[(typ, idx)] = mva if math.isfinite(mva) else 0.0
    return out


def _build_n11_cases(net, element_type: str) -> Tuple[List[Dict[str, Any]], int]:
    """
    Every pair of the N-1 outages, and how many there are. Beyond N11_MAX_CASES, the pairs that
    carry the most MVA in the drawn load flow. (Only lines with lines and with two-winding
    transformers were paired: with "transformers" chosen nothing ran, and the column said 0.)
    """
    singles = _build_n1_cases(net, element_type)
    pairs = list(combinations(singles, 2))
    total = len(pairs)
    if total > N11_MAX_CASES:
        solved = deepcopy(net)
        if _run_pf(solved):
            mva = _carried_mva(solved)
            weight = {id(c): mva.get((c["type"], c["element_idx"]), 0.0) for c in singles}
            pairs.sort(key=lambda ab: -(weight[id(ab[0])] + weight[id(ab[1])]))
        pairs = pairs[:N11_MAX_CASES]

    def part(case):
        return case["name"][len("Line_"):] if case["type"] == "line" else case["name"]

    return [{"name": f"N11_{part(a)}+{part(b)}", "tier": "N-1-1",
             "outages": [(a["type"], a["element_idx"]), (b["type"], b["element_idx"])]} for a, b in pairs], total


def _headroom_mw(
    net_template,
    active_load_idx: int,
    site_load_indices: List[int],
    load_snapshot: Dict[int, Tuple[float, float]],
    power_factor: float,
    limits: Dict[str, Any],
    on_step=None,
) -> float:
    lo, hi = 0.0, HEADROOM_SEARCH_MAX_MW
    best = 0.0
    for step in range(HEADROOM_STEPS):
        if on_step and (step == 0 or step == HEADROOM_STEPS - 1 or (step + 1) % 5 == 0):
            on_step(step + 1, HEADROOM_STEPS)
        mid = (lo + hi) / 2.0
        net = deepcopy(net_template)
        for idx in site_load_indices:
            p0, q0 = load_snapshot[idx]
            net.load.loc[idx, "p_mw"] = 0.0
            net.load.loc[idx, "q_mvar"] = 0.0
        _set_load_mw(net, active_load_idx, mid, power_factor)
        if not _run_pf(net):
            hi = mid
            continue
        n_v, _ = _count_violations(net, **limits)
        if n_v == 0:
            best = mid
            lo = mid
        else:
            hi = mid
    return round(best, 2)


def _violation_key(v: Dict[str, Any]) -> Tuple[str, str, bool]:
    return (v.get("kind"), v.get("id"), v.get("text") == "de-energised")


def _contingency_violation_keys(net_template, cases, limits) -> List[Optional[set]]:
    """
    Per contingency, in the cases' order, the violations present on this network (the site at
    0 MW); None where it does not solve. Not by name: nine generators all called "Generator"
    shared the last one's.
    """
    keys: List[Optional[set]] = []
    for case in cases:
        net_c = deepcopy(net_template)
        for typ, eidx in case.get("outages") or [(case["type"], case["element_idx"])]:
            _apply_outage(net_c, {"type": typ, "element_idx": eidx})
        keys.append({_violation_key(v) for v in _count_violations(net_c, **limits)[1]} if _run_pf(net_c) else None)
    return keys


def _run_contingency_batch(
    net_template,
    cases: List[Dict[str, Any]],
    limits: Dict[str, Any],
    on_step=None,
    site_load: Optional[Dict[str, Any]] = None,
    without_site: Optional[List[Optional[set]]] = None,
    site_bus: Optional[str] = None,
) -> Tuple[int, str, List[str], List[str], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Worst contingency for the site. With without_site (violation keys per
    contingency at 0 MW), only what the site adds counts: an outage that cut
    off some unrelated spur flagged every site and size as needing an
    upgrade. Losing the site's own bus (site_bus) always counts.

    Returns the worst count and its case, the cases that do not solve though they do
    without the site, those that do not solve without it either, and the worst case's
    violations and snapshot.
    """
    worst = 0
    worst_name = ""
    worst_details: List[Dict[str, Any]] = []
    worst_snap = None
    failed: List[str] = []
    failed_anyway: List[str] = []
    total = len(cases)
    for i, case in enumerate(cases, 1):
        if on_step and (i == 1 or i == total or i % 10 == 0):
            on_step(i, total)
        net_c = deepcopy(net_template)
        if case.get("outages"):
            for typ, eidx in case["outages"]:
                _apply_outage(net_c, {"type": typ, "element_idx": eidx})
        else:
            _apply_outage(net_c, case)
        there = without_site[i - 1] if without_site is not None else set()
        if not _run_pf(net_c):
            (failed_anyway if there is None else failed).append(case.get("name", ""))
            continue
        n_v, details = _count_violations(net_c, **limits)
        if without_site is not None:
            details = [
                v for v in details
                if _violation_key(v) not in (there or ())
                or (v.get("text") == "de-energised" and v.get("id") == site_bus)
            ]
            n_v = len(details)
        if n_v > worst:
            worst = n_v
            worst_name = case.get("name", "")
            worst_details = details
            worst_snap = _dashboard_snapshot(net_c, worst_name or "Contingency", site_load)
    return worst, worst_name, failed, failed_anyway, worst_details, worst_snap


def _unsolved_note(failed: List[str], failed_anyway: List[str]) -> str:
    """What the outages that did not solve mean for a row's answer."""
    def named(cases):
        shown = ", ".join(re.sub(r"^N11_", "", c).replace("_", " ") for c in cases[:3])
        return shown + (f" and {len(cases) - 3} more" if len(cases) > 3 else "")

    notes = []
    if failed:
        notes.append(f"{len(failed)} outage(s) have no load flow solution at this size, though they do without the "
                     f"site: {named(failed)}.")
    if failed_anyway:
        notes.append(f"{len(failed_anyway)} outage(s) do not solve even without the site, so they are not judged: "
                     f"{named(failed_anyway)}.")
    return " ".join(notes)


def site_screening_analysis(net, params: Dict[str, Any]) -> str:
    try:
        load_ids = _parse_id_list(params.get("site_load_ids", ""))
        if not load_ids:
            raise ValueError("No site load IDs specified. Select at least one Load on the diagram.")

        mw_sizes = _parse_float_list(params.get("mw_sizes", ""), [300.0, 500.0, 1000.0])
        power_factor = float(params.get("power_factor", 0.95))
        include_n11 = str(params.get("include_n11", "true")).lower() in ("true", "1", "yes")
        element_type = params.get("element_type", "all")
        voltage_limits = str(params.get("voltage_limits", "true")).lower() == "true"
        thermal_limits = str(params.get("thermal_limits", "true")).lower() == "true"
        min_vm_pu = float(params.get("min_vm_pu", 0.95))
        max_vm_pu = float(params.get("max_vm_pu", 1.05))
        max_loading_percent = float(params.get("max_loading_percent", 100))

        limits = {
            "voltage_limits": voltage_limits,
            "thermal_limits": thermal_limits,
            "min_vm_pu": min_vm_pu,
            "max_vm_pu": max_vm_pu,
            "max_loading_percent": max_loading_percent,
        }

        _progress(params, "Checking connectivity…")
        isolated = top.unsupplied_buses(net)
        if len(isolated) > 0:
            raise ValueError(f"Isolated buses: {list(isolated)}")

        load_indices = _load_indices_for_ids(net, load_ids)
        if not load_indices:
            raise ValueError(f"No loads matched IDs: {load_ids}")
        size_label = ", ".join(f"{mw:g}" for mw in mw_sizes)
        _progress(params, f"Sites: {len(load_indices)}. Sizes: {size_label} MW.")

        load_snapshot = {
            idx: (float(net.load.loc[idx, "p_mw"]), float(net.load.loc[idx, "q_mvar"]))
            for idx in load_indices
        }

        _progress(params, "Preparing N-1 cases…")
        n1_cases = _build_n1_cases(net, element_type)
        if include_n11:
            _progress(params, "Preparing N-1-1 cases…")
            n11_cases, n11_total = _build_n11_cases(net, element_type)
        else:
            n11_cases, n11_total = [], 0
        _progress(params, f"Contingencies ready: {len(n1_cases)} N-1, {len(n11_cases)} N-1-1.")

        rows = []
        n_sites = len(load_indices)
        for site_i, load_idx in enumerate(load_indices, 1):
            site_name = _contingency_friendly_name(net, net.load.loc[load_idx, "name"])
            site_id = str(net.load.loc[load_idx, "id"]) if "id" in net.load.columns else site_name
            _progress(params, f"{site_name} ({site_i}/{n_sites}) — intact system")

            # Baseline violations at 0 MW project load
            net0 = deepcopy(net)
            for idx in load_indices:
                net0.load.loc[idx, "p_mw"] = 0.0
                net0.load.loc[idx, "q_mvar"] = 0.0
            base_violations = 0
            base_details: List[Dict[str, Any]] = []
            base_snap = None
            base_solved = _run_pf(net0)
            if base_solved:
                base_violations, base_details = _count_violations(net0, **limits)
                base_snap = _dashboard_snapshot(net0, f"{site_name} — intact system, 0 MW", _site_marker(net0, load_idx))
            # What the contingencies do without the site, so only what it adds is
            # charged to it.
            _progress(params, f"{site_name} — contingencies without the site")
            n1_without_site = _contingency_violation_keys(net0, n1_cases, limits)
            n11_without_site = _contingency_violation_keys(net0, n11_cases, limits) if n11_cases else []
            site_bus = _named(net, net.bus, int(net.load.loc[load_idx, "bus"]))[0]

            # The site's headroom does not depend on the size asked about: find
            # it once. Each size searched again for the same answer, and a size
            # whose load flow failed reported 0 MW - so every row of the
            # default 300-1000 MW sizes at a 20 kV site said it could take
            # nothing, when it could take 21.65 MW.
            _progress(params, f"{site_name} — headroom")
            # Its sizes and each size's base case are this one with the site's load
            # set: started from its results, as the contingencies are.
            solved0 = net0 if base_solved else net
            headroom = _headroom_mw(
                solved0, load_idx, load_indices, load_snapshot, power_factor, limits,
                on_step=lambda i, n, site_name=site_name: _progress(params, f"{site_name} — headroom {i}/{n}"),
            )
            _progress(params, f"{site_name} — headroom {headroom:g} MW")

            for mw in mw_sizes:
                label = f"{site_name} · {mw:g} MW"
                _progress(params, f"{label} — base case")
                net_case = deepcopy(solved0)
                for idx in load_indices:
                    net_case.load.loc[idx, "p_mw"] = 0.0
                    net_case.load.loc[idx, "q_mvar"] = 0.0
                _set_load_mw(net_case, load_idx, mw, power_factor)
                if not _run_pf(net_case):
                    rows.append(
                        {
                            "site_id": site_id,
                            "site_name": site_name,
                            "requested_mw": mw,
                            "headroom_mw": headroom,
                            "base_violations": base_violations,
                            "worst_n1_violations": -1,
                            "worst_n11_violations": -1,
                            "n1_worst_case": "",
                            "n11_worst_case": "",
                            "n1_failed_cases": 0,
                            "n11_failed_cases": 0,
                            "upgrade_likely": True,
                            "notes": (f"Base load flow did not converge at requested MW; the site can take "
                                      f"{headroom:g} MW within the limits."),
                            "base_violation_details": base_details,
                            "base_snapshot": base_snap,
                            "case_violations": -1,
                            "case_violation_details": [],
                            "case_snapshot": None,
                            "n1_violation_details": [],
                            "n1_snapshot": None,
                            "n11_violation_details": [],
                            "n11_snapshot": None,
                        }
                    )
                    continue

                case_n, case_details = _count_violations(net_case, **limits)
                case_snap = _dashboard_snapshot(net_case, f"{label} — intact", _site_marker(net_case, load_idx))
                site_mark = _site_marker(net_case, load_idx)
                w_n1, n1_name, n1_fail, n1_unjudged, n1_details, n1_snap = _run_contingency_batch(
                    net_case, n1_cases, limits,
                    on_step=lambda i, n, label=label: _progress(params, f"{label} — N-1 {i}/{n}"),
                    site_load=site_mark, without_site=n1_without_site, site_bus=site_bus,
                )
                w_n11, n11_name, n11_fail, n11_unjudged, n11_details, n11_snap = (
                    _run_contingency_batch(
                        net_case, n11_cases, limits,
                        on_step=lambda i, n, label=label: _progress(params, f"{label} — N-1-1 {i}/{n}"),
                        site_load=site_mark, without_site=n11_without_site, site_bus=site_bus,
                    )
                    if n11_cases else (0, "", [], [], [], None)
                )
                # An outage the network rides through without the site but not with it is the site's
                # doing: it was only counted, and the answer still said no upgrade was likely.
                upgrade = headroom < mw or w_n1 > 0 or w_n11 > 0 or bool(n1_fail or n11_fail)
                notes = [_unsolved_note(n1_fail + n11_fail, n1_unjudged + n11_unjudged)]
                if n11_total > len(n11_cases):
                    notes.append(f"Double outages: the {len(n11_cases)} of {n11_total} pairs carrying the most MVA were run.")

                rows.append(
                    {
                        "site_id": site_id,
                        "site_name": site_name,
                        "requested_mw": mw,
                        "headroom_mw": headroom,
                        "base_violations": base_violations,
                        "worst_n1_violations": w_n1,
                        "worst_n11_violations": w_n11,
                        "n1_worst_case": n1_name,
                        "n11_worst_case": n11_name,
                        "n1_failed_cases": len(n1_fail) + len(n1_unjudged),
                        "n11_failed_cases": len(n11_fail) + len(n11_unjudged),
                        "upgrade_likely": upgrade,
                        "notes": " ".join(n for n in notes if n),
                        "base_violation_details": base_details,
                        "base_snapshot": base_snap,
                        "case_violations": case_n,
                        "case_violation_details": case_details,
                        "case_snapshot": case_snap,
                        "n1_violation_details": n1_details,
                        "n1_snapshot": n1_snap,
                        "n11_violation_details": n11_details,
                        "n11_snapshot": n11_snap,
                    }
                )

        summary = {
            "sites_analyzed": len(load_indices),
            "mw_sizes": mw_sizes,
            "include_n11": include_n11,
            "n1_cases": len(n1_cases),
            "n11_cases": len(n11_cases),
            "n11_cases_possible": n11_total,
            "upgrade_likely_count": sum(1 for r in rows if r.get("upgrade_likely")),
        }

        _progress(params, "Screening finished.")
        return json.dumps(
            {"study": "data_center_site_screening", "summary": summary, "screening_results": rows},
            default=_json_serialize_default,
            allow_nan=False,
            separators=(",", ":"),
        )
    except SiteScreeningCancelled:
        raise
    except Exception as e:
        return json.dumps({"error": str(e), "screening_results": []})
