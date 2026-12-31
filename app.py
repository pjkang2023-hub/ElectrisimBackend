# -*- coding: utf-8 -*-
import os
import sys
# line_buffering: PowerShell/Cursor often capture Werkzeug stderr but drop block-buffered stdout.
sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)


_DEV_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'electrisim-dev.log')


def _console(msg):
    """Main-thread stderr plus a file. Windows hides prints from Flask worker threads."""
    line = str(msg)
    try:
        sys.stderr.write(line + '\n')
        sys.stderr.flush()
    except Exception:
        pass
    try:
        sys.stdout.write(line + '\n')
        sys.stdout.flush()
    except Exception:
        pass
    try:
        with open(_DEV_LOG_PATH, 'a', encoding='utf-8') as logf:
            logf.write(line + '\n')
            logf.flush()
    except Exception:
        pass


def _as_frequency(value, default=50.0):
    """Parse a frequency field from the request. Never eval() request data."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not (1.0 <= f <= 1000.0):
        raise ValueError(f'frequency out of range: {f}')
    return f


def _coerce_export_flag(value):
    """Normalize JSON export checkboxes from the Electrisim frontend."""
    if value is True or value == 1:
        return True
    if isinstance(value, str) and value.strip().lower() in ('true', '1', 'yes', 'on'):
        return True
    return False


def _drop_null_text(in_data):
    """
    Remove fields whose value is the text "null", "undefined" or "NaN".

    Diagrams imported before the frontend stopped writing them hold pandapower's
    empty cells as that text. OpenDSS reads every field with .get(key, default),
    so a dropped field takes its default, where the text stopped the run with
    "could not convert string to float: 'null'".
    """
    for element in (in_data.values() if isinstance(in_data, dict) else in_data):
        if not isinstance(element, dict):
            continue
        for key in [k for k, v in element.items()
                    if isinstance(v, str) and v in ('null', 'undefined', 'NaN')]:
            del element[key]


import pandapower_electrisim
import grid_code_pq_electrisim
import grid_code_vq_electrisim
import opendss_electrisim
import electrisim_ops
import electrisim_sld
import opender_electrisim
import arcflash_electrisim
import load_profiles_electrisim
import andes_electrisim
import motor_starting_electrisim
import json

from flask import Flask, request, jsonify, make_response, Response, stream_with_context, g
from flask_cors import CORS, cross_origin #żeby działało trzeba wywołać polecenie pip install -U flask-cors==3.0.10 
import pandapower as pp
import pandas as pd
import gzip
import io
import queue
import threading
import re

import numpy as np

from typing import List

import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# Get CORS origins from environment variable or use defaults
_cors_env = os.getenv('CORS_ORIGINS', '').strip()
cors_origins = [o.strip() for o in _cors_env.split(',') if o.strip()] if _cors_env else [
    # Any live-server / Cursor Simple Browser port on loopback
    re.compile(r'^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$'),
    re.compile(r'^https://[\w.-]+\.devtunnels\.ms$'),
    re.compile(r'^https://[\w.-]+\.githubpreview\.dev$'),
    # Production origins
    'https://app.electrisim.com',
    'https://www.electrisim.com',
    'https://electrisim.com',
]

# CORS configuration for both development and production
CORS(app, 
     origins=cors_origins, 
     methods=['GET', 'POST', 'OPTIONS'],
     allow_headers=['Content-Type', 'Accept', 'Accept-Encoding',
                    'Access-Control-Allow-Credentials'],
     expose_headers=['X-Electrisim-State', 'X-Electrisim-State-Missing', 'X-Electrisim-Envelope', 'X-Electrisim-Envelope-Why'],
     supports_credentials=True)

electrisim_ops.install(app)
_console(electrisim_ops.startup_report(app))

app.config['CORS_HEADERS'] = 'Content-Type'
#app.config['CORS_ORIGINS'] = 'http://128.0.0.1:5500' #nie było tego
 #nie było tego
 #@cross_origin()
#@cross_origin(origins=['http://127.0.0.1:5500'],allow_headers=['Content-Type, access-control-allow-origin'])#supports_credentials=True #nie było tego

def _element_typ(item):
    """Return the element type string, or '' if this payload entry is not an element dict."""
    if not isinstance(item, dict):
        return ''
    typ = item.get('typ')
    return typ if isinstance(typ, str) else ''


@app.after_request
def add_noindex_header(response):
    """API host is not a website — keep it out of Google Search index."""
    response.headers.setdefault('X-Robots-Tag', 'noindex, nofollow')
    # The operating state a study ran in (mgtwin_state), readable by the frontend.
    state_id = getattr(g, 'mgtwin_state_id', None)
    if state_id:
        response.headers['X-Electrisim-State'] = str(state_id)
        # names the state acts on that the drawing does not have: those parts of the state were not applied
        missing = getattr(g, 'mgtwin_missing', None)
        if missing:
            response.headers['X-Electrisim-State-Missing'] = ', '.join(missing).encode('ascii', 'replace').decode('ascii')[:900]
    # The twin's validity envelope on that study (mgtwin_check.study_label): inside / provisional / outside, why.
    label = getattr(g, 'mgtwin_label', None)
    if label:
        verdict, why = label
        response.headers['X-Electrisim-Envelope'] = verdict
        if why:
            text = '; '.join(why)
            response.headers['X-Electrisim-Envelope-Why'] = text.encode('ascii', 'replace').decode('ascii')[:900]
    # REMOVED: this header lets public websites reach this server on loopback/private
    # IPs. With exec/eval endpoints below that is drive-by code execution.
    # response.headers.setdefault('Access-Control-Allow-Private-Network', 'true')
    return response


@app.route('/robots.txt', methods=['GET'])
def robots_txt():
    body = 'User-agent: *\nDisallow: /\n'
    resp = make_response(body)
    resp.headers['Content-Type'] = 'text/plain; charset=utf-8'
    return resp


#pobieranie danych z frontend
@app.route('/', methods=['GET'])
def index():
        return 'Please send data to backend'

@app.before_request
def _log_incoming_request():
    _console(f"[incoming] {request.method} {request.path} from {request.remote_addr}")


@app.route('/', methods=['POST'])
def simulation():
    try:
        in_data = request.get_json(force=True, silent=True)
        if not isinstance(in_data, dict):
            return jsonify({
                'error': 'Request body must be a JSON object with simulation elements.'
            }), 400
        # An operating state of the network's mgtwin Site: {"site": <Site>, "state_id": "..."}. The drawn diagram is
        # its normal state; the study runs in the one chosen - its switches, its sources, its load transfers - as
        # the twin reads a state (mgtwin_site_io.apply_state).
        state_request = in_data.pop('mgtwin_state', None)
        if state_request is not None:
            from mgtwin_site_io import apply_state
            try:
                site, state_id = state_request['site'], state_request['state_id']
                from mgtwin_site_io import state_names_missing
                g.mgtwin_missing = state_names_missing(in_data, site, state_id)
                in_data = apply_state(in_data, site, state_id)
            except (KeyError, TypeError, StopIteration) as e:
                return jsonify({'error': True, 'message': f"Operating state not applied: mgtwin_state needs a 'site' "
                                f"with the state {state_request.get('state_id') if isinstance(state_request, dict) else None!r} "
                                f"among its islands ({type(e).__name__}: {e})."}), 400
            g.mgtwin_state_id = state_id
            g.mgtwin_site = site
            try:
                from mgtwin_check import study_label
                g.mgtwin_label = study_label(site, state_id, (in_data.get('0') or {}).get('typ'))
            except Exception as e:   # noqa: BLE001 - a label is an aid; its failure must not stop the study
                _console(f"mgtwin envelope label not given: {type(e).__name__}: {e}")
        try:
            _typs = sorted({
                _element_typ(v) for v in in_data.values() if _element_typ(v)
            })
            _console(f"payload keys={len(in_data)} typs={_typs[:16]}")
        except Exception:
            _console('payload (unprintable)')
       
        Busbars = {}
        
        # BESS dispatch reversal / P-step voltage screening (OpenDER + OpenDSS)
        bess_rev_params = in_data.get('bess_dispatch_reversal_params')
        if isinstance(bess_rev_params, dict) and bess_rev_params.get('typ') == 'BessDispatchReversalOpenDss':
            user_email = bess_rev_params.get('user_email', 'unknown@user.com')
            _console(f"=== BESS DISPATCH REVERSAL REQUESTED BY USER: {user_email} ===")
            _drop_null_text(in_data)
            response_data = opender_electrisim.bess_dispatch_reversal(in_data, bess_rev_params)
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = gzip.compress(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            return response_data

        # DG Interconnection Screening (OpenDSS)
        dg_params = in_data.get('dg_interconnection_params')
        if isinstance(dg_params, dict) and 'DgInterconnectionOpenDss' in str(dg_params.get('typ', '')):
            user_email = dg_params.get('user_email', 'unknown@user.com')
            print(f"=== DG INTERCONNECTION SCREENING REQUESTED BY USER: {user_email} ===")
            _drop_null_text(in_data)
            response_data = opendss_electrisim.dg_interconnection_screening(in_data, dg_params)
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = gzip.compress(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            return response_data

        # BESS preliminary design study
        bess_prelim_params = in_data.get('bess_preliminary_params')
        if isinstance(bess_prelim_params, dict) and bess_prelim_params.get('typ') == 'BessPreliminaryPandaPower':
            import bess_preliminary_electrisim
            user_email = bess_prelim_params.get('user_email', 'unknown@user.com')
            print(f"=== BESS PRELIMINARY DESIGN REQUESTED BY USER: {user_email} ===")
            frequency = float(bess_prelim_params.get('frequency', 50))
            net = pp.create_empty_network(f_hz=frequency)
            Busbars = pandapower_electrisim.create_busbars(in_data, net)
            pandapower_electrisim.create_other_elements(in_data, net, None, Busbars)
            use_stream = bool(bess_prelim_params.get('rpc_stream', False))
            if use_stream:
                def _prelim_ndjson_stream():
                    q = queue.Queue()
                    cancel_event = threading.Event()

                    def _progress_cb(msg):
                        if cancel_event.is_set():
                            raise grid_code_pq_electrisim.GridCodePqCancelled('Stopped by user')
                        q.put(('p', msg))

                    def _worker():
                        try:
                            rp = {**bess_prelim_params, '_progress_callback': _progress_cb, '_cancel_event': cancel_event}
                            out = bess_preliminary_electrisim.bess_preliminary_study(net, rp, in_data)
                            q.put(('d', out))
                        except grid_code_pq_electrisim.GridCodePqCancelled:
                            q.put(('c', 'Stopped by user'))
                        except Exception as ex:
                            q.put(('e', str(ex)))

                    threading.Thread(target=_worker, daemon=True).start()
                    try:
                        while True:
                            try:
                                kind, payload = q.get(timeout=10)
                            except queue.Empty:
                                if cancel_event.is_set():
                                    yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    break
                                yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                continue
                            if kind == 'p':
                                yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                            elif kind == 'd':
                                raw = payload if isinstance(payload, str) else json.dumps(payload)
                                try:
                                    obj = json.loads(raw)
                                except Exception:
                                    yield json.dumps({'type': 'error', 'message': 'Invalid study JSON'}, ensure_ascii=False) + '\n'
                                    break
                                if isinstance(obj, dict) and obj.get('error'):
                                    yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                    break
                                yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                                break
                            elif kind == 'c':
                                yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                break
                            elif kind == 'e':
                                yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                break
                    except GeneratorExit:
                        cancel_event.set()

                resp = Response(
                    stream_with_context(_prelim_ndjson_stream()),
                    mimetype='application/x-ndjson',
                )
                resp.headers['Cache-Control'] = 'no-cache'
                resp.headers['X-Accel-Buffering'] = 'no'
                return resp
            response_data = bess_preliminary_electrisim.bess_preliminary_study(net, bess_prelim_params, in_data)
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = gzip.compress(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            return response_data

        # Check for BESS sizing request first (it's in a nested structure)
        bess_params = in_data.get('bess_sizing_params')
        if isinstance(bess_params, dict) and bess_params.get('typ') == 'BessSizingPandaPower':
            # Extract user email for logging
            user_email = bess_params.get('user_email', 'unknown@user.com')
            print(f"=== BESS SIZING REQUESTED BY USER: {user_email} ===")
            
            # Extract BESS sizing parameters
            frequency = float(bess_params.get('frequency', 50))
            algorithm = bess_params.get('algorithm', 'nr')
            calculation_mode = bess_params.get('calculationMode', 'single')
            
            # Check if multiple scenarios mode
            if calculation_mode == 'multiple' and 'scenarios' in bess_params:
                scenarios = bess_params.get('scenarios', [])
                print(f"=== MULTIPLE SCENARIOS MODE: {len(scenarios)} scenarios ===")
                
                scenario_results = []
                for scenario in scenarios:
                    scenario_name = scenario.get('name', 'Unknown')
                    scenario_p = float(scenario.get('p', 0.0))
                    scenario_q = float(scenario.get('q', 0.0))
                    
                    print(f"=== Processing scenario: {scenario_name} (P={scenario_p} MW, Q={scenario_q} Mvar) ===")
                    
                    # Create fresh network for each scenario (as in notebook)
                    net = pp.create_empty_network(f_hz=frequency)
                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, None, Busbars)
                    
                    # Create scenario-specific params
                    scenario_params = bess_params.copy()
                    scenario_params['targetP'] = scenario_p
                    scenario_params['targetQ'] = scenario_q
                    
                    # Run BESS sizing calculation for this scenario
                    scenario_result_json = pandapower_electrisim.bess_sizing(net, scenario_params)
                    scenario_result = json.loads(scenario_result_json)
                    
                    # Add scenario name to result
                    scenario_result['scenario_name'] = scenario_name
                    scenario_result['scenario_p'] = scenario_p
                    scenario_result['scenario_q'] = scenario_q
                    scenario_results.append(scenario_result)
                
                # Aggregate results
                response_data = json.dumps({
                    'calculationMode': 'multiple',
                    'scenarios': scenario_results,
                    'total_scenarios': len(scenarios)
                })
            else:
                # Single target mode (existing logic)
                print(f"=== SINGLE TARGET MODE ===")
                
                # Create network
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                # Process all elements (create_other_elements loops internally, so call once)
                pandapower_electrisim.create_other_elements(in_data, net, None, Busbars)
                
                # Run BESS sizing calculation
                response_data = pandapower_electrisim.bess_sizing(net, bess_params)
            
            # Check if client accepts gzip compression
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = gzip.compress(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            else:
                return response_data
              
        #utworzenie sieci - w pierwszej petli sczytujemy parametry symulacji i tworzymy szyny
        for x in in_data:    
            typ = _element_typ(in_data[x])
            if not typ:
                continue
            if "FuseCharacteristicPreviewPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== FUSE CHARACTERISTIC PREVIEW: {user_email} ===")
                body = pandapower_electrisim.fuse_characteristic_preview(in_data[x])
                return Response(body, mimetype='application/json')

            if "OptimalPowerFlowPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract OPF parameters
                opf_params = {
                    'opf_type': in_data[x]['opf_type'],
                    'frequency': _as_frequency(in_data[x]['frequency']),
                    'ac_algorithm': in_data[x]['ac_algorithm'],
                    'dc_algorithm': in_data[x]['dc_algorithm'],
                    'calculate_voltage_angles': in_data[x]['calculate_voltage_angles'],
                    'init': in_data[x]['init'],
                    'delta': in_data[x]['delta'],
                    'trafo_model': in_data[x]['trafo_model'],
                    'trafo_loading': in_data[x]['trafo_loading'],
                    'ac_line_model': in_data[x]['ac_line_model'],
                    'numba': in_data[x]['numba'],
                    'suppress_warnings': in_data[x]['suppress_warnings'],
                    'cost_function': in_data[x]['cost_function'],
                    'cost_currency': in_data[x].get('cost_currency') or 'EUR',
                    'generator_cost_cp1': in_data[x].get('generator_cost_cp1') or {},
                    'generator_cost_cp2': in_data[x].get('generator_cost_cp2') or {},
                    'ext_grid_cost_cp1': in_data[x].get('ext_grid_cost_cp1') or {},
                    'ext_grid_cost_cp2': in_data[x].get('ext_grid_cost_cp2') or {},
                    'storage_cost_cp1': in_data[x].get('storage_cost_cp1') or {},
                    'storage_cost_cp2': in_data[x].get('storage_cost_cp2') or {},
                    'sgen_cost_cp1': in_data[x].get('sgen_cost_cp1') or {},
                    'sgen_cost_cp2': in_data[x].get('sgen_cost_cp2') or {},
                    'load_cost_cp1': in_data[x].get('load_cost_cp1') or {},
                    'load_cost_cp2': in_data[x].get('load_cost_cp2') or {},
                    'dcline_cost_cp1': in_data[x].get('dcline_cost_cp1') or {},
                    'dcline_cost_cp2': in_data[x].get('dcline_cost_cp2') or {},
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=opf_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run optimal power flow
                response = pandapower_electrisim.optimalPowerFlow(net, opf_params)
                return jsonify(response) # Changed to jsonify for direct dict return
            
            if "PowerFlowPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== LOAD FLOW SIMULATION REQUESTED BY USER: {user_email} ===")
                
                frequency=_as_frequency(in_data[x]['frequency'])
                algorithm=in_data[x]['algorithm']
                calculate_voltage_angles = in_data[x]['calculate_voltage_angles']
                init = in_data[x]['initialization']
                export_python = in_data[x].get('exportPython', False)  # Export Python code flag
                rc2, rc3, rcs = pandapower_electrisim._resolve_controller_family_flags(in_data[x])

                net = pp.create_empty_network(f_hz=frequency)
           
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)   

                response_data = pandapower_electrisim.powerflow(
                    net, algorithm, calculate_voltage_angles, init, export_python, in_data, Busbars,
                    run_control_trafo2w=rc2, run_control_trafo3w=rc3, run_control_shunt=rcs,
                )  

                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data
            
            
            if "RPCAnalysisPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== RPC ANALYSIS REQUESTED BY USER: {user_email} ===")

                frequency = float(in_data[x].get('frequency', 50))
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                q_mode = in_data[x].get('q_capability_mode', 'from_rating')
                if q_mode == 'from_sgen_curve':
                    pandapower_electrisim.apply_sgen_q_capability_curves(
                        net, in_data, rpc_use_diagram_curves=True)

                rpc_params = {
                    'pcc_bus_name': in_data[x].get('pcc_bus_name'),
                    'ext_grid_name': in_data[x].get('ext_grid_name'),
                    'generator_names': in_data[x].get('generator_names', []),
                    'voltage_levels': [float(v) for v in in_data[x].get('voltage_levels', [1.0])],
                    'p_min_mw': in_data[x].get('p_min_mw', 0),
                    'p_max_mw': in_data[x].get('p_max_mw', 0),
                    'p_steps': in_data[x].get('p_steps', 10),
                    'q_capability_mode': q_mode,
                    'limit_overloads': in_data[x].get('limit_overloads', False),
                    'max_loading_percent': in_data[x].get('max_loading_percent', 100),
                    'requirements': in_data[x].get('requirements', None),
                    'uq_requirements': in_data[x].get('uq_requirements', None),
                    'verbose_iwamoto': in_data[x].get('verbose_iwamoto', False),
                    'run_control': in_data[x].get('run_control', False),
                    'grid_code_template_key': in_data[x].get('grid_code_template_key'),
                    'grid_code_template_name': in_data[x].get('grid_code_template_name'),
                    'uq_grid_code_template_key': in_data[x].get('uq_grid_code_template_key'),
                    'uq_grid_code_template_name': in_data[x].get('uq_grid_code_template_name'),
                }
                for _rpc_flag in ('run_control_trafo2w', 'run_control_trafo3w', 'run_control_shunt'):
                    if _rpc_flag in in_data[x]:
                        rpc_params[_rpc_flag] = in_data[x].get(_rpc_flag)

                use_rpc_stream = bool(in_data[x].get('rpc_stream', False))

                if use_rpc_stream:

                    def _rpc_ndjson_stream():
                        q = queue.Queue()

                        def _progress_cb(msg):
                            q.put(('p', msg))

                        def _worker():
                            try:
                                rp = {**rpc_params, '_progress_callback': _progress_cb}
                                out = pandapower_electrisim.reactive_power_capability(net, rp)
                                q.put(('d', out))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()

                        while True:
                            try:
                                kind, payload = q.get(timeout=10)
                            except queue.Empty:
                                # Heartbeat: keep the HTTP/2 stream from going idle (dev tunnels /
                                # proxies drop long-silent connections). Frontend ignores this type.
                                yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                continue
                            if kind == 'p':
                                yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                            elif kind == 'e':
                                yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                return
                            elif kind == 'd':
                                raw = payload
                                break

                        if raw is None:
                            yield json.dumps({'type': 'error', 'message': 'No RPC result'}, ensure_ascii=False) + '\n'
                            return
                        try:
                            obj = json.loads(raw)
                        except Exception:
                            yield json.dumps({'type': 'error', 'message': 'Invalid RPC JSON'}, ensure_ascii=False) + '\n'
                            return
                        if isinstance(obj, dict) and obj.get('error'):
                            yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                            return
                        yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'

                    resp = Response(
                        stream_with_context(_rpc_ndjson_stream()),
                        mimetype='application/x-ndjson'
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = pandapower_electrisim.reactive_power_capability(net, rpc_params)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "GridCodePqPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== GRID CODE COMPLIANCE (P-Q) REQUESTED BY USER: {user_email} ===")

                frequency = float(in_data[x].get('frequency', 50))
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                q_mode = in_data[x].get('q_capability_mode', 'from_rating')
                if q_mode == 'from_sgen_curve':
                    pandapower_electrisim.apply_sgen_q_capability_curves(
                        net, in_data, rpc_use_diagram_curves=True)

                pq_params = dict(in_data[x])
                use_pq_stream = bool(in_data[x].get('rpc_stream', False))

                if use_pq_stream:

                    def _pq_ndjson_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            if cancel_event.is_set():
                                raise grid_code_pq_electrisim.GridCodePqCancelled('Stopped by user')
                            q.put(('p', msg))

                        def _worker():
                            try:
                                rp = {
                                    **pq_params,
                                    '_progress_callback': _progress_cb,
                                    '_cancel_event': cancel_event,
                                }
                                out = grid_code_pq_electrisim.grid_code_pq_capability(net, rp, in_data)
                                q.put(('d', out))
                            except grid_code_pq_electrisim.GridCodePqCancelled:
                                q.put(('c', 'Stopped by user'))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()

                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    if cancel_event.is_set():
                                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                        return
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'e':
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'd':
                                    raw = payload
                                    break

                            if raw is None:
                                yield json.dumps({'type': 'error', 'message': 'No P-Q result'}, ensure_ascii=False) + '\n'
                                return
                            try:
                                obj = json.loads(raw)
                            except Exception:
                                yield json.dumps({'type': 'error', 'message': 'Invalid P-Q JSON'}, ensure_ascii=False) + '\n'
                                return
                            if isinstance(obj, dict) and obj.get('error'):
                                yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                return
                            yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                        except GeneratorExit:
                            cancel_event.set()
                            raise
                        except Exception:
                            cancel_event.set()
                            raise

                    resp = Response(
                        stream_with_context(_pq_ndjson_stream()),
                        mimetype='application/x-ndjson'
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = grid_code_pq_electrisim.grid_code_pq_capability(net, pq_params, in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "GridCodeVqPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== GRID CODE COMPLIANCE (V-Q) REQUESTED BY USER: {user_email} ===")

                frequency = float(in_data[x].get('frequency', 50))
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                q_mode = in_data[x].get('q_capability_mode', 'from_rating')
                if q_mode == 'from_sgen_curve':
                    pandapower_electrisim.apply_sgen_q_capability_curves(
                        net, in_data, rpc_use_diagram_curves=True)

                vq_params = dict(in_data[x])
                use_vq_stream = bool(in_data[x].get('rpc_stream', False))

                if use_vq_stream:

                    def _vq_ndjson_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            if cancel_event.is_set():
                                raise grid_code_vq_electrisim.GridCodeVqCancelled('Stopped by user')
                            q.put(('p', msg))

                        def _worker():
                            try:
                                rp = {
                                    **vq_params,
                                    '_progress_callback': _progress_cb,
                                    '_cancel_event': cancel_event,
                                }
                                out = grid_code_vq_electrisim.grid_code_vq_capability(net, rp, in_data)
                                q.put(('d', out))
                            except grid_code_vq_electrisim.GridCodeVqCancelled:
                                q.put(('c', 'Stopped by user'))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()

                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    if cancel_event.is_set():
                                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                        return
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'e':
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'd':
                                    raw = payload
                                    break

                            if raw is None:
                                yield json.dumps({'type': 'error', 'message': 'No V-Q result'}, ensure_ascii=False) + '\n'
                                return
                            try:
                                obj = json.loads(raw)
                            except Exception:
                                yield json.dumps({'type': 'error', 'message': 'Invalid V-Q JSON'}, ensure_ascii=False) + '\n'
                                return
                            if isinstance(obj, dict) and obj.get('error'):
                                yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                return
                            yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                        except GeneratorExit:
                            cancel_event.set()
                            raise
                        except Exception:
                            cancel_event.set()
                            raise

                    resp = Response(
                        stream_with_context(_vq_ndjson_stream()),
                        mimetype='application/x-ndjson'
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = grid_code_vq_electrisim.grid_code_vq_capability(net, vq_params, in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ShortCircuitPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')

                # At the network's frequency: an earth fault's thermal current depends on it.
                net = pp.create_empty_network(f_hz=_as_frequency(in_data[x].get('frequency', 50)))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                export_python = _coerce_export_flag(in_data[x].get('exportPython', False))
                response_data = pandapower_electrisim.shortcircuit(
                    net, in_data[x], in_data, export_python=export_python, Busbars=Busbars,
                )
                
                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ShortCircuitAnsi" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== ANSI/IEEE C37 SHORT CIRCUIT REQUESTED BY USER: {user_email} ===")

                import ansi_shortcircuit_electrisim
                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = ansi_shortcircuit_electrisim.shortcircuit_with_optional_pre_post(
                    net, in_data[x], in_data
                )

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "PoiFaultStudy" in typ:
                import poi_fault_study_electrisim

                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = poi_fault_study_electrisim.poi_fault_study(
                    net, in_data[x], in_data
                )
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "EmtStudy" in typ:
                import emt_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== EMT STUDY REQUESTED BY USER: {user_email} ===")

                net = pp.create_empty_network(f_hz=float(in_data[x].get('frequency') or 50))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = emt_electrisim.emt_study(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "AcDcOpfPandaPower" in typ:
                # The AC/DC optimal power flow with least shed (Pyomo and Ipopt), on the drawn network.
                import acdc_opf_electrisim
                net = pp.create_empty_network(f_hz=float(in_data[x].get('frequency') or 50))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = acdc_opf_electrisim.acdc_opf_study(net, in_data[x], in_data)
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "DcFaultStudy" in typ:
                import dc_fault_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== DC FAULT STUDY REQUESTED BY USER: {user_email} ===")

                net = pp.create_empty_network(f_hz=float(in_data[x].get('frequency') or 50))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = dc_fault_electrisim.dc_fault_study(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "StateEstimationPandaPower" in typ:
                import state_estimation_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== STATE ESTIMATION REQUESTED BY USER: {user_email} ===")

                net = pp.create_empty_network(f_hz=float(in_data[x].get('frequency') or 50))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = state_estimation_electrisim.state_estimation(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "ArcFlashPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== ARC FLASH REQUESTED BY USER: {user_email} ===")

                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = arcflash_electrisim.arcflash(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "MotorStartingPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== MOTOR STARTING REQUESTED BY USER: {user_email} ===")

                # Both modes get the pandapower network: the dynamic start's
                # thermal check is a load flow at its moment of largest demand.
                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = motor_starting_electrisim.motor_starting(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ParameterSweep" in typ:
                import sweep_electrisim
                return jsonify({'sweep': sweep_electrisim.run(app, in_data, x)})

            if "VoltageStabilityPandaPower" in typ:
                import voltage_stability_electrisim
                net = pp.create_empty_network(f_hz=float(in_data[x].get('frequency') or 50))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                return jsonify({'voltage_stability': voltage_stability_electrisim.study(net, in_data[x])})

            if "CriticalClearingAndes" in typ or "ContingencyBatchAndes" in typ:
                import dynamic_studies_electrisim as dyn
                if "CriticalClearingAndes" in typ:
                    return jsonify({'critical_clearing': dyn.critical_clearing(in_data, in_data[x])})
                return jsonify({'contingency_batch': dyn.contingency_batch(in_data, in_data[x])})

            if "TransientStabilityAndes" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== TRANSIENT STABILITY (ANDES) REQUESTED BY USER: {user_email} ===")
                response_data = andes_electrisim.run_tds(in_data, in_data[x])
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "EigenvalueAndes" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== EIGENVALUE ANALYSIS (ANDES) REQUESTED BY USER: {user_email} ===")
                response_data = andes_electrisim.run_eig(in_data, in_data[x])
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "ShortCircuitOpenDss" in typ:
                _drop_null_text(in_data)
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                frequency = int(in_data[x].get('frequency', 50))
                fault_type = in_data[x].get('fault', '3ph')
                export_open_dss_results = _coerce_export_flag(in_data[x].get('exportOpenDSSResults', False))
                export_commands = _coerce_export_flag(in_data[x].get('exportCommands', False))

                response_data = opendss_electrisim.shortcircuit(
                    in_data,
                    frequency=frequency,
                    fault_type=fault_type,
                    export_open_dss_results=export_open_dss_results,
                    export_commands=export_commands,
                    fault_bus_mode=in_data[x].get('fault_bus_mode', 'all'),
                    fault_bus_ids=in_data[x].get('fault_bus_ids') or [],
                    fault_bus_names=in_data[x].get('fault_bus_names') or [],
                )

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data
           
            if "DgInterconnectionOpenDss" in typ:
                _drop_null_text(in_data)
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== DG INTERCONNECTION SCREENING REQUESTED BY USER: {user_email} ===")
                response_data = opendss_electrisim.dg_interconnection_screening(in_data, in_data[x])
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "PowerFlowOpenDss" in typ:
                _drop_null_text(in_data)
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract OpenDSS parameters based on OpenDSS documentation
                # Reference: https://opendss.epri.com/PowerFlow.html
                frequency = float(in_data[x]['frequency'])  # Base frequency (Hz)
                analysis_type = in_data[x].get('analysisType', 'loadflow')
                mode = in_data[x].get('mode', 'Snapshot')  # Solution mode (Snapshot, Daily, Dutycycle, Yearly)
                algorithm = in_data[x].get('algorithm', 'Normal')  # Solution algorithm (Normal, Newton)
                loadmodel = in_data[x].get('loadmodel', 'Powerflow')  # Load model (Powerflow, Admittance)
                harmonics = in_data[x].get('harmonics', '3,5,7,11,13')
                neglect_load_y = bool(in_data[x].get('neglectLoadY', False))
                max_iterations = int(in_data[x].get('maxIterations', 100))  # Maximum iterations
                tolerance = float(in_data[x].get('tolerance', 0.0001))  # Convergence tolerance
                controlmode = in_data[x].get('controlmode', 'Static')  # Control mode (Static, Event, Time)
                export_commands = in_data[x].get('exportCommands', False)  # Export OpenDSS commands flag
                monte_carlo_number = in_data[x].get('monteCarloNumber', 100)
                monte_carlo_random = in_data[x].get('monteCarloRandom', 'Uniform')
                monte_carlo_hour = in_data[x].get('monteCarloHour')
                
                # For backwards compatibility, default to standard power flow when analysisType is missing
                if str(analysis_type).lower() == 'harmonic':
                    response_data = opendss_electrisim.harmonic_analysis(
                        in_data,
                        frequency,
                        mode,
                        algorithm,
                        loadmodel,
                        max_iterations,
                        tolerance,
                        controlmode,
                        harmonics,
                        neglect_load_y,
                        export_commands,
                        skin_effect=str(in_data[x].get('skinEffect', False)).strip().lower() in ('true', '1', 'yes'),
                        transformer_eddy_percent=in_data[x].get('transformerEddyPercent')
                    )
                else:
                    response_data = opendss_electrisim.powerflow(
                        in_data, 
                        frequency, 
                        mode,
                        algorithm, 
                        loadmodel,
                        max_iterations, 
                        tolerance, 
                        controlmode,
                        export_commands,
                        monte_carlo_number,
                        monte_carlo_random,
                        monte_carlo_hour
                    )
                
                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data
            
            if "DataCenterSiteScreeningPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                import data_center_site_screening_electrisim

                screening_params = {
                    'site_load_ids': in_data[x].get('site_load_ids', ''),
                    'mw_sizes': in_data[x].get('mw_sizes', '300,500,1000'),
                    'power_factor': in_data[x].get('power_factor', '0.95'),
                    'include_n11': in_data[x].get('include_n11', 'true'),
                    'element_type': in_data[x].get('element_type', 'all'),
                    'voltage_limits': in_data[x].get('voltage_limits', 'true'),
                    'thermal_limits': in_data[x].get('thermal_limits', 'true'),
                    'min_vm_pu': in_data[x].get('min_vm_pu', '0.95'),
                    'max_vm_pu': in_data[x].get('max_vm_pu', '1.05'),
                    'max_loading_percent': in_data[x].get('max_loading_percent', '100'),
                }
                use_stream = in_data[x].get('rpc_stream') in (True, 'true', '1', 1, 'yes')

                def _run_site_screening(progress_cb=None, cancel_event=None):
                    if progress_cb:
                        progress_cb('Building network model…')
                    net = pp.create_empty_network()
                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                    if progress_cb:
                        progress_cb('Network model ready.')
                    rp = dict(screening_params)
                    if progress_cb:
                        rp['_progress_callback'] = progress_cb
                    if cancel_event is not None:
                        rp['_cancel_event'] = cancel_event
                    return data_center_site_screening_electrisim.site_screening_analysis(net, rp)

                if use_stream:
                    def _site_ndjson_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            if cancel_event.is_set():
                                raise data_center_site_screening_electrisim.SiteScreeningCancelled('Stopped by user')
                            q.put(('p', msg))

                        def _worker():
                            try:
                                out = _run_site_screening(_progress_cb, cancel_event)
                                q.put(('d', out))
                            except data_center_site_screening_electrisim.SiteScreeningCancelled:
                                q.put(('c', 'Stopped by user'))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()
                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    if cancel_event.is_set():
                                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                        break
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                elif kind == 'd':
                                    raw = payload if isinstance(payload, str) else json.dumps(payload)
                                    try:
                                        obj = json.loads(raw)
                                    except Exception:
                                        yield json.dumps({'type': 'error', 'message': 'Invalid study JSON'}, ensure_ascii=False) + '\n'
                                        break
                                    if isinstance(obj, dict) and obj.get('error'):
                                        yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                        break
                                    yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                                    break
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    break
                                elif kind == 'e':
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                    break
                        except GeneratorExit:
                            cancel_event.set()

                    resp = Response(
                        stream_with_context(_site_ndjson_stream()),
                        mimetype='application/x-ndjson',
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = _run_site_screening()

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ContingencyAnalysisPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract contingency analysis parameters
                contingency_params = {
                    'element_type': in_data[x].get('element_type', 'line'),
                    'voltage_limits': in_data[x].get('voltage_limits', 'true'),
                    'thermal_limits': in_data[x].get('thermal_limits', 'true'),
                    'min_vm_pu': in_data[x].get('min_vm_pu', '0.95'),
                    'max_vm_pu': in_data[x].get('max_vm_pu', '1.05'),
                    'max_loading_percent': in_data[x].get('max_loading_percent', '100'),
                    'q_limits': in_data[x].get('q_limits', 'true'),
                    'keep_islands': in_data[x].get('keep_islands', 'false'),
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=_as_frequency(in_data[x].get('frequency', 50)))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run contingency analysis
                response_data = pandapower_electrisim.contingency_analysis(net, contingency_params)
                
                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ProtectionCoordinationPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== PROTECTION COORDINATION REQUESTED BY USER: {user_email} ===")

                prot_params = {
                    'fault_type': in_data[x].get('fault_type', '3ph'),
                    'case': in_data[x].get('case', 'max'),
                    'fault_location_mode': in_data[x].get('fault_location_mode', 'line'),
                    'fault_bus_id': in_data[x].get('fault_bus_id', ''),
                    'sc_line_id': in_data[x].get('sc_line_id'),
                    'sc_fraction': in_data[x].get('sc_fraction', 0.5),
                    'grading_mode': in_data[x].get('grading_mode', 'auto'),
                    'curve_type': in_data[x].get('curve_type', 'standard_inverse'),
                    'overload_factor': in_data[x].get('overload_factor', 1.25),
                    'ct_current_factor': in_data[x].get('ct_current_factor', 1.2),
                    'safety_factor': in_data[x].get('safety_factor', 1.0),
                    't_diff': in_data[x].get('t_diff', 0.3),
                    't_g': in_data[x].get('t_g', 0.5),
                    't_gg': in_data[x].get('t_gg', 0.07),
                    'tms': in_data[x].get('tms', 1.0),
                    't_grade': in_data[x].get('t_grade', 0.5),
                    'r_fault_ohm': in_data[x].get('r_fault_ohm', 0),
                    'export_results': in_data[x].get('export_results', False),
                }

                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                response_data = pandapower_electrisim.protection_coordination(net, prot_params, in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = gzip.compress(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ReliabilityElectrisim" in typ:
                # Reliability by contingency enumeration over the protection zones (reliability_electrisim):
                # the drawn network as an mgtwin Site - its operating state's Site lends the states - every
                # zone fault, stuck breaker, relay failure, maintenance overlap and failed black start priced.
                import reliability_electrisim
                p_in = in_data[x]
                numeric = ('lam_zone', 'lam_tx', 'lam_cab_km', 'p_bf', 'p_rf', 'beta_cc', 'p_vrt', 't_rep_h',
                           'restore_min', 't_maint_h', 'maint_restore_h', 'lam_bo', 'p_step', 't_man_h', 'p_cold',
                           't_cold_h', 't_rt_min', 'ups_min', 'recoverable_factor', 'storage_mwh', 'aux_shed_max_h',
                           'voll_it', 'voll_aux', 'p_forming_mw', 'p_following_mw', 'zone_kv', 'p_fc')
                rel_params = {k: float(p_in[k]) for k in numeric if str(p_in.get(k, '')).strip() not in ('', 'None')}
                if 'black_start_steps' in p_in and str(p_in['black_start_steps']).strip():
                    rel_params['black_start_steps'] = int(float(p_in['black_start_steps']))
                for k in ('dup_87', 'backup_trips_gfl', 'forming_storage_backed', 'include_maintenance', 'include_second_order'):
                    if k in p_in:
                        rel_params[k] = str(p_in[k]).strip().lower() in ('true', '1', 'yes', 'on')
                split = lambda v: [t.strip() for t in str(v or '').replace(';', ',').split(',') if t.strip()]  # noqa: E731
                if split(p_in.get('it_loads')):
                    rel_params['it_loads'] = split(p_in.get('it_loads'))
                pairs = [[t.strip() for t in grp.split('+') if t.strip()] for grp in split(p_in.get('transfer_groups'))]
                if pairs:
                    rel_params['transfer_groups'] = [grp for grp in pairs if len(grp) > 1]

                def own_inputs(text):
                    # a design's own inputs, 'storage_mwh=0.0635; black_start_steps=1; transfer_groups=A1+B1, A2+B2'
                    # (a switch: true / false; its IT loads and dual-cord pairs as in the dialog)
                    out = {}
                    for item in str(text or '').split(';'):
                        if '=' not in item:
                            continue
                        k, v = (t.strip() for t in item.split('=', 1))
                        if k == 'it_loads':
                            out[k] = [t.strip() for t in v.split(',') if t.strip()]
                        elif k == 'transfer_groups':
                            out[k] = [grp for grp in ([t.strip() for t in pair.split('+') if t.strip()]
                                                      for pair in v.split(',')) if len(grp) > 1]
                        elif k in reliability_electrisim.BOOLEAN:
                            out[k] = v.lower() in ('true', '1', 'yes', 'on')
                        elif k in reliability_electrisim.SWEEPABLE or k in ('p_forming_mw', 'p_following_mw'):
                            out[k] = int(float(v)) if k == 'black_start_steps' else float(v)
                    return out

                def numbers(text):
                    # an hourly profile pasted as numbers (24 for a day, 8760 for a year), any separators
                    return [float(t) for t in re.split(r'[\s,;]+', str(text or '').strip()) if t]

                sweep = {'param': str(p_in.get('sweep_param') or '').strip(), 'values': p_in.get('sweep_values')}
                if sweep['param'] and sweep['param'] not in reliability_electrisim.SWEEPABLE:
                    return jsonify({'error': True, 'message': f"No sweep of '{sweep['param']}'"}), 400
                try:
                    # other pages of the drawing, as designs set beside this one, and one input swept across them
                    designs = [{'name': d.get('name'), 'payload': d.get('network') or {},
                                'capex_meur': float(d.get('capex_meur') or 0), 'params': own_inputs(d.get('own_inputs'))}
                               for d in (p_in.get('designs') or []) if isinstance(d, dict)]
                    result = reliability_electrisim.study(
                        in_data, rel_params, getattr(g, 'mgtwin_site', None), getattr(g, 'mgtwin_state_id', None),
                        designs=designs, sweep=sweep, crf=float(p_in.get('crf') or 0.08),
                        capex_meur=float(p_in.get('capex_meur') or 0), title=str(p_in.get('page_name') or 'This page'),
                        mc={'years': min(10 ** 6, int(float(p_in.get('mc_years') or 0))), 'seed': int(float(p_in.get('mc_seed') or 1)),
                            'repair': 'fixed' if str(p_in.get('mc_repair')) == 'fixed' else 'exponential',
                            'recharge_h': float(p_in.get('mc_recharge_h') or 0),
                            'it_profile': numbers(p_in.get('mc_it_profile')),
                            'storage_profile': numbers(p_in.get('mc_storage_profile')),
                            # the last time-series run of this drawing, when the dialog takes its profiles from it
                            'time_series': p_in.get('mc_time_series') if isinstance(p_in.get('mc_time_series'), dict) else None})
                except (KeyError, ValueError, TypeError, StopIteration) as e:
                    return jsonify({'error': True, 'message': f'The reliability study could not read the network: '
                                    f'{type(e).__name__}: {e}'}), 400
                return jsonify(result)

            if "EconomicAnalysisPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== ECONOMIC ANALYSIS REQUESTED BY USER: {user_email} ===")
                
                # Extract economic analysis parameters
                economic_params = {
                    'frequency': _as_frequency(in_data[x].get('frequency', '50')),
                    'currency': in_data[x].get('currency', 'EUR'),
                    'algorithm': in_data[x].get('algorithm', 'nr'),
                    'calculate_voltage_angles': in_data[x].get('calculate_voltage_angles', 'auto'),
                    'init': in_data[x].get('init', 'dc'),
                    'use_generation_profile': in_data[x].get('use_generation_profile', False),
                    'time_steps': int(in_data[x].get('time_steps', 24)),
                    'lifetime_years': int(in_data[x].get('lifetime_years', 30)),
                    'calculation_mode': in_data[x].get('calculation_mode', 'full'),
                    'load_profile': in_data[x].get('load_profile', 'constant'),
                    'generation_profile': in_data[x].get('generation_profile', 'constant'),
                    'energy_price_per_mwh': in_data[x].get('energy_price_per_mwh'),
                    'energy_price_currency': in_data[x].get('energy_price_currency', 'EUR')
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=economic_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run economic analysis
                response = pandapower_electrisim.economic_analysis(net, in_data, economic_params)
                print(f"=== ECONOMIC ANALYSIS RESPONSE: total_capex={response.get('total_capex')}, total_power_losses_mw={response.get('total_power_losses_mw')}, error={response.get('error')} ===")
                return jsonify(response)
                
            if "ControllerSimulationPandaPower Parameters" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract controller simulation parameters
                controller_params = {
                    'voltage_control': in_data[x].get('voltage_control', False),
                    'tap_control': in_data[x].get('tap_control', False),
                    'discrete_tap_control': in_data[x].get('discrete_tap_control', False),
                    'continuous_tap_control': in_data[x].get('continuous_tap_control', False),
                    'frequency': _as_frequency(in_data[x].get('frequency', '50')),
                    'algorithm': in_data[x].get('algorithm', 'nr'),
                    'calculate_voltage_angles': in_data[x].get('calculate_voltage_angles', 'auto'),
                    'init': in_data[x].get('init', 'dc')
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=controller_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run controller simulation
                response = pandapower_electrisim.controller_simulation(net, controller_params)
                return jsonify(response)
                
            if "TimeSeriesSimulationPandaPower Parameters" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract time series simulation parameters
                timeseries_params = {
                    'time_steps': int(in_data[x].get('time_steps', 24)),
                    'load_profile': in_data[x].get('load_profile', 'constant'),
                    'generation_profile': in_data[x].get('generation_profile', 'constant'),
                    'profile_mode': in_data[x].get('profile_mode', 'preset'),
                    'element_profiles': in_data[x].get('element_profiles') or {},
                    'frequency': _as_frequency(in_data[x].get('frequency', '50')),
                    'algorithm': in_data[x].get('algorithm', 'nr'),
                    'calculate_voltage_angles': in_data[x].get('calculate_voltage_angles', 'auto'),
                    'init': in_data[x].get('init') or in_data[x].get('initialization') or 'auto',
                    # Seconds between steps (hourly by default) and the
                    # diagram's load profile library, with the loads that follow it.
                    'time_step_s': in_data[x].get('time_step_s'),
                    'load_profiles': in_data[x].get('load_profiles') or {},
                    'profile_repeat': in_data[x].get('profile_repeat', True),
                    'load_profile_assignments': load_profiles_electrisim.load_assignments(in_data),
                    # DC loads following the library (rack training cycles), and the microgrid's dispatch.
                    'dc_load_profile_assignments': load_profiles_electrisim.dc_load_assignments(in_data),
                    'microgrid_dispatch': in_data[x].get('microgrid_dispatch', False),
                    'sofc_tau_s': in_data[x].get('sofc_tau_s'),
                    'secondary_soc_percent': in_data[x].get('secondary_soc_percent'),
                    'secondary_restore_h': in_data[x].get('secondary_restore_h'),
                }

                # Create network
                net = pp.create_empty_network(f_hz=timeseries_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run time series simulation
                response = pandapower_electrisim.time_series_simulation(net, timeseries_params)
                return jsonify(response)
                 
        #print(net.bus)
        #print(net.shunt)
#print(net.ext_grid)    
#print(net.line))

# If no simulation type matches, return error
        seen_typs = sorted({
            _element_typ(v) for v in in_data.values() if _element_typ(v)
        })
        param_typs = [t for t in seen_typs if 'Parameters' in t or 'PandaPower' in t or 'OpenDss' in t]
        print(
            f'=== NO MATCHING SIMULATION TYPE. Parameter-like typs: {param_typs} ===',
            flush=True,
        )
        hint = ', '.join(param_typs) if param_typs else '(none)'
        return jsonify({
            'error': (
                'No valid simulation type found in request data. '
                f'Parameter types in payload: {hint}. '
                'If you just added Grid Code Compliance (V-Q), restart the Flask backend '
                'so it loads GridCodeVqPandaPower.'
            )
        })
    
    except ValueError as ve:
        # Handle validation errors (like missing bus connections)
        error_message = str(ve)
        print(f"Validation Error: {error_message}")
        return jsonify({'error': error_message}), 400
    
    except Exception as e:
        # Handle other unexpected errors
        error_message = (
            f"Server error: {str(e)} "
            f"- if this problem persists, please contact electrisim@electrisim.com for support."
        )
        print(f"Unexpected Error: {error_message}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': error_message}), 500   


def pandapower_net_to_json(net):
    """
    Convert a pandapower network to the JSON structure expected by the frontend.
    This matches the format used by insertComponentsForData in supportingFunctions.js

    pandapower 3.x DataFrames include extra columns (e.g. zone, controllable) vs the
    fixed tuple positions assumed by the frontend. Missing bus names become None and
    render as "null", so findVertexByBusId matches the same bus for every element.
    We normalize rows/columns here so import layouts resolve correctly.
    """
    import json
    import numpy as np

    def dataframe_to_list(df):
        """Convert a pandapower DataFrame to a list of lists for the frontend"""
        if df.empty:
            return []
        return df.replace({np.nan: None, pd.NA: None}).values.tolist()

    def _is_blank_name(val):
        if val is None:
            return True
        try:
            if pd.isna(val):
                return True
        except Exception:
            pass
        s = str(val).strip()
        return s == '' or s.lower() == 'none'

    def _scalar(val):
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
        except Exception:
            pass
        if hasattr(val, 'item'):
            try:
                return val.item()
            except Exception:
                pass
        return val

    def _bus_geo_xy_from_cell(val):
        """Return (x, y) from pandapower bus ``geo`` (GeoJSON Point dict or JSON string)."""
        if val is None:
            return None, None
        try:
            if pd.isna(val):
                return None, None
        except Exception:
            pass
        try:
            if isinstance(val, str):
                text = val.strip()
                if not text:
                    return None, None
                import json as _json
                val = _json.loads(text)
            if isinstance(val, dict):
                coord = val.get('coordinates')
                if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                    return float(coord[0]), float(coord[1])
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                return float(val[0]), float(val[1])
        except (TypeError, ValueError):
            return None, None
        return None, None

    # The diagram addresses buses as T.data[i], i.e. the row in this export.
    # Pandapower bus.index is often sparse (LV Schutterwald is 1..3298 with
    # gaps). Leaving those ids in from_bus/to_bus makes lines miss their busbars.
    bus_pos = {}
    bus_export_name = {}
    if hasattr(net, 'bus') and net.bus is not None and not net.bus.empty:
        _used_bus_names = set()
        for _bi, _bidx in enumerate(net.bus.index):
            _raw = net.bus.at[_bidx, 'name'] if 'name' in net.bus.columns else None
            if _is_blank_name(_raw):
                _base = f'Bus_{_bidx}'
            else:
                _base = str(_raw).strip()
            _uniq = _base
            _dup = 0
            while _uniq in _used_bus_names:
                _dup += 1
                _uniq = f'{_base}_{_dup}'
            _used_bus_names.add(_uniq)
            bus_pos[int(_bidx)] = _bi
            bus_export_name[int(_bidx)] = _uniq

    def _pos_bus(val):
        try:
            i = int(_scalar(val))
        except (TypeError, ValueError):
            return val
        return bus_pos.get(i, i)

    def export_element_rows(df):
        if df is None or getattr(df, 'empty', True):
            return []
        bus_cols = [c for c in (
            'bus', 'from_bus', 'to_bus', 'hv_bus', 'mv_bus', 'lv_bus',
        ) if c in getattr(df, 'columns', [])]
        if not bus_cols:
            return dataframe_to_list(df)
        slim = df.copy()
        for c in bus_cols:
            slim[c] = [_pos_bus(v) for v in slim[c].tolist()]
        return dataframe_to_list(slim)

    def normalize_bus_rows():
        df = net.bus
        if df.empty:
            return []
        names_out = []
        geo_x_out = []
        geo_y_out = []
        for idx in df.index:
            names_out.append(bus_export_name.get(int(idx), f'Bus_{idx}'))
            gx, gy = None, None
            if 'geo' in df.columns:
                gx, gy = _bus_geo_xy_from_cell(df.at[idx, 'geo'])
            geo_x_out.append(gx)
            geo_y_out.append(gy)
        slim = pd.DataFrame({
            'name': names_out,
            'vn_kv': df['vn_kv'].values if 'vn_kv' in df.columns else 0.0,
            'type': df['type'].values if 'type' in df.columns else 'b',
            'in_service': df['in_service'].values if 'in_service' in df.columns else True,
            'geo_x': geo_x_out,
            'geo_y': geo_y_out,
        }, index=df.index)
        return dataframe_to_list(slim)

    def normalize_ext_grid_rows():
        df = net.ext_grid
        if df.empty:
            return []
        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'ExtGrid_{idx}'
            rows.append([
                nm,
                _pos_bus(r['bus']),
                _scalar(r['vm_pu']),
                _scalar(r['va_degree']),
                _scalar(r['slack_weight']),
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
                # The importer reads the short-circuit data from here on; without
                # it every imported grid drew as an infinite 1e6 MVA source.
                *[_scalar(r.get(c)) for c in ('s_sc_max_mva', 's_sc_min_mva', 'rx_max', 'rx_min',
                                             'r0x0_max', 'x0x_max', 'r0x0_min', 'x0x_min')],
            ])
        return rows

    def normalize_gen_rows():
        df = net.gen
        if df.empty:
            return []
        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Gen_{idx}'
            rows.append([
                nm,
                _pos_bus(r['bus']),
                _scalar(r['p_mw']),
                _scalar(r['vm_pu']),
                _scalar(r['sn_mva']),
                _scalar(r['min_q_mvar']),
                _scalar(r['max_q_mvar']),
                _scalar(r['scaling']),
                bool(_scalar(r['slack'])) if 'slack' in df.columns and r.get('slack') is not None else False,
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
                float(_scalar(r['slack_weight'])) if 'slack_weight' in df.columns and r.get('slack_weight') is not None else 0.0,
                _scalar(r['type']) if r.get('type') is not None else 'async',
            ])
        return rows

    def normalize_sgen_rows():
        # The importer reads sgen rows by position. pandapower's own column order
        # has min_q_mvar / max_q_mvar after q_mvar, which shifted sn_mva, scaling,
        # in_service and type each onto the wrong field.
        df = net.sgen
        if df.empty:
            return []
        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Sgen_{idx}'
            rows.append([
                nm,
                _pos_bus(r['bus']),
                _scalar(r['p_mw']),
                _scalar(r['q_mvar']),
                _scalar(r['sn_mva']) if 'sn_mva' in df.columns else None,
                _scalar(r['scaling']) if 'scaling' in df.columns else 1.0,
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
                _scalar(r['type']) if r.get('type') is not None else 'wye',
                bool(_scalar(r['current_source'])) if r.get('current_source') is not None else True,
            ])
        return rows

    def normalize_storage_rows():
        # Importer order: name, bus, p_mw, q_mvar, sn_mva, soc_percent,
        # min_e_mwh, max_e_mwh, scaling, in_service, type. pandapower's own
        # matched it until a column was added (controllable, for the OPF),
        # which shifted in_service and type onto the wrong fields.
        df = net.storage
        if df.empty:
            return []
        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Storage_{idx}'
            rows.append([
                nm, _pos_bus(r['bus']),
                *[_scalar(r.get(c)) for c in ('p_mw', 'q_mvar', 'sn_mva', 'soc_percent',
                                              'min_e_mwh', 'max_e_mwh', 'scaling')],
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
                _scalar(r.get('type')),
            ])
        return rows

    def normalize_shunt_rows():
        # Importer order: bus, name, q_mvar, p_mw, vn_kv, step, max_step,
        # in_service. pandapower 3.x puts its characteristic-table columns
        # before in_service.
        df = net.shunt
        if df.empty:
            return []
        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Shunt_{idx}'
            rows.append([
                _pos_bus(r['bus']),
                nm,
                _scalar(r['q_mvar']),
                _scalar(r['p_mw']),
                _scalar(r['vn_kv']),
                _scalar(r['step']),
                _scalar(r['max_step']),
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
            ])
        return rows

    def build_electrisim_import_sidecar():
        """Extra SC / breaker fields keyed by element name for frontend import."""
        sidecar = {'switch': {}, 'gen': {}, 'sgen': {}, 'storage': {}, 'trafo': {},
                   'trafo3w': {}, 'line': {}, 'ext_grid': {}, 'bus': {}, 'shunt': {}}
        # A harmonic filter's tuning: its rated Mvar, order, type and quality, on its Capacitor.
        if hasattr(net, 'shunt') and not net.shunt.empty and 'electrisim_filter_order' in net.shunt.columns:
            for idx, r in net.shunt.iterrows():
                if _scalar(r.get('electrisim_filter_order')):
                    nm = r.get('name', f'Shunt_{idx}')
                    if _is_blank_name(nm):
                        nm = f'Shunt_{idx}'
                    sidecar['shunt'][str(nm)] = {
                        'q_mvar': _scalar(r.get('electrisim_filter_rated_q_mvar')),
                        'filter_order': _scalar(r.get('electrisim_filter_order')),
                        'filter_type': _scalar(r.get('electrisim_filter_type')),
                        'filter_q': _scalar(r.get('electrisim_filter_quality')),
                    }

        def opf_fields(table, idx, r, columns):
            # What an optimal power flow reads beyond the load-flow rows: the
            # dispatch limits, and the price as the canvas names it.
            out = {c: _scalar(r.get(c)) for c in columns}
            if 'controllable' in out and out['controllable'] is not None:
                out['controllable'] = 'true' if bool(out['controllable']) else 'false'
            pc = getattr(net, 'poly_cost', None)
            if pc is not None and not pc.empty:
                rows = pc[(pc['et'] == table) & (pc['element'] == idx)]
                if len(rows):
                    out['opf_marginal_cost_eur_per_mwh'] = _scalar(rows.iloc[0]['cp1_eur_per_mw'])
                    out['opf_cp2_eur_per_mw2'] = _scalar(rows.iloc[0]['cp2_eur_per_mw2'])
            return out

        opf_pq = ('controllable', 'min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar')
        if hasattr(net, 'switch') and net.switch is not None and not net.switch.empty:
            for idx, r in net.switch.iterrows():
                nm = r.get('name', f'Switch_{idx}')
                if _is_blank_name(nm):
                    nm = f'Switch_{idx}'
                sidecar['switch'][str(nm)] = {
                    'interrupting_rating_ka': _scalar(r.get('interrupting_rating_ka')),
                    'momentary_rating_ka': _scalar(r.get('momentary_rating_ka')),
                    'in_ka': _scalar(r.get('in_ka')),
                    'type': _scalar(r.get('type')),
                    'ansi_device_class': _scalar(r.get('ansi_device_class')),
                    # Its Protection tab, as a spec gives it (electrisim_sld): the drawing kept the defaults.
                    'protection': {c: _scalar(r.get(c)) for c in electrisim_sld.SWITCH_PROTECTION_FIELDS
                                   if c in net.switch.columns and _scalar(r.get(c)) is not None},
                }
        if hasattr(net, 'gen') and not net.gen.empty:
            for idx, r in net.gen.iterrows():
                nm = r.get('name', f'Gen_{idx}')
                if _is_blank_name(nm):
                    nm = f'Gen_{idx}'
                sidecar['gen'][str(nm)] = {
                    'vn_kv': _scalar(r.get('vn_kv')),
                    'xdss_pu': _scalar(r.get('xdss_pu')),
                    'rdss_ohm': _scalar(r.get('rdss_ohm')),
                    'rdss_pu': _scalar(r.get('rdss_pu')),
                    'cos_phi': _scalar(r.get('cos_phi')),
                    **opf_fields('gen', idx, r, opf_pq),
                    # Its Dynamics tab, as a spec gives it (electrisim_sld): the drawing kept the defaults.
                    **{c: _scalar(r.get(c)) for c in net.gen.columns if str(c).startswith('dyn_')},
                }
        if hasattr(net, 'sgen') and not net.sgen.empty:
            for idx, r in net.sgen.iterrows():
                nm = r.get('name', f'Sgen_{idx}')
                if _is_blank_name(nm):
                    nm = f'Sgen_{idx}'
                sidecar['sgen'][str(nm)] = {
                    'generator_type': _scalar(r.get('generator_type')),
                    'max_ik_ka': _scalar(r.get('max_ik_ka')),
                    'rx': _scalar(r.get('rx')),
                    'k': _scalar(r.get('k')),
                    'current_source': _scalar(r.get('current_source')),
                    'lrc_pu': _scalar(r.get('lrc_pu')),
                    **opf_fields('sgen', idx, r, opf_pq),
                }
        if hasattr(net, 'storage') and not net.storage.empty:
            for idx, r in net.storage.iterrows():
                nm = r.get('name', f'Storage_{idx}')
                if _is_blank_name(nm):
                    nm = f'Storage_{idx}'
                sidecar['storage'][str(nm)] = {
                    'max_ik_ka': _scalar(r.get('max_ik_ka')),
                    'rx': _scalar(r.get('rx')),
                    'current_source': _scalar(r.get('current_source')),
                    **opf_fields('storage', idx, r, ('controllable',)),
                }
        if hasattr(net, 'ext_grid') and not net.ext_grid.empty:
            for idx, r in net.ext_grid.iterrows():
                nm = r.get('name', f'ExtGrid_{idx}')
                if _is_blank_name(nm):
                    nm = f'ExtGrid_{idx}'
                sidecar['ext_grid'][str(nm)] = opf_fields('ext_grid', idx, r, ('min_p_mw', 'max_p_mw'))
        if not net.bus.empty:
            for idx, r in net.bus.iterrows():
                sidecar['bus'][str(bus_export_name.get(int(idx), f'Bus_{idx}'))] = {
                    k: _scalar(r.get(k)) for k in ('min_vm_pu', 'max_vm_pu')
                }
        if hasattr(net, 'trafo') and not net.trafo.empty:
            for idx, r in net.trafo.iterrows():
                nm = r.get('name', f'Trafo_{idx}')
                if _is_blank_name(nm):
                    nm = f'Trafo_{idx}'
                sidecar['trafo'][str(nm)] = {
                    'vector_group': _scalar(r.get('vector_group')),
                    'vk0_percent': _scalar(r.get('vk0_percent')),
                    'vkr0_percent': _scalar(r.get('vkr0_percent')),
                    'rn_ohm': _scalar(r.get('rn_ohm')),
                    'xn_ohm': _scalar(r.get('xn_ohm')),
                    'mag0_percent': _scalar(r.get('mag0_percent')),
                    'mag0_rx': _scalar(r.get('mag0_rx')),
                    'si0_hv_partial': _scalar(r.get('si0_hv_partial')),
                }
        # Zero sequence the row formats have no place for: without it a
        # single-phase fault on the drawing used the canvas placeholders.
        if hasattr(net, 'trafo3w') and not net.trafo3w.empty:
            for idx, r in net.trafo3w.iterrows():
                nm = r.get('name', f'Trafo3w_{idx}')
                if _is_blank_name(nm):
                    nm = f'Trafo3w_{idx}'
                sidecar['trafo3w'][str(nm)] = {
                    k: _scalar(r.get(k)) for k in (
                        'vector_group', 'vk0_hv_percent', 'vk0_mv_percent', 'vk0_lv_percent',
                        'vkr0_hv_percent', 'vkr0_mv_percent', 'vkr0_lv_percent')
                }
        if hasattr(net, 'line') and not net.line.empty:
            for idx, r in net.line.iterrows():
                nm = r.get('name', f'Line_{idx}')
                if _is_blank_name(nm):
                    nm = f'Line_{idx}'
                sidecar['line'][str(nm)] = {
                    k: _scalar(r.get(k)) for k in ('r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km',
                                                   'endtemp_degree')
                }
        return sidecar

    def normalize_load_rows():
        df = net.load
        if df.empty:
            return []
        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Load_{idx}'
            cz = None
            if 'const_z_percent' in df.columns:
                cz = _scalar(r['const_z_percent'])
            elif 'const_z_p_percent' in df.columns:
                cz = _scalar(r['const_z_p_percent'])
            ci = None
            if 'const_i_percent' in df.columns:
                ci = _scalar(r['const_i_percent'])
            elif 'const_i_p_percent' in df.columns:
                ci = _scalar(r['const_i_p_percent'])
            rows.append([
                nm,
                _pos_bus(r['bus']),
                _scalar(r['p_mw']),
                _scalar(r['q_mvar']),
                cz,
                ci,
                _scalar(r['sn_mva']),
                _scalar(r['scaling']),
                _scalar(r['type']) if r.get('type') is not None else 'wye',
            ])
        return rows

    def normalize_trafo_rows():
        df = net.trafo
        if df.empty:
            return []
        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Trafo_{idx}'
            tap_phase = False
            if 'tap_phase_shifter' in df.columns and r.get('tap_phase_shifter') is not None:
                tap_phase = bool(_scalar(r['tap_phase_shifter']))
            rows.append([
                nm,
                _scalar(r['std_type']),
                _pos_bus(r['hv_bus']),
                _pos_bus(r['lv_bus']),
                _scalar(r['sn_mva']),
                _scalar(r['vn_hv_kv']),
                _scalar(r['vn_lv_kv']),
                _scalar(r['vk_percent']),
                _scalar(r['vkr_percent']),
                _scalar(r['pfe_kw']),
                _scalar(r['i0_percent']),
                _scalar(r['shift_degree']),
                _scalar(r['tap_side']),
                _scalar(r['tap_neutral']),
                _scalar(r['tap_min']),
                _scalar(r['tap_max']),
                _scalar(r['tap_step_percent']),
                _scalar(r['tap_step_degree']),
                _scalar(r['tap_pos']),
                tap_phase,
                _scalar(r['parallel']),
                _scalar(r['df']),
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
            ])
        return rows

    def normalize_trafo3w_rows():
        """
        Rows in the fixed order insertComponentsForData destructures.

        pandapower 3.x put shift_lv_degree straight after shift_mv_degree, and the
        importer has no slot for it, so exporting the DataFrame as-is shifted
        every later field by one: the tap settings stored on the drawn
        transformer were each read from the column before (tap_side from
        shift_lv_degree, tap_neutral from tap_side, ...). shift_lv_degree has no
        place in the importer's row and is dropped here.
        """
        df = net.trafo3w
        if df.empty:
            return []

        def col(r, name):
            return _scalar(r[name]) if name in df.columns else None

        rows = []
        for idx in df.index:
            r = df.loc[idx]
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Trafo3w_{idx}'
            in_service = col(r, 'in_service')
            rows.append([
                nm,
                col(r, 'std_type'),
                _pos_bus(r['hv_bus']),
                _pos_bus(r['mv_bus']),
                _pos_bus(r['lv_bus']),
                col(r, 'sn_hv_mva'), col(r, 'sn_mv_mva'), col(r, 'sn_lv_mva'),
                col(r, 'vn_hv_kv'), col(r, 'vn_mv_kv'), col(r, 'vn_lv_kv'),
                col(r, 'vk_hv_percent'), col(r, 'vk_mv_percent'), col(r, 'vk_lv_percent'),
                col(r, 'vkr_hv_percent'), col(r, 'vkr_mv_percent'), col(r, 'vkr_lv_percent'),
                col(r, 'pfe_kw'),
                col(r, 'i0_percent'),
                col(r, 'shift_mv_degree'),
                col(r, 'tap_side'),
                col(r, 'tap_neutral'),
                col(r, 'tap_min'),
                col(r, 'tap_max'),
                col(r, 'tap_step_percent'),
                col(r, 'tap_step_degree'),
                col(r, 'tap_pos'),
                bool(col(r, 'tap_at_star_point')),
                bool(in_service) if in_service is not None else True,
            ])
        return rows

    line_cols = [
        'name', 'std_type', 'from_bus', 'to_bus', 'length_km', 'r_ohm_per_km',
        'x_ohm_per_km', 'c_nf_per_km', 'g_us_per_km', 'max_i_ka', 'df',
        'parallel', 'type', 'in_service',
    ]

    def normalize_line_rows():
        df = net.line
        if df.empty:
            return []
        slim = df[[c for c in line_cols if c in df.columns]].copy()
        for idx in slim.index:
            if _is_blank_name(slim.at[idx, 'name']):
                slim.at[idx, 'name'] = f'Line_{idx}'
        return export_element_rows(slim)

    def normalize_switch_rows():
        """Export pandapower switches for Electrisim import (protection coordination).

        Each row: [name, bus_name, element_name, et, closed, type, z_ohm, in_ka]
        bus_name / element_name match XML ``name`` on imported buses / lines / trafos.
        """
        if not hasattr(net, 'switch') or net.switch is None or getattr(net.switch, 'empty', True):
            return []
        rows = []
        for idx in net.switch.index:
            r = net.switch.loc[idx]
            nm = r['name'] if 'name' in net.switch.columns else None
            if _is_blank_name(nm):
                nm = f'Switch_{idx}'
            bus_i = int(_scalar(r['bus']))
            bus_nm = bus_export_name.get(bus_i)
            if _is_blank_name(bus_nm):
                bus_nm = f'Bus_{bus_i}'
            et = _scalar(r['et']) if 'et' in net.switch.columns else 'l'
            if et is None or str(et).strip() == '':
                et = 'l'
            et = str(et)
            el_i = int(_scalar(r['element']))
            elem_nm = None
            try:
                if et == 'l' and not net.line.empty and el_i in net.line.index:
                    elem_nm = net.line.at[el_i, 'name']
                elif et == 't' and not net.trafo.empty and el_i in net.trafo.index:
                    elem_nm = net.trafo.at[el_i, 'name']
                elif et == 't3' and hasattr(net, 'trafo3w') and not net.trafo3w.empty and el_i in net.trafo3w.index:
                    elem_nm = net.trafo3w.at[el_i, 'name']
                elif et == 'b':
                    elem_nm = bus_export_name.get(el_i)
            except Exception:
                elem_nm = None
            if _is_blank_name(elem_nm):
                elem_nm = str(el_i)
            closed = True
            if 'closed' in net.switch.columns and r.get('closed') is not None:
                closed = bool(_scalar(r['closed']))
            sw_type = _scalar(r['type']) if 'type' in net.switch.columns and r.get('type') is not None else 'CB'
            zohm = _scalar(r['z_ohm']) if 'z_ohm' in net.switch.columns else 0.0
            inka = _scalar(r['in_ka']) if 'in_ka' in net.switch.columns else float('nan')
            rows.append([nm, bus_nm, elem_nm, et, closed, sw_type, zohm, inka])
        return rows

    model = {
        "_object": {
            "bus": {
                "_object": json.dumps({
                    "data": normalize_bus_rows()
                })
            },
            "line": {
                "_object": json.dumps({
                    "data": normalize_line_rows()
                })
            },
            "switch": {
                "_object": json.dumps({
                    "data": normalize_switch_rows()
                })
            },
            "ext_grid": {
                "_object": json.dumps({
                    "data": normalize_ext_grid_rows()
                })
            },
            "gen": {
                "_object": json.dumps({
                    "data": normalize_gen_rows()
                })
            },
            "sgen": {
                "_object": json.dumps({
                    "data": normalize_sgen_rows() if hasattr(net, 'sgen') else []
                })
            },
            "asymmetric_sgen": {
                "_object": json.dumps({
                    "data": export_element_rows(net.asymmetric_sgen) if hasattr(net, 'asymmetric_sgen') and not net.asymmetric_sgen.empty else []
                })
            },
            "trafo": {
                "_object": json.dumps({
                    "data": normalize_trafo_rows()
                })
            },
            "trafo3w": {
                "_object": json.dumps({
                    "data": normalize_trafo3w_rows() if hasattr(net, 'trafo3w') else []
                })
            },
            "shunt": {
                "_object": json.dumps({
                    "data": normalize_shunt_rows() if hasattr(net, 'shunt') else []
                })
            },
            "load": {
                "_object": json.dumps({
                    "data": normalize_load_rows()
                })
            },
            "asymmetric_load": {
                "_object": json.dumps({
                    "data": export_element_rows(net.asymmetric_load) if hasattr(net, 'asymmetric_load') and not net.asymmetric_load.empty else []
                })
            },
            "impedance": {
                "_object": json.dumps({
                    "data": export_element_rows(net.impedance) if hasattr(net, 'impedance') and not net.impedance.empty else []
                })
            },
            "ward": {
                "_object": json.dumps({
                    "data": export_element_rows(net.ward) if hasattr(net, 'ward') and not net.ward.empty else []
                })
            },
            "xward": {
                "_object": json.dumps({
                    "data": export_element_rows(net.xward) if hasattr(net, 'xward') and not net.xward.empty else []
                })
            },
            "motor": {
                "_object": json.dumps({
                    "data": export_element_rows(net.motor) if hasattr(net, 'motor') and not net.motor.empty else []
                })
            },
            "storage": {
                "_object": json.dumps({
                    "data": normalize_storage_rows() if hasattr(net, 'storage') else []
                })
            },
            "svc": {
                "_object": json.dumps({
                    "data": export_element_rows(net.svc) if hasattr(net, 'svc') and not net.svc.empty else []
                })
            },
            "tcsc": {
                "_object": json.dumps({
                    "data": export_element_rows(net.tcsc) if hasattr(net, 'tcsc') and not net.tcsc.empty else []
                })
            },
            "dcline": {
                "_object": json.dumps({
                    "data": export_element_rows(net.dcline) if hasattr(net, 'dcline') and not net.dcline.empty else []
                })
            },
            "electrisim_import_sidecar": {
                "_object": json.dumps(build_electrisim_import_sidecar())
            },
            "user_friendly_names": {
                "_object": json.dumps(getattr(net, 'user_friendly_names', {}) or {})
            },
        }
    }

    return json.dumps(model)


@app.route('/mgtwin/states', methods=['POST'])
def mgtwin_states():
    """
    A Site's operating states, for the state selector: {"site": <Site>} -> {"states": [{id, description,
    grid_connected, sources, open_switches, closed_switches, load_factors, settings_group}]}.
    """
    body = request.get_json(force=True, silent=True) or {}
    site = body.get('site')
    if not isinstance(site, dict) or not isinstance(site.get('islands'), list):
        return jsonify({'error': True, 'message': "Send {'site': <mgtwin Site>} with its 'islands' (operating states)."}), 400
    return jsonify({'site_id': site.get('id'), 'states': [
        {'id': i.get('id'), 'description': i.get('description', ''), 'grid_connected': bool(i.get('grid_connected')),
         'sources': len(i.get('energized_source_ids') or []), 'open_switches': i.get('open_switches') or [],
         'closed_switches': i.get('closed_switches') or [], 'load_factors': i.get('load_factors') or {},
         'settings_group': i.get('settings_group', 'A')} for i in site['islands']]})


@app.route('/mgtwin/site', methods=['POST'])
def mgtwin_site():
    """
    The drawn diagram as an mgtwin Site: {"diagram": <payload>, "site_id"?, "s_base_mva"?, "template"?: <Site>} ->
    the Site. A template - a Site of the same network - lends its states, relays and what a diagram cannot hold.
    """
    from mgtwin_site_io import payload_to_site
    body = request.get_json(force=True, silent=True) or {}
    diagram = body.get('diagram')
    if not isinstance(diagram, dict):
        return jsonify({'error': True, 'message': "Send {'diagram': <the diagram payload>}."}), 400
    try:
        site = payload_to_site(diagram, str(body.get('site_id') or 'DRAWN'), float(body.get('s_base_mva') or 50.0),
                               template=body.get('template'))
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({'error': True, 'message': f'The diagram could not be read as a Site: {type(e).__name__}: {e}'}), 400
    return jsonify(site)


@app.route('/mgtwin/check', methods=['POST'])
def mgtwin_check_design():
    """
    Check design: the drawn network through mgtwin's gates - {"diagram": <payload>, "site_id"?, "s_base_mva"?,
    "template"?: <Site>} -> {counts, by_gate, findings (FAIL and WARN), states}. The template lends the states and
    relays the gates screen.
    """
    import mgtwin_check
    if not mgtwin_check.available():
        return jsonify({'error': True, 'message': 'mgtwin is not installed on this server (requirements-mgtwin.txt).'}), 501
    body = request.get_json(force=True, silent=True) or {}
    diagram = body.get('diagram')
    if not isinstance(diagram, dict):
        return jsonify({'error': True, 'message': "Send {'diagram': <the diagram payload>}."}), 400
    try:
        out = mgtwin_check.check_design(diagram, str(body.get('site_id') or 'DRAWN'),
                                        float(body.get('s_base_mva') or 50.0), template=body.get('template'))
    except Exception as e:   # noqa: BLE001 - a Site the twin refuses: say why
        return jsonify({'error': True, 'message': f'The design could not be checked: {type(e).__name__}: {e}'}), 400
    return jsonify(out)


@app.route('/mgtwin/protection', methods=['POST'])
def mgtwin_protection():
    """
    The Site's relay settings as the drawn breakers' protection fields: {"site": <Site>, "group"?: "A",
    "fault_type"?: "3ph" | "1ph"} -> {"group", "switches": {breaker id: {field: value}}, "fields": [the fields a
    breaker's protection is made of], "notes"}. For a relay with phase and earth elements, "1ph" carries the earth one
    (mgtwin_site_io.protection_settings); the drawing applies them to the breakers it has.
    """
    from mgtwin_site_io import PROTECTION_FIELDS, protection_settings
    body = request.get_json(force=True, silent=True) or {}
    site = body.get('site')
    if not isinstance(site, dict) or not isinstance(site.get('relays'), list) or not site['relays']:
        return jsonify({'error': True, 'message': "Send {'site': <mgtwin Site>} with its 'relays' and their settings."}), 400
    group = str(body.get('group') or 'A')
    fault_type = body.get('fault_type') if body.get('fault_type') in ('3ph', '1ph') else None
    try:
        switches, notes = protection_settings(site, group, fault_type)
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({'error': True, 'message': f'The Site\'s relays could not be read: {type(e).__name__}: {e}'}), 400
    unset = sorted(sw for sw, f in switches.items() if f.get('protection_type') == 'none')
    if len(unset) == len(switches):
        notes.append('no relay in this Site has a setting yet: every breaker would get no protection')
    return jsonify({'group': group, 'fault_type': fault_type, 'switches': switches, 'fields': list(PROTECTION_FIELDS),
                    'notes': notes})


@app.route('/import-pandapower', methods=['POST'])
def import_pandapower():
    """
    Accepts a Pandapower .py script, executes it to build `net`,
    and returns the network as JSON (the structure expected by insertComponentsForData).
    """
    # Disabled: exec() of request-supplied Python on a public endpoint.
    # Set ELECTRISIM_ALLOW_SCRIPT_IMPORT=1 only on a trusted, isolated host.
    if os.getenv('ELECTRISIM_ALLOW_SCRIPT_IMPORT') != '1':
        return jsonify({'error': 'Pandapower script import is disabled on this server.'}), 403

    payload = request.get_json(force=True)
    code = payload.get('content', '')

    if not code:
        return jsonify({'error': 'Empty file content'}), 400

    import pandapower as pp
    import sys
    import io

    # Simple execution environment – assumes the script defines a variable `net`
    global_env = {'pp': pp}
    local_env = {}

    try:
        # Capture stdout to suppress print statements from the uploaded script
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        try:
            exec(code, global_env, local_env)
        except (UserWarning, Exception) as run_err:
            # Power flow may fail (no reference bus, zero impedance, etc.) - for import we only need the net structure
            net = local_env.get('net') or global_env.get('net')
            if net is not None:
                # Import does not require power flow results; use net topology anyway
                pass
            else:
                raise run_err
        finally:
            sys.stdout = old_stdout
        
        net = local_env.get('net') or global_env.get('net')
        if net is None:
            return jsonify({'error': 'No variable named `net` found in Python file'}), 400

        # Convert pandapower net to the JSON structure the frontend expects
        model_json = pandapower_net_to_json(net)
        # Return as plain JSON string (frontend will JSON.parse it)
        return model_json, 200, {'Content-Type': 'application/json'}
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in import_pandapower: {error_details}")
        return jsonify({'error': str(e), 'details': error_details}), 400


@app.route('/build-model', methods=['POST'])
def build_model():
    """
    Build a network from a declarative single-line-diagram spec and return the
    model JSON the canvas consumes.

    This is the structured counterpart to /import-pandapower. That route takes a
    Python script and exec()s it, which is why it is disabled by default; this
    one takes data and validates it field by field, so it is safe to leave on.
    """
    payload = request.get_json(force=True, silent=True)
    if not isinstance(payload, dict):
        return jsonify({'error': 'Request body must be a JSON object holding the spec.'}), 400

    # Accept either {"spec": {...}, options} or the spec itself.
    wrapped = isinstance(payload.get('spec'), dict)
    spec = payload['spec'] if wrapped else payload
    options = payload if wrapped else {}

    try:
        net, report = electrisim_sld.build_network(spec)
    except electrisim_sld.SpecError as exc:
        # Every problem at once: the caller is usually generating the spec and
        # can fix them in one pass rather than one round trip each.
        return jsonify({
            'error': 'The spec could not be built.',
            'problems': exc.problems,
        }), 400
    except Exception as exc:  # pragma: no cover - unexpected pandapower failure
        return jsonify({'error': f'Could not build the network: {exc}'}), 400

    body = {'report': report}
    if options.get('include_model', True):
        # Serialised before solving, so result tables never reach the diagram.
        body['model'] = pandapower_net_to_json(net)
        layer = electrisim_sld.electrisim_elements(net)
        if layer:
            # The DC and microgrid layer is Electrisim's, not pandapower's: drawn by its own routine.
            model = json.loads(body['model'])
            model['_object']['electrisim_elements'] = {'_object': json.dumps(layer)}
            body['model'] = json.dumps(model)
    if options.get('run_power_flow'):
        def _limit(key, default):
            try:
                return float(options.get(key, default))
            except (TypeError, ValueError):
                return default
        body['power_flow'] = electrisim_sld.solve(
            net,
            vm_min_pu=_limit('vm_min_pu', 0.95),
            vm_max_pu=_limit('vm_max_pu', 1.05),
            max_loading_percent=_limit('max_loading_percent', 100.0),
        )
    return jsonify(body), 200


def _infer_opendss_voltage_bases(dss, dss_text=''):
    """Collect line-to-line voltage levels (kV) for OpenDSS calcv from equipment."""
    import re
    import math

    levels = set()
    for vname in dss.Vsources.AllNames() or []:
        try:
            dss.Vsources.Name(vname)
            levels.add(float(dss.Vsources.BasekV()))
        except (TypeError, ValueError):
            pass
    for tname in dss.Transformers.AllNames() or []:
        try:
            dss.Transformers.Name(tname)
            for wdg in (1, 2, 3):
                try:
                    dss.Transformers.Wdg(wdg)
                    kv = float(dss.Transformers.kV())
                    if kv > 0:
                        levels.add(kv)
                except Exception:
                    break
        except (TypeError, ValueError):
            pass
    for pname in dss.PVsystems.AllNames() or []:
        try:
            dss.Circuit.SetActiveClass('PVSystem')
            dss.ActiveClass.Name(pname)
            kv = float(dss.Properties.Value('kV'))
            if kv > 0:
                levels.add(kv)
        except (TypeError, ValueError):
            pass
    m = re.search(r'voltagebases\s*=\s*\[([^\]]+)\]', dss_text, re.IGNORECASE)
    if m:
        for part in m.group(1).split(','):
            try:
                levels.add(float(part.strip()))
            except ValueError:
                pass
    positive = sorted((v for v in levels if v > 0), reverse=True)
    return positive


def _bus_voltages_from_equipment(dss, bus_names):
    """Map each bus to line-to-line kV from Vsource, transformer windings, and PV kV."""
    canon = {b.lower(): b for b in bus_names}
    vn = {}

    def set_vn(bus_raw, kv_ll):
        key = bus_raw.split('.')[0]
        c = canon.get(key.lower())
        if c is None:
            return
        prev = vn.get(c)
        if prev is None or kv_ll > prev:
            vn[c] = kv_ll

    for vname in dss.Vsources.AllNames() or []:
        try:
            dss.Circuit.SetActiveElement(f'Vsource.{vname}')
            bus_raw = dss.CktElement.BusNames()[0]
            dss.Vsources.Name(vname)
            set_vn(bus_raw, float(dss.Vsources.BasekV()))
        except (TypeError, ValueError, IndexError):
            pass

    for tname in dss.Transformers.AllNames() or []:
        try:
            dss.Circuit.SetActiveElement(f'Transformer.{tname}')
            buses = [b.split('.')[0] for b in dss.CktElement.BusNames()]
            dss.Transformers.Name(tname)
            kvs = []
            for wdg in (1, 2, 3):
                try:
                    dss.Transformers.Wdg(wdg)
                    kvs.append(float(dss.Transformers.kV()))
                except Exception:
                    break
            for bus, kv in zip(buses, kvs):
                set_vn(bus, kv)
        except (TypeError, ValueError, IndexError):
            pass

    for pname in dss.PVsystems.AllNames() or []:
        try:
            dss.Circuit.SetActiveClass('PVSystem')
            dss.ActiveClass.Name(pname)
            kv = float(dss.Properties.Value('kV'))
            dss.Circuit.SetActiveElement(f'PVSystem.{pname}')
            set_vn(dss.CktElement.BusNames()[0], kv)
        except (TypeError, ValueError, IndexError):
            pass

    return vn


@app.route('/import-opendss', methods=['POST'])
def import_opendss():
    """
    Accepts an OpenDSS .dss text, builds a model, and returns
    a JSON structure compatible with insertComponentsForData.
    NOTE: this is a minimal implementation focused on buses and lines;
    you can extend it to cover more element types as needed. 
    """
    payload = request.get_json(force=True)
    dss_text = payload.get('content', '')

    if not dss_text:
        return jsonify({'error': 'Empty file content'}), 400

    try:
        import tempfile
        import opendssdirect as dss
        import json as _json
        import os
        import re

        # Inject TCR_PU and HVDC_PU spectrum definitions if referenced but not defined
        dss_text_to_use = dss_text
        needs_tcr = bool(re.search(r'spectrum\s*=\s*TCR_PU', dss_text, re.IGNORECASE))
        needs_hvdc = bool(re.search(r'spectrum\s*=\s*HVDC_PU', dss_text, re.IGNORECASE))
        has_tcr = bool(re.search(r'New\s+Spectrum\.TCR_PU\b', dss_text, re.IGNORECASE))
        has_hvdc = bool(re.search(r'New\s+Spectrum\.HVDC_PU\b', dss_text, re.IGNORECASE))
        if (needs_tcr and not has_tcr) or (needs_hvdc and not has_hvdc):
            inj = []
            if needs_tcr and not has_tcr:
                cmd = opendss_electrisim._spectrum_dss_from_csv('TCR_PU', opendss_electrisim.SPECTRUM_TCR_PU_CSV)
                if cmd:
                    inj.append('! Injected TCR_PU spectrum (IEEE benchmark)')
                    inj.append(cmd)
            if needs_hvdc and not has_hvdc:
                cmd = opendss_electrisim._spectrum_dss_from_csv('HVDC_PU', opendss_electrisim.SPECTRUM_HVDC_PU_CSV)
                if cmd:
                    inj.append('! Injected HVDC_PU spectrum (IEEE benchmark)')
                    inj.append(cmd)
            if inj:
                # Insert after first "Clear" so spectra exist before Loads
                inj_block = '\n'.join(inj) + '\n\n'
                if re.match(r'^\s*Clear\s*$', dss_text, re.MULTILINE | re.IGNORECASE):
                    dss_text_to_use = re.sub(r'^(\s*Clear\s*)$', r'\1\n\n' + inj_block, dss_text, count=1, flags=re.MULTILINE | re.IGNORECASE)
                else:
                    dss_text_to_use = inj_block + dss_text

        # Create temp file without auto-delete (Windows issue)
        fd, temp_path = tempfile.mkstemp(suffix='.dss', text=True)
        try:
            # Write the DSS content
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(dss_text_to_use)
            
            # Now load it in OpenDSS
            dss.Text.Command("Clear")
            dss.Text.Command(f"Redirect \"{temp_path}\"")

            # Assign per-bus kV bases (HV + LV) before reading bus nominal voltages
            vb_list = _infer_opendss_voltage_bases(dss, dss_text_to_use)
            if vb_list:
                dss.Text.Command('set voltagebases=[' + ','.join(str(v) for v in vb_list) + ']')
            dss.Text.Command('calcv')
            dss.Solution.Solve()

            # Build a complete model JSON with all OpenDSS elements
            import math
            bus_names = dss.Circuit.AllBusNames()
            equip_vn = _bus_voltages_from_equipment(dss, bus_names)
            buses = []
            for idx, bname in enumerate(bus_names):
                dss.Circuit.SetActiveBus(bname)
                kv_base = dss.Bus.kVBase()
                # OpenDSS kVBase is line-to-neutral; Electrisim vn_kv expects line-to-line (pandapower convention)
                vn_kv_ll = float(kv_base) * math.sqrt(3) if kv_base is not None else 0.0
                if bname in equip_vn:
                    vn_kv_ll = equip_vn[bname]
                buses.append([bname, vn_kv_ll, "b", True])

            # Lines
            line_names = dss.Lines.AllNames()
            lines = []
            if line_names:
                for lname in line_names:
                    dss.Lines.Name(lname)
                    bus1 = dss.Lines.Bus1()
                    bus2 = dss.Lines.Bus2()
                    length = dss.Lines.Length()
                    r1 = dss.Lines.R1()
                    x1 = dss.Lines.X1()
                    c1 = dss.Lines.C1()
                    # Map OpenDSS fields into something close to the pandapower "line" table layout
                    # [name, std_type, from_bus, to_bus, length_km, r_ohm_per_km, x_ohm_per_km, c_nf_per_km, g_us_per_km, max_i_ka, df, parallel, type, in_service]
                    try:
                        from_idx = bus_names.index(bus1.split('.')[0])
                        to_idx = bus_names.index(bus2.split('.')[0])
                    except ValueError:
                        # Skip lines whose buses are not found
                        continue
                    length_km = float(length)
                    r_ohm_per_km = float(r1)
                    x_ohm_per_km = float(x1)
                    c_nf_per_km = float(c1)
                    line_row = [
                        lname,           # name
                        "",              # std_type
                        from_idx,        # from_bus index
                        to_idx,          # to_bus index
                        length_km,
                        r_ohm_per_km,
                        x_ohm_per_km,
                        c_nf_per_km,
                        0.0,             # g_us_per_km
                        1.0,             # max_i_ka (placeholder)
                        1.0,             # df
                        1,               # parallel
                        "ol",            # type
                        True             # in_service
                    ]
                    lines.append(line_row)

            # Parse transformer connection/vector group from DSS text
            import re
            _trafo_vecgrp_cache = {}
            trafo_blocks = re.split(r'(?=New\s+Transformer\.)', dss_text, flags=re.IGNORECASE)
            for blk in trafo_blocks:
                m = re.match(r'New\s+Transformer\.(\w+)', blk, re.IGNORECASE)
                if not m:
                    continue
                tname = m.group(1)
                info = {}
                conns_m = re.search(r'conns\s*=\s*\[([^\]]+)\]', blk, re.IGNORECASE)
                if conns_m:
                    info['conns'] = [c.strip().lower() for c in conns_m.group(1).split(',')]
                ang1_m = re.search(r'ANG1[^\d]*(-?\d+(?:\.\d+)?)', blk, re.IGNORECASE)
                if ang1_m:
                    info['ang1'] = float(ang1_m.group(1))
                vecgrp_m = re.search(r'\(record\s+in\s+table\s+is\s+"([^"]+)"\)', blk, re.IGNORECASE)
                if vecgrp_m:
                    info['vecgrp'] = vecgrp_m.group(1).strip()
                leadlag_m = re.search(r'leadlag\s*=\s*(\w+)', blk, re.IGNORECASE)
                if leadlag_m:
                    info['leadlag'] = leadlag_m.group(1).strip().lower()
                if info:
                    _trafo_vecgrp_cache[tname] = info

            def _opendss_vecgrp_to_iec(tname):
                """Map OpenDSS conns/leadlag/ANG1 to IEC vector group."""
                info = _trafo_vecgrp_cache.get(tname, {})
                if info.get('vecgrp'):
                    return info['vecgrp']
                conns = info.get('conns', ['wye', 'wye'])
                ang1 = info.get('ang1', 0.0)
                leadlag = info.get('leadlag', 'lead')
                hv_conn = conns[0] if len(conns) > 0 else 'wye'
                lv_conn = conns[1] if len(conns) > 1 else 'wye'
                # Map to IEC vector groups
                if hv_conn == 'wye' and lv_conn == 'wye':
                    return 'YNyn0' if abs(ang1) < 1 else ('YNyn6' if ang1 > 0 else 'YNyn0')
                if hv_conn == 'wye' and lv_conn == 'delta':
                    if abs(ang1 + 30) < 1 or leadlag == 'lead':
                        return 'YNd1'
                    if abs(ang1 - 30) < 1 or leadlag == 'lag':
                        return 'YNd11'
                    return 'YNd1'
                if hv_conn == 'delta' and lv_conn == 'wye':
                    if abs(ang1 + 30) < 1 or leadlag == 'lead':
                        return 'Dyn11'
                    if abs(ang1 - 30) < 1 or leadlag == 'lag':
                        return 'Dyn1'
                    return 'Dyn11'
                if hv_conn == 'delta' and lv_conn == 'delta':
                    return 'Dd0' if abs(ang1) < 1 else 'Dd6'
                return 'Dyn11'

            # Transformers
            trafo_names = dss.Transformers.AllNames()
            trafos = []
            if trafo_names:
                for tname in trafo_names:
                    dss.Circuit.SetActiveElement(f"Transformer.{tname}")
                    num_windings = dss.Transformers.NumWindings()
                    if num_windings == 2:
                        # Get bus names using CktElement interface
                        bus_names_xfmr = dss.CktElement.BusNames()
                        if len(bus_names_xfmr) >= 2:
                            # Get transformer parameters
                            dss.Transformers.Wdg(1)
                            wdg1_kv = float(dss.Transformers.kV())
                            wdg1_bus = bus_names_xfmr[0].split('.')[0]
                            dss.Transformers.Wdg(2)
                            wdg2_kv = float(dss.Transformers.kV())
                            wdg2_bus = bus_names_xfmr[1].split('.')[0]
                            sn_mva = dss.Transformers.kVA() / 1000.0  # Convert to MVA

                            if wdg1_kv >= wdg2_kv:
                                hv_kv, lv_kv = wdg1_kv, wdg2_kv
                                hv_bus, lv_bus = wdg1_bus, wdg2_bus
                            else:
                                hv_kv, lv_kv = wdg2_kv, wdg1_kv
                                hv_bus, lv_bus = wdg2_bus, wdg1_bus

                            xhl = 6.0
                            vkr = 1.0
                            pfe_kw = 0.0
                            i0_pct = 0.0
                            try:
                                dss.Circuit.SetActiveClass('Transformer')
                                dss.ActiveClass.Name(tname)
                                xhl = float(dss.Properties.Value('XHL'))
                                rs_raw = dss.Properties.Value('%Rs')
                                if isinstance(rs_raw, (list, tuple)):
                                    vkr = sum(float(x) for x in rs_raw if x not in (None, ''))
                                else:
                                    import ast
                                    parsed = ast.literal_eval(str(rs_raw).strip())
                                    if isinstance(parsed, (list, tuple)):
                                        vkr = sum(float(x) for x in parsed)
                                    else:
                                        vkr = float(parsed)
                                nll = dss.Properties.Value('%noloadloss')
                                imag = dss.Properties.Value('%imag')
                                if nll not in (None, ''):
                                    pfe_kw = float(nll) * sn_mva * 10.0  # % of kVA -> kW
                                if imag not in (None, ''):
                                    i0_pct = float(imag)
                            except (TypeError, ValueError, SyntaxError):
                                pass
                            vk_percent = math.sqrt(xhl ** 2 + vkr ** 2)
                            
                            try:
                                hv_idx = bus_names.index(hv_bus)
                                lv_idx = bus_names.index(lv_bus)
                            except ValueError:
                                continue
                            
                            vector_group = _opendss_vecgrp_to_iec(tname)
                            
                            # [name, std_type, hv_bus, lv_bus, sn_mva, vn_hv_kv, vn_lv_kv, vk_percent, vkr_percent, pfe_kw, i0_percent, shift_degree, ..., vector_group]
                            trafo_row = [
                                tname, "", hv_idx, lv_idx, sn_mva, hv_kv, lv_kv,
                                vk_percent, vkr, pfe_kw, i0_pct, 0.0,
                                None, 0, 0, 0, 0.0, 0.0, 0, False, 1, 1.0, True,
                                vector_group
                            ]
                            trafos.append(trafo_row)

            # Parse spectrum definitions from DSS text for custom spectra
            import re
            _SPECTRUM_TEMPLATES = {'defaultload', 'defaultgen', 'defaultvsource', 'linear', 'none'}
            _spectrum_cache = {}
            for spec_match in re.finditer(
                r'New\s+Spectrum\.(\w+).*?harmonic=\s*\(([^)]+)\).*?%mag=\s*\(([^)]+)\).*?angle=\s*\(([^)]+)\)',
                dss_text, re.IGNORECASE | re.DOTALL
            ):
                spec_name, harm_s, mag_s, ang_s = spec_match.groups()
                try:
                    harms = [int(x.strip()) for x in harm_s.split()]
                    mags = [float(x.strip()) for x in mag_s.split()]
                    angs = [float(x.strip()) for x in ang_s.split()]
                    csv_lines = [f'{h},{m},{a}' for h, m, a in zip(harms, mags, angs)]
                    _spectrum_cache[spec_name.lower()] = '\n'.join(csv_lines)
                except (ValueError, TypeError):
                    pass

            # Loads
            load_names = dss.Loads.AllNames()
            loads = []
            if load_names:
                for lname in load_names:
                    dss.Circuit.SetActiveElement(f"Load.{lname}")
                    bus_names_load = dss.CktElement.BusNames()
                    if bus_names_load:
                        bus = bus_names_load[0].split('.')[0]
                        dss.Loads.Name(lname)
                        kw = dss.Loads.kW()
                        kvar = dss.Loads.kvar()
                        
                        try:
                            bus_idx = bus_names.index(bus)
                        except ValueError:
                            continue
                        
                        # Harmonic parameters
                        try:
                            spec_name = (dss.Loads.Spectrum() or 'defaultload').strip() or 'defaultload'
                        except (TypeError, AttributeError):
                            spec_name = 'defaultload'
                        spec_lower = spec_name.lower()
                        pct_series_rl = 100.0
                        try:
                            pct_series_rl = float(dss.Loads.puSeriesRL())
                        except (TypeError, AttributeError):
                            pass
                        pu_xharm = 0.0
                        xr_harm = 6.0
                        try:
                            dss.Circuit.SetActiveClass('Load')
                            dss.ActiveClass.Name(lname)
                            pv = dss.Properties.Value('puXharm')
                            if pv:
                                pu_xharm = float(pv)
                            xv = dss.Properties.Value('XRharm')
                            if xv:
                                xr_harm = float(xv)
                        except (TypeError, AttributeError, ValueError):
                            pass
                        conn_load = 'wye'
                        try:
                            dss.Circuit.SetActiveClass('Load')
                            dss.ActiveClass.Name(lname)
                            cv = dss.Properties.Value('conn')
                            if cv:
                                conn_load = str(cv).strip().lower()
                        except (TypeError, AttributeError):
                            pass
                        
                        if spec_lower in _SPECTRUM_TEMPLATES:
                            spectrum = 'Linear' if spec_lower == 'linear' else spec_lower
                            spectrum_csv = ''
                        elif spec_lower in ('tcr_pu', 'hvdc_pu'):
                            spectrum = spec_name  # preserve TCR_PU or HVDC_PU
                            spectrum_csv = ''
                        else:
                            spectrum = 'custom'
                            spectrum_csv = _spectrum_cache.get(spec_lower, '')
                        
                        # [name, bus, p_mw, q_mvar, const_z, const_i, sn_mva, scaling, type, spectrum, spectrum_csv, pctSeriesRL, puXharm, XRharm, conn]
                        load_row = [
                            lname, bus_idx, kw/1000.0, kvar/1000.0, 0.0, 0.0, None, 1.0, "wye",
                            spectrum, spectrum_csv, pct_series_rl, pu_xharm, xr_harm, conn_load
                        ]
                        loads.append(load_row)

            # Generators (Vsources in OpenDSS)
            vsource_names = dss.Vsources.AllNames()
            generators = []
            ext_grids = []
            if vsource_names:
                for idx, vname in enumerate(vsource_names):
                    dss.Circuit.SetActiveElement(f"Vsource.{vname}")
                    bus_names_vsrc = dss.CktElement.BusNames()
                    if bus_names_vsrc:
                        bus = bus_names_vsrc[0].split('.')[0]
                        try:
                            bus_idx = bus_names.index(bus)
                        except ValueError:
                            continue
                        dss.Vsources.Name(vname)
                        basekv = dss.Vsources.BasekV()
                        pu = dss.Vsources.PU()
                        angle = dss.Vsources.AngleDeg()
                        bus_vn_ll = float(buses[bus_idx][1]) if bus_idx < len(buses) else float(basekv) * math.sqrt(3)
                        s_sc_max = 1000000.0
                        s_sc_min = 0.0
                        rx_max = 0.0
                        rx_min = 0.0
                        r0x0_max = 0.0
                        x0x_max = 0.0
                        r0x0_min = 0.0
                        x0x_min = 0.0
                        try:
                            dss.Circuit.SetActiveClass('Vsource')
                            dss.ActiveClass.Name(vname)
                            r1 = float(dss.Properties.Value('R1') or 0)
                            x1 = float(dss.Properties.Value('X1') or 0)
                            r0 = float(dss.Properties.Value('R0') or 0)
                            x0 = float(dss.Properties.Value('X0') or 0)
                            if abs(r1) > 1e-9 or abs(x1) > 1e-9:
                                z1 = math.hypot(r1, x1)
                                if z1 > 0 and bus_vn_ll > 0:
                                    s_sc_max = (bus_vn_ll ** 2) / z1
                                    rx_max = r1 / x1 if abs(x1) > 1e-9 else 0.0
                                if abs(r0) > 1e-9 or abs(x0) > 1e-9:
                                    z0 = math.hypot(r0, x0)
                                    if z0 > 0 and bus_vn_ll > 0:
                                        s_sc_min = (bus_vn_ll ** 2) / z0
                                        r0x0_max = r0 / x0 if abs(x0) > 1e-9 else 0.0
                                        r0x0_min = r0x0_max
                                        x0x_max = 1.0
                                        x0x_min = 1.0
                            else:
                                try:
                                    mvasc3 = float(dss.Vsources.MVAsc3())
                                    if mvasc3 > 0.1:
                                        s_sc_max = mvasc3
                                except (TypeError, ValueError, AttributeError):
                                    pass
                        except (TypeError, ValueError, AttributeError):
                            pass
                        
                        # First Vsource is typically the external grid (slack bus)
                        if idx == 0:
                            ext_grid_row = [
                                vname, bus_idx, pu, angle, 1.0, True,
                                s_sc_max, s_sc_min, rx_max, rx_min, r0x0_max, x0x_max, r0x0_min, x0x_min,
                            ]
                            ext_grids.append(ext_grid_row)
                        else:
                            # Other Vsources as generators
                            # [name, bus, p_mw, vm_pu, sn_mva, min_q_mvar, max_q_mvar, scaling, slack, in_service, slack_weight, type]
                            gen_row = [vname, bus_idx, 0.0, pu, 100.0, -50.0, 50.0, 1.0, False, True, 0.0, ""]
                            generators.append(gen_row)

            # Reactors (inductors) - these connect buses and are used in filters
            reactor_names = dss.Reactors.AllNames()
            impedances = []
            # Read base MVA from OpenDSS circuit for per-unit conversion
            base_mva = 100.0
            try:
                if hasattr(dss.Circuit, 'BaseMVA'):
                    base_mva = float(dss.Circuit.BaseMVA())
                else:
                    # Fallback: parse from DSS text (e.g. baseMVA=100.0 in Circuit or Vsource)
                    m = re.search(r'baseMVA\s*=\s*([\d.]+)', dss_text, re.IGNORECASE)
                    if m:
                        base_mva = float(m.group(1))
            except (TypeError, ValueError, AttributeError):
                pass
            if base_mva <= 0:
                base_mva = 100.0
            if reactor_names:
                print(f"Found {len(reactor_names)} reactors in OpenDSS model (baseMVA={base_mva})")
                for rname in reactor_names:
                    dss.Circuit.SetActiveElement(f"Reactor.{rname}")
                    bus_names_reactor = dss.CktElement.BusNames()
                    print(f"Reactor {rname}: buses = {bus_names_reactor}")
                    if len(bus_names_reactor) >= 2:
                        from_bus = bus_names_reactor[0].split('.')[0]
                        to_bus = bus_names_reactor[1].split('.')[0]
                        
                        dss.Reactors.Name(rname)
                        r_ohm = dss.Reactors.R()
                        x_ohm = dss.Reactors.X()
                        
                        try:
                            from_idx = bus_names.index(from_bus)
                            to_idx = bus_names.index(to_bus)
                            print(f"  Reactor {rname}: {from_bus}({from_idx}) -> {to_bus}({to_idx}), R={r_ohm}, X={x_ohm}")
                        except ValueError as ve:
                            print(f"  WARNING: Skipping reactor {rname}, bus not found: {ve}")
                            continue
                        
                        # Convert R and X from Ohms to per-unit
                        # Z_base = V_base^2 / S_base (V_base in kV, S_base in MVA)
                        vn_kv = float(buses[from_idx][1]) if buses[from_idx][1] else 1.0
                        z_base = (vn_kv ** 2) / base_mva if vn_kv > 0 else 1.0
                        r_pu = float(r_ohm) / z_base
                        x_pu = float(x_ohm) / z_base
                        
                        # [name, from_bus, to_bus, rft_pu, xft_pu, rtf_pu, xtf_pu, sn_mva, in_service]
                        impedance_row = [rname, from_idx, to_idx, r_pu, x_pu, r_pu, x_pu, base_mva, True]
                        impedances.append(impedance_row)
                
                print(f"Total impedances extracted: {len(impedances)}")

            # Capacitors
            cap_names = dss.Capacitors.AllNames()
            shunts = []
            if cap_names:
                for cname in cap_names:
                    dss.Circuit.SetActiveElement(f"Capacitor.{cname}")
                    bus_names_cap = dss.CktElement.BusNames()
                    if bus_names_cap:
                        bus = bus_names_cap[0].split('.')[0]
                        dss.Capacitors.Name(cname)
                        kvar_val = dss.Capacitors.kvar()
                        
                        try:
                            bus_idx = bus_names.index(bus)
                        except ValueError:
                            continue
                        
                        # [bus, name, q_mvar, p_mw, vn_kv, step, max_step, in_service]
                        shunt_row = [bus_idx, cname, kvar_val/1000.0, 0.0, 1.0, 1, 1, True]
                        shunts.append(shunt_row)

            # PVSystems (OpenDSS-only; mapped to Electrisim PVSystem cells on import)
            pvsystems = []
            pv_names = dss.PVsystems.AllNames()
            if pv_names:
                def _pv_float(pvname, prop, default=0.0):
                    try:
                        dss.Circuit.SetActiveClass('PVSystem')
                        dss.ActiveClass.Name(pvname)
                        raw = dss.Properties.Value(prop)
                        if raw in (None, ''):
                            return default
                        return float(raw)
                    except (TypeError, ValueError, AttributeError):
                        return default

                for pvname in pv_names:
                    dss.Circuit.SetActiveElement(f"PVSystem.{pvname}")
                    bus_names_pv = dss.CktElement.BusNames()
                    if not bus_names_pv:
                        continue
                    bus = bus_names_pv[0].split('.')[0]
                    try:
                        bus_idx = bus_names.index(bus)
                    except ValueError:
                        continue
                    pmpp = _pv_float(pvname, 'pmpp', 0.0)
                    kva = _pv_float(pvname, 'kVA', pmpp if pmpp else 0.0)
                    cutin_pct = _pv_float(pvname, '%Cutin', 10.0)
                    cutout_pct = _pv_float(pvname, '%Cutout', 10.0)
                    # Electrisim stores cut-in/out as per-unit (0.1); OpenDSS uses percent (10)
                    pvsystems.append([
                        pvname,
                        bus_idx,
                        _pv_float(pvname, 'irradiance', 1.0),
                        pmpp,
                        _pv_float(pvname, 'temperature', 25.0),
                        int(_pv_float(pvname, 'phases', 3)),
                        _pv_float(pvname, 'kV', 0.4),
                        _pv_float(pvname, 'pf', 1.0),
                        _pv_float(pvname, 'kvar', 0.0),
                        kva,
                        cutin_pct / 100.0,
                        cutout_pct / 100.0,
                        True,
                    ])

            # Storage (BESS) — OpenDSS-only; mapped to Electrisim Storage cells on import
            storages = []
            try:
                storage_names = dss.Storages.AllNames() if hasattr(dss, 'Storages') else []
            except (TypeError, AttributeError):
                storage_names = []
            if storage_names:
                def _storage_float(sname, prop, default=0.0):
                    try:
                        dss.Circuit.SetActiveClass('Storage')
                        dss.ActiveClass.Name(sname)
                        raw = dss.Properties.Value(prop)
                        if raw in (None, ''):
                            return default
                        return float(raw)
                    except (TypeError, ValueError, AttributeError):
                        return default

                for sname in storage_names:
                    dss.Circuit.SetActiveElement(f"Storage.{sname}")
                    bus_names_st = dss.CktElement.BusNames()
                    if not bus_names_st:
                        continue
                    bus = bus_names_st[0].split('.')[0]
                    try:
                        bus_idx = bus_names.index(bus)
                    except ValueError:
                        # OpenDSS may lowercase bus names; match case-insensitively
                        bus_lower = bus.lower()
                        matches = [i for i, bn in enumerate(bus_names) if bn.lower() == bus_lower]
                        if not matches:
                            continue
                        bus_idx = matches[0]
                    kw = _storage_float(sname, 'kW', 0.0)
                    kvar = _storage_float(sname, 'kvar', 0.0)
                    kva = _storage_float(sname, 'kVA', 0.0)
                    # OpenDSS: +kW discharge, +kvar supply; Electrisim: -p_mw export, +q_mvar absorb
                    p_mw = -kw / 1000.0
                    q_mvar = -kvar / 1000.0
                    sn_mva = kva / 1000.0 if kva > 0 else abs(p_mw)
                    kwh = _storage_float(sname, 'kWhrated', 0.0)
                    max_e_mwh = kwh / 1000.0 if kwh > 0 else 0.0
                    soc_percent = _storage_float(sname, '%stored', 50.0)
                    pct_reserve = _storage_float(sname, '%reserve', 0.0)
                    min_e_mwh = (pct_reserve / 100.0) * max_e_mwh if max_e_mwh > 0 else 0.0
                    in_service = True
                    try:
                        dss.Circuit.SetActiveClass('Storage')
                        dss.ActiveClass.Name(sname)
                        en = dss.Properties.Value('enabled')
                        if en is not None and str(en).lower() in ('no', 'false', '0'):
                            in_service = False
                    except (TypeError, AttributeError):
                        pass
                    storages.append([
                        sname, bus_idx, p_mw, q_mvar, sn_mva,
                        soc_percent, min_e_mwh, max_e_mwh, 1.0, in_service, 'BESS',
                    ])

            def _detect_single_phase_model():
                if re.search(r'New\s+Circuit\.[^\n\r]*\bphases\s*=\s*1\b', dss_text_to_use, re.IGNORECASE):
                    return True
                line_names_sp = dss.Lines.AllNames() or []
                if not line_names_sp:
                    return False
                for lname in line_names_sp:
                    try:
                        dss.Lines.Name(lname)
                        if int(dss.Lines.Phases()) != 1:
                            return False
                    except (TypeError, ValueError, AttributeError):
                        return False
                return True

            def _build_opendss_1ph_import_tables():
                """Build ElectriSim OpenDSS-only 1ph element tables for canvas import."""
                bus_vn = {buses[i][0]: float(buses[i][1] or 0) for i in range(len(buses))}
                hv_bus_names = {name for name, vn in bus_vn.items() if vn >= 1.0}
                lv_bus_names = {name for name, vn in bus_vn.items() if 0 < vn < 1.0}

                start_bus_idx = ext_grids[0][1] if ext_grids else 0
                adj = {}
                line_by_pair = {}
                for row in lines:
                    lname, _, f_idx, t_idx, length_km, r_ohm, x_ohm, c_nf = row[:8]
                    adj.setdefault(f_idx, []).append(t_idx)
                    line_by_pair[(f_idx, t_idx)] = row

                ordered_hv_nodes = [start_bus_idx]
                ordered_lines = []
                cur = start_bus_idx
                while cur in adj and adj[cur]:
                    nxt = adj[cur][0]
                    pair_row = line_by_pair.get((cur, nxt))
                    if not pair_row:
                        break
                    ordered_lines.append(pair_row)
                    ordered_hv_nodes.append(nxt)
                    cur = nxt

                line_1ph = []
                for row in ordered_lines:
                    lname, _, f_idx, t_idx, length_km, r_ohm, x_ohm, c_nf = row[:8]
                    line_1ph.append([
                        lname,
                        bus_names[f_idx],
                        bus_names[t_idx],
                        float(length_km),
                        float(r_ohm),
                        float(x_ohm),
                        float(c_nf),
                        True,
                    ])

                trafo_by_hv = {}
                trafo_1ph = []
                for row in trafos:
                    tname = row[0]
                    hv_idx, lv_idx = row[2], row[3]
                    sn_kva = float(row[4]) * 1000.0
                    vn_hv_kv = float(row[5])
                    vn_lv_kv = float(row[6])
                    vk_percent = float(row[7])
                    vkr_percent = float(row[8])
                    hv_name = bus_names[hv_idx]
                    lv_name = bus_names[lv_idx]
                    if hv_name not in hv_bus_names or lv_name not in lv_bus_names:
                        continue
                    trafo_by_hv[hv_name] = lv_name
                    trafo_1ph.append([
                        tname, hv_name, lv_name, sn_kva, vn_hv_kv, vn_lv_kv,
                        vk_percent, vkr_percent, True,
                    ])

                load_1ph = []
                for row in loads:
                    lname, bus_idx, p_mw, q_mvar = row[0], row[1], row[2], row[3]
                    bus_name = bus_names[bus_idx]
                    if bus_name not in lv_bus_names:
                        continue
                    pf = 1.0
                    if p_mw and abs(float(p_mw)) > 1e-12:
                        s = math.hypot(float(p_mw), float(q_mvar or 0))
                        if s > 0:
                            pf = abs(float(p_mw)) / s
                    load_1ph.append([
                        lname,
                        bus_name,
                        float(p_mw) * 1000.0,
                        float(q_mvar or 0) * 1000.0,
                        bus_vn.get(bus_name, 0.110),
                        pf,
                        'wye',
                        True,
                    ])

                source_1ph = []
                for row in ext_grids:
                    vname, bus_idx, vm_pu, va_degree = row[0], row[1], row[2], row[3]
                    s_sc_max = row[6] if len(row) > 6 else 1000000.0
                    source_1ph.append([
                        vname,
                        bus_names[bus_idx],
                        float(vm_pu),
                        float(va_degree),
                        float(s_sc_max),
                        True,
                    ])

                node_labels = []
                for idx, bus_idx in enumerate(ordered_hv_nodes):
                    node_labels.append([bus_names[bus_idx], idx])

                return {
                    'line_1ph': line_1ph,
                    'trafo_1ph': trafo_1ph,
                    'load_1ph': load_1ph,
                    'source_1ph': source_1ph,
                    'feeder_nodes': node_labels,
                    'trafo_by_hv': trafo_by_hv,
                }

            single_phase = _detect_single_phase_model()
            opendss_1ph_bundle = _build_opendss_1ph_import_tables() if single_phase else None

            # Control classes are not exposed consistently by all OpenDSSDirect
            # bindings, so retain their authored properties from the DSS source.
            def _import_control_rows(class_name, properties):
                rows = []
                pattern = rf'^\s*(?:new|edit)\s+{class_name}\.([^\s]+)\s+([^\r\n!]*)'
                for match in re.finditer(pattern, dss_text_to_use, re.IGNORECASE | re.MULTILINE):
                    values = []
                    text = match.group(2)
                    for prop, default in properties:
                        value_match = re.search(rf'(?<!\w){re.escape(prop)}\s*=\s*(?:\[([^\]]*)\]|([^\s]+))', text, re.IGNORECASE)
                        values.append((value_match.group(1) or value_match.group(2)) if value_match else default)
                    rows.append([match.group(1)] + values)
                return rows

            regcontrols = _import_control_rows('RegControl', [
                ('Transformer', ''), ('Winding', '2'), ('VReg', '120'), ('Band', '3'),
                ('PTRatio', '60'), ('CTPrim', '300'), ('Delay', '15'), ('Enabled', 'yes')
            ])
            capcontrols = _import_control_rows('CapControl', [
                ('Capacitor', ''), ('Type', 'Voltage'), ('ONSetting', '115'),
                ('OFFSetting', '125'), ('CTRatio', '1'), ('PTRatio', '1'),
                ('Delay', '15'), ('Enabled', 'yes')
            ])
            storagecontrollers = _import_control_rows('StorageController', [
                ('ElementList', ''), ('Element', ''), ('Mode', 'PeakShave'),
                ('kWTarget', '0'), ('%Reserve', '20'), ('Enabled', 'yes')
            ])

            # Compose structure similar to example_simple.json
            model = {
                "_object": {
                    "meta": {
                        "_object": _json.dumps({
                            "single_phase": single_phase,
                            "import_mode": "opendss_1ph" if single_phase else "standard",
                        })
                    },
                    "bus": {
                        "_object": _json.dumps({
                            "data": buses
                        })
                    },
                    "line": {
                        "_object": _json.dumps({
                            "data": lines
                        })
                    },
                    "ext_grid": {
                        "_object": _json.dumps({
                            "data": ext_grids
                        })
                    },
                    "gen": {
                        "_object": _json.dumps({
                            "data": generators
                        })
                    },
                    "trafo": {
                        "_object": _json.dumps({
                            "data": trafos
                        })
                    },
                    "load": {
                        "_object": _json.dumps({
                            "data": loads
                        })
                    },
                    "shunt": {
                        "_object": _json.dumps({
                            "data": shunts
                        })
                    },
                    "impedance": {
                        "_object": _json.dumps({
                            "data": impedances
                        })
                    },
                    "pvsystems": {
                        "_object": _json.dumps({
                            "data": pvsystems
                        })
                    },
                    "regcontrol": {"_object": _json.dumps({"data": regcontrols})},
                    "capcontrol": {"_object": _json.dumps({"data": capcontrols})},
                    "storagecontroller": {"_object": _json.dumps({"data": storagecontrollers})},
                    "line_1ph": {
                        "_object": _json.dumps({
                            "data": opendss_1ph_bundle['line_1ph'] if opendss_1ph_bundle else []
                        })
                    },
                    "trafo_1ph": {
                        "_object": _json.dumps({
                            "data": opendss_1ph_bundle['trafo_1ph'] if opendss_1ph_bundle else []
                        })
                    },
                    "load_1ph": {
                        "_object": _json.dumps({
                            "data": opendss_1ph_bundle['load_1ph'] if opendss_1ph_bundle else []
                        })
                    },
                    "source_1ph": {
                        "_object": _json.dumps({
                            "data": opendss_1ph_bundle['source_1ph'] if opendss_1ph_bundle else []
                        })
                    },
                    "feeder_nodes": {
                        "_object": _json.dumps({
                            "data": opendss_1ph_bundle['feeder_nodes'] if opendss_1ph_bundle else []
                        })
                    },
                    # Empty tables for elements not yet extracted
                    "sgen": {"_object": _json.dumps({"data": []})},
                    "asymmetric_sgen": {"_object": _json.dumps({"data": []})},
                    "trafo3w": {"_object": _json.dumps({"data": []})},
                    "asymmetric_load": {"_object": _json.dumps({"data": []})},
                    "ward": {"_object": _json.dumps({"data": []})},
                    "xward": {"_object": _json.dumps({"data": []})},
                    "motor": {"_object": _json.dumps({"data": []})},
                    "storage": {
                        "_object": _json.dumps({
                            "data": storages
                        })
                    },
                    "svc": {"_object": _json.dumps({"data": []})},
                    "tcsc": {"_object": _json.dumps({"data": []})},
                    "dcline": {"_object": _json.dumps({"data": []})}
                }
            }

            return _json.dumps(model)
        finally:
            # Clean up temp file
            try:
                os.unlink(temp_path)
            except:
                pass
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in import_opendss: {error_details}")
        return jsonify({'error': str(e), 'details': error_details}), 400

#DLA PRODUKCJI USUWAJ PONIŻSZE WERSJE        
if __name__ == '__main__':
    # Get port from environment variable (Railway sets this automatically)
    port = int(os.getenv('PORT', 5000))
    
    # Check if running in production
    is_production = os.getenv('RAILWAY_ENVIRONMENT') or os.getenv('FLASK_ENV') == 'production'
    
    if is_production:
        # Production mode
        app.run(host='0.0.0.0', port=port, debug=False)
    else:
        import socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            already = probe.connect_ex(('127.0.0.1', port)) == 0
        finally:
            probe.close()
        if already:
            _console(
                f'[Electrisim] Port {port} is already taken by another python app.py. '
                f'Stop that process first or this window will get no requests/logs.'
            )
            raise SystemExit(1)
        _console(f'[Electrisim] logging to this terminal; POST / on port {port}')
        app.run(host='0.0.0.0', port=port, debug=True, use_reloader=False, threaded=True)