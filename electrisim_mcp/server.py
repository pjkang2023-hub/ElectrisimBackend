# -*- coding: utf-8 -*-
"""
Electrisim MCP server: draw single-line diagrams, and check them, from a JSON spec.

    MCP client  --tools-->  this server  --/build-model-->  Electrisim backend
                                 |
                                 +--> local bridge  <--polls--  Electrisim tab

Run it the way an MCP client launches it, over stdio:

    python -m electrisim_mcp            (from the backend directory)
    python path/to/electrisim_mcp/server.py

Configuration (environment):

    ELECTRISIM_BACKEND_URL    backend base URL            (http://127.0.0.1:5000)
    ELECTRISIM_BRIDGE_PORT    local bridge port           (5503)
    ELECTRISIM_BRIDGE_ORIGINS comma-separated page origins allowed to use the bridge
                              (http://127.0.0.1:5501,http://localhost:5501)
    ELECTRISIM_FRONTEND_URL   where to tell the user to open Electrisim
                              (http://127.0.0.1:5501)

stdout carries the MCP protocol. Nothing here may print to it; logs go to stderr.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal

if __package__ in (None, ''):
    # Launched as a script: make the package importable by its absolute name.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from electrisim_mcp.backend_client import BackendClient, BackendError, SpecProblems
from electrisim_mcp.bridge import DEFAULT_ORIGINS, DEFAULT_PORT, Bridge

log = logging.getLogger('electrisim.mcp')

SPEC_FORMAT = (Path(__file__).resolve().parent / 'spec_format.md').read_text(encoding='utf-8')

INSTRUCTIONS = """\
Builds power-system single-line diagrams in Electrisim from a JSON network spec.

Call get_spec_format once before writing a spec - it has every field, default and
an example. check_network validates a spec and can run a power flow without
touching the diagram; draw_diagram puts it on the Electrisim canvas. Drawing adds
to what is already there, so draw a design once it is settled rather than after
every edit. Elements refer to each other by id, and results come back under the
same ids.

read_diagram shows what is on the open diagram: each element's cell id, type,
name, centre position, main parameters and connections. edit_diagram changes it
by those ids - parameters, moves, wires, deletions and new elements - as one
undoable step; if any operation fails, nothing changes. Read before editing:
cell ids are not the spec ids.

A file can hold several diagrams of the one network: "Diagram 1" (the network
as drawn) and sub-diagrams such as a substation or a feeder, each with its own
layout. read_diagram lists their names; pass diagram="<name>" to read or edit
one. Data, wires and deletions always change the network, so every diagram
shows them; moves with a diagram given move the element in that diagram only.
"""

Layout = Literal['auto', 'transmission', 'radial']

EDIT_OPS_DOC = """\
Each op is an object; they run in order as one undo step:
  {"op": "set", "id": ID, "params": {"name": "...", "p_mw": "0.5"}}   parameters, as read_diagram shows them
  {"op": "move", "id": ID, "x": X, "y": Y}        new centre (or "dx"/"dy"); snapped to 10
  {"op": "connect", "a": ID, "b": ID}             wire two elements; bus to bus makes a Line
  {"op": "delete", "id": ID}                      with its wires
  {"op": "add", "type": "Load", "connect_to": BUS_ID, "params": {...}, "ref": "L1"}
                                                  place a palette element (x/y, or below connect_to)
With "diagram" given (a sub-diagram name):
  move acts in that diagram only; add puts the new element on it as well
  {"op": "show", "ids": [ID, ...]}                put elements on it (one id may take x/y)
  {"op": "hide", "ids": [ID, ...]}                take them off it (the network keeps them)
Any time:
  {"op": "new_diagram", "name": "Feeder A", "ids": [ID, ...]}   a new sub-diagram showing these
ID is a cell id from read_diagram, or the ref of an element added earlier in the call."""

EDIT_OPS = ('set', 'move', 'connect', 'delete', 'add', 'show', 'hide', 'new_diagram')


def _origins():
    raw = os.getenv('ELECTRISIM_BRIDGE_ORIGINS')
    return tuple(o.strip() for o in raw.split(',')) if raw else DEFAULT_ORIGINS


def _frontend_url():
    return os.getenv('ELECTRISIM_FRONTEND_URL', 'http://127.0.0.1:5501').rstrip('/')


def _spec_error(problems):
    lines = '\n'.join(f'- {p}' for p in problems)
    return ToolError(
        f'The spec has {len(problems)} problem(s). Fix all of them and call again:\n{lines}'
    )


def create_server(backend=None, bridge=None):
    """Build the server. Tests pass their own backend client and bridge."""
    backend = backend or BackendClient()
    if bridge is None:
        bridge = Bridge(port=int(os.getenv('ELECTRISIM_BRIDGE_PORT', DEFAULT_PORT)),
                        allowed_origins=_origins())
        bridge.start()

    server = MCPServer(name='electrisim', title='Electrisim',
                       instructions=INSTRUCTIONS, version='0.1.0')

    def build(spec, **kw):
        try:
            return backend.build_model(spec, **kw)
        except SpecProblems as exc:
            raise _spec_error(exc.problems) from None
        except BackendError as exc:
            raise ToolError(str(exc)) from None

    @server.tool(
        title='Network spec format',
        description='Reference for the JSON network spec: every element, field, '
                    'unit and default, the layouts, and a worked example. '
                    'Read it before writing a spec.',
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True,
                                    open_world_hint=False),
    )
    def get_spec_format() -> str:
        return SPEC_FORMAT

    @server.tool(
        title='Check network',
        description='Validate a network spec without drawing it, and optionally run '
                    'a balanced AC power flow. Returns element counts, warnings '
                    '(missing slack, isolated buses, swapped transformer windings) '
                    'and, with run_power_flow, bus voltages, line and transformer '
                    'loadings and any limit violations, all keyed by spec id.',
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True,
                                    open_world_hint=False),
    )
    def check_network(
        spec: dict[str, Any],
        run_power_flow: bool = True,
        vm_min_pu: float = 0.95,
        vm_max_pu: float = 1.05,
        max_loading_percent: float = 100.0,
    ) -> dict[str, Any]:
        body = build(spec, run_power_flow=run_power_flow, include_model=False,
                     limits={'vm_min_pu': vm_min_pu, 'vm_max_pu': vm_max_pu,
                             'max_loading_percent': max_loading_percent})
        out = {'valid': True, **body['report']}
        if run_power_flow:
            out['power_flow'] = body.get('power_flow')
        return out

    @server.tool(
        title='Draw diagram',
        description='Draw a network spec as a single-line diagram on the open '
                    'Electrisim canvas. Adds to the current diagram; does not '
                    'replace it. layout: transmission (meshed), radial (plant or '
                    'feeder single-line) or auto. Waits up to wait_seconds for the '
                    'page to finish; if Electrisim is not open, the diagram is '
                    'queued and drawn when it is.',
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                    idempotent_hint=False, open_world_hint=False),
    )
    def draw_diagram(
        spec: dict[str, Any],
        layout: Layout | None = None,
        title: str | None = None,
        wait_seconds: float = 20.0,
    ) -> dict[str, Any]:
        if not bridge.running:
            raise ToolError(f'The local bridge is not running: {bridge.start_error}')
        body = build(spec, include_model=True)
        # The report's `layout` is the spec's hint. Take it out before the report
        # is merged into the result, where it would overwrite the layout drawn.
        report = dict(body['report'])
        spec_layout = report.pop('layout', None)
        chosen = layout or spec_layout or 'auto'
        if chosen == 'auto' and (report.get('counts') or {}).get('trafo3w'):
            # The radial layout cannot place three-winding transformers yet, and
            # auto picks radial for small networks. Don't let it guess wrong.
            chosen = 'transmission'
        job = bridge.submit(body['model'], chosen, title or spec.get('name'))

        if not job.wait(max(0.0, min(float(wait_seconds), 120.0))):
            status = bridge.status()
            where = _frontend_url()
            if not status['page_connected']:
                hint = (f'No Electrisim page is connected. Open {where} and open or create a '
                        f'diagram - the diagram is queued and will be drawn then.')
            elif status['diagram_open'] is False:
                # A page reports ready only with a diagram open in the tab in view.
                hint = ('Electrisim is open but no diagram is in view. Open or create one '
                        '(File > New), or switch to its tab - the diagram is queued and will '
                        'be drawn into the diagram in view.')
            else:
                hint = 'The page is connected but has not finished drawing yet.'
            return {'status': 'queued', 'id': job.id, 'layout': chosen,
                    'hint': hint, **report}

        if job.status == 'failed':
            result = job.result or {}
            detail = result.get('error') or 'the page reported a failure'
            extra = result.get('console_errors') or []
            raise ToolError(f'Electrisim could not draw the diagram: {detail}'
                            + (f'\nConsole errors: {extra}' if extra else ''))
        if job.status != 'done':
            raise ToolError(f'The diagram was {job.status} before it could be drawn.')

        result = job.result or {}
        out = {'status': 'drawn', 'id': job.id,
               'layout': result.get('layout') or chosen,
               'cells_added': result.get('cells_added'), **report}
        if result.get('file'):
            out['drawn_into'] = result['file']
        unplaced = result.get('unplaced') or []
        if unplaced:
            # Drawn, but not faithfully: the radial layout stacked these in one
            # column, so the picture does not show how they connect.
            out['warnings'] = list(out.get('warnings') or []) + [
                f'The radial layout could not place {len(unplaced)} bus(es) and stacked them '
                f'in a column, so the diagram misrepresents how they connect: '
                f'{", ".join(unplaced)}. Radial expects one path from the grid to a single '
                f'collector bus (lines, or one main transformer) with feeders below it. '
                f'Redraw with layout="transmission".'
            ]
            out['unplaced_buses'] = unplaced
        if result.get('console_errors'):
            out['console_errors'] = result['console_errors']
        return out

    def run_on_page(kind, args, wait_seconds):
        if not bridge.running:
            raise ToolError(f'The local bridge is not running: {bridge.start_error}')
        job = bridge.submit_op(kind, args)
        if not job.wait(max(1.0, min(float(wait_seconds), 120.0))):
            if bridge.cancel(job):
                status = bridge.status()
                where = _frontend_url()
                if not status['page_connected']:
                    hint = f'No Electrisim page is connected. Open {where} and open a diagram.'
                elif status['diagram_open'] is False:
                    hint = 'Electrisim is open but no diagram is in view. Open one, or switch to its tab.'
                else:
                    hint = 'The page did not pick the request up in time.'
                raise ToolError(f'Nothing was {"read" if kind == "read" else "changed"}: {hint}')
            raise ToolError('The page took the request but has not answered yet; '
                            'call read_diagram to see whether it was applied.')
        result = job.result or {}
        if job.status != 'done':
            raise ToolError(result.get('error') or f'The request was {job.status}.')
        content = result.get('content')
        out = content if isinstance(content, dict) else {'content': content}
        if result.get('file') and 'file' not in out:
            out['file'] = result['file']
        return out

    @server.tool(
        title='Read diagram',
        description='What is on the open Electrisim diagram: for each element its cell id, '
                    'type, name, centre position (x, y), size, main parameters and what it '
                    'connects to (with the wire id), plus counts by type and the current '
                    'selection. Filter with element_type (e.g. "Bus", "Load") or ids; '
                    'all_params lists every parameter; include_results adds the result boxes; '
                    'include_types lists the element types edit_diagram can add. diagram names '
                    'a sub-diagram: only what it shows is listed, at its places there; the '
                    'answer always lists the diagram names. At most 400 elements are listed.',
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True,
                                    open_world_hint=False),
    )
    def read_diagram(
        element_type: str | None = None,
        ids: list[str] | None = None,
        all_params: bool = False,
        include_results: bool = False,
        include_types: bool = False,
        diagram: str | None = None,
        wait_seconds: float = 15.0,
    ) -> dict[str, Any]:
        args = {'element_type': element_type, 'ids': ids or [], 'all_params': all_params,
                'include_results': include_results, 'include_types': include_types}
        if diagram:
            args['diagram'] = diagram
        return run_on_page('read', args, wait_seconds)

    @server.tool(
        title='Edit diagram',
        description='Change the open Electrisim diagram by cell id (from read_diagram): set '
                    'parameters, move, connect, delete or add elements, and show or hide them on a '
                    'sub-diagram named by diagram. All ops apply as one '
                    'step the user can undo with Ctrl+Z; if any op fails, none is applied and '
                    'the error says which. Study results on the diagram are not rerun.\n'
                    + EDIT_OPS_DOC,
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                    idempotent_hint=False, open_world_hint=False),
    )
    def edit_diagram(ops: list[dict[str, Any]], diagram: str | None = None,
                     wait_seconds: float = 30.0) -> dict[str, Any]:
        if not ops:
            raise ToolError('Give at least one op.\n' + EDIT_OPS_DOC)
        problems = []
        for i, op in enumerate(ops, 1):
            if not isinstance(op, dict) or op.get('op') not in EDIT_OPS:
                problems.append(f'op {i}: "op" must be one of {", ".join(EDIT_OPS)}')
            elif op['op'] in ('show', 'hide') and not diagram:
                problems.append(f'op {i}: {op["op"]} needs diagram (a sub-diagram name)')
        if problems:
            raise ToolError('\n'.join(problems) + '\n' + EDIT_OPS_DOC)
        args = {'ops': ops}
        if diagram:
            args['diagram'] = diagram
        return run_on_page('edit', args, wait_seconds)

    @server.tool(
        title='Bridge status',
        description='Whether an Electrisim page is connected to receive diagrams, '
                    'which URL to open if not, any diagrams waiting to be drawn, and the '
                    'outcome of recent ones - including a queued diagram drawn after '
                    'draw_diagram returned, and which diagram it went into.',
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True,
                                    open_world_hint=False),
    )
    def bridge_status() -> dict[str, Any]:
        return {**bridge.status(), 'frontend_url': _frontend_url(),
                'backend_url': backend.base_url}

    return server


def main():
    logging.basicConfig(level=os.getenv('ELECTRISIM_MCP_LOG', 'INFO'), stream=sys.stderr,
                        format='%(asctime)s %(name)s %(levelname)s %(message)s')
    create_server().run('stdio')


if __name__ == '__main__':
    main()
