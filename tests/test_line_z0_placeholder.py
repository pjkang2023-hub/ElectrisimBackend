"""
Lines with no zero-sequence data of their own in an earth fault. A new line starts with r0 = x0 = 0.1 ohm/km, there
so that OpenDSS runs, and 46 of the 51 templates with lines carry it: mostly below the line's own positive sequence,
so the earth-fault currents came out too high, and nothing said so.
"""
import json

import pytest

from test_iec_neutral_resistor import _bus, _grid, _params

ANSI = {'typ': 'ShortCircuitAnsiPandaPower Parameters', 'frequency_hz': 50, 'prefault_v_pu': 1.0,
        'contact_parting_cycles': 3, 'fault_bus_mode': 'all', 'fault_bus_ids': [], 'fault_bus_names': [],
        'user_email': 't@t'}


def _line(n, r0='0.1', x0='0.1', x='0.35', in_service='true'):
    row = {'typ': f'Line{n}', 'name': f'l{n}', 'id': f'cell-l{n}', 'userFriendlyName': f'Feeder {n}', 'busFrom': 'a',
           'busTo': 'b', 'length_km': '10', 'parallel': '1', 'df': '1', 'in_service': in_service,
           'r_ohm_per_km': '0.1', 'x_ohm_per_km': x, 'c_nf_per_km': '10', 'g_us_per_km': '0', 'max_i_ka': '1',
           'type': 'ol', 'r0_ohm_per_km': r0, 'x0_ohm_per_km': x0, 'c0_nf_per_km': '5', 'endtemp_degree': '80'}
    return {k: v for k, v in row.items() if v is not None}


def _notes(client, quiet, lines, study='iec', fault='1ph'):
    params = {**(_params() if study == 'iec' else ANSI), 'fault_type': fault}
    rows = [params, _bus('a', 20), _bus('b', 20), _grid('a'), *lines]
    with quiet():
        out = json.loads(client.post('/', json={str(k): r for k, r in enumerate(rows)}).get_data(as_text=True))
    assert not out.get('error'), out.get('message')
    return [w for w in out.get('warnings') or [] if 'zero-sequence data' in w], out


@pytest.mark.parametrize('study', ['iec', 'ansi'])
def test_an_earth_fault_names_the_lines_left_at_the_placeholder(client, quiet, study):
    (note,), out = _notes(client, quiet, [_line(1), _line(2, '0.3', '1.0')], study)
    assert '1 of 2 lines has (Feeder 1)' in note
    assert 'r0 = x0 = 0.1 ohm/km' in note and 'too high' in note
    assert out['busbars']   # the study still runs


@pytest.mark.parametrize('study', ['iec', 'ansi'])
def test_no_note_with_data_of_its_own_or_without_an_earth_fault(client, quiet, study):
    assert _notes(client, quiet, [_line(1, '0.3', '1.0')], study)[0] == []
    assert _notes(client, quiet, [_line(1, '0.1', '0.4')], study)[0] == []   # one value alike is no placeholder
    for fault in ('3ph', '2ph'):
        assert _notes(client, quiet, [_line(1)], study, fault)[0] == []


def test_a_line_out_of_service_is_not_named(client, quiet):
    assert _notes(client, quiet, [_line(1, in_service='false'), _line(2, '0.3', '1.0')])[0] == []


def test_many_lines_are_counted_not_all_named(client, quiet):
    (note,), _ = _notes(client, quiet, [_line(n) for n in range(1, 9)])
    assert note.startswith('All 8 lines have')
    (note,), _ = _notes(client, quiet, [*(_line(n) for n in range(1, 9)), _line(9, '0.3', '1.0')])
    assert '8 of 9 lines have (' in note and ' and 3 more)' in note and note.count('Feeder') == 5


@pytest.mark.parametrize('blank', [None, ''])
def test_a_line_sent_with_nothing_entered(client, quiet, blank):
    (note,), _ = _notes(client, quiet, [_line(1, blank, blank)])
    assert '1 ohm/km taken where nothing is entered' in note and 'too high' not in note


def test_a_line_whose_own_impedance_is_lower_is_not_called_too_high(client, quiet):
    (note,), _ = _notes(client, quiet, [_line(1, x='0.05')])
    assert 'may be wrong' in note and 'too high' not in note
