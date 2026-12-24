"""The EMT study's warning that an island's grid-forming converters sat at their current limit."""
from types import SimpleNamespace

import pytest

from emt_electrisim import _island_at_limit_warning


def _vsc(label, limited_ms, control='grid_forming'):
    return SimpleNamespace(label=label, control_mode=control, limited_time=limited_ms / 1e3)


def test_warns_naming_only_those_long_at_their_limit():
    text = _island_at_limit_warning([_vsc('PCS 1', 212.3), _vsc('PCS 2', 180), _vsc('PCS 3', 11.4)], True, False)
    assert text.startswith('Island: PCS 1, PCS 2 at the current limit for up to 212 ms')
    assert 'PCS 3' not in text


@pytest.mark.parametrize('vscs, islanded, generators', [
    ([_vsc('PCS 1', 11.4)], True, False),                          # briefly at its limit
    ([_vsc('PCS 1', 212.3)], False, False),                        # a grid holds the voltage
    ([_vsc('PCS 1', 212.3)], True, True),                          # a generator does
    ([_vsc('Rectifier', 212.3, 'grid_following')], True, False),   # it does not hold the voltage
    ([SimpleNamespace(label='VSC', limited_time=0.2)], True, False),
    ([], True, False)])
def test_no_warning(vscs, islanded, generators):
    assert _island_at_limit_warning(vscs, islanded, generators) is None
