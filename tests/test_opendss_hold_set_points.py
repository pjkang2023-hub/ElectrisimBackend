"""
The external grid's bus and each voltage-controlled generator at the voltage set on it, whichever attempt of
the OpenDSS load flow converges. OpenDSS holds a Vsource's EMF, not its bus: with realistic zero-sequence line
data the first attempt converged on the 4-bus case and left the grid's bus at 0.9885 pu instead of 1.0.
"""
import pytest

import opendss_electrisim as od

NETWORK = """clear
set DefaultBaseFrequency=50
New Circuit.c bus1=g basekv=110 pu=1.03 phases=3 Mvasc3=500 Mvasc1=500
New Line.l1 phases=3 Bus1=g Bus2=a R1=2 X1=8 R0=5 X0=24 C1=0 C0=0.1 Length=1 units=km
New Line.l2 phases=3 Bus1=a Bus2=b R1=2 X1=8 R0=5 X0=24 C1=0 C0=0.1 Length=1 units=km
New Load.ld Bus1=b kV=110 kW=60000 kvar=20000 Vminpu=0.5 Vmaxpu=2
{gen}
set voltagebases=[{bases}]
calcv
set MaxIterations=100"""
GEN = ('New Generator.g1 Bus1=a kV=110 kW=20000 kvar=0 Model=3 Vpu=1.01 conn=delta Vminpu=0.5 Vmaxpu=2.0 '
       'Maxkvar=1e9 Minkvar=-1e9')
PLAN = {'label': 'Normal', 'algorithm': 'Normal', 'max_iterations': 100, 'gen_vminpu': None}


def _build(gen=GEN, bases='110'):
    import opendssdirect as dss
    for cmd in NETWORK.format(gen=gen, bases=bases).splitlines():
        if cmd:
            dss.Text.Command(cmd)
    return dss


def test_opendss_alone_lets_the_grid_bus_sag():
    dss = _build()
    dss.Text.Command('solve')
    assert dss.Solution.Converged()
    assert od._opendss_bus_v1_pu(dss, 'g') < 1.03 - 0.005


def test_grid_and_generator_are_held():
    dss, plan = _build(), dict(PLAN)
    assert od._opendss_solve_snapshot_plan(dss, dss.Text.Command, plan, {'g1': 'g1'})
    assert not plan['unheld']
    assert od._opendss_bus_v1_pu(dss, 'g') == pytest.approx(1.03, abs=2e-4)
    assert od._opendss_bus_v1_pu(dss, 'a') == pytest.approx(1.01, abs=2e-3)


def test_set_points_are_per_unit_of_the_elements_own_kv():
    """OpenDSS gives the buses the only base there is, 132 kV; the set-points are still of 110 kV."""
    dss, plan = _build(bases='132'), dict(PLAN)
    assert od._opendss_solve_snapshot_plan(dss, dss.Text.Command, plan, {'g1': 'g1'})
    assert od._opendss_bus_v1_pu(dss, 'g') == pytest.approx(1.03 * 110 / 132, abs=2e-4)
    assert od._opendss_bus_v1_pu(dss, 'g', 110) == pytest.approx(1.03, abs=2e-4)


def test_without_such_generators_the_grid_stays_behind_its_impedance():
    dss, plan = _build(gen=''), dict(PLAN)
    assert od._opendss_solve_snapshot_plan(dss, dss.Text.Command, plan, {})
    assert od._opendss_bus_v1_pu(dss, 'g') < 1.03 - 0.005


def test_an_attempt_that_cannot_hold_them_is_queued_last_once(monkeypatch):
    monkeypatch.setattr(od, '_opendss_hold_set_points', lambda *a, **k: False)
    dss, plans = _build(), od._opendss_snapshot_solve_plans('Normal', 100)
    n = len(plans)
    for plan in plans[:2]:
        assert not od._opendss_solve_snapshot_plan(_build(), dss.Text.Command, plan, {'g1': 'g1'})
        od._opendss_queue_unheld_plan(plans, plan)
    assert len(plans) == n + 1 and plans[-1]['set_points_free'] and not plans[-1]['unheld']
    # taken as it is, the grid's bus wherever OpenDSS leaves it
    assert od._opendss_solve_snapshot_plan(_build(), dss.Text.Command, plans[-1], {'g1': 'g1'})
