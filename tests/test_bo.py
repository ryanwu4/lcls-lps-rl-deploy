"""bo.py, Zihan's Bayesian optimisation in the policy's place, without Xopt (this repo's pixi environment hasn't it; the
validation against his notebook's setup and his run's candidates is test_bo_xopt.py): his run's recorded points are
interpolated as Xopt interpolates ours; with the generator stubbed, the episode's bookkeeping (the box, the start read
N_INIT times, the interpolated points as proposals, a row only where the beam reached the point asked for, a goal
change), and a closed loop through advise on the soft IOC.
"""
import json

import numpy as np
import pytest
import yaml

from conftest import DUMP, needs_lcls
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from test_advise import clean, fake, start  # noqa: F401 (clean: autouse)
from lcls_lps_deploy import actuate, advise, bo, controller, pvs, simplex

needs_dump = pytest.mark.skipif(not DUMP.exists(), reason=f"needs Zihan's Xopt dump {DUMP}")
MANIFEST = controller.Policy("lcls_smoke_linear_6knob").manifest
GOAL = {"time_fwhm_px": 40.0, "energy_fwhm_px": 20.0}
START = {pvs.WRITE[k]["pv"]: v for k, v in zip(pvs.WRITE, (105.6, -26.0, 18.6, -165.0, 5230.0, -37.2))}
BUDGET = np.array([pvs.WRITE[k]["budget"] for k in pvs.WRITE])


def reading(time_fwhm=40.0, energy_fwhm=20.0):
    return {"time_fwhm_px": time_fwhm, "energy_fwhm_px": energy_fwhm, "time_rms_px": 30.0, "energy_rms_px": 35.0}


def dump():
    """His run's VOCS, generator block and data rows (each variable and his objective, mse_lat_deter), in order."""
    d = yaml.safe_load(DUMP.read_text())
    names = list(d["vocs"]["variables"]) + list(d["vocs"]["objectives"])
    rows = [{n: float(d["data"][n][i]) for n in names} for i in sorted(d["data"][names[0]], key=int)]
    return d["vocs"], d["generator"], rows


@needs_dump
def test_his_points_are_xopts_interpolation():
    """His run after its 3 initial evaluations (in this run three points near the start, not the start three times as
    bo.py reads it: docs/LCLS_DIFFERENCES.md): each candidate reached in 3 equal steps from the point before (Xopt's
    n_interpolate_points), each evaluated, as bo.Episode proposes them."""
    vocs, _, data = dump()
    names = list(vocs["variables"])
    evaluations = np.array([[r[n] for n in names] for r in data[::4]])
    assert len(evaluations) == 33
    for k in range(3, len(evaluations) - 2, 3):
        x0, c = evaluations[k - 1], evaluations[k + 2]
        np.testing.assert_allclose(evaluations[k:k + 3], [x0 + (c - x0) * j / 3 for j in (1, 2, 3)], rtol=0,
                                   atol=1e-8)


def test_objectives():
    """The goal cost is simplex's; his x_fwhm, y_fwhm and mse_fwhm read the reading's FWHMs."""
    r = reading(43.0, 16.0)
    assert bo.objective("cost", r, GOAL, MANIFEST["goals"]) == simplex.cost(r, GOAL, MANIFEST["goals"])
    assert bo.objective("x_fwhm", r, GOAL, []) == 43.0 and bo.objective("y_fwhm", r, GOAL, []) == 16.0
    assert bo.objective("mse_fwhm", r, GOAL, []) == pytest.approx(5.0)
    with pytest.raises(ValueError, match="one of"):
        bo.Policy(MANIFEST, BUDGET, START, {"objective": "mse_lat"})


def test_episode_bookkeeping(monkeypatch):
    """The box is the start +- the budget; the start is read N_INIT times (no move asked); then the generator's points
    are asked one per proposal, from data rows at each point reached; a declined proposal asks for the same point and
    adds no row; a goal change starts the data again from where the beam is."""
    calls = []

    def candidates(bounds, rows, settings):
        calls.append((bounds, [dict(r) for r in rows], settings))
        last = np.array([rows[-1][pv] for pv in START])
        target = last + 0.3 * np.array([b[1] - b[0] for b in bounds.values()]) / 2
        return [dict(zip(START, last + (target - last) * j / 3)) for j in (1, 2, 3)]

    monkeypatch.setattr(bo, "candidates", candidates)
    p = bo.Policy(MANIFEST, BUDGET, START, {"objective": "cost"})      # the goal cost, to check against simplex.cost
    assert p.bounds == {pv: [v - b, v + b] for (pv, v), b in zip(START.items(), BUDGET)}
    e = bo.Episode(p, GOAL, reading(44.0))
    step = np.asarray(MANIFEST["action_step"])
    for k in range(2):                                      # rows 2 and 3 at the start: no move
        assert np.all(p.act(e.inputs()) == 0)
        e.advance(np.zeros(6), np.zeros(6), reading(44.0 + k))
    assert len(calls) == 1 and len(e.rows) == 3 and calls[0][1][0] == {**START, "cost": e.rows[0]["cost"]}
    assert calls[0][1][1]["cost"] == pytest.approx(simplex.cost(reading(44.0), GOAL, MANIFEST["goals"]))
    first = 0.3 * BUDGET / 3                                # the first interpolated point, as a net move
    np.testing.assert_allclose(p.act(e.inputs()) * step, first)
    e.advance(np.zeros(6), np.zeros(6), reading(46.0))     # declined: the same point again, no row
    assert len(e.rows) == 3
    np.testing.assert_allclose(p.act(e.inputs()) * step, first)
    for j in (1, 2, 3):                                     # the three points, each a row
        change = p.act(e.inputs()) * step
        e.advance(p.act(e.inputs()), change, reading(42.0))
        assert len(e.rows) == 3 + j
    assert len(calls) == 2 and calls[1][1][-1] == {**{pv: v + 0.3 * b for (pv, v), b in zip(START.items(), BUDGET)},
                                                    "cost": pytest.approx(e.rows[-1]["cost"])}
    e.set_goal({**GOAL, "time_fwhm_px": 42.0}, reading(42.0))
    assert len(e.rows) == 1 and e.rows[0]["cost"] == pytest.approx(0.0) and not e.scaled and not e.over


@needs_lcls
def test_closed_loop_through_advise(armed, monkeypatch):     # noqa: F811
    """use_goal(controller="bo") and run(): the box is the arm point +- the session's budget; a move longer than one
    write is made in equal writes within the step, under its proposal's number; BO's settings and box in the log."""
    initial, ledger, _ = armed
    seen = []

    def candidates(bounds, rows, settings):
        seen.append(bounds)
        last = np.array([rows[-1][pv] for pv in bounds])
        far = np.array([b[1] for b in bounds.values()])                     # the box's corner: several writes
        return [dict(zip(bounds, last + (far - last) * j / 3)) for j in (1, 2, 3)]

    monkeypatch.setattr(bo, "candidates", candidates)
    start(monkeypatch, *[fake(44.0 - k) for k in range(5)])
    first = advise.use_goal("A", controller="bo")
    assert first["bo"]["settings"] == bo.SETTINGS and first["bo"]["start"] == {pvs.WRITE[k]["pv"]: initial[
        pvs.WRITE[k]["pv"]] for k in pvs.WRITE}
    assert advise.run(None, schedule=[("A", 5)]) == "the end of the schedule"
    assert seen[0] == {pvs.WRITE[k]["pv"]: [initial[pvs.WRITE[k]["pv"]] - b, initial[pvs.WRITE[k]["pv"]] + b]
                       for k, b in zip(pvs.WRITE, BUDGET)}
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    proposals = [e for e in log if "made" in e]
    writes = [w for w in lines(ledger)[1:] if w["state"] == "done"]
    assert not any(proposals[0]["change"]) and any(proposals[1]["change"])  # the start read again, then BO's first
    for p in proposals:
        for kind, change, step in zip(pvs.WRITE, p["change"], p["step"]):
            mine = [w["delta"] for w in writes if w["proposal"] == p["proposal"] and w["kind"] == kind]
            assert len(mine) == int(np.ceil(abs(change) / step - 1e-9)) and sum(mine) == pytest.approx(change)
    assert any(abs(c) > s for p in proposals for c, s in zip(p["change"], p["step"]))      # a multi-write move
    np.testing.assert_allclose(actuate.state()["net"]["L2_P"], BUDGET[5])                  # at the corner
    actuate.disarm()
