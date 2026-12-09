"""simplex.py, Nelder-Mead in the policy's place: its search against Xopt 2.7's NelderMeadGenerator, its bookkeeping,
a toy beam it settles on, and a closed-loop run through advise on the soft IOC, with moves longer than one write."""
import json

import numpy as np
import pytest

from conftest import needs_lcls
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from test_advise import clean, fake, start  # noqa: F401 (clean: autouse)
from lcls_lps_deploy import actuate, advise, controller, pvs, simplex

MANIFEST = controller.Policy("lcls_smoke_linear_6knob").manifest
GOAL = {"time_fwhm_px": 40.0, "energy_fwhm_px": 20.0}
FIRST = [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7]]
# Xopt 2.7.0's NelderMeadGenerator in the box [-1, 1]^2 from the simplex FIRST: its points for three costs (generated
# in the slac-rl env, 12-01). "edge" has its minimum outside the box, so its points are clipped.
COSTS = {"quad": lambda p: (p[0] - 0.3) ** 2 + 2 * (p[1] + 0.2) ** 2,
         "abs": lambda p: abs(p[0] + 0.45) + 0.5 * abs(p[1] - 0.6),
         "edge": lambda p: (p[0] - 1.4) ** 2 + (p[1] - 0.1) ** 2}
XOPT = {
    "quad": [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7], [0.75, 0.3], [0.875, 0.1], [0.625, 0.1], [0.5625, -0.1],
             [0.9375, -0.5], [0.828125, -0.25], [0.515625, -0.45], [0.25, -0.3], [-0.0390625, -0.325], [0.296875, 0.05],
             [0.3515625, -0.075], [0.0390625, -0.275], [0.169921875, -0.23125], [0.068359375, -0.45625],
             [0.28076171875, -0.1703125], [0.20068359375, -0.1015625], [0.2376708984375, -0.250390625],
             [0.3485107421875, -0.189453125], [0.3916015625, -0.109375], [0.276153564453125, -0.21513671875],
             [0.208404541015625, -0.19599609375], [0.313484191894531, -0.1910888671875]],
    "abs": [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7], [0.25, 0.7], [0.0, 0.8], [0.0, 0.6], [-0.25, 0.55], [-0.75, 0.85],
            [-1.0, 0.6], [-0.25, 0.75], [0.25, 0.45], [-0.5, 0.75], [-0.5, 0.55], [-0.625, 0.45], [-0.75, 0.75],
            [-0.375, 0.6], [-0.375, 0.4], [-0.46875, 0.6625], [-0.59375, 0.6125], [-0.4296875, 0.603125],
            [-0.3984375, 0.715625], [-0.474609375, 0.59140625], [-0.435546875, 0.53203125],
            [-0.44384765625, 0.5646484375], [-0.39892578125, 0.5763671875], [-0.4556884765625, 0.587646484375],
            [-0.4415283203125, 0.626123046875], [-0.467529296875, 0.61064453125],
            [-0.43914794921875, 0.6050048828125], [-0.45330810546875, 0.5665283203125]],
    "edge": [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7], [0.75, 0.3], [0.875, 0.1], [1.0, 0.1], [1.0, -0.1], [1.0, -0.3],
             [1.0, -0.1], [1.0, -0.1], [1.0, -0.05], [1.0, 0.15], [1.0, 0.3], [1.0, 0.0375], [1.0, 0.2125],
             [1.0, 0.08125], [1.0, 0.03125], [1.0, 0.1203125], [1.0, 0.0609375], [1.0, 0.10546875]]}


def reading(time_fwhm=40.0, energy_fwhm=20.0):
    return {"time_fwhm_px": time_fwhm, "energy_fwhm_px": energy_fwhm, "time_rms_px": 30.0, "energy_rms_px": 35.0}


@pytest.mark.parametrize("name", list(XOPT))
def test_search_is_xopts(name):
    search = simplex.nelder_mead(np.array(FIRST), {})
    points, point = [], next(search)
    for _ in XOPT[name]:
        points.append(point)
        point = search.send(COSTS[name](point))
    np.testing.assert_allclose(points, XOPT[name], rtol=0, atol=1e-12)


def test_cost_is_the_training_rewards_goal_part():
    """Each goal's |log10(reading / goal)| over its scale (0.05), summed: lcls_rl/env.py's reward, less its action
    cost."""
    assert simplex.cost(reading(40.0 * 10 ** 0.05, 20.0 / 10 ** 0.1), GOAL, MANIFEST["goals"]) == pytest.approx(3.0)


def test_episode_bookkeeping():
    """The first simplex: the start and one step along each control (towards +1 unless that leaves the box); the start's
    reading is its first cost. A move not made (declined) asks for the same point again; a goal change starts a new
    simplex where the beam is."""
    budget = np.array([1.0, 2.0, 1.0, 3.0, 20.0, 2.0])
    p = simplex.Policy(MANIFEST, budget)
    net = np.array([0.9, 0.0, 0.0, 0.0, 0.0, -0.3])
    e = simplex.Episode(p, GOAL, reading(40.0 * 10 ** 0.1), step_scale=[0.5] * 6, net=net)
    step = 0.5 * np.asarray(MANIFEST["action_step"])
    first = np.vstack([net / budget] + [net / budget + np.eye(6)[k] * step[k] / budget[k] * (-1 if k == 0 else 1)
                                        for k in range(6)])
    np.testing.assert_allclose(e.state["sim"], first)
    assert e.state["fsim"][0] == pytest.approx(2.0) and np.isnan(e.state["fsim"][1:]).all()
    np.testing.assert_allclose(e.target, first[1])
    action = p.act(e.inputs())
    np.testing.assert_allclose(action * step, [-step[0], 0, 0, 0, 0, 0], atol=1e-12)
    e.advance(np.zeros(6), np.zeros(6), reading(40.0 * 10 ** 0.05))     # declined: still asks for the same point
    np.testing.assert_allclose(e.target, first[1])
    assert e.steps == 1 and e.cost == pytest.approx(1.0)
    e.advance(action, action * step, reading(40.0 * 10 ** 0.05))        # reached: its cost read, the next point asked
    assert e.state["fsim"][1] == pytest.approx(1.0)
    np.testing.assert_allclose(e.target, e.state["sim"][2])
    e.set_goal({**GOAL, "time_fwhm_px": 40.0 * 10 ** 0.05}, reading(40.0 * 10 ** 0.05))
    assert e.cost == pytest.approx(0.0) and not e.parked and not e.over and not e.scaled
    np.testing.assert_allclose(e.state["sim"][0], e.net / p.budget)


def test_settles_on_a_linear_beam():
    """A noiseless beam whose log widths are linear in the phases (the amplitudes don't move it): from a cost of 2, the
    simplex brings it under 0.5, moving more than one step at a time when it asks, then parks: no move after."""
    budget = np.array([1.0, 2.0, 1.0, 3.0, 20.0, 2.0])
    p = simplex.Policy(MANIFEST, budget)
    gain = np.array([[0, -0.08, 0, 0.01, 0, 0.12], [0, 0.03, 0, 0.0, 0, -0.14]])      # log10 per unit, time and energy
    best = np.array([0.0, 0.6, 0.0, -0.5, 0.0, -0.4])

    def beam(net):
        t, en = gain @ (net - best)
        return reading(40.0 * 10 ** t, 20.0 * 10 ** en)
    net = np.zeros(6)
    e = simplex.Episode(p, GOAL, beam(net))
    costs, moves, parked_at = [e.cost], [], None
    for i in range(200):
        action = p.act(e.inputs())
        change = np.clip(action * e.step, -p.budget - net, p.budget - net)
        net = net + change
        e.advance(action, change, beam(net))
        costs.append(e.cost)
        moves.append(np.abs(change) / e.step)
        if e.parked and parked_at is None:
            parked_at = i
    assert costs[0] > 2 and min(costs) < 0.5 and np.max(moves) > 1.0
    assert parked_at is not None and np.max(moves[parked_at + 2:]) == 0.0


@needs_lcls
def test_closed_loop_through_advise(armed, monkeypatch):     # noqa: F811
    """use_goal(controller="simplex") and run(): a move longer than one write is made in equal writes within the step,
    all under its proposal's number; the simplex's position is the session's net move; its settings in the log."""
    _, ledger, _ = armed
    start(monkeypatch, fake(44.0), fake(50.0), fake(60.0), fake(48.0), fake(52.0), fake(41.0))
    with pytest.raises(ValueError, match="'mbrl', 'bo', 'simplex' or 'none'"):
        advise.use_goal("A", controller="pid")
    first = advise.use_goal("A", controller="simplex")
    assert first["controller"] == "simplex" and first["simplex"]["settings"] == simplex.SETTINGS
    assert advise.run(None, schedule=[("A", 6)]) == "the end of the schedule"
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    proposals = [e for e in log if "made" in e]
    writes = [w for w in lines(ledger)[1:] if w["state"] == "done"]
    budget = np.array([pvs.WRITE[k]["budget"] for k in pvs.WRITE])
    for p in proposals:
        np.testing.assert_allclose(np.asarray(p["inputs"][:6]) * budget, p["net"], atol=1e-6)
        for kind, change, step in zip(pvs.WRITE, p["change"], p["step"]):
            mine = [w["delta"] for w in writes if w["proposal"] == p["proposal"] and w["kind"] == kind]
            assert len(mine) == int(np.ceil(abs(change) / step - 1e-9)) and sum(mine) == pytest.approx(change)
            assert all(abs(d) <= step + 1e-9 for d in mine)
    assert [d["decision"] for d in log if "applied" in d] == ["applied (unattended)"] * 6
    actuate.disarm()
