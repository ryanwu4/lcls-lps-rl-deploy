"""plan.py, the crew's trials: a block of return trials, a stop that undoes and disarms, and holds and watches; with
stand-in readings (session.step replaced), BO's generator stubbed (Xopt isn't in this environment) and the writes on
the soft IOC."""
import itertools
import json
import types

import numpy as np
import pytest

from conftest import needs_lcls
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from test_advise import clean, fake, feed  # noqa: F401 (clean: autouse)
from lcls_lps_deploy import actuate, advise, bo, machine, plan, pvs, session

SETPOINTS = [w["pv"] for w in pvs.WRITE.values()]


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(plan, "PROPOSALS", 3)
    monkeypatch.setattr(plan, "_log_path", None)
    # BO's next points: a quarter of the way back to the box's centre, in Xopt's three interpolated steps
    monkeypatch.setattr(bo, "candidates", lambda bounds, rows, settings: [
        {pv: rows[-1][pv] + (np.mean(b) - rows[-1][pv]) * j / 12 for pv, b in bounds.items()} for j in (1, 2, 3)])


@needs_lcls
def test_block(armed, monkeypatch):     # noqa: F811
    """A goal from three fresh steps; one detune (inside DETUNE, the same for every controller), the controllers in
    shuffled order, each run for its proposals and undone; the setpoints end where they began; one plan-log line a
    trial."""
    start, ledger, _ = armed
    n = len(plan.CONTROLLERS)
    feed(monkeypatch, *[fake(40.0 + i % 3) for i in range(3 + n * (1 + plan.PROPOSALS))])
    trials = plan.block(None, seed=7)
    assert [t["stop"] for t in trials] == ["the end of the schedule"] * n
    assert sorted(t["controller"] for t in trials) == sorted(plan.CONTROLLERS)
    detune = trials[0]["detune"]
    assert all(t["detune"] == detune for t in trials) and list(detune) == advise.kinds()
    for kind, (lo, hi) in plan.DETUNE.items():
        assert lo <= abs(detune[kind]) <= hi
    sizes = {(abs(detune[k]) - lo) / (hi - lo) for k, (lo, hi) in plan.DETUNE.items()}
    assert max(sizes) - min(sizes) < 1e-9                                  # the knobs scaled together
    manual = [w for w in lines(ledger)[1:] if w["state"] == "done" and "proposal" not in w and w["undo"] is None]
    for kind in pvs.WRITE:
        moves = [w["delta"] for w in manual if w["kind"] == kind]
        assert len(moves) == n * int(np.ceil(abs(detune[kind]) / pvs.WRITE[kind]["step"]))
        assert sum(moves) == pytest.approx(n * detune[kind])
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)
    assert all(abs(n) < 1e-6 for n in actuate.state()["net"].values())
    logged = [json.loads(line) for line in plan._log_path.read_text().splitlines()]
    assert logged == trials and all(t["order"] == trials[0]["order"] for t in trials)


@needs_lcls
def test_block_stop_undoes_and_disarms(armed, monkeypatch):     # noqa: F811
    """Three unreadable steps in a trial (the beam alert): the plan undoes the session's writes, disarms and raises."""
    start, _, _ = armed
    feed(monkeypatch, *[fake(40.0) for _ in range(4)], *[fake(valid=False) for _ in range(3)])
    with pytest.raises(RuntimeError, match="plan stopped: the beam alert.*undone, back to the arm point; disarmed"):
        plan.block(None, seed=1)
    assert not actuate.state()["armed"] and advise.state() == {"episode": None}
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)


@needs_lcls
def test_block_needs_the_arm_point(armed, monkeypatch):     # noqa: F811
    actuate.move("L1S_P", 0.1)
    with pytest.raises(RuntimeError, match="at its arm point"):
        plan.block(None)
    with pytest.raises(RuntimeError, match="runs disarmed"):            # watch() never writes
        plan.watch(None)


@needs_lcls
def test_budget_used_up_is_a_result(armed, monkeypatch):     # noqa: F811
    """A trial that ends with the budget used up on every knob is a result: the block goes on to the next controller,
    each undone back to the arm point."""
    start, _, _ = armed
    feed(monkeypatch, *[fake(40.0 + i % 3) for i in range(3 + len(plan.CONTROLLERS))])
    monkeypatch.setattr(advise, "run", lambda *args, **kw: plan.BUDGET_USED)
    trials = plan.block(None, seed=3)
    assert [t["stop"] for t in trials] == [plan.BUDGET_USED] * len(plan.CONTROLLERS)
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)


def test_a_hold_waits_for_its_beam(monkeypatch):
    """A hold or a watch waits for a valid reading to start for as long as it would run: more unreadable steps than
    RETRIES + 1 within its minutes are waited out; a block's start gives up after RETRIES + 1."""
    monkeypatch.setattr(plan, "RETRIES", 1)
    clock = itertools.count(0.0, 5.0)                    # plan's clock, 5 s a call: four steps fit in the minute
    monkeypatch.setattr(plan, "time", types.SimpleNamespace(time=lambda: next(clock)))
    feed(monkeypatch, *[fake(valid=False) for _ in range(4)], fake(40.0))
    plan._valid_step(None, 5, minutes=1)
    assert advise._readings[-1]["values"] is not None and len(advise._readings) == 5
    feed(monkeypatch, *[fake(valid=False) for _ in range(3)])
    with pytest.raises(RuntimeError, match="2 invalid readings in a row before the trial"):
        plan._valid_step(None, 5)


def test_watch_and_hold(monkeypatch):
    """watch() runs disarmed for its minutes and logs a "watch" line; hold() refuses unarmed (a hold after a plan's
    stop, not re-armed, would otherwise run as watches). A step with no frames before it is retried. A BO watch's
    episode records BO's settings."""
    feed(monkeypatch, *[fake(40.0 + i % 3) for i in range(3)], session.NoFrames("no frame"),
         *[fake(40.0 + i % 3) for i in range(10)])
    for _ in range(3):
        advise.step(None)
    advise.record_goal("A")
    with pytest.raises(RuntimeError, match="needs an armed session"):
        plan.hold(None, "A", "bo", minutes=0)
    monkeypatch.setattr(advise, "_arm_point", lambda: {w["pv"]: 0.0 for w in pvs.WRITE.values()})   # unarmed: now
    line = plan.watch(None, "A", "bo", minutes=0)
    assert line["trial"] == "watch" and line["stop"] == "the time limit" and line["controller"] == "bo"
    first = json.loads(open(line["episode_log"]).readline())
    assert first["bo"]["settings"] == bo.SETTINGS
    clock = itertools.count(0.0, 10.0)                   # 10 s a call: a few steps fit in the minute
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    n = len(advise._readings)
    assert plan.watch(None, "A", "mbrl", minutes=1)["stop"] == "the time limit"
    assert 2 <= len(advise._readings) - n <= 5
