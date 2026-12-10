"""Advise.py. Goals, episodes and proposals with stand-in readings (session.step replaced), checked against
controller.py's bookkeeping; apply() and cycle() through actuate on the soft IOC; and a proposal from a real step() on
the soft IOC replaying the 2026-03-23 shots."""
import datetime
import itertools
import json
import os
import signal
import time

import numpy as np
import pytest

from conftest import BACKGROUND, needs_lcls
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from lcls_lps_deploy import acquire, actuate, advise, controller, machine, pvs, session

COUNT = itertools.count()
ZERO = np.zeros(6)
BEAM_STATE = "beam off the screen edges in most frames"
ACQUISITION = "5 shots kept"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    for name, value in (("_readings", []), ("_episode", None), ("_proposal", None)):
        monkeypatch.setattr(advise, name, value)
    monkeypatch.setattr(actuate, "episode", None)
    monkeypatch.setattr(actuate, "writes", 0)
    monkeypatch.setattr(actuate, "written_at", 0.0)
    yield
    advise.end_episode()


def fake(time_fwhm=40.0, energy_fwhm=20.0, valid=True, failed=BEAM_STATE):
    """A stand-in step() reading; if not valid, the check `failed` fails (a beam-state one by default; a tuple: each
    of them)."""
    checks = {ACQUISITION: True, BEAM_STATE: True}
    for check in (failed,) if isinstance(failed, str) else failed:
        checks[check] = valid
    reading = {"time_fwhm_px": time_fwhm, "energy_fwhm_px": energy_fwhm, "time_rms_px": 0.8 * time_fwhm,
               "energy_rms_px": 1.9 * energy_fwhm}
    return session.Reading({"valid": valid, "checks": checks, "reading": reading}, f"step_{next(COUNT)}.json", {}, [])


def feed(monkeypatch, *readings):
    """session.step returns these, in order, raising any that is an exception."""
    queue = list(readings)

    def step(*args, **kw):
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(session, "step", step)


def start(monkeypatch, *later):
    """Three valid readings, goal A from them, an episode on the third; then `later` for the following step()s."""
    feed(monkeypatch, fake(40.0), fake(42.0), fake(44.0), *later)
    for _ in range(3):
        advise.step(None)
    goal = advise.record_goal("A")
    advise.use_goal("A")
    return goal


def test_goal_is_the_mean_of_three_valid_readings(monkeypatch):
    feed(monkeypatch, fake(40.0, 20.0), fake(10.0, valid=False), fake(42.0, 22.0), fake(44.0, 24.0))
    for _ in range(3):
        advise.step(None)
    with pytest.raises(RuntimeError, match="needs 3"):
        advise.record_goal("A")
    advise.step(None)
    goal = advise.record_goal("A")
    assert goal["time_fwhm_px"] == pytest.approx(42.0) and goal["energy_fwhm_px"] == pytest.approx(22.0)
    assert goal["time_rms_px"] == pytest.approx(0.8 * 42.0) and set(controller.READING) <= set(goal)
    assert goal["readings"] == [r["reading"].path for r in advise._readings if r["values"]]
    assert json.loads((session.DATA / "goals.json").read_text()) == {"A": goal}


def test_only_the_latest_reading_keeps_its_frames(monkeypatch):
    """A step drops the median crop and PV updates of the reading before it; the latest keeps them for show(), and
    every reading keeps its record and values."""
    feed(monkeypatch, *[fake()._replace(medians={"kept": 1}, updates=[2]) for _ in range(3)])
    for _ in range(3):
        advise.step(None)
    assert [(r["reading"].medians, r["reading"].updates) for r in advise._readings] == [({}, [])] * 2 + [
        ({"kept": 1}, [2])]
    assert all(r["values"] is not None and r["reading"].record["valid"] for r in advise._readings)


def test_goals_kept_until_removed_or_replaced(monkeypatch, tmp_path):
    """The goal store outlives the day: a goal recorded today is used tomorrow (its episode log in tomorrow's folder);
    recording under its name replaces it; once removed, use_goal() refuses with the goals left."""
    goal = start(monkeypatch, fake(50.0))
    monkeypatch.setattr(advise, "_day", lambda: tmp_path)                   # the next day's folder
    advise.step(None)
    advise.use_goal("A")
    assert advise._episode["goal"] == goal and advise._episode["log"].parent == tmp_path
    replaced = advise.record_goal("A")                                       # the last three: 42, 44, 50 px
    assert replaced["time_fwhm_px"] == pytest.approx(136 / 3) and list(advise._goals()) == ["A"]
    advise.remove_goal("A")
    assert advise._episode["goal"] == goal                                   # the running episode keeps its copy
    with pytest.raises(RuntimeError, match="no goal 'A' \\(goals: \\[\\]\\)"):
        advise.use_goal("A")


def test_goal_refused_with_a_write_between(monkeypatch):
    feed(monkeypatch, fake(), fake(), fake(), fake(), fake(), fake())
    advise.step(None)
    monkeypatch.setattr(actuate, "writes", 1)            # a write between the first and the second
    advise.step(None)
    advise.step(None)
    with pytest.raises(RuntimeError, match="write was sent"):
        advise.record_goal("A")
    advise.step(None)                                    # three valid readings after it
    advise.record_goal("A")


def test_shadow_episode_follows_training_bookkeeping(monkeypatch, capsys):
    """Unarmed: proposals are made and logged, never decided, so each next step is "asked for nothing, got nothing"; an
    invalid reading holds; one proposal per reading. The stand-in policy says it is one."""
    goal = start(monkeypatch, fake(10.0, valid=False), fake(41.0, 21.0), fake(43.0, 19.0))
    assert "smoke-test export" in capsys.readouterr().out
    policy = advise.policy()
    reference = controller.Episode(policy, goal, advise._readings[2]["values"])
    first = advise.propose()
    np.testing.assert_array_equal(first["inputs"], reference.inputs())
    np.testing.assert_array_equal(first["action"], policy.act(reference.inputs()))
    assert not first["armed"] and first["net"] == [0.0] * 6
    with pytest.raises(RuntimeError, match="already proposed"):
        advise.propose()
    advise.step(None)
    assert advise.propose() is None and advise.state()["step"] == 0              # held
    for _ in range(2):
        advise.step(None)
        p = advise.propose()
        reference.advance(ZERO, ZERO, advise._readings[-1]["values"])
        np.testing.assert_array_equal(p["inputs"], reference.inputs())
    assert p["episode_step"] == 2 and p["proposal"] == 3
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert log[0]["goal"] == "A" and log[0]["policy"] == advise.POLICY and len(log) == 5        # 3 proposals, 1 hold
    assert log[0]["kinds"] == list(pvs.WRITE)
    assert log[2]["failed"] == [BEAM_STATE] and log[2]["beam_state"]


def test_a_named_controller_runs_its_policy_for_its_episode(monkeypatch):
    """use_goal(controller=<a name in POLICIES>) runs that policy for the episode, and its log names both; outside it
    "mbrl" and kinds() are POLICY's; a policy moving other knobs is refused (Ryan 12-09: "pretrain", "expdata")."""
    monkeypatch.setattr(advise, "POLICIES", {"pretrain": advise.POLICY, "expdata": "jd_data_all_s1"})
    feed(monkeypatch, *[fake(40.0 + i % 3) for i in range(4)])
    for _ in range(3):
        advise.step(None)
    advise.record_goal("A")
    first = advise.use_goal("A", controller="expdata")
    assert first["controller"] == "expdata" and first["policy"] == "jd_data_all_s1"
    assert advise.policy().name == "jd_data_all_s1"
    advise.step(None)
    p = advise.propose()
    np.testing.assert_array_equal(p["action"], advise.policy("jd_data_all_s1").act(np.asarray(p["inputs"])))
    advise.end_episode()
    assert advise.policy().name == advise.POLICY
    monkeypatch.setattr(advise, "POLICIES", {"pretrain": advise.POLICY, "expdata": "jd_data_ph_s1"})
    with pytest.raises(ValueError, match="must move the same knobs"):
        advise.use_goal("A", controller="expdata")


def test_alert_after_beam_state_holds(monkeypatch, capsys):
    """Holds with a beam-state fault count towards the alert; acquisition faults neither count nor reset it; a valid
    reading resets it. The alert prints once, at ALERT_HOLDS, and is logged with the net move."""
    start(monkeypatch, fake(valid=False), fake(valid=False, failed=ACQUISITION), fake(valid=False),
          fake(valid=False), fake(valid=False), fake(), fake(valid=False))
    advise.propose()
    counts = []
    for _ in range(5):
        advise.step(None)
        assert advise.propose() is None
        counts.append(advise.state()["beam_holds"])
    assert counts == [1, 1, 2, 3, 4] and capsys.readouterr().out.count("ALERT") == 1
    advise.step(None)
    assert advise.propose() is not None and advise.state()["beam_holds"] == 0
    advise.step(None)
    advise.propose()
    assert advise.state()["beam_holds"] == 1
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert sum("alert" in e for e in log) == 1 and sum("held" in e for e in log) == 6


def test_no_beam_is_an_acquisition_hold(monkeypatch, capsys):
    """With no beam (the peak cut in most frames) the edge and shot checks can fail too: an acquisition hold, not counted
    towards the alert. The XTCAV off is an acquisition hold too. The beam on the edge, with the beam there, counts."""
    no_beam = ("beam: peak >= 400 in most frames", ACQUISITION, BEAM_STATE)
    start(monkeypatch, *[fake(valid=False, failed=no_beam) for _ in range(2)], fake(valid=False, failed="XTCAV on"),
          *[fake(valid=False, failed=(ACQUISITION, BEAM_STATE)) for _ in range(3)])
    for _ in range(3):
        advise.step(None)
        assert advise.propose() is None
    assert advise.state()["beam_holds"] == 0 and "ALERT" not in capsys.readouterr().out
    for _ in range(3):
        advise.step(None)
        advise.propose()
    assert advise.state()["beam_holds"] == 3 and "ALERT" in capsys.readouterr().out


def test_goal_outside_training_is_recorded_with_a_warning(monkeypatch, capsys):
    monkeypatch.setitem(advise.policy().manifest, "envelope", {"goal_px": {"time_fwhm_px": [20.0, 120.0]}})
    feed(monkeypatch, fake(15.0), fake(15.0), fake(15.0))
    for _ in range(3):
        advise.step(None)
    goal = advise.record_goal("A")
    assert goal["outside_training"] == ["time_fwhm_px 15.0 px is outside the trained 20.0-120.0 px, by 5.0 px"]
    assert "warning: goal A" in capsys.readouterr().out and advise._goals()["A"] == goal


def test_period_is_logged_and_flagged(monkeypatch, capsys):
    """Each proposal logs the time since the reading the episode last advanced on, flagged over the trained range."""
    monkeypatch.setitem(advise.policy().manifest, "envelope", {"step_period_s": [10.0, 40.0]})
    start(monkeypatch, fake())
    first = advise.propose()
    advise.step(None)
    advise._readings[-1]["began"] = advise._readings[2]["began"] + 50.0
    p = advise.propose()
    assert first["period_s"] is None and p["period_s"] == pytest.approx(50.0)
    assert "period 50 s (over the trained 40 s)" in capsys.readouterr().out


def test_episode_restarts_after_its_length(monkeypatch):
    start(monkeypatch, fake(41.0), fake(42.0))
    monkeypatch.setitem(advise.policy().manifest, "episode_length", 1)
    advise.propose()
    advise.step(None)
    restarted = advise.propose()                          # advanced to step 1 = the length: a new episode
    reference = controller.Episode(advise.policy(), advise._episode["goal"], advise._readings[-1]["values"])
    np.testing.assert_array_equal(restarted["inputs"], reference.inputs())
    assert restarted["episode_step"] == 0
    assert any(json.loads(line).get("restarted") for line in advise._episode["log"].read_text().splitlines())


def test_manual_moves_refused_during_an_episode(monkeypatch):
    start(monkeypatch)
    for kind in ("L1S_P", "L2_A"):
        with pytest.raises(RuntimeError, match="episode on goal A"):
            actuate.move(kind, 0.1)
    advise.end_episode()
    with pytest.raises(RuntimeError, match="not armed"):
        actuate.move("L1S_P", 0.1)


def test_reading_must_follow_the_last_write(monkeypatch):
    start(monkeypatch, fake())
    advise.propose()
    monkeypatch.setattr(actuate, "writes", 1)
    with pytest.raises(RuntimeError, match="step\\(\\) again"):
        advise.propose()
    advise.step(None)
    assert advise.propose()["proposal"] == 2


def test_cycle_unarmed_asks_nothing(monkeypatch):
    start(monkeypatch, fake())
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked while unarmed"))
    p = advise.cycle(None)
    assert p["proposal"] == 1 and p["decision"] is None
    with pytest.raises(RuntimeError, match="not armed"):
        advise.apply()
    assert advise.state()["episode"] == "A" and p["decision"] is None
    with pytest.raises(RuntimeError, match="no goal 'B'"):
        advise.use_goal("B")
    first = advise._episode["log"]
    advise.use_goal("A")                                  # a new episode ends the running one
    assert json.loads(first.read_text().splitlines()[-1])["ended"]


def test_set_goal_keeps_the_history():
    """controller.Episode.set_goal(): a goal change mid-episode as training's, history and cumulative change kept, the
    goal error against the new goal with trend 0."""
    p = advise.policy()
    e = controller.Episode(p, {"time_fwhm_px": 45.0, "energy_fwhm_px": 20.0}, fake(40.0).record["reading"])
    e.advance(np.full(6, 0.5), np.full(6, 0.1), fake(42.0).record["reading"])
    history, change = e.history.copy(), e.change.copy()
    e.set_goal({"time_fwhm_px": 60.0, "energy_fwhm_px": 20.0}, fake(42.0).record["reading"])
    assert np.array_equal(e.history, history) and np.array_equal(e.change, change)
    assert e.error[0] == pytest.approx((np.log10(42.0) - np.log10(60.0)) / 0.05)
    assert np.array_equal(e.error, e.error_before)


def test_run_unarmed_is_a_watch(monkeypatch, capsys):
    """Unarmed, run() is a watch: proposals made and logged as shadow, nothing decided or written, the episode advancing
    as "asked for nothing, got nothing"; it stops at the end of its schedule, or at the time limit before a step that
    would begin after it."""
    start(monkeypatch, fake(50.0), fake(48.0), *[fake(46.0) for _ in range(6)])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.full(6, 0.5))
    assert advise.run(None, schedule=[("A", 2)]) == "the end of the schedule"
    assert "a watch" in capsys.readouterr().out
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    proposals = [e for e in log if "made" in e]
    assert [p["armed"] for p in proposals] == [False, False] and not any("applied" in e for e in log)
    assert proposals[1]["inputs"][:6] == [0.0] * 6 and log[-2]["armed"] is False       # cumulative change 0
    clock = itertools.count(0.0, 10.0)                                                   # 10 s a call
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    assert advise.run(None, minutes=1) == "the time limit"
    assert 3 <= advise._episode["n"] <= 6                                                # a few more steps


def test_run_retries_holds(monkeypatch, capsys):
    """retries: holds are retried, up to `retries` in a row, then it stops; a valid reading in between resets the
    count. Unarmed (a watch) the beam alert is printed and logged but doesn't stop it; armed it does (test_plan's block
    stop)."""
    acq = dict(valid=False, failed=ACQUISITION)
    start(monkeypatch, fake(**acq), fake(**acq), fake(), fake(**acq), fake(**acq), fake(**acq),
          *[fake(valid=False) for _ in range(4)])
    assert advise.run(None, retries=2) == "3 holds in a row"
    assert advise._episode["n"] == 1
    assert advise.run(None, retries=3) == "4 holds in a row"
    assert advise.state()["beam_holds"] == 4 and "a watch goes on" in capsys.readouterr().out


def test_run_holds_on_a_step_that_raises(monkeypatch, capsys):
    """A step with no frames, or a camera readback that didn't answer, is an acquisition hold in run(): logged,
    retried, counted towards `retries` (None: no limit), never towards the alert."""
    start(monkeypatch, session.NoFrames("no frame"), TimeoutError("no answer from the camera"), fake(), fake(),
          TimeoutError("no answer from the camera"), TimeoutError("no answer from the camera"))
    assert advise.run(None, schedule=[("A", 2)], retries=None) == "the end of the schedule"
    assert advise.run(None, retries=1) == "2 holds in a row"
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    held = [e for e in log if "held" in e]
    assert len(held) == 4 and not any(e["beam_state"] for e in held) and "NoFrames" in held[0]["failed"][0]
    assert "hold, acquisition (no frame)" in capsys.readouterr().out


@needs_lcls
def test_apply_writes_through_actuate(armed, monkeypatch):     # noqa: F811
    initial, ledger, _ = armed
    start(monkeypatch, fake(41.0), fake(42.0))
    action = np.array([0.4, -0.5, 0.0, 0.2, 1.0, -1.0])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: action)
    p = advise.propose()
    step = np.array(advise.policy().manifest["action_step"])
    assert p["armed"] and p["change"] == pytest.approx(action * step)
    applied = advise.apply()
    assert applied["decision"] == "applied" and applied["applied"] == pytest.approx(action * step)
    done = [e for e in lines(ledger)[1:] if e["state"] == "done"]
    assert [(e["kind"], e["delta"], e["proposal"]) for e in done] == [
        (k, pytest.approx(c), 1) for k, c in zip(pvs.WRITE, action * step) if c]          # L1X_A's 0 isn't written
    name = pvs.WRITE["L2_A"]["pv"]
    assert machine.get(name) == pytest.approx(initial[name] + 5.0)
    with pytest.raises(RuntimeError, match="no proposal to decide"):
        advise.apply()
    advise.step(None)
    second = advise.propose()                             # the episode's next step: the applied action and change
    reference = controller.Episode(advise.policy(), advise._episode["goal"], advise._readings[2]["values"])
    reference.advance(action, action * step, advise._readings[-1]["values"])
    np.testing.assert_allclose(second["inputs"], reference.inputs(), atol=1e-12)
    with pytest.raises(RuntimeError, match="episode on goal A"):
        actuate.move("L1S_P", 0.1)
    actuate.undo_all()                                    # ends the episode
    with pytest.raises(RuntimeError, match="no episode running"):
        advise.propose()


@needs_lcls
def test_proposals_use_the_session_settings(fresh, monkeypatch):     # noqa: F811
    """Armed with a step setting and a budget: the episode's inputs end with the setting, the change is the action times
    the session's step, clipped to its budget. Armed again at another setting, the episode refuses to propose."""
    actuate.arm("test", budget={"L1S_P": 0.4}, step_scale={k: 0.5 for k in pvs.WRITE})
    start(monkeypatch, fake(), fake(), fake())
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]))
    p = advise.propose()
    assert p["step"] == pytest.approx([0.25, 0.25, 0.25, 0.25, 2.5, 0.25])
    assert p["change"] == pytest.approx([0.0, 0.25, 0.0, 0.0, 0.0, -0.25]) and p["budget"][1] == 0.4
    assert p["inputs"][-6:] == [0.5] * 6
    advise.apply()
    advise.step(None)
    assert advise.propose()["change"][1] == pytest.approx(0.15)          # 0.4 - 0.25 left on L1S phase
    actuate.disarm()
    actuate.arm("test")
    advise.step(None)
    with pytest.raises(RuntimeError, match="use_goal"):
        advise.propose()


@needs_lcls
def test_a_session_armed_without_the_policys_knobs_is_refused(fresh, monkeypatch):     # noqa: F811
    actuate.arm("test", kinds=["L1S_P", "L1X_P", "L2_P"])                # the phases, for the 6-knob policy
    with pytest.raises(RuntimeError, match="not the policy's knobs"):
        start(monkeypatch)                                                # at use_goal()


@needs_lcls
def test_cycle_asks_and_decides(armed, monkeypatch):     # noqa: F811
    _, ledger, _ = armed
    start(monkeypatch, fake(), fake(), fake())
    action = np.array([0.0, 0.4, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: action)
    answers = iter(["y", "", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert advise.cycle(None)["decision"] == "applied"
    assert advise.cycle(None)["decision"] == "declined"
    monkeypatch.setattr(advise, "EXPIRE_S", 0.0)
    assert advise.cycle(None)["decision"] == "expired"
    reference = controller.Episode(advise.policy(), advise._episode["goal"], advise._readings[2]["values"])
    for a, change, r in ((ZERO, ZERO, 3), (action, action * 0.5, 4), (ZERO, ZERO, 5)):
        reference.advance(a, change, advise._readings[r]["values"])     # applied, then declined: 0 and 0
    np.testing.assert_allclose(advise._proposal["inputs"], reference.inputs(), atol=1e-12)
    assert [e["kind"] for e in lines(ledger)[1:] if e["state"] == "done"] == ["L1S_P"]
    decisions = [json.loads(line) for line in advise._episode["log"].read_text().splitlines() if "decision" in line]
    assert [d["decision"] for d in decisions if d["decision"]] == ["applied", "declined", "expired"]


@needs_lcls
def test_failed_write_ends_the_episode(armed, monkeypatch):     # noqa: F811
    start(monkeypatch)
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    put = actuate.put_setpoint
    monkeypatch.setattr(actuate, "put_setpoint", lambda target: put({n: v + 0.1 for n, v in target.items()}))
    advise.propose()
    path = advise._episode["log"]
    with pytest.raises(RuntimeError, match="disarmed"):
        advise.apply()
    assert actuate.episode is None and not actuate.state()["armed"]
    log = [json.loads(line) for line in path.read_text().splitlines()]
    assert log[-2]["decision"] == "failed" and log[-1]["ended"]


@needs_lcls
def test_propose_from_a_real_step(replay, monkeypatch):
    """advise.step() on the soft IOC serving the 2026-03-23 shots: a valid reading, and a proposal the policy makes
    from it."""
    monkeypatch.setattr(acquire, "EVERY_S", 0.25)               # the soft IOC publishes at 5 Hz
    replay()
    reading = advise.step(session.load_background(BACKGROUND))
    assert reading.record["valid"], reading.record["checks"]
    values = advise._readings[-1]["values"]
    assert values == {k: reading.record["reading"][k] for k in controller.READING}
    goal = {k: 0.9 * v for k, v in values.items()}
    (session.DATA / "goals.json").write_text(json.dumps({"A": {"time": "now", **goal}}))
    advise.use_goal("A")
    p = advise.propose()
    expected = advise.policy().act(controller.Episode(advise.policy(), goal, values).inputs())
    np.testing.assert_array_equal(p["action"], expected)


@needs_lcls
def test_run_until_the_budget_is_used_up(armed, monkeypatch):     # noqa: F811
    """Unattended at full scale on L1S and L2 phase, which reach their budgets (1 deg) after 2 writes of 0.5 deg; the
    next proposal is clipped to 0 on every knob and the run stops there, leaving it undecided."""
    _, ledger, _ = armed
    start(monkeypatch, *[fake() for _ in range(6)])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    assert advise.run(None) == "the budget used up on every knob"
    done = [e for e in lines(ledger)[1:] if e["state"] == "done"]
    assert [e["kind"] for e in done] == ["L1S_P", "L2_P"] * 2
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert [d["decision"] for d in log if "applied" in d] == ["applied (unattended)"] * 2          # decision lines
    assert advise._proposal["decision"] is None and log[-1]["reason"] == "the budget used up on every knob"


@needs_lcls
def test_run_with_a_goal_schedule(armed, monkeypatch):     # noqa: F811
    """A schedule [(A, 2), (B, 2)]: two applied proposals on A, then B takes over mid-episode (after that step's
    advance, as training's goal changes), two more, and the run stops at the end of the schedule."""
    start(monkeypatch, fake(60.0), fake(62.0), fake(64.0), *[fake(50.0) for _ in range(4)])
    for _ in range(3):
        advise.step(None)
    advise.record_goal("B")
    action = np.array([0.2, 0.2, 0.0, 0.0, 0.0, 0.2])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: action)
    reference = controller.Episode(advise.policy(), advise._goals()["A"], advise._readings[2]["values"])
    assert advise.run(None, schedule=[("A", 2), ("B", 2)]) == "the end of the schedule"
    change = action * np.array(advise.policy().manifest["action_step"])
    reference.advance(ZERO, ZERO, advise._readings[6]["values"])
    reference.advance(action, change, advise._readings[7]["values"])
    reference.advance(action, change, advise._readings[8]["values"])
    reference.set_goal(advise._goals()["B"], advise._readings[8]["values"])
    log = advise._episode["log"].read_text().splitlines()
    third = [json.loads(line) for line in log if '"proposal": 3,' in line][0]
    np.testing.assert_allclose(third["inputs"], reference.inputs(), atol=1e-12)
    assert advise.state()["episode"] == "B" == actuate.episode and advise._episode["n"] == 4


@needs_lcls
def test_run_stops_on_a_hold_and_reports_the_schedule_left(armed, monkeypatch, capsys):     # noqa: F811
    """With retries=0 a hold stops the run and the schedule; what is left of it is printed. A goal switch asked for but
    not yet made (the hold came first) is dropped, so later approved cycles keep the episode's goal."""
    start(monkeypatch, fake(), fake(valid=False, failed=ACQUISITION), fake(valid=False, failed=ACQUISITION))
    assert advise.run(None, schedule=[("A", 3)], retries=0) == "a hold"
    assert "schedule left: [('A', 2)]" in capsys.readouterr().out
    advise._save_goals({**advise._goals(), "B": {**advise._goals()["A"], "time_fwhm_px": 70.0}})
    assert advise.run(None, schedule=[("B", 2)], retries=0) == "a hold"
    assert "schedule left: [('B', 2)]" in capsys.readouterr().out
    assert "next_goal" not in advise._episode and advise.state()["episode"] == "A"


@needs_lcls
def test_ctrl_c_during_a_write_waits_for_it(armed, monkeypatch):     # noqa: F811
    """Ctrl-C (SIGINT) while a write is in flight: the write finishes, is checked and logged, so does the proposal's
    other write, the proposal is decided as applied, and then the run stops; no write is left pending."""
    _, ledger, _ = armed
    start(monkeypatch, fake(), fake())
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.0, 0.4, 0.0, 0.0, 0.0, 0.4]))
    put = actuate.put_setpoint

    def interrupted(target):
        os.kill(os.getpid(), signal.SIGINT)
        put(target)
    monkeypatch.setattr(actuate, "put_setpoint", interrupted)
    assert advise.run(None) == "Ctrl-C"
    entries = lines(ledger)[1:]
    assert [(e["kind"], e["state"]) for e in entries] == [("L1S_P", "pending"), ("L1S_P", "done"), ("L2_P", "pending"),
                                                          ("L2_P", "done")]
    assert advise._proposal["decision"] == "applied (unattended)" and actuate.state()["pending"] == []


@needs_lcls
def test_pre_shift_record(replay, monkeypatch, capsys):
    """pre_shift() on the soft IOC: the stand-in policy named as one, the XTCAV amplitude under each name (None where it
    doesn't answer), the setpoints, the BC currents and the beam rate read, entered values checked against the envelope
    where it has a range and recorded as given."""
    replay()
    time.sleep(1.0)                                 # the replay's frames are streaming
    monkeypatch.setitem(advise.policy().manifest, "envelope", {"budget": {"l1s_phase_deg": [2.0, 4.0]},
                                                               "step_scale": {"l2_amp_mev": [0.3, 1.5]}})
    entered = {"charge_pC": 170.0, "budget": {"L1S_P": 1.0}, "step_scale": {"L2_A": 0.5}, "tcav_calibration": None}
    record = advise.pre_shift(entered)
    rows = {r["item"]: r for r in record["table"]}
    assert rows["budget L1S_P (entered)"]["inside"] is False and rows["step_scale L2_A (entered)"]["inside"] is True
    assert rows["XTCAV amplitude TCAV:DMPH:360:0:FB_FAST_AACTCUHBR"]["value"] == 50.0
    assert rows["XTCAV amplitude TCAV:DMP0:360:0:FB_FAST_AACTCUHBR"]["value"] is None
    assert rows["camera pixel size, um"]["value"] == 27.47 and rows["L2_A setpoint, MeV"]["value"] > 5000
    assert rows["beam rate, Hz (BC2 bunch-length updates in 2 s)"]["value"] > 0
    out = capsys.readouterr().out
    [saved] = advise._day().glob("session_*.json")
    assert json.loads(saved.read_text())["entered"] == entered and "OUTSIDE" in out and "smoke-test export" in out


def test_a_reading_outside_the_trained_window_is_a_beam_state_hold(monkeypatch):
    m = dict(advise.policy().manifest)
    m["envelope"] = {**m.get("envelope", {}), "window_px": {"time_fwhm_px": [3.0, 200.0], "energy_fwhm_px": [3.0, 200.0],
                                                            "time_rms_px": [3.0, 120.0], "energy_rms_px": [3.0, 120.0]}}
    monkeypatch.setattr(advise.policy(), "manifest", m)
    inside, outside = fake(150.0), fake(250.0)
    assert advise.checks(inside)[advise.TRAINED_WINDOW] and advise.values(inside) is not None
    assert not advise.checks(outside)[advise.TRAINED_WINDOW] and advise.values(outside) is None
    assert advise.TRAINED_WINDOW.startswith(advise.BEAM_STATE)


@needs_lcls
def test_day_check_with_the_opposite_l2_sign_keeps_mbrl_shadow(armed, monkeypatch, tmp_path):     # noqa: F811
    """A day check that found the time FWHM falling with L2 phase: apply() refuses an MBRL proposal (it stays
    undecided, nothing is written); with the archived sign, or no day check, it applies."""
    _, ledger, _ = armed
    summary = {"l2_phase_time_fwhm_sign_ok": False, "step_setting": 0.5, "why": "test"}
    (tmp_path / "day.json").write_text(json.dumps({"summary": summary}))
    advise.load_day_check(tmp_path / "day.json")
    start(monkeypatch, fake(41.0), fake(42.0))
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    advise.propose()
    with pytest.raises(RuntimeError, match="stay shadow"):
        advise.apply()
    assert [e for e in lines(ledger)[1:] if e["state"] == "done"] == []
    monkeypatch.setattr(advise, "DAY_CHECK", {**summary, "l2_phase_time_fwhm_sign_ok": True})
    assert advise.apply()["decision"] == "applied"


@needs_lcls
def test_amplitude_writes_are_paced(armed, monkeypatch):     # noqa: F811
    """A proposal's amplitude writes after its first write wait AMPLITUDE_PAUSE_S; phase writes don't."""
    _, ledger, _ = armed
    monkeypatch.setattr(actuate, "AMPLITUDE_PAUSE_S", 0.3)
    start(monkeypatch, fake(41.0), fake(42.0))
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0]))
    advise.propose()
    advise.apply()
    done = [e for e in lines(ledger)[1:] if e["state"] == "done"]
    assert [e["kind"] for e in done] == ["L1S_A", "L1S_P", "L2_A"]
    t = [datetime.datetime.fromisoformat(e["time"]).timestamp() for e in done]
    assert t[1] - t[0] < 0.3 <= t[2] - t[1]          # L1S_A first: no wait; L1S_P a phase; L2_A waits
