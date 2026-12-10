"""The machine development shift's trials as one call each, so a shift crew can run them without Ryan
(docs/shift_crew.md). Only strings advise's and actuate's calls together: the same steps, goals, episodes, run(), ledger
and undo underneath.

  block(...)   return trials: a goal where the beam is, then for each controller in shuffled order: the same detune,
               32 closed-loop proposals, undo_all() back to the goal's setpoints (armed at the default budget)
  hold(...)    one controller holding a goal for 15 min (armed at the console's HOLD_BUDGET, the trial limits)
  watch(...)   the same, disarmed, for stretches with ops' bunch-length feedbacks on (shadow proposals, nothing
               written)
  new_goal(...) a fresh goal where the beam is (steps until 3 are valid): before every hold, as block() records its goal
  scan(...)    the morning's one-knob scan (L2 phase +-0.5 deg in 0.1 deg moves), then undo_all() and the day check
               on it (tools/day_check.py), for advise.load_day_check() and the L2-sign guard

Each trial is a line in the day's plan log (data/<date>_V2/plan_<HHMMSS>.jsonl, one per kernel): what was run, its
episode log, why it stopped. Holds (no reading, or an unreadable one) are retried: RETRIES in a row in a block, and in a
hold or a watch until its time limit (beam trips outlast a few steps). A trial that ends with the budget used up on
every knob is a result, not a stop. Any other stop (the beam alert, too many holds, an error) stops the plan:
armed, it undoes the session's writes and disarms, then raises with what to do next; after a failed write actuate has
disarmed already and nothing more is written. Ctrl-C stops it where it is (a write in flight finishes first):
undo_all() or keep is the crew's call.
"""
from __future__ import annotations

import datetime
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from . import actuate, advise, session

CONTROLLERS = ("pretrain", "expdata", "bo", "none")  # a block's (Ryan 12-09): both policies (advise.POLICIES), Zihan's
                                                      # BO, no action; simplex by controllers=(..., "simplex")
# Each block's detune per knob (pvs.WRITE's unit), drawn uniformly between these (the policy's knobs scaled together),
# each knob's sign at random but L2 phase's opposite to L1S phase's: their time-FWHM slopes have opposite signs on all
# 6 archived plants, so same signs nearly cancel (12-09 audit; FACET's same-sign detunes started at the goal, 12-03)
# (FACET's rule: a quarter to a half of the default budget)
DETUNE = {"L1S_A": (0.25, 0.5), "L1S_P": (0.25, 0.5), "L1X_A": (0.25, 0.5), "L1X_P": (0.75, 1.5), "L2_A": (5.0, 10.0),
          "L2_P": (0.25, 0.5)}
PROPOSALS = 32                                      # per return trial, as at FACET
HOLD_MINUTES = 15                                   # Ryan 12-09: 15 min, as FACET's holds ran
RETRIES = 20                                        # holds in a row before a block stops
BUDGET_USED = "the budget used up on every knob"    # run()'s stop when every proposal is clipped to 0: a trial result

_log_path = None


def block(background, goal: str = "return", shots: int = session.SHOTS, controllers=CONTROLLERS,
          seed: int | None = None) -> list[dict]:
    """One block of return trials. Needs an armed session with nothing written since arm() or its last undo (net 0),
    so every trial starts and ends at the same setpoints. Takes steps until goal `goal` can be recorded where the beam
    is, draws the block's detune of the policy's knobs (DETUNE), then for each of `controllers` in shuffled order:
    detunes (each write within the session's step), takes a step, use_goal(goal, controller), run() for PROPOSALS
    proposals, end_episode(), undo_all(). Returns the trials' plan-log lines."""
    state = actuate.state()
    if not state["armed"] or any(abs(n) > 1e-6 for n in state["net"].values()):
        raise RuntimeError("block() needs an armed session at its arm point (net 0): arm(), or undo_all() first")
    advise.end_episode()                                # the detunes are manual moves
    rng = np.random.default_rng(seed)
    size = rng.uniform()
    detune = {k: float(rng.choice([-1, 1]) * (DETUNE[k][0] + size * (DETUNE[k][1] - DETUNE[k][0])))
              for k in advise.kinds()}
    if {"L1S_P", "L2_P"} <= set(detune):                # opposite signs: theirs cancel in the widths (FACET's 12-03 lesson)
        detune["L2_P"] = -np.sign(detune["L1S_P"]) * abs(detune["L2_P"])
    order = [str(c) for c in rng.permutation(list(controllers))]
    block_id = datetime.datetime.now().isoformat(timespec="seconds")   # the block's trials share it (monitor.py)
    new_goal(background, goal, shots)
    print(f"block on goal {goal}: detune {', '.join(f'{k} {d:+.3f}' for k, d in detune.items())}; order {order}")
    done = []
    for controller in order:
        if advise.is_policy(controller) and advise.guard_on():  # MBRL stays shadow today: skipped, the others run
            done.append(_trial("return", goal, controller, None, f"skipped: {advise.GUARD}", detune=detune, order=order,
                               block=block_id))
            continue
        with _safe():
            written = 0
            for kind, d in detune.items():
                n = int(np.ceil(abs(d) / actuate.state()["write"][kind]["step"] - 1e-9))
                for _ in range(n):
                    if written and kind.endswith("_A"):          # one amplitude step at a time (Ryan 12-09)
                        time.sleep(actuate.AMPLITUDE_PAUSE_S)
                    actuate.move(kind, d / n)
                    written += 1
            _valid_step(background, shots)
            advise.use_goal(goal, controller)
            log = str(advise._episode["log"])
            stop = advise.run(background, schedule=[(goal, PROPOSALS)], shots=shots, retries=RETRIES)
            done.append(_trial("return", goal, controller, log, stop, detune=detune, order=order, block=block_id))
            advise.end_episode()
            _check(stop, ("the end of the schedule", BUDGET_USED, *(_stuck(stop) if controller in SEARCHES else ())))
            actuate.undo_all()
    return done


def hold(background, goal: str = "A", controller: str = "mbrl", minutes: float = HOLD_MINUTES,
         shots: int = session.SHOTS) -> dict:
    """`controller` holding goal `goal` for `minutes`: a step, use_goal(goal, controller), run() for that long, then
    end_episode(). Needs an armed session, at the console's HOLD_BUDGET (the trial limits). Nothing is undone
    at its end: holds follow one another from where the last left the beam, and undo_all() or keep is the crew's call at
    the end. Returns its plan-log line."""
    if not actuate.state()["armed"]:
        raise RuntimeError("hold() needs an armed session: actuate.arm(name, budget=HOLD_BUDGET, "
                           "step_scale=STEP_SCALE, kinds=KINDS); watch() is the one that runs disarmed")
    return _hold("hold", background, goal, controller, minutes, shots)


def watch(background, goal: str = "A", controller: str = "mbrl", minutes: float = HOLD_MINUTES,
          shots: int = session.SHOTS) -> dict:
    """hold()'s loop disarmed, for a stretch with ops' bunch-length feedbacks on: `controller`'s proposals on goal
    `goal` logged for `minutes`, nothing written. Refuses while armed (it would write against the feedbacks). Returns
    its plan-log line."""
    if actuate.state()["armed"]:
        raise RuntimeError("watch() runs disarmed: actuate.undo_all() (or keep), then actuate.disarm(), before ops "
                           "turn their feedbacks on")
    return _hold("watch", background, goal, controller, minutes, shots)


def _hold(kind, background, goal, controller, minutes, shots) -> dict:
    if kind == "hold" and advise.is_policy(controller) and advise.guard_on():   # a watch writes nothing: runs shadow
        return _trial(kind, goal, controller, None, f"skipped: {advise.GUARD}", minutes=minutes)
    with _safe():
        _valid_step(background, shots, minutes=minutes)
        advise.use_goal(goal, controller)
        log = str(advise._episode["log"])
        stop = advise.run(background, shots=shots, minutes=minutes, retries=None)
        line = _trial(kind, goal, controller, log, stop, minutes=minutes)
        advise.end_episode()
        _check(stop, ("the time limit", BUDGET_USED))
    return line


SEARCHES = ("bo", "simplex")    # their points are their own: one they can't read ends their trial, not the block


def _stuck(stop: str) -> tuple:
    """A search's stop on its own unreadable point (audit 12-09: BO's first point is the box's corner, which on a steep
    day can be off the screen, and it asks for the same point again): a result of its trial; the block goes on after
    the undo, from a valid step at the arm point."""
    return (stop,) if stop.endswith("holds in a row") or stop == "the beam alert" else ()


def _check(stop: str, planned: tuple) -> None:
    """A trial's run() stopped as one of `planned`, or the plan stops: Ctrl-C where it is, anything else through
    _safe."""
    if stop == "Ctrl-C":
        raise KeyboardInterrupt("plan stopped by Ctrl-C: undo_all() or keep is the crew's call")
    if stop not in planned:
        raise RuntimeError(stop)


class _safe:
    """Around each trial: on any stop or error but Ctrl-C, end the episode and, if still armed, undo the session's
    writes and disarm; then raise with the next steps."""

    def __enter__(self):
        return self

    def __exit__(self, kind, err, tb):
        if err is None or isinstance(err, KeyboardInterrupt):
            return False
        advise.end_episode()
        undone = "nothing (not armed: a failed write disarmed it, or a watch)"
        if actuate.state()["armed"]:
            undone = f"{len(actuate.undo_all())} writes undone, back to the arm point; disarmed"
            actuate.disarm()
        raise RuntimeError(f"plan stopped: {err}. {undone}. Check the beam and the last step's figure before going "
                           "on; after a failed write, the ledger's last lines show what moved (docs/shift_crew.md)") \
            from err


def new_goal(background, goal: str = "A", shots: int = session.SHOTS) -> None:
    """A fresh goal `goal` from the beam as it is: steps until GOAL_READINGS of them are valid (at most RETRIES more
    steps), then advise.record_goal(goal) from those. block() records its goal this way; the console runs it before
    every hold (Ryan 12-09, as at FACET from 12-03 evening)."""
    first = len(advise._readings)
    for _ in range(advise.GOAL_READINGS + RETRIES):
        _step(background, shots)
        if sum(r["values"] is not None for r in advise._readings[first:]) == advise.GOAL_READINGS:
            advise.record_goal(goal)
            return
    raise RuntimeError(f"no goal {goal}: fewer than {advise.GOAL_READINGS} valid readings in "
                       f"{advise.GOAL_READINGS + RETRIES} steps")


def scan(background, kind: str = "L2_P", span: float = 0.5, step: float = 0.1, shots: int = session.SHOTS) -> Path:
    """The day check's one-knob scan (Ryan 12-08). Needs an armed session at its arm point. A step at the arm point,
    then one after each move of `step` down to -`span` and up to +`span` (1 + 3 span/step steps), each step's shots in
    Zihan's format in data/<date>_S5/scan_<HHMMSS>/; then undo_all(), and the day check on the valid steps' shots,
    saved there as day_check.json (load it with advise.load_day_check). A step without frames raises (after the undo).
    Returns that file's path."""
    state = actuate.state()
    if not state["armed"] or any(abs(n) > 1e-6 for n in state["net"].values()):
        raise RuntimeError("scan() needs an armed session at its arm point (net 0): arm(), or undo_all() first")
    now = datetime.datetime.now()
    folder = session.DATA / f"{now:%Y-%m-%d}_S5" / f"scan_{now:%H%M%S}"
    n = int(round(span / step))
    valid = set()                                       # the shot times of the valid steps: only those are read
    try:
        for move in [0.0] + [-step] * n + [step] * (2 * n):
            if move:
                actuate.move(kind, move)
            r = session.step(background, shots, shots_folder=folder)
            if r.record["valid"]:
                valid.add(r.record["shots_time"])
    finally:                                            # after a failed write actuate has disarmed: its error shows
        if actuate.state()["armed"]:
            actuate.undo_all()
    spec = importlib.util.spec_from_file_location("day_check", Path(__file__).parents[1] / "tools" / "day_check.py")
    day_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(day_check)
    rows = day_check.evaluations(folder, background.image, times=valid)
    response = day_check.response(rows)
    summary = day_check.summary(rows, response)
    path = folder / "day_check.json"
    path.write_text(json.dumps({"summary": summary, "response": response, "evaluations": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    return path


def _valid_step(background, shots, minutes: float | None = None) -> None:
    """Steps until one is valid (an episode starts on a valid reading taken after the last write): RETRIES + 1 at
    most, or for `minutes` if that is longer (a hold or a watch waits as long as it would run, 12-02)."""
    began, n = time.time(), 0
    while n <= RETRIES or (minutes is not None and time.time() - began < 60 * minutes):
        n += 1
        if _step(background, shots) and advise._readings[-1]["values"] is not None:
            return
    raise RuntimeError(f"{n} invalid readings in a row before the trial")


def _step(background, shots) -> bool:
    """advise.step(); False, printed, if it raised one of advise.ACQUISITION_ERRORS (no frames, a camera readback that
    didn't answer): no reading, as in run()."""
    try:
        advise.step(background, shots)
        return True
    except advise.ACQUISITION_ERRORS as err:
        print(f"no reading ({err}): take another step")
        return False


def _trial(kind: str, goal: str, controller: str, log: str, stop: str, **extra) -> dict:
    """Append a trial's line to this kernel's plan log; returns it."""
    global _log_path
    if _log_path is None:
        _log_path = advise._day() / f"plan_{datetime.datetime.now():%H%M%S}.jsonl"
    line = {"trial": kind, "goal": goal, "controller": controller, "episode_log": log, "stop": stop,
            "time": datetime.datetime.now().isoformat(timespec="seconds"), **extra}
    with open(_log_path, "a") as f:
        print(json.dumps(line), file=f)
    print(f"{kind} {controller} on goal {goal}: {stop}")
    return line
