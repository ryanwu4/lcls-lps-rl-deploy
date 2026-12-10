"""The policy's goals, episodes and proposals, and the approved cycle. Writes only through actuate's moves, so
arm(), the limits, the budget and the ledger apply as to any write. Each episode's proposals and decisions go in its
log, data/<date>_V2/episode_<HHMMSS_mmm>.jsonl. Goals are kept in data/goals.json until removed or replaced.

A session:
  pre_shift(entered)            the policy's envelope beside the live values and what the operator enters
  step(background)              readings, as session.step(), remembered here with the writes sent around them
  record_goal("A")              the mean of the last GOAL_READINGS valid readings, with no write between them
  actuate.arm("name", kinds=kinds()), actuate.move()   detune, inside the budget
  use_goal("A")                 an episode on the latest reading, with no history, as training's reset
  use_goal("A", controller="bo")   the same with Zihan's Bayesian optimisation proposing in the policy's place (bo.py)
  use_goal("A", controller="none") the same proposing no move: a run() of it records the drift alone
  use_goal("A", controller="simplex")   the same with Nelder-Mead proposing (simplex.py): a move may take several writes
  remove_goal("A")              a goal that no longer applies
  cycle(background)             step(), propose(), and when armed a y/N prompt: y applies, anything else declines
  run(background, schedule)     closed loop: cycles applied without asking until a stop; unarmed, a watch: proposals
                                logged, nothing written
  end_episode(); actuate.undo_all() or keep; actuate.disarm()

The policy moves the knobs its manifest names (kinds(): all six, or the three phases); a session arms those. Unarmed,
cycle() is shadow mode: proposals are logged and nothing is written. The policy's inputs follow training's bookkeeping
(controller.py): a declined, expired, unanswered or shadow proposal is "asked for nothing, got nothing" (action and
observed change 0); an applied one is the policy's action and the change written. A proposal is clipped to the
session's budget, as training's knob window clipped actions. An invalid reading gets no proposal and the episode doesn't
advance (a hold). After ALERT_HOLDS holds in a row with a beam-state fault (the beam itself unreadable, not the
acquisition) it alerts, and the operator decides; nothing is undone. Goals outside the policy's trained ranges are
recorded with a warning. Each proposal logs the time since the reading the episode last advanced on. After the policy's
episode length the episode restarts on the same goal.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import actuate, bo, controller, machine, pvs, screen, session, simplex

# The policies a trial can run, by the name the console gives it (Ryan 12-09): "pretrain", Ryan's (pretrained on the
# Bmad and per-day linear plants, v7); "expdata", Jessie's (trained on the archive's data). Both phases only; their
# six-knob versions are lcls_all5_s0_seed0 and jd_data_all_s1. They must move the same knobs: a session arms one set.
POLICIES = {"pretrain": "lcls_ph7_trim_s1", "expdata": "jd_data_ph_s1"}
POLICY = POLICIES["pretrain"]      # the default policy: controller "mbrl" runs it, and kinds() and pre_shift() read it
# Policies that are stand-ins, not controllers for the machine: pre_shift() and use_goal() say so
STAND_IN = {"lcls_smoke_linear_6knob": "a smoke-test export (BPTT on the linear plant), not the machine's controller"}
GOAL_READINGS = 3       # record_goal() averages this many valid readings
EXPIRE_S = 60.0         # a proposal can be applied for this long after it is made
# the manifest's control names (the training data's knob columns) and the knob each moves (pvs.WRITE)
KINDS = {"l1s_amp_mev": "L1S_A", "l1s_phase_deg": "L1S_P", "l1x_amp_mev": "L1X_A", "l1x_phase_deg": "L1X_P",
         "l2_amp_mev": "L2_A", "l2_phase_deg": "L2_P"}
ALERT_HOLDS = 3         # holds in a row with a beam-state fault before the alert
TRAINED_WINDOW = "widths inside the policy's trained window"
BEAM_STATE = ("beam off the screen edges", "widths above the training cut", TRAINED_WINDOW)   # checks that say the beam itself is
                        # unreadable, in a way our moves can cause; the others (shots kept, beam, XTCAV) are
                        # acquisition faults. A hold is a beam-state hold only if the step had its beam (its beam check
                        # passed): with no beam the others fail too, and a beam trip isn't our moves.
ACQUISITION_ERRORS = (TimeoutError, session.NoFrames)  # a step that raises one of these is an acquisition hold in run()
DAY_CHECK = None        # today's tools/day_check.py summary (load_day_check()); None: not loaded, the sign guard is off
                        # (a camera readback that didn't answer, no frames): no reading, take another step

_policies: dict[str, controller.Policy] = {}     # loaded policies, by folder
_readings: list[dict] = []          # this kernel's step()s: the Reading, its features (None if invalid), the writes
                                    # sent before and after it (actuate.writes)
_episode: dict | None = None        # goal, the policy's inputs, the reading they are at, the last decision's outcome
_proposal: dict | None = None       # the latest proposal


def policy(folder: str | None = None) -> controller.Policy:
    """The policy in policies/`folder`: by default the running episode's (use_goal), else POLICY. Loaded once; its
    controls must be knobs of pvs.WRITE and its action steps within their limits."""
    folder = folder or (_episode or {}).get("policy_folder") or POLICY
    if folder not in _policies:
        p = controller.Policy(folder)
        m = p.manifest
        if any(c not in KINDS for c in m["controls"]) or any(
                s > pvs.WRITE[KINDS[c]]["step"] + 1e-9 for c, s in zip(m["controls"], m["action_step"])):
            raise ValueError(f"{folder}: controls {m['controls']} with steps {m['action_step']} don't fit pvs.WRITE")
        _policies[folder] = p
    return _policies[folder]


def is_policy(controller: str) -> bool:
    """Whether `controller` runs a policy: "mbrl" (POLICY) or a name in POLICIES."""
    return controller == "mbrl" or controller in POLICIES


def kinds(folder: str | None = None) -> list[str]:
    """The knobs the policy moves (pvs.WRITE's kinds), in its controls' order: a session arms these."""
    return [KINDS[c] for c in policy(folder).manifest["controls"]]


def pre_shift(entered: dict) -> dict:
    """The policy's envelope (the ranges it was trained on) beside the live values, for the before-shift checklist,
    saved as the session's record (data/<date>_V2/session_<HHMMSS>.json) and printed one line per item. Reads once:
    the XTCAV amplitude under each of its names, the camera's pixel size, the policy's knobs' setpoints and the BC1 and
    BC2 current setpoints, 2 s of the BC2 bunch-length monitor's updates for the beam rate, and the free disk where the
    records go (session.DATA). `entered` is what the operator enters, saved as given; these keys are checked against the
    envelope when present: charge_pC, budget and step_scale ({kind: ..}). Other keys (the TCAV calibration, the
    feedback states) are recorded only. Nothing here refuses: the operator ticks the checklist."""
    import shutil

    m = policy().manifest
    envelope = m.get("envelope", {})
    if POLICY in STAND_IN:
        print(f"policy {POLICY}: {STAND_IN[POLICY]}")
    tcav = machine.describe(pvs.TCAV_AMPLITUDES)
    camera = machine.describe(list(pvs.CAMERA_SETTINGS))
    resolution = next(v for name, v in camera.items() if name.endswith(":RESOLUTION"))
    setpoints = machine.describe([pvs.WRITE[k]["pv"] for k in kinds()])
    bc = machine.describe(pvs.BC_CURRENT)
    with machine.updates([pvs.MONITOR["BC2 bunch length"]], required=[]) as updates:
        time.sleep(2)
    session.DATA.mkdir(parents=True, exist_ok=True)
    rows = [(f"XTCAV amplitude {name}", envelope.get("tcav"), None if v is None else v["value"])
            for name, v in tcav.items()]
    rows += [("beam rate, Hz (BC2 bunch-length updates in 2 s)", None, max(len(updates) - 1, 0) / 2),
             ("free disk for records, GB (about 15 MB a step, 40 MB an unreadable one)", None, shutil.disk_usage(session.DATA).free / 1e9),
             ("camera pixel size, um", None, None if resolution is None else resolution["value"])]
    for control, kind in zip(m["controls"], kinds()):
        v = setpoints[pvs.WRITE[kind]["pv"]]
        rows.append((f"{kind} setpoint, {pvs.WRITE[kind]['unit']}", envelope.get("setpoints", {}).get(control),
                     None if v is None else v["value"]))
    for name, v in bc.items():
        rows.append((pvs.SLOW[name], envelope.get("bc_current", {}).get(name), None if v is None else v["value"]))
    rows.append(("charge_pC (entered)", envelope.get("charge_pC"), entered.get("charge_pC")))
    for key, span in (("budget", "budget"), ("step_scale", "step_scale")):
        for control, kind in zip(m["controls"], kinds()):
            rows.append((f"{key} {kind} (entered)", envelope.get(span, {}).get(control),
                         entered.get(key, {}).get(kind)))
    table = [{"item": item, "trained": span, "value": value,
              "inside": None if span is None or value is None else span[0] <= value <= span[1]}
             for item, span, value in rows]
    for row in table:
        flag = {True: "ok", False: "OUTSIDE", None: ""}[row["inside"]]
        print(f"{row['item']:<52} {str(row['trained']):<26} {row['value']!s:<24} {flag}")
    record = {"policy": POLICY, "stand_in": STAND_IN.get(POLICY), "envelope": envelope, "entered": entered,
              "table": table, "tcav": tcav, "camera": camera, "setpoints": setpoints, "bc": bc}
    now = datetime.datetime.now()
    (_day() / f"session_{now:%H%M%S}.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    return record


def step(background, shots: int = session.SHOTS) -> session.Reading:
    """session.step(), remembered for record_goal() and propose() with when it began and the writes sent before and
    after it. Only the latest reading keeps its median crop and PV updates (for show()): the step's files on disk keep
    them all."""
    before, began = actuate.writes, time.time()
    reading = session.step(background, shots)
    if _readings:
        _readings[-1]["reading"] = _readings[-1]["reading"]._replace(medians={}, updates=[])
    _readings.append({"reading": reading, "values": values(reading), "writes": (before, actuate.writes),
                      "began": began})
    return reading


def checks(reading: session.Reading) -> dict:
    """The reading's checks (session.step's), and, when the policy's envelope gives one, its widths inside the window the
    policy was trained on (window_px: {width: [lo, hi]} px); the training env held a step outside it."""
    c = dict(reading.record["checks"])
    window = policy().manifest.get("envelope", {}).get("window_px")
    if window and reading.record.get("reading"):
        c[TRAINED_WINDOW] = all(lo <= reading.record["reading"][k] <= hi for k, (lo, hi) in window.items())
    return c


def values(reading: session.Reading) -> dict | None:
    """A valid reading's widths as the policy takes them (px, controller.READING); None if any check fails."""
    if not all(checks(reading).values()):
        return None
    return {k: reading.record["reading"][k] for k in controller.READING}


def record_goal(name: str) -> dict:
    """Goal `name`: the mean of each width (controller.READING, the policy's goals among them) over the last
    GOAL_READINGS valid readings, saved in the goal store (replacing a goal of that name). Refused if there are fewer,
    or if a write was sent between the first and the last."""
    valid = [r for r in _readings if r["values"] is not None][-GOAL_READINGS:]
    if len(valid) < GOAL_READINGS:
        raise RuntimeError(f"{len(valid)} valid readings so far; a goal needs {GOAL_READINGS}")
    if valid[0]["writes"][0] != valid[-1]["writes"][1]:
        raise RuntimeError(f"a write was sent between the last {GOAL_READINGS} valid readings: take more steps")
    goal = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
            "readings": [r["reading"].path for r in valid],
            **{k: float(np.mean([r["values"][k] for r in valid])) for k in controller.READING}}
    goal["outside_training"] = _outside(goal)
    for line in goal["outside_training"]:
        print(f"warning: goal {name}: {line}; recorded, the operator decides")
    _save_goals({**_goals(), name: goal})
    return goal


def remove_goal(name: str) -> None:
    """Remove goal `name` from the store. A running episode keeps its own copy."""
    goals = _goals()
    if name not in goals:
        raise RuntimeError(f"no goal {name!r} (goals: {sorted(goals)})")
    del goals[name]
    _save_goals(goals)


def load_day_check(path=None) -> dict:
    """Load today's tools/day_check.py result (its --out file; by default today's newest plan.scan() result) as
    DAY_CHECK. If it found the time FWHM falling with L2 phase, the opposite of all 8 archived days and of what the
    policy was chosen on, MBRL stays shadow (Ryan 12-08): plan.block skips it, run() stops before it and apply() refuses
    its proposals. BO, simplex and no action are not affected."""
    global DAY_CHECK
    if path is None:
        found = sorted((session.DATA / f"{datetime.date.today()}_S5").glob("scan_*/day_check.json"))
        if not found:
            raise FileNotFoundError(f"no plan.scan() day check today in {session.DATA}: plan.scan() first")
        path = found[-1]
    DAY_CHECK = json.loads(Path(path).read_text())["summary"]
    said = {True: "as on the archived days", False: "OPPOSITE: MBRL stays shadow", None: "NOT MEASURED"}
    print(f"day check ({path}): L2-phase sign {said[DAY_CHECK['l2_phase_time_fwhm_sign_ok']]}; "
          f"step setting {DAY_CHECK['step_setting']} ({DAY_CHECK['why']})")
    return DAY_CHECK


GUARD = "the L2-sign guard: the day check found the time FWHM falling with L2 phase, opposite to every archived day"


def guard_on() -> bool:
    """Whether MBRL stays shadow today (load_day_check)."""
    return DAY_CHECK is not None and DAY_CHECK.get("l2_phase_time_fwhm_sign_ok") is False


def _sign_guard(controller: str) -> None:
    if is_policy(controller) and guard_on():
        raise RuntimeError(f"{GUARD}: MBRL proposals stay shadow (advise.DAY_CHECK)")


def _guard_notes(scale: list) -> None:
    """At an MBRL episode's start: the guard's state, loading today's newest scan if none is loaded (a restarted
    kernel), and an armed step setting outside the policy's trained range."""
    if DAY_CHECK is None:
        try:
            load_day_check()
        except FileNotFoundError:
            print("WARNING no day check (plan.scan(), then load_day_check()): the L2-sign guard is off")
    if DAY_CHECK is not None and DAY_CHECK.get("l2_phase_time_fwhm_sign_ok") is None:
        print("WARNING the day check did not measure the L2-phase sign: the L2-sign guard can't decide (scan again?)")
    if guard_on():
        print(f"{GUARD}: MBRL stays shadow, nothing it proposes is written")
    trained = policy().manifest.get("envelope", {}).get("step_scale", {})
    for control, kind, v in zip(policy().manifest["controls"], kinds(), scale or []):     # None: not armed
        lo, hi = trained.get(control, (v, v))
        if not lo - 1e-6 <= v <= hi + 1e-6:
            print(f"WARNING {kind} armed at step setting {v}, outside the policy's trained {lo:.2f}-{hi:.2f}")


def use_goal(name: str, controller: str = "mbrl") -> dict:
    """Start an episode on goal `name` (from the goal store) from the latest reading, which must be valid and taken
    with no write since: the policy's inputs with no history, as training's reset. Prints when the goal was recorded:
    whether an old goal still applies is the operator's call. Manual moves are refused until end_episode(); a running
    episode ends first. Returns the episode log's first line.

    controller: "mbrl", the policy POLICY; a name in POLICIES ("pretrain", "expdata"), that policy for this episode.
    controller="bo": Zihan's Bayesian optimisation proposes instead (bo.py), in the session's budget box about the arm
    point with bo.SETTINGS, which the log's first line records; the rest (goals, clips, holds, decisions, logs, run())
    is the same. Its moves may be longer than one write (apply() makes them in several).
    controller="none": every proposal is no move, so nothing is written (apply() skips zero changes): the no-action
    trial, run and logged as the others.
    controller="simplex": Nelder-Mead proposes (simplex.py) in the session's budget box like BO; once converged it parks
    on its best point."""
    global _episode, _proposal
    goals = _goals()
    if name not in goals:
        raise RuntimeError(f"no goal {name!r} (goals: {sorted(goals)}): record_goal() first")
    goal = goals[name]
    latest = _latest()
    if latest["values"] is None:
        raise RuntimeError("the latest reading is invalid: an episode starts on a valid one")
    if not (is_policy(controller) or controller in ("bo", "none", "simplex")):
        raise ValueError(f"controller {controller!r}: {', '.join(map(repr, POLICIES))}, 'mbrl', 'bo', 'simplex' "
                         "or 'none'")
    folder = POLICIES.get(controller, POLICY)
    if kinds(folder) != kinds(POLICY):
        raise ValueError(f"{controller}: {folder} moves {kinds(folder)}, not the session's {kinds(POLICY)} (POLICY's): "
                         "the policies in POLICIES must move the same knobs")
    end_episode()
    now = datetime.datetime.now()
    _, net, budget, scale = _limits()
    chosen, inputs = _proposer(controller, goal, latest["values"], net, budget, scale, folder)
    _episode = {"name": name, "goal": goal, "controller": controller, "policy": chosen, "policy_folder": folder,
                "inputs": inputs,
                "reading": latest, "proposed": False, "outcome": None, "n": 0, "beam_holds": 0,
                "log": _day() / f"episode_{now:%H%M%S}_{now.microsecond // 1000:03d}.jsonl"}
    _proposal = None
    actuate.episode = name
    if is_policy(controller) and folder in STAND_IN:
        print(f"policy {folder}: {STAND_IN[folder]}")
    if is_policy(controller):
        _guard_notes(scale)
    print(f"goal {name}, recorded {goal['time']}: "
          + ", ".join(f"{g['key']} {goal[g['key']]:.1f}" for g in policy().manifest["goals"]))
    return _log({"goal": name, "goal_record": goal, "kinds": kinds(), "goals": policy().manifest["goals"],
                 "step_scale": scale, "controller": controller,
                 **_proposer_record(chosen), "code_sha256": session.code_sha256(), "reading": latest["reading"].path})


def _proposer(kind: str, goal: dict, values: dict, net, budget, scale, folder: str) -> tuple:
    """The episode's proposer and its inputs: the policy in `folder` (controller.py), or BO (bo.py) or simplex
    (simplex.py) in the session's budget box from its net move."""
    m = policy(folder).manifest
    if is_policy(kind) or kind == "none":
        return (policy(folder) if is_policy(kind) else _NoAction()), controller.Episode(policy(folder), goal, values,
                                                                                         scale)
    if kind == "bo":
        chosen = bo.Policy(m, budget, _arm_point())
        return chosen, bo.Episode(chosen, goal, values, scale, net)
    chosen = simplex.Policy(m, budget)
    return chosen, simplex.Episode(chosen, goal, values, scale, net)


class _NoAction:
    """controller="none": proposes no move on every reading."""

    def act(self, inputs: np.ndarray) -> np.ndarray:
        return np.zeros(len(kinds()))


def _proposer_record(chosen) -> dict:
    """For the episode log's first line: the policy and its files' sha256, or BO's or simplex's settings and box."""
    if isinstance(chosen, _NoAction):
        return {}
    if isinstance(chosen, (bo.Policy, simplex.Policy)):
        return {chosen.name: {k: chosen.manifest[k] for k in ("settings", "budget", "start", "bounds")
                              if k in chosen.manifest}}
    files = [controller.POLICIES / chosen.name / f for f in ("policy.json", "weights.npz")]
    return {"policy": chosen.name, "policy_sha256": hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()}


def _arm_point() -> dict:
    """Each of the policy's knobs' setpoint PV and its value at the arm point (the ledger's first line), or now if
    unarmed: BO's box is about it."""
    names = [pvs.WRITE[k]["pv"] for k in kinds()]
    st = actuate.state()
    if not st["armed"]:
        return {n: machine.get(n) for n in names}
    start = json.loads(Path(st["ledger"]).read_text().splitlines()[0])["start"]
    return {n: start[n] for n in names}


def end_episode() -> None:
    """End the running episode: manual moves are allowed again."""
    global _episode, _proposal
    if _episode is not None:
        _log({"ended": True})
    _episode, _proposal = None, None
    actuate.episode = None


def propose() -> dict | None:
    """The policy's proposal from the latest reading, logged and printed; None, with the reason, if the reading is
    invalid. A newer reading first advances the episode with the last decision's outcome (none, or not applied: action
    and change 0). The change is the action times the session's step, clipped to its budget (unarmed: nothing has been
    written, pvs.WRITE's budget). Refused if the session is armed at another step setting than the episode began
    with."""
    global _proposal
    e = _running()
    latest = _latest()
    if latest["values"] is None:
        return _hold(e, latest)
    e["beam_holds"] = 0
    n = len(kinds())
    period = None                       # since the reading the episode last advanced on
    if latest is e["reading"]:
        if e["proposed"]:
            raise RuntimeError("already proposed on this reading: step() first")
    else:
        period = latest["began"] - e["reading"]["began"]
        action, change = e["outcome"] or (np.zeros(n), np.zeros(n))
        e["inputs"].advance(action, change, latest["values"])
        e.update(reading=latest, outcome=None)
        if e["inputs"].over:
            scale = e["inputs"].step_scale if e["inputs"].scaled else None
            e["inputs"] = controller.Episode(policy(), e["goal"], latest["values"], scale)
            print(f"episode at {policy().manifest['episode_length']} steps: restarted on goal {e['name']}")
            _log({"restarted": True, "reading": latest["reading"].path})
    if e.get("next_goal"):                  # a schedule's next goal (run()), after the step's advance as in training
        name = e.pop("next_goal")
        e["name"], e["goal"] = name, _goals()[name]
        e["inputs"].set_goal(e["goal"], latest["values"])
        actuate.episode = name
        _log({"goal_change": name, "goal_record": e["goal"]})
        print(f"goal now {name}")
    armed, net, budget, scale = _limits()
    if armed and not np.allclose(scale or [1.0] * n, e["inputs"].step_scale):
        raise RuntimeError(f"the episode runs at step setting {e['inputs'].step_scale.tolist()}, the session is "
                           f"armed at {scale or [1.0] * n}: use_goal() again")
    if armed and e["controller"] in ("bo", "simplex") and not (np.allclose(e["policy"].budget, budget)
                                                              and np.allclose(e["inputs"].net, net, atol=1e-6)):
        raise RuntimeError(f"{'BO' if e['controller'] == 'bo' else 'Simplex'} moves in the box "
                           f"+-{e['policy'].budget.tolist()} from net "
                           f"{e['inputs'].net.tolist()}; the session is armed at +-{budget.tolist()} with net "
                           f"{net.tolist()}: use_goal() again")
    inputs = e["inputs"].inputs()
    action = e["policy"].act(inputs)
    step = e["inputs"].step
    if e["controller"] in ("bo", "simplex"):    # a move may take several writes (apply()): only the budget clips it
        change = np.clip(action * step, -budget - net, budget - net)
    else:
        change = controller.clip(action, step, net, budget)
    e["n"], e["proposed"] = e["n"] + 1, True
    _proposal = _log({"proposal": e["n"], "made": time.time(), "reading": latest["reading"].path,
                      "episode_step": e["inputs"].steps, "armed": armed, "values": latest["values"],
                      "action": action.tolist(), "asked": (action * step).tolist(), "change": change.tolist(),
                      "net": net.tolist(), "budget": budget.tolist(), "step": step.tolist(), "period_s": period,
                      "inputs": inputs.tolist(), "external": actuate.external_moves(), "decision": None})
    print(_line(_proposal, e))
    return _proposal


def apply(unattended: bool = False) -> dict:
    """Write the latest proposal, once: each knob whose change isn't 0, in the policy's order. A BO or simplex proposal
    longer than one write is made in the fewest equal writes within the session's step, all under its number. Refused
    if it has been decided, expired (EXPIRE_S) or a newer reading taken, or if not armed. A failed write ends the
    episode (actuate disarms); the decision records what was written. Ctrl-C meanwhile waits until the writes are made,
    checked and the decision recorded."""
    p = _undecided()
    if not actuate.state()["armed"]:
        raise RuntimeError("not armed: the proposal stays undecided (shadow)")
    _sign_guard(_episode["controller"])
    got = np.zeros(len(kinds()))
    if time.time() - p["made"] > EXPIRE_S:
        _decide(p, "expired", got)
        raise RuntimeError(f"proposal {p['proposal']} expired ({EXPIRE_S:.0f} s): not applied")
    with actuate.held_interrupt():
        try:
            written = 0
            for i, (kind, change, step) in enumerate(zip(kinds(), p["change"], p["step"])):
                if change == 0:
                    continue
                n = int(np.ceil(abs(change) / step - 1e-9))         # 1 but for a BO or simplex move longer than a step
                for _ in range(n):
                    if written and kind.endswith("_A"):              # one amplitude step at a time (Ryan 12-09)
                        time.sleep(actuate.AMPLITUDE_PAUSE_S)
                    actuate.move(kind, change / n, proposal=p["proposal"])
                    got[i] += change / n
                    written += 1
        except Exception:
            _decide(p, "failed", got)
            end_episode()
            raise
        _decide(p, "applied (unattended)" if unattended else "applied", got)
    return p


def decline() -> dict:
    """Decline the latest proposal: the next step's inputs say it asked for nothing and got nothing."""
    return _decide(_undecided(), "declined", np.zeros(len(kinds())))


def cycle(background, shots: int = session.SHOTS) -> dict | None:
    """One cycle: step(), propose(), then, if armed, `apply? [y/N]`: y applies the proposal, anything else declines
    it; an answer after EXPIRE_S declines it as expired. Unarmed (shadow mode) nothing is asked or written. Returns
    the proposal, or None if the reading was invalid."""
    step(background, shots)
    p = propose()
    if p is None or not p["armed"]:
        return p
    answer = input(f"apply proposal {p['proposal']}? [y/N] ").strip().lower()
    if time.time() - p["made"] > EXPIRE_S:
        print(f"answered after {EXPIRE_S:.0f} s: proposal {p['proposal']} expired, not applied")
        return _decide(p, "expired", np.zeros(len(kinds())))
    return apply() if answer == "y" else decline()


def run(background, schedule: list | None = None, shots: int = session.SHOTS, minutes: float | None = None,
        retries: int | None = None) -> str:
    """Closed loop: cycles (step(), propose(), apply()) without asking, until a stop: the beam alert, more holds in a
    row than `retries`, a failed write, a proposal clipped to 0 on every knob (the budget used up), the end of the
    schedule, the time limit, or Ctrl-C (a write in flight finishes first). Needs the running episode. `schedule`:
    [(goal name, n), ...]: each goal for n proposals, then the next takes over mid-episode as training's goal changes did
    (history kept, the goal error restarting at the new goal); without one the episode's goal is kept. A stop ends the
    schedule; to go on, pass the rest. Prints and returns why it stopped, and logs it; the episode stays, approved.

    Unarmed it is a watch (the hold with ops' bunch-length feedbacks on, when arm() refuses): the same steps, proposals
    (shadow, nothing written), holds and logs; the beam alert is logged but doesn't stop it, as nothing is written.
    `minutes`: stop before a step that would begin after this long. `retries`: holds don't stop it until more than this
    many in a row; None (the default), never: they're waited out, and armed only the beam alert (ALERT_HOLDS beam-state
    holds in a row) stops it. A step that raises one of ACQUISITION_ERRORS is an acquisition hold like any other:
    logged, counted, retried."""
    e = _running()
    armed = actuate.state()["armed"]
    plan = [(name, int(n)) for name, n in (schedule or [])]
    unknown = [name for name, _ in plan if name not in _goals()]
    if unknown or any(n < 1 for _, n in plan):
        raise ValueError(f"schedule {plan}: goals {unknown} unknown (goals: {sorted(_goals())}), or n < 1")
    _log({"run": "started", "schedule": plan, "armed": armed, "minutes": minutes, "retries": retries})
    if not armed:
        print("not armed: a watch, proposals logged and nothing written")
    stop, current, left, held, began = None, None, None, 0, time.time()
    if armed and is_policy(e["controller"]) and guard_on():
        stop = GUARD
    try:
        while stop is None:
            if minutes is not None and time.time() - began >= 60 * minutes:
                stop = "the time limit"
                break
            if plan and not left:
                current, left = plan.pop(0)
                if current != e["name"]:
                    e["next_goal"] = current            # switched by propose(), after the step's advance
            try:
                step(background, shots)
                p = propose()
            except ACQUISITION_ERRORS as err:
                _log({"held": None, "failed": [repr(err)], "beam_state": False, "beam_holds": e["beam_holds"]})
                print(f"hold, acquisition ({err}): no reading; take another step")
                p = None
            if p is None:
                held += 1
                if armed and e["beam_holds"] >= ALERT_HOLDS:
                    stop = "the beam alert"
                elif retries is not None and held > retries:
                    stop = "a hold" if not retries else f"{held} holds in a row"
                continue
            held = 0
            if armed and not any(p["change"]) and any(p["asked"]):
                stop = "the budget used up on every knob"
                continue
            left = None if left is None else left - 1          # counted first: an interrupt waits for the decision
            if armed:
                try:
                    apply(unattended=True)
                except Exception as err:
                    stop = f"a failed write ({err}); the episode ended"
                    continue
            if left == 0 and not plan:
                stop = "the end of the schedule"
    except KeyboardInterrupt:
        stop = "Ctrl-C"
    rest = ([(current, left)] if left else []) + plan
    if _episode is not None:
        _episode.pop("next_goal", None)
        _log({"run": "stopped", "reason": stop, "schedule_left": rest})
    print(f"run stopped: {stop}" + (f"; schedule left: {rest}" if rest else ""))
    return stop


def state() -> dict:
    """The running episode: goal, step, proposals made, the latest proposal's decision."""
    if _episode is None:
        return {"episode": None}
    return {"episode": _episode["name"], "controller": _episode["controller"], "log": str(_episode["log"]),
            "step": _episode["inputs"].steps,
            "proposals": _episode["n"], "beam_holds": _episode["beam_holds"], "latest": None if _proposal is None else
            {k: _proposal[k] for k in ("proposal", "change", "decision")}}


def _hold(e: dict, latest: dict) -> None:
    """A held reading: no proposal, and the episode doesn't advance. Logged with its failed checks; one that says the
    beam itself is unreadable, in a step that had its beam (BEAM_STATE), counts towards the alert (a valid reading resets
    the count), at ALERT_HOLDS."""
    failed = [check for check, ok in checks(latest["reading"]).items() if not ok]
    had_beam = not any(c.startswith("beam: ") for c in failed)
    beam = [check for check in failed if check.startswith(BEAM_STATE)] if had_beam else []
    e["beam_holds"] += bool(beam)
    _log({"held": latest["reading"].path, "failed": failed, "beam_state": bool(beam), "beam_holds": e["beam_holds"]})
    print(f"hold, {'beam state' if beam else 'acquisition'} ({'; '.join(failed)}): no proposal, the episode doesn't "
          "advance" + ("; take another step" if not beam else f" ({e['beam_holds']} in a row)"))
    if beam and e["beam_holds"] == ALERT_HOLDS:
        last, state = actuate.last_write(), actuate.state()
        written = "none" if last is None else \
            f"{last['kind']} {last['delta']:+.3f} {pvs.WRITE[last['kind']]['unit']} at {last['time']}"
        print(f"ALERT: {ALERT_HOLDS} readings in a row with the beam unreadable: " + (
              f"operator decision needed (wait, end_episode() and move by hand, or undo_all()). Last write: {written}; "
              f"net move: {state.get('net')}. Nothing is proposed or written." if state["armed"] else
              "not armed, so nothing to decide: logged, and a watch goes on."))
        _log({"alert": failed, "last_write": last, "net": state.get("net")})
    return None


def _outside(goal: dict) -> list[str]:
    """Where the goal lies outside the policy's trained goal ranges (its envelope's goal_px), and by how much."""
    ranges = policy().manifest.get("envelope", {}).get("goal_px", {})
    out = []
    for g in policy().manifest["goals"]:
        if g["key"] in ranges:
            lo, hi = ranges[g["key"]]
            value = goal[g["key"]]
            if not lo <= value <= hi:
                off = lo - value if value < lo else value - hi
                out.append(f"{g['key']} {value:.1f} px is outside the trained {lo:.1f}-{hi:.1f} px, by {off:.1f} px")
    return out


def _decide(p: dict, decision: str, got: np.ndarray) -> dict:
    """Record a decision on proposal `p` and its outcome for the episode's next step: the action and the change the
    beam got if applied, else 0 and 0."""
    p["decision"], p["applied"] = decision, got.tolist()
    if _episode is not None:
        _episode["outcome"] = (np.array(p["action"]) if decision.startswith("applied") else np.zeros(len(got)), got)
        _log({"proposal": p["proposal"], "decision": decision, "applied": got.tolist()})
    return p


def _undecided() -> dict:
    _running()
    if _proposal is None or _proposal["decision"] is not None:
        raise RuntimeError("no proposal to decide: propose() first")
    if _readings[-1]["reading"].path != _proposal["reading"]:
        raise RuntimeError(f"proposal {_proposal['proposal']} is from an older reading: propose() again")
    return _proposal


def _limits() -> tuple[bool, np.ndarray, np.ndarray, list | None]:
    """Armed or not, and per knob of the policy the net move, the budget and the step setting (None when 1 for all).
    Unarmed: nothing written, pvs.WRITE's budget, setting 1. Armed, the session must have armed the policy's knobs."""
    st, ks = actuate.state(), kinds()
    if not st["armed"]:
        return False, np.zeros(len(ks)), np.array([pvs.WRITE[k]["budget"] for k in ks]), None
    if set(ks) - set(st["kinds"]):
        raise RuntimeError(f"the session is armed with {st['kinds']}, not the policy's knobs {ks}: "
                           "arm(name, ..., kinds=advise.kinds())")
    scale = [st["step_scale"][k] for k in ks]
    return (True, np.array([st["net"][k] for k in ks]), np.array([st["write"][k]["budget"] for k in ks]),
            None if scale == [1.0] * len(ks) else scale)


def _running() -> dict:
    if _episode is None or actuate.episode != _episode["name"]:
        raise RuntimeError("no episode running: use_goal() first")
    return _episode


def _latest() -> dict:
    """The latest reading, which must have had no write sent since it began."""
    if not _readings:
        raise RuntimeError("no reading yet: step() first")
    if _readings[-1]["writes"][0] != actuate.writes:
        raise RuntimeError("a write was sent during or after the latest reading: step() again")
    return _readings[-1]


def _goals() -> dict:
    path = session.DATA / "goals.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _save_goals(goals: dict) -> None:
    session.DATA.mkdir(parents=True, exist_ok=True)
    (session.DATA / "goals.json").write_text(json.dumps(goals, indent=1) + "\n")


def _day() -> Path:
    path = session.DATA / f"{datetime.date.today():%Y-%m-%d}_V2"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _log(entry: dict) -> dict:
    """Append `entry` to the episode's log, with the time; returns it."""
    entry = {**entry, "time": datetime.datetime.now().isoformat(timespec="milliseconds")}
    with open(_episode["log"], "a") as f:
        print(json.dumps(entry), file=f)
    return entry


def _line(p: dict, e: dict) -> str:
    v, g = p["values"], e["goal"]
    change = ", ".join(f"{k} {c:+.3f}" + (f" (clipped from {a:+.3f})" if abs(c - a) > 1e-9 else "")
                       for k, c, a in zip(kinds(), p["change"], p["asked"]) if c or a)
    net = ", ".join(f"{k} {n:+.2f}/{b:g}" for k, n, b in zip(kinds(), p["net"], p["budget"]))
    longest = policy().manifest.get("envelope", {}).get("step_period_s", [None, float("inf")])[1]
    period = "" if p["period_s"] is None else f" | period {p['period_s']:.0f} s" + (
        f" (over the trained {longest:.0f} s)" if p["period_s"] > longest else "")
    goals = ", ".join(f"{q['key']} {v[q['key']]:.1f} px (goal {g[q['key']]:.1f})" for q in policy().manifest["goals"])
    return (f"proposal {p['proposal']} (episode step {p['episode_step']}, goal {e['name']}): {goals} | "
            f"{change or 'no move'} | net {net}{period}" + ("" if p["armed"] else " | shadow: not written")
            + "".join(f" | {k} moved by others {m:+.3f} since our last write" for k, m in p["external"].items()
                      if abs(m) > 1e-3))
