"""Writes to the machine (v2). The only module that writes: tests/test_read_only.py forbids write calls everywhere
else, and here allows them only in put_setpoint().

- arm(), disarm(), move(), undo_all(), state()
- episode, for advise.py: manual moves are refused while an episode runs (its moves come from advise.apply(), with
  the proposal's number in the ledger)
- held_interrupt(): Ctrl-C during a write is held until the write and its readback check finish
- arm(..., external=[...]): for a hold under a slow detune, ops may move those knobs' setpoints while we write; their
  changes are logged and accepted, not refused, and undo_all() reverses only our own moves

What can be written is in pvs.WRITE: the six RF setpoints (L1S, L1X and L2 amplitude and phase, absolute), each write at
most one policy action, and the net move per armed session within a budget. A session arms the kinds it moves (the
policy's: all six, or the three phases); only those are read, written, ledgered and undone. Nothing is written before
arm(), which takes a lock (one armed session at a time, across processes) and checks that nothing else writes the
setpoints (no feedback on them). Every write goes in the session's ledger (data/<date>_V2/ledger_<HHMMSS>.jsonl), once
before it is sent and once after its readback check. undo_all() reverses a ledger's writes from any process, so a
session that died can be undone.
"""
from __future__ import annotations

import contextlib
import datetime
import functools
import json
import os
import signal
import socket
import threading
import time
from pathlib import Path

from . import machine, pvs, session

QUIET_S = 10.0          # arm() refuses if a setpoint updated in this long: a feedback writes it
TOL = 1e-3              # in the knob's unit (deg, MeV): a setpoint must read back the value written within this. The
                        # checks read the setpoints written, never an RF readback, which jitters (L1X phase ~0.2 deg)
UNDO_PAUSE_S = 1.0      # between undo_all()'s writes, so the setpoints step back at a pace the machine can follow
AMPLITUDE_PAUSE_S = 1.0  # before an amplitude write that follows another write of the same move (a detune, BO's
                         # multi-write moves): one MPS-sized step at a time (Ryan 12-09; Zihan: large amplitude steps trip MPS)


_session: dict | None = None    # this process's armed session: name, ledger, kinds, limits
writes = 0                      # writes this process has sent, in any session (advise.py checks readings against it)
written_at = 0.0                # when this process last sent a write (time.time()): session.step() settles after it
episode: str | None = None      # the goal of the episode advise.py is running: manual moves are refused meanwhile
_holding = False                # held_interrupt() is holding Ctrl-C


def lock_path() -> Path:
    return session.DATA / "armed.lock"


def arm(name: str, budget: dict | None = None, step_scale: dict | None = None, external: list | None = None,
        kinds: list | None = None) -> dict:
    """Arm this process to write `kinds` (default all of pvs.WRITE's; the console passes the policy's), as `name`, with
    the session's `budget` (net move per kind, in its unit; default pvs.WRITE's) and `step_scale` (per kind, within
    pvs.STEP_SCALE, pvs.AMPLITUDE_STEP_SCALE for the amplitudes; default 1): the largest write is pvs.WRITE's step times it. FACET's order, `kinds` last. Take the lock, check that no feedback writes the kinds' setpoints (no
    update in QUIET_S), read the starting setpoints and open a ledger with them and the session's limits as its first
    line, which is returned.

    `external`: the kinds someone else may move while we write (a hold while ops detune a knob slowly). For them the
    feedback check is skipped, and a move or undo that finds the setpoint changed since our last write logs the change
    as an "external" ledger line and goes on from there, instead of disarming. The budget counts only our writes.
    Nothing tells such a change from a feedback left on.

    Refuses if this process is armed already, if a running process holds the lock, or if a setpoint updated. A lock
    left by a process that no longer runs on this host is taken over, saying so: then undo_all() can reverse its ledger.
    """
    global _session
    if _session is not None:
        raise RuntimeError(f"already armed, as {_session['name']}")
    kinds, external = list(kinds or pvs.WRITE), list(external or [])
    if set(kinds) - set(pvs.WRITE) or set(budget or {}) - set(kinds) or set(step_scale or {}) - set(kinds) \
            or set(external) - set(kinds):
        raise ValueError(f"kinds take {list(pvs.WRITE)}; budget, step_scale and external take the armed kinds {kinds}")
    scale = {k: float((step_scale or {}).get(k, 1.0)) for k in kinds}
    allowed = {k: pvs.AMPLITUDE_STEP_SCALE if k.endswith("_A") else pvs.STEP_SCALE for k in kinds}
    if not all(allowed[k][0] <= v <= allowed[k][1] for k, v in scale.items()):
        raise ValueError(f"step setting {scale} outside {pvs.STEP_SCALE} (amplitudes {pvs.AMPLITUDE_STEP_SCALE})")
    budget = {k: float((budget or {}).get(k, pvs.WRITE[k]["budget"])) for k in kinds}
    write = {k: {"step": pvs.WRITE[k]["step"] * scale[k], "budget": budget[k]} for k in kinds}
    if lock_path().exists():
        held = json.loads(lock_path().read_text())
        if held["host"] != socket.gethostname() or _running(held["pid"]):
            raise RuntimeError(f"armed by {held['name']} (pid {held['pid']} on {held['host']}) since {held['time']}")
        print(f"taking over the lock {held['name']} left (pid {held['pid']} no longer runs); "
              f"its ledger: {held['ledger']}")
    if external:
        print(f"{', '.join(external)} external: their feedback check is skipped; their setpoints' changes by others "
              "are logged and accepted")
    quiet = [pvs.WRITE[k]["pv"] for k in kinds if k not in external]
    if quiet:
        with machine.updates(quiet) as updates:
            time.sleep(QUIET_S)
        moved = len(updates) - len(quiet)                   # a monitor's first update is the current value
        if moved:
            names = sorted({u.name for u in updates if sum(v.name == u.name for v in updates) > 1})
            raise RuntimeError(f"setpoints updated {moved} times in {QUIET_S:.0f} s ({', '.join(names)}): a feedback "
                               "is on")
    now = datetime.datetime.now()
    ledger = (session.DATA / f"{now:%Y-%m-%d}_V2" / f"ledger_{now:%H%M%S}.jsonl").resolve()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    first = {"armed": name, "time": now.isoformat(timespec="seconds"), "pid": os.getpid(),
             "host": socket.gethostname(), "kinds": kinds, "write": write, "step_scale": scale, "external": external,
             "start": _read([pvs.WRITE[k]["pv"] for k in kinds])}
    with open(ledger, "x") as f:                            # never over an existing ledger
        print(json.dumps(first), file=f)
    lock_path().write_text(json.dumps({"name": name, "pid": os.getpid(), "host": socket.gethostname(),
                                       "time": first["time"], "ledger": str(ledger)}))
    _session = {"name": name, "ledger": ledger, "kinds": kinds, "write": write, "step_scale": scale,
                "external": external}
    return first


def disarm() -> None:
    """Stop writing from this process: release the lock."""
    global _session
    if _session is not None and lock_path().exists() and json.loads(lock_path().read_text())["pid"] == os.getpid():
        lock_path().unlink()
    _session = None


def move(kind: str, delta: float, proposal: int | None = None) -> dict:
    """Move knob `kind` (pvs.WRITE) by `delta` in its unit: its setpoint to its current value plus `delta`. Refuses
    unless armed with `kind`, within one action and the budget, and unless the setpoint still reads what this session
    last wrote (or found at arm()): otherwise a feedback or someone else moved it, and it disarms (unless armed with the
    kind external: then logged, and the move goes on from there). While an episode runs only advise.apply() moves,
    giving the `proposal` it applies. Returns the ledger entry."""
    _manual(proposal)
    _check(kind, delta)
    before = _read(_names(kind))
    _others(kind, before)
    return _write(kind, delta, before, {n: v + delta for n, v in before.items()}, proposal=proposal)


def undo_all(ledger: str | Path | None = None) -> list[dict]:
    """Reverse the writes in `ledger` (this session's if None), newest first, through the same checks as a move; the
    reversals go in this session's ledger, each naming the write it reverses. Each write is undone only if its setpoint
    still reads its after value (it is set back to its before value). For a kind this session was armed with as
    external, each write is reversed by minus its delta from wherever the setpoint is, so others' changes stay (logged
    first, as in a move). Writes that a ledger already records as reversed are skipped, so undo_all() can be run again
    after stopping part way. Only completed writes are reversed: one that ended as "mismatch" disarmed the session, and
    its ledger lines show what moved, for ops to restore by hand. The reversals are UNDO_PAUSE_S apart. Needs this
    process armed with the ledger's kinds; ends a running episode. Returns the reversals' ledger entries."""
    global episode
    if _session is None:
        raise RuntimeError("not armed")
    if episode is not None:
        print(f"undo_all() ends the episode on goal {episode}")
        episode = None
    path = (Path(ledger) if ledger is not None else _session["ledger"]).resolve()
    reversed_already = _reversed(path)
    done = [e for e in _entries(path) if e["state"] == "done" and e["undo"] is None]
    undone = []
    for e in reversed(done):
        if e["write"] in reversed_already:
            continue
        names = _names(e["kind"])
        now = _read(names)
        relative = e["kind"] in _session["external"]
        if relative:
            _others(e["kind"], now)
        elif not all(abs(now[n] - e["after"][n]) <= TOL for n in names):
            disarm()
            raise RuntimeError(f"write {e['write']} of {path} can't be undone: its setpoint is {now}, not "
                               f"{e['after']}; disarmed")
        try:
            _check(e["kind"], -e["delta"])
        except ValueError as err:           # this session's limits are smaller than the undone one's, or its kinds
            limits = json.loads(path.read_text().splitlines()[0])["write"]
            raise ValueError(f"{err}. To undo {path.name}, arm with at least its kinds and limits: {limits}") from None
        if undone:
            time.sleep(UNDO_PAUSE_S)
        target = {n: now[n] - e["delta"] for n in names} if relative else e["before"]
        undone.append(_write(e["kind"], -e["delta"], now, target, {"ledger": str(path), "write": e["write"]}))
    return undone


def state() -> dict:
    """This process's session: armed or not, as whom, its ledger, the net move per kind, and any write logged as pending
    with no result (the process died while sending it, or the call is still running)."""
    if _session is None:
        return {"armed": False, "lock": json.loads(lock_path().read_text()) if lock_path().exists() else None}
    entries = _entries(_session["ledger"])
    ended = {e["write"] for e in entries if e["state"] != "pending"}
    return {"armed": True, "name": _session["name"], "ledger": str(_session["ledger"]), "kinds": _session["kinds"],
            "write": _session["write"], "step_scale": _session["step_scale"], "external": _session["external"],
            "net": {kind: _net(kind) for kind in _session["kinds"]},
            "pending": [e for e in entries if e["state"] == "pending" and e["write"] not in ended]}


def last_write() -> dict | None:
    """This session's last completed write (its ledger entry), or None."""
    if _session is None:
        return None
    done = [e for e in _entries(_session["ledger"]) if e["state"] == "done"]
    return done[-1] if done else None


@contextlib.contextmanager
def held_interrupt():
    """Ctrl-C inside the block is held until the block ends, then raised: a write and its readback check always finish
    and are logged (Ryan 11-26). Nested blocks hold to the outermost; an exception raised in the block wins."""
    global _holding
    if _holding or threading.current_thread() is not threading.main_thread():     # signals reach the main thread only
        yield
        return
    caught = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: caught.append(signum))
    _holding = True
    try:
        yield
    finally:
        _holding = False
        signal.signal(signal.SIGINT, previous)
    if caught:
        raise KeyboardInterrupt("held until the write and its check had finished")


def _held(write):
    """A write function whose call holds Ctrl-C until it returns (held_interrupt)."""
    @functools.wraps(write)
    def held(*args, **kw):
        with held_interrupt():
            return write(*args, **kw)
    return held


def put_setpoint(target: dict) -> None:
    """Write each RF setpoint in `target` its value over Channel Access, waiting for each write to complete."""
    import epics

    for name, value in target.items():
        if name not in [w["pv"] for w in pvs.WRITE.values()]:
            raise ValueError(f"{name} is not an RF setpoint")
        pv = epics.PV(name, auto_monitor=False)
        pv.put(value, wait=True, timeout=5)
        pv.disconnect()


def _manual(proposal: int | None) -> None:
    if episode is not None and proposal is None:
        raise RuntimeError(f"an episode on goal {episode} is running: its moves go through advise.apply(); "
                           "advise.end_episode() first")


def external_moves() -> dict:
    """For each kind this session was armed with as external: how far others have moved its setpoint since our last
    write (in its unit), read now and not logged. advise prints it on each proposal."""
    if _session is None:
        return {}
    moved = {}
    for kind in _session["external"]:
        names, expected = _names(kind), _last(kind)
        now = _read(names)
        moved[kind] = sum(now[n] - expected[n] for n in names) / len(names)
    return moved


def _others(kind: str, now: dict) -> None:
    """The setpoint of `kind` read `now`, against what this session last left: if someone else moved it, log it as an
    "external" ledger line and go on when the session was armed with `kind` external; otherwise disarm and raise."""
    expected = _last(kind)
    if all(abs(now[n] - expected[n]) <= TOL for n in now):
        return
    if kind in _session["external"]:
        _log({"write": None, "kind": kind, "before": expected, "after": now, "state": "external"})
        print(f"{kind} setpoint moved by others since our last write, by "
              f"{', '.join(f'{now[n] - expected[n]:+.3f}' for n in now)} {pvs.WRITE[kind]['unit']}: logged (external), "
              "going on")
        return
    disarm()
    raise RuntimeError(f"{kind} setpoint is {now}, not {expected} as last written: something else moved it; disarmed")


def _check(kind: str, delta: float) -> None:
    """Refuse a write unless armed with `kind`, `delta` is at most one of the session's steps, and the session's net
    move stays within its budget. (No idle limit: an armed session doesn't write by itself, and each write checks the
    setpoint is where we left it.)"""
    if _session is None:
        raise RuntimeError("not armed")
    if kind not in _session["write"]:
        raise ValueError(f"{kind} isn't armed (armed: {_session['kinds']})")
    limit, unit = _session["write"][kind], pvs.WRITE[kind]["unit"]
    if abs(delta) > limit["step"] + 1e-9:
        raise ValueError(f"{kind} {delta:+.3f} {unit} is more than one step ({limit['step']:g} {unit})")
    if abs(_net(kind) + delta) > limit["budget"] + 1e-9:
        raise ValueError(f"{kind} {delta:+.3f} {unit} would take the net move past the budget "
                         f"(+-{limit['budget']:g} {unit})")


@_held
def _write(kind: str, delta: float, before: dict, target: dict, undo: dict | None = None,
           proposal: int | None = None) -> dict:
    global written_at
    entry = _log({"kind": kind, "delta": delta, "before": before, "target": target, "undo": undo, "state": "pending",
                  **({"proposal": proposal} if proposal is not None else {})})
    put_setpoint(target)
    written_at = time.time()
    after = _read(_names(kind))
    ok = all(abs(after[n] - target[n]) <= TOL for n in target)
    entry = _log({**entry, "after": after, "state": "done" if ok else "mismatch"})
    if not ok:
        disarm()
        raise RuntimeError(f"{kind} reads {after} after writing {target}; disarmed")
    return entry


def _log(entry: dict) -> dict:
    """Append `entry` to this session's ledger, numbered and timed; returns it as written. A new write gets the next
    number; its result line repeats it with the same number. An external line has write None (no number)."""
    global writes
    if "write" not in entry:
        entry = {"write": sum(1 for e in _entries(_session["ledger"]) if e["state"] == "pending") + 1, **entry}
        writes += 1
    entry = {**entry, "time": datetime.datetime.now().isoformat(timespec="milliseconds")}
    with open(_session["ledger"], "a") as f:
        print(json.dumps(entry), file=f)
    return entry


def _reversed(path: Path) -> set[int]:
    """The writes of the ledger at `path` that a ledger under data/ records as reversed (undo_all)."""
    return {e["undo"]["write"] for other in session.DATA.glob("*_V2/ledger_*.jsonl") for e in _entries(other)
            if e["state"] == "done" and e["undo"] is not None and e["undo"]["ledger"] == str(path)}


def _entries(path: Path) -> list[dict]:
    """A ledger's write lines (all but the first, which holds the session and its starting setpoints)."""
    return [json.loads(line) for line in Path(path).read_text().splitlines()[1:]]


def _names(kind: str) -> list[str]:
    """The setpoint PVs a kind writes: its one RF setpoint."""
    return [pvs.WRITE[kind]["pv"]]


def _last(kind: str) -> dict:
    """The setpoint of `kind` as this session's last write (or the last external change it logged) left it, or as
    arm() found it."""
    done = [e for e in _entries(_session["ledger"]) if e["kind"] == kind and e["state"] in ("done", "external")]
    if done:
        return done[-1]["after"]
    start = json.loads(Path(_session["ledger"]).read_text().splitlines()[0])["start"]
    return {n: start[n] for n in _names(kind)}


def _net(kind: str) -> float:
    return sum(e["delta"] for e in _entries(_session["ledger"]) if e["kind"] == kind and e["state"] == "done")


def _read(names: list[str]) -> dict:
    return {n: machine.get(n) for n in names}


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
