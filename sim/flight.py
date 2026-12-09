"""The LCLS flight sim from a notebook: start the simulated machine (server.py), point this Python's Channel Access and
PVAccess at it, act as ops, inject faults, and see the truth the operator can't.

    from sim import flight as sim
    sim.start(day="2026-03-23", speed="fast")   # fast: the machine clock (and the drift) runs 4x
    ... lcls_lps_deploy's calls, as at the machine ...
    sim.ops("feedback", "on")                   # what ops would do
    sim.fault("xtcav_off")                      # something going wrong; sim.clear() ends it
    sim.truth()                                 # the knobs the beam sees, the drift and the plant's widths there
    sim.history()                               # truth against the session's readings, for after-action review

attach() (start() calls it) sets this Python up for the sim: Channel Access and PVAccess go to 127.0.0.1 at the sim's
ports only, set before the first Channel Access call (when pyepics reads them), and session.DATA moves to data/sim/,
so the sim's goals, ledgers, armed lock and records stay apart from the machine's (data/ is git-ignored). It refuses to
run on lcls-srv01. Its ports and control PV differ from the FACET sim's, so both can run on one host.
"""
from __future__ import annotations

import datetime
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "sim"
PORTS = {"ca": 5184, "pva": 5195, "pva_broadcast": 5196}
CONTROL = "LPSSIM:CTRL"
SPEEDS = {"real": 1.0, "fast": 4.0}             # the machine clock against the wall clock: the drift's pace

PID = DATA / "server.pid"

_context = None


def environment() -> dict:
    """Channel Access and PVAccess on 127.0.0.1 at the sim's ports, for the sim and the processes that use it."""
    ca, pva, bcast = (str(PORTS[k]) for k in ("ca", "pva", "pva_broadcast"))
    return {"EPICS_CA_ADDR_LIST": "127.0.0.1", "EPICS_CA_AUTO_ADDR_LIST": "NO", "EPICS_CA_SERVER_PORT": ca,
            "EPICS_CAS_INTF_ADDR_LIST": "127.0.0.1", "EPICS_CAS_SERVER_PORT": ca,
            "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1", "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_CA_MAX_ARRAY_BYTES": "80000000",
            "EPICS_PVA_ADDR_LIST": "127.0.0.1", "EPICS_PVA_AUTO_ADDR_LIST": "NO", "EPICS_PVA_SERVER_PORT": pva,
            "EPICS_PVA_BROADCAST_PORT": bcast, "EPICS_PVAS_INTF_ADDR_LIST": "127.0.0.1",
            "EPICS_PVAS_SERVER_PORT": pva, "EPICS_PVAS_BROADCAST_PORT": bcast}


def attach() -> None:
    """Point this Python at the sim (see the module docstring). Run it before anything reads a PV."""
    if socket.gethostname().startswith("lcls-srv"):
        raise RuntimeError("the flight sim doesn't run on the machine's host")
    if "epics" in sys.modules and getattr(sys.modules["epics"].ca, "libca", None) is not None:
        if os.environ.get("EPICS_CA_ADDR_LIST") != "127.0.0.1":
            raise RuntimeError("Channel Access already started in this kernel, not on the sim: restart the kernel "
                               "and attach before reading any PV")
    os.environ.update(environment())
    sys.path.insert(0, str(REPO)) if str(REPO) not in sys.path else None
    from lcls_lps_deploy import session
    session.DATA = DATA
    DATA.mkdir(parents=True, exist_ok=True)


def start(day: str = "2026-03-23", speed: str = "fast", drift: str = "nominal", gain: list | None = None,
          seed: int | None = None, restart: bool = False) -> dict:
    """Attach, then start the simulated machine: the plant of training day `day` (plant.json), `speed` "fast" or
    "real", `drift` (quiet, nominal, stressed or none), `gain` (the beam's change per change written, per knob in
    pvs.WRITE's order; None: 1, the plant as fitted). Ready as ops would hand it over: feedbacks off, the XTCAV on,
    beam on the screen.

    The machine runs on its own, so it outlives a kernel restart (a session can be undone from a new kernel, as at
    the machine) until stop(). If one is running already, start() uses it as it is, unless `restart`. Returns
    status()."""
    attach()
    if running():
        if not restart:
            s = status()
            print(f"flight sim already running (day {s['day']}, {s['speed']:g}x, faults "
                  f"{sorted(s['faults']) or 'none'}): using it. start(..., restart=True) for a fresh one.")
            return s
        stop()
    folder = DATA / f"{datetime.date.today():%Y-%m-%d}_SIM"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"server_{datetime.datetime.now():%H%M%S}.log"
    cmd = [sys.executable, "-m", "sim.server", "--day", day, "--speed", str(SPEEDS[speed]), "--drift", drift]
    if gain:
        cmd += ["--gain", json.dumps(gain)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    with open(log, "w") as out:
        server = subprocess.Popen(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"},
                                  stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    PID.write_text(str(server.pid))
    deadline = time.time() + 60
    while not running():
        if server.poll() is not None:
            raise RuntimeError(f"the sim stopped; see {log}")
        if time.time() > deadline:
            stop()
            raise TimeoutError(f"the sim didn't start in 60 s; see {log}")
        time.sleep(0.5)
    time.sleep(1.0)                                     # the first frames
    s = status()
    print(f"flight sim: the plant of {day}, {speed} ({SPEEDS[speed]:g}x drift), drift {drift}"
          f"{', gain ' + json.dumps(gain) if gain else ''}. Records in {DATA}.")
    return s


def console() -> None:
    """For console.ipynb on the flight-sim kernel (sim/jupyter): attach, and start the sim in real time unless one
    runs. The sim's own calls: import sim.flight as sim."""
    attach()
    if not running():
        start(speed="real")
    print("this kernel reads and writes the flight sim, not the machine (data under data/sim/). "
          "Sim controls: import sim.flight as sim; sim.help()")


def ready(recentre: bool = False) -> dict:
    """Back to how ops hand the machine over: no faults, feedbacks off, no detune ramps, the XTCAV on, beam on the
    screen; with `recentre`, the beam retuned to where the sim started (the drift so far undone). The plant and what
    was written stay."""
    clear()
    for what, value in (("feedback", "off"), ("xtcav", "on"), ("beam", "on")) + (
            (("recentre", True),) if recentre else ()):
        ops(what, value)
    for kind in status()["ops"]["ramps"]:
        ops("ramp", [kind, 0])
    return status()


def stop() -> None:
    """Stop the simulated machine (whoever started it)."""
    global _context
    if _context is not None:
        _context.close()
        _context = None
    if PID.exists():
        pid = int(PID.read_text())
        try:
            os.kill(pid, 15)
            for _ in range(50):
                os.kill(pid, 0)
                time.sleep(0.1)
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
        PID.unlink(missing_ok=True)


def running() -> bool:
    """Whether a sim answers on this host (from this Python or another)."""
    from p4p.client.thread import Context

    os.environ.update(environment())
    probe = Context("pva")                      # its own: a context that searched before a server existed can
    try:                                        # keep answering empty afterwards
        _call({"cmd": "status"}, timeout=2, context=probe)
        return True
    except Exception:
        return False
    finally:
        probe.close()


def ops(what: str, value) -> dict:
    """Do what ops would: ops("feedback", "on"), ops("xtcav", "off"), ops("beam", "off"), ops("move", ["L2_P", 0.3]),
    ops("drift", "stressed"), ... (help() lists them)."""
    return _call({"cmd": "ops", "what": what, "value": value})


def fault(name: str, **args) -> dict:
    """Make something go wrong until clear(): fault("xtcav_off"), fault("setpoint_stuck", kind="L2_P"),
    fault("beam_trip", seconds=5), fault("mps", mev=0.3), ... (help() lists them)."""
    return _call({"cmd": "fault", "name": name, "args": args})


DEAD = ("pv_dead",)


def clear(name: str | None = None) -> dict:
    """End fault `name`, or all of them. Ending a dead-PV fault also drops this Python's Channel Access connections
    (epics.ca.clear_cache), so the PVs reconnect at once: libca would retry their searches only slowly."""
    had = set(status()["faults"])
    out = _call({"cmd": "clear", "name": name})
    if had & set(DEAD) and (name is None or name in DEAD) and "epics" in sys.modules:
        sys.modules["epics"].ca.clear_cache()
    return out


def later(after_s: float, kind: str, name: str, value=None, **args) -> dict:
    """In `after_s` s of machine time: later(20, "fault", "beam_trip", seconds=5), later(30, "ops", "jump", ["L2_P", 0.5])."""
    then = ({"cmd": "fault", "name": name, "args": args} if kind == "fault"
            else {"cmd": "ops", "what": name, "value": value} if kind == "ops" else None)
    if then is None:
        raise ValueError("kind: 'fault' or 'ops'")
    return _call({"cmd": "schedule", "after_s": after_s, "then": then})


def truth() -> dict:
    """What the operator can't see: the knobs' change the beam sees and what moved them (written, drift, jumps), and the
    plant's widths there."""
    return _call({"cmd": "truth"})


def status() -> dict:
    return _call({"cmd": "status"})


def help() -> None:
    """The faults and ops actions."""
    from . import server
    print("faults (sim.fault(name, **args); sim.clear(name)):")
    for k, v in server.FAULTS.items():
        print(f"  {k:20s} {v}")
    print("ops (sim.ops(what, value)):")
    for k, v in server.OPS.items():
        print(f"  {k:20s} {v}")


def history(since: str | None = None):
    """Truth against the session's readings, for the latest sim run today (its truth log under data/sim/): each goal
    width the plant gives at the beam's knobs (line), each step's reading (dots: filled valid, open held; red lines: no
    reading) and the goals in the store (dashed); below, the knobs' change written and the drift. `since`: "HH:MM", from
    then on. Returns the figure."""
    import matplotlib.pyplot as plt
    import numpy as np

    today = f"{datetime.date.today():%Y-%m-%d}"
    logs = sorted((DATA / f"{today}_SIM").glob("truth_*.jsonl"))
    rows = [json.loads(line) for line in logs[-1].read_text().splitlines() if line] if logs else []
    t0 = rows[0]["time"] if rows else None
    if since is not None:
        t0 = max(t0 or 0.0, datetime.datetime.fromisoformat(f"{today}T{since}").timestamp())
    rows = [r for r in rows if t0 is None or r["time"] >= t0]
    steps = []
    for f in sorted((DATA / f"{today}_S5").glob("step_*.json")):
        rec = json.loads(f.read_text())
        when = datetime.datetime.fromisoformat(f"{today}T{f.stem[5:7]}:{f.stem[7:9]}:{f.stem[9:11]}").timestamp()
        if t0 is None or when >= t0:
            steps.append((when, rec))
    goals = json.loads((DATA / "goals.json").read_text()) if (DATA / "goals.json").exists() else {}
    keys = ("time_fwhm_px", "energy_fwhm_px")
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    if rows:
        ref = rows[0]["time"]
        t = np.array([(r["time"] - ref) / 60 for r in rows])
        for a, key, c in zip(ax[:2], keys, ("C0", "C1")):
            a.plot(t, [r["widths"][key] for r in rows], c, lw=1, label="plant")
            for when, rec in steps:
                x = (when - ref) / 60
                if rec.get("reading"):
                    a.plot(x, rec["reading"][key], "o", color="k", ms=4, mfc="k" if rec["valid"] else "none")
                else:
                    a.axvline(x, color="r", lw=0.5, alpha=0.5)
            for name, g in goals.items():
                a.axhline(g[key], color=c, ls="--", lw=0.8)
                a.text(0, g[key], f" goal {name}", color=c, va="bottom", fontsize=8)
            a.set_ylabel(f"{key}")
        for k, kind in enumerate(rows[0]["written"]):
            ax[2].plot(t, [r["written"][kind] for r in rows], f"C{k}", lw=1.2, label=f"{kind} written")
            ax[2].plot(t, [r["drift"][kind] + r["jumps"][kind] for r in rows], f"C{k}:", lw=1)
    ax[2].set_ylabel("change from the start\n(written; dotted: drift + jumps)")
    ax[2].set_xlabel("minutes (wall clock)")
    ax[2].legend(fontsize=7, ncol=3, loc="best")
    ax[0].set_title("flight sim: the plant's widths (lines) and step readings (dots: filled valid, open held; red: none)")
    fig.tight_layout()
    return fig


def _call(cmd: dict, timeout: float = 30, context=None) -> dict:
    """One command to the sim's control service over PVAccess."""
    global _context
    from p4p.client.thread import Context
    from p4p.nt import NTURI

    if context is None:
        if _context is None:
            os.environ.update(environment())
            _context = Context("pva")
        context = _context
    request = NTURI([("CMD", "s")]).wrap(scheme="pva", path=CONTROL, kws={"CMD": json.dumps(cmd)})
    reply = context.rpc(CONTROL, request, timeout=timeout)
    return json.loads(reply if isinstance(reply, str) else reply["value"])     # unwrapped or not, by p4p's mood
