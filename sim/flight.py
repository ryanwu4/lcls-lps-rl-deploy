"""The flight sim from a notebook: start the simulated machine (server.py), point this Python's Channel Access and
PVAccess at it, act as ops, inject faults, and see the truth the operator can't.

    from sim import flight as sim
    sim.start(state="E331", speed="fast")       # fast: the machine clock runs 4x, capture 4 s for a 15 s step
    ... twobunch_deploy's calls, as at the machine ...
    sim.ops("preq_feedback", "on")              # what ops would do
    sim.fault("tcav_phase_offset")              # something going wrong; sim.clear() ends it
    sim.truth()                                 # the beam's phases, drift and what the model reads there
    sim.history()                               # truth against the session's readings, for after-action review

attach() (start() calls it) sets this Python up for the sim: Channel Access and PVAccess go to 127.0.0.1 at the sim's
ports only, set before the first Channel Access call (when pyepics reads them), and session.DATA moves to data/sim/,
so the sim's goals, ledgers, armed lock and records stay apart from the machine's (data/ is git-ignored). It refuses to
run on facet-srv01.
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
PORTS = {"ca": 5164, "pva": 5175, "pva_broadcast": 5176}
CONTROL = "SIM:CTRL"
SPEEDS = {"real": 1.0, "fast": 4.0}
CAPTURE_S = {"real": 15, "fast": 4}             # a step's capture: the same frames either way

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
    if socket.gethostname().startswith("facet-srv"):
        raise RuntimeError("the flight sim doesn't run on the machine's host")
    if "epics" in sys.modules and getattr(sys.modules["epics"].ca, "libca", None) is not None:
        if os.environ.get("EPICS_CA_ADDR_LIST") != "127.0.0.1":
            raise RuntimeError("Channel Access already started in this kernel, not on the sim: restart the kernel "
                               "and attach before reading any PV")
    os.environ.update(environment())
    sys.path.insert(0, str(REPO)) if str(REPO) not in sys.path else None
    from twobunch_deploy import session
    session.DATA = DATA
    DATA.mkdir(parents=True, exist_ok=True)


def start(state: str = "E331", speed: str = "fast", drift: str = "nominal", mismatch: dict | None = None,
          seed: int | None = None, restart: bool = False) -> dict:
    """Attach, then start the simulated machine: machine state `state` (E331, E300 or golden: the machine model's
    fitted states and the design one), `speed` "fast" or "real", `drift` (quiet, nominal, stressed or none),
    `mismatch` (None: the model the policy trained on; e.g. {"gain": [0.8, 0.6], "rotate_deg": 10,
    "offset_deg": [0.5, -0.5]}). Ready as ops would hand it over: feedbacks off, the TCAV toggling, two-bunch beam.

    The machine runs on its own, so it outlives a kernel restart (a session can be undone from a new kernel, as at
    the machine) until stop(). If one is running already, start() uses it as it is, unless `restart`. Returns
    status()."""
    attach()
    if running():
        if not restart:
            s = status()
            print(f"flight sim already running (machine state {s['state']}, {s['speed']:g}x, faults "
                  f"{sorted(s['faults']) or 'none'}): using it. start(..., restart=True) for a fresh one.")
            return s
        stop()
    day = DATA / f"{datetime.date.today():%Y-%m-%d}_SIM"
    day.mkdir(parents=True, exist_ok=True)
    log = day / f"server_{datetime.datetime.now():%H%M%S}.log"
    cmd = [sys.executable, "-m", "sim.server", "--state", state, "--speed", str(SPEEDS[speed]), "--drift", drift]
    if mismatch:
        cmd += ["--mismatch", json.dumps(mismatch)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    with open(log, "w") as out:
        server = subprocess.Popen(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, stdout=out,
                                  stderr=subprocess.STDOUT, start_new_session=True)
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
    print(f"flight sim: machine state {state}, {speed} ({SPEEDS[speed]:g}x: capture {CAPTURE_S[speed]} s a step), "
          f"drift {drift}{', mismatch ' + json.dumps(mismatch) if mismatch else ''}. Ops' streak calibration: "
          f"{s['calibration_um_per_deg']:g} um/deg at {s['tcav_MV']:g} MV. Records in {DATA}.")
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
    """Back to how ops hand the machine over: no faults, feedbacks off, no detune ramps, the TCAV toggling, beam on at
    10 Hz, the camera's ROI as live; with `recentre`, the beam retuned to where the sim started (the drift so far undone).
    The machine state and what was written stay."""
    clear()
    for what, value in (("preq_feedback", "off"), ("l2_feedback", "off"), ("tcav", "toggling"), ("beam", "on"),
                        ("rate", 10), ("camera_roi", "live"), ("l1_ramp", 0), ("l2_klystron_ramp", 0)) + (
                            (("recentre", True),) if recentre else ()):
        ops(what, value)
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


def capture_s() -> int:
    """The capture length for a step at the running sim's speed (4 s fast, 15 s real: the same frames)."""
    return CAPTURE_S["fast" if status()["speed"] > 1 else "real"]


def calibration() -> float:
    """Ops' streak calibration for the session, um on the screen per degree (enter it as STREAK_UM_PER_DEG)."""
    return status()["calibration_um_per_deg"]


def ops(what: str, value) -> dict:
    """Do what ops would: ops("preq_feedback", "on"), ops("tcav", "off"), ops("beam", "off"), ops("move_l1", 0.3),
    ops("drift", "stressed"), ... (help() lists them)."""
    return _call({"cmd": "ops", "what": what, "value": value})


def fault(name: str, **args) -> dict:
    """Make something go wrong until clear(): fault("mkb_timeout"), fault("pv_dead", pv="TORO:LI20:3163:TMITBR"),
    fault("beam_trip", seconds=5), ... (help() lists them)."""
    return _call({"cmd": "fault", "name": name, "args": args})


DEAD = ("pv_dead", "slc_dead", "gateway_down")


def clear(name: str | None = None) -> dict:
    """End fault `name`, or all of them. Ending a dead-PV fault also drops this Python's Channel Access connections
    (epics.ca.clear_cache), so the PVs reconnect at once: libca would retry their searches only slowly."""
    had = set(status()["faults"])
    out = _call({"cmd": "clear", "name": name})
    if had & set(DEAD) and (name is None or name in DEAD) and "epics" in sys.modules:
        sys.modules["epics"].ca.clear_cache()
    return out


def later(after_s: float, kind: str, name: str, value=None, **args) -> dict:
    """In `after_s` s of machine time: later(20, "fault", "beam_trip", seconds=5), later(30, "ops", "l2_jump", 1.0)."""
    then = ({"cmd": "fault", "name": name, "args": args} if kind == "fault"
            else {"cmd": "ops", "what": name, "value": value} if kind == "ops" else None)
    if then is None:
        raise ValueError("kind: 'fault' or 'ops'")
    return _call({"cmd": "schedule", "after_s": after_s, "then": then})


def truth() -> dict:
    """What the operator can't see: the beam's L1 and L2 phases (model frame, deg) and what moved them (written,
    drift, wander, jumps), what the machine model reads there and the true spacing and drive sigma_z."""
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
    """Truth against the session's readings, for the latest sim run today (its truth log under data/sim/): the
    spacing and drive sigma_z the machine model reads at the beam's phases (line), the true ones (dotted), each step's
    reading (dots: filled valid, open held; red lines: no reading) and the goals in the store (dashed); below, the
    beam's phases from the start and what moved them. `since`: "HH:MM", from then on. Returns the figure."""
    import matplotlib.pyplot as plt
    import numpy as np

    today = f"{datetime.date.today():%Y-%m-%d}"
    logs = sorted((DATA / f"{today}_SIM").glob("truth_*.jsonl"))
    rows = [json.loads(line) for line in logs[-1].read_text().splitlines() if line] if logs else []
    t0 = rows[0]["time"] if rows else None
    if since is not None:
        t0 = max(t0 or 0.0, datetime.datetime.fromisoformat(f"{today}T{since}").timestamp())
    rows = [r for r in rows if t0 is None or r["time"] >= t0]
    for a, b in zip(rows[:-1], rows[1:]):                # a gap in the log (the sim paused): break the lines
        if b["time"] - a["time"] > 5:
            a["gap"] = True
    steps = []
    for f in sorted((DATA / f"{today}_S5").glob("step_*.json")):
        rec = json.loads(f.read_text())
        when = datetime.datetime.fromisoformat(f"{today}T{f.stem[5:7]}:{f.stem[7:9]}:{f.stem[9:11]}").timestamp()
        if t0 is None or when >= t0:
            steps.append((when, rec))
    goals = json.loads((DATA / "goals.json").read_text()) if (DATA / "goals.json").exists() else {}
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    if rows:
        t = np.array([(r["time"] - rows[0]["time"]) / 60 for r in rows])
        t = np.where([r.get("gap", False) for r in rows], np.nan, t)
        ref = rows[0]["time"]
        ax[0].plot(t, [r["reading_model"]["spacing_um"] for r in rows], "C0", lw=1, label="model reading")
        ax[0].plot(t, [r["true"]["spacing_um"] for r in rows], "C0:", lw=1, label="true")
        ax[1].plot(t, [r["reading_model"]["drive_sigma_z_um"] for r in rows], "C1", lw=1)
        ax[1].plot(t, [r["true"]["drive_sigma_z_um"] for r in rows], "C1:", lw=1)
        for k, (label, c) in enumerate((("L1", "C2"), ("L2", "C3"))):
            start = np.array([r["start_deg"][k] for r in rows])
            ax[2].plot(t, np.array([r["phases_deg"][k] for r in rows]) - start, c, lw=1.2, label=f"{label} beam")
            ax[2].plot(t, [r["written_deg"][k] for r in rows], c + "--", lw=1, label=f"{label} written")
            ax[2].plot(t, [r["drift_deg"][k] + r["wander_deg"][k] + r["jumps_deg"][k] for r in rows], c + ":", lw=1,
                       label=f"{label} drift + wander + jumps")
        for when, rec in steps:
            x = (when - ref) / 60
            if rec.get("reading"):
                style = dict(color="k", ms=4, marker="o", mfc="k" if rec["valid"] else "none", ls="none")
                ax[0].plot(x, rec["reading"]["spacing_um"], **style)
                ax[1].plot(x, rec["reading"]["drive_sigma_z_um"], **style)
            else:
                ax[0].axvline(x, color="r", lw=0.5, alpha=0.5)
        for name, g in goals.items():
            ax[0].axhline(1e6 * g["bunch_spacing"], color="C0", ls="--", lw=0.8)
            ax[0].text(0, 1e6 * g["bunch_spacing"], f" goal {name}", color="C0", va="bottom", fontsize=8)
            ax[1].axhline(1e6 * g["drive_sigma_z"], color="C1", ls="--", lw=0.8)
    ax[0].set_ylabel("spacing, um")
    ax[1].set_ylabel("drive sigma_z, um")
    ax[2].set_ylabel("phase from start, deg")
    ax[2].set_xlabel("minutes (wall clock)")
    ax[0].legend(fontsize=8, loc="best")
    ax[2].legend(fontsize=7, ncol=3, loc="best")
    ax[0].set_title("flight sim: truth (lines) and step readings (dots: filled valid, open held; red: no reading)")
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
