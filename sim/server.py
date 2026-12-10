"""The flight sim's machine: every PV the package reads, over Channel Access (caproto), at the live machine's names and
values (sim/pv_values.json), the six RF setpoints it writes, and the sim's control service over PVAccess (p4p). All on
127.0.0.1 at the sim's ports (flight.PORTS), so nothing reaches a real IOC.

    python -m sim.server --day 2026-03-23 --speed 4 --drift nominal

Prints "ready" once it serves. Each frame (5 a second of wall time; --speed 4 runs the machine clock, and so the drift,
4x the wall clock):
- the beam (model.Beam) moves on: the knobs it sees from the setpoints written, the drift and the faults, its widths
  from the plant;
- the beam-rate PVs (the RF readbacks about their setpoints, the bunch lengths, the beam PVs, the XTCAV) get one value
  with the shot's pulse ID, then the screen's frame (camera.Camera) with the same pulse ID;
- the slow PVs keep their values; the setpoints change only when written (by the package, or by a feedback or ops).
Commands (flight.py: ops, faults, truth) come over the control service and run between frames. A truth log, one line
a second of machine time, goes to data/sim/<date>_SIM/truth_<HHMMSS>.jsonl.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import flight

os.environ.update(flight.environment())         # before p4p or caproto read them

from caproto import AccessRights, ChannelDouble, ChannelEnum, ChannelInteger, ChannelShort  # noqa: E402
from caproto.asyncio.server import Context  # noqa: E402

from lcls_lps_deploy import pvs  # noqa: E402

from . import camera, model  # noqa: E402

EPICS_EPOCH = 631152000         # POSIX seconds at the EPICS epoch (1990-01-01)
PULSE_ID_PERIOD = 131040
FRAME_S = 0.2                   # wall seconds between frames
VALUES = json.loads(Path(__file__).with_name("pv_values.json").read_text())["pvs"]
KINDS = list(pvs.WRITE)
SETPOINTS = [pvs.WRITE[k]["pv"] for k in KINDS]
READBACKS = dict(zip(KINDS, pvs.MONITOR["RF readbacks"].values()))
BEAM_RATE = [*pvs.BLEN, *pvs.BEAM, *[n for n in pvs.TCAV if n in VALUES]]
# The MPS state (pvs.MPS) as enums: the first label while the beam is tripped (beam_trip, an MPS-sized write), the
# label pvs.MPS reads otherwise; ops("beam", "off") blocks the beam without a fault (a background)
MPS_LABELS = {"IOC:BSY0:MP01:PC_RATE": ["0 Hz", "1 Hz", "10 Hz", "30 Hz", "60 Hz", "120 Hz"],
              "BCS:MCC0:1:BEAMPMSV": ["FAULT", "OK"]}
JITTER = {"L1S_A": 0.02, "L1S_P": 0.05, "L1X_A": 0.02, "L1X_P": 0.2, "L2_A": 0.0, "L2_P": 0.0}   # readback rms
FAULTS = {
    "low_charge": "beam charge times `factor` (default 0.2): the peak cut fails",
    "beam_trip": "no beam for `seconds` (default 10) of machine time",
    "edge": "the beam moves to the screen's left edge",
    "xtcav_off": "the XTCAV trips (an MPS fault, its cooling): its amplitude reads 0.3, the beam isn't streaked",
    "camera_stopped": "the camera stops publishing frames",
    "setpoint_stuck": "puts to `kind`'s setpoint (default L2_P) complete but the setpoint doesn't change",
    "setpoint_timeout": "puts take `seconds` (default 8) to complete",
    "mps": "an amplitude write larger than `mev` (default 0.3; L2 x 10) trips the beam for `seconds` (default 30)",
    "pv_dead": "PV `pv` (default the BC2 energy BPM) stops answering",
}
OPS = {"feedback": "on/off: the bunch-length feedbacks writing the setpoints (cancelling the drift)",
       "beam": "on/off: beam on the screen (off: for a background)",
       "xtcav": "on/off",
       "move": "[kind, delta]: someone moves a setpoint",
       "ramp": "[kind, per minute of machine time]: ops detune a knob slowly; [kind, 0] stops",
       "jump": "[kind, delta]: the beam's knob jumps (not its setpoint)",
       "drift": f"one of {list(model.DRIFT)}",
       "recentre": "True: ops retune the beam back to where the sim started (drift and jumps to 0)"}


def stamp(t: float, pulse_id: int | None = None) -> tuple[int, int]:
    """An EPICS timestamp (seconds and nanoseconds since the EPICS epoch) for POSIX time `t`, with `pulse_id` in the
    nanoseconds' low 17 bits as the timing system stamps beam-synchronous data."""
    sec = int(t)
    ns = int((t - sec) * 1e9)
    if pulse_id is not None:
        ns = (ns & ~0x1ffff) | pulse_id
        if ns >= 1_000_000_000:
            ns = ((999_999_999 & ~0x1ffff) - 0x20000) | pulse_id
    return sec - EPICS_EPOCH, ns


class ReadOnly:
    def check_access(self, hostname, username):
        return AccessRights.READ


class Double(ReadOnly, ChannelDouble):
    pass


class Integer(ReadOnly, ChannelInteger):
    pass


class Setpoint(ChannelDouble):
    """An RF setpoint: clients may write it; the machine decides what the write does (faults)."""

    def __init__(self, machine, kind, **kw):
        super().__init__(**kw)
        self.machine, self.kind = machine, kind

    async def verify_value(self, data):
        return await self.machine.put(self, data)


class SimContext(Context):
    """caproto's server, where a hidden PV doesn't answer searches (a dead PV: hide() disconnects its channels)."""
    hidden: set = set()

    def __getitem__(self, pvname):
        if pvname.split(".")[0] in self.hidden:
            raise KeyError(pvname)
        return super().__getitem__(pvname)


class Machine:
    def __init__(self, day="2026-03-23", speed=1.0, drift="nominal", gain=None, seed=None):
        self.rng = np.random.default_rng(seed)
        self.beam = model.Beam(day, drift, gain, seed=None if seed is None else seed + 1)
        self.camera = camera.Camera(seed=None if seed is None else seed + 2)
        self.speed, self.day = float(speed), day
        self.time = 0.0                     # machine time, s
        self.pulse_id = int(self.rng.integers(PULSE_ID_PERIOD // 72)) * 72
        self.faults: dict[str, dict] = {}
        self.ops = {"feedback": "off", "beam": "on", "xtcav": "on", "ramps": {}}
        self.schedule: list[tuple[float, dict]] = []
        self.commands: queue.Queue = queue.Queue()
        self.start = {n: VALUES[n]["value"] for n in SETPOINTS}
        self.pvdb = self._channels()
        self.hidden: set[str] = set()
        self.log = None
        self.pending: list[tuple] = []      # what a command asked for, done after it: ("write", name, value),
                                            # ("hide", names), ("show", names)

    # ----- channels ---------------------------------------------------------------------------------------------
    def _channels(self) -> dict:
        db = {pvs.CAMERA: type("Image", (ReadOnly, ChannelShort), {})(value=self.camera.frame(None),
                                                                         max_length=1024 * 1024)}
        for name, d in VALUES.items():
            if name in SETPOINTS:
                db[name] = Setpoint(self, KINDS[SETPOINTS.index(name)], value=float(d["value"]), precision=4)
            elif name.endswith("_RBV"):
                db[name] = Integer(value=int(d["value"]))
            else:
                db[name] = Double(value=float(d["value"]), precision=4)
        for name, ok in pvs.MPS.items():
            db[name] = ChannelEnum(value=ok, enum_strings=MPS_LABELS[name])
        return db

    # ----- the loop ---------------------------------------------------------------------------------------------
    async def run(self):
        self.ctx = SimContext(self.pvdb, interfaces=["127.0.0.1"])
        self.ctx.hidden = self.hidden
        loop_task = asyncio.create_task(self._loop())
        await self.ctx.run(startup_hook=self._ready)
        loop_task.cancel()

    async def _ready(self, async_lib):
        day = flight.DATA / f"{datetime.date.today():%Y-%m-%d}_SIM"
        day.mkdir(parents=True, exist_ok=True)
        self.log = open(day / f"truth_{datetime.datetime.now():%H%M%S}.jsonl", "a")
        print("ready", flush=True)

    async def _loop(self):
        wall, last_log, feedback_at = time.monotonic(), -1.0, 0.0
        while True:
            dt = FRAME_S * self.speed
            await self._commands()
            self.time += dt
            self.beam.advance(dt)
            self.pulse_id = (self.pulse_id + 72) % PULSE_ID_PERIOD
            await self._ramps(dt)
            if self.ops["feedback"] == "on" and self.time - feedback_at >= 1.0:
                feedback_at = self.time
                await self._feedback()
            self.beam.written = np.array([self.pvdb[n].value - self.start[n] for n in SETPOINTS])
            await self._shot(time.time())
            await self._mps()
            for at, cmd in [s for s in self.schedule if s[0] <= self.time]:
                self.schedule.remove((at, cmd))
                self._command(cmd)
            if self.time - last_log >= 1.0:
                last_log = self.time
                self._log()
            wall += FRAME_S
            await asyncio.sleep(max(0.0, wall - time.monotonic()))
            if wall < time.monotonic() - 1.0:           # fell behind by more than a second: don't race to catch up
                wall = time.monotonic()

    async def _write(self, name: str, value, t: float, pulse_id: int | None = None):
        channel = self.pvdb.get(name)
        if channel is not None and name not in self.hidden:
            await channel.write(value, timestamp=stamp(t, pulse_id), verify_value=False)

    def beam_on(self) -> bool:
        return self.ops["beam"] == "on" and "beam_trip" not in self.faults

    async def _shot(self, t: float):
        """One shot: the beam-rate PVs, then the frame, all with the shot's pulse ID."""
        pid, r = self.pulse_id, self.rng
        factor = self.faults["low_charge"].get("factor", 0.2) if "low_charge" in self.faults else 1.0
        charge = factor if self.beam_on() else 0.0
        widths = self.beam.reading()
        xtcav = self.ops["xtcav"] == "on" and "xtcav_off" not in self.faults
        for kind, name in READBACKS.items():
            setpoint = self.pvdb[pvs.WRITE[kind]["pv"]].value
            await self._write(name, setpoint + VALUES[name]["value"] - self.start[pvs.WRITE[kind]["pv"]]
                              + JITTER[kind] * r.standard_normal(), t, pid)
        for name in BEAM_RATE:
            v = VALUES[name]["value"]
            if name.startswith("BLEN"):
                v = v * 40.0 / widths["time_fwhm_px"] * charge * (1 + 0.05 * r.standard_normal())
            elif name.startswith("TORO"):
                v = v * charge * (1 + 0.01 * r.standard_normal())
            elif name.startswith("TCAV"):
                v = (v if xtcav else 0.3) + 0.2 * r.standard_normal()
            elif name.startswith("BPMS"):
                v = v + 0.02 * r.standard_normal() if charge else 0.0
            await self._write(name, v, t, pid)
        await self._write(pvs.CAMERA_COUNTER, int(self.pvdb[pvs.CAMERA_COUNTER].value) + 24, t, pid)
        if "camera_stopped" not in self.faults:
            centre = (camera.CENTRE[0], 2.0) if "edge" in self.faults else camera.CENTRE
            beam = self.camera.beam(widths, camera.COUNTS * charge, centre, streaked=xtcav) if charge else None
            await self._write(pvs.CAMERA, self.camera.frame(beam), t, pid)

    async def _ramps(self, dt: float):
        for kind, rate in list(self.ops["ramps"].items()):
            name = pvs.WRITE[kind]["pv"]
            await self._write(name, self.pvdb[name].value + rate * dt / 60, time.time())

    async def _feedback(self):
        """The bunch-length feedbacks hold the beam: each phase setpoint written to cancel its drift."""
        for k, kind in enumerate(KINDS):
            if k in model.PHASES:
                name = pvs.WRITE[kind]["pv"]
                target = self.start[name] - (self.beam.drift[k] + self.beam.jumps[k]) / self.beam.gain[k]
                await self._write(name, target + 0.002 * self.rng.standard_normal(), time.time())

    # ----- writes from the package ------------------------------------------------------------------------------
    async def put(self, channel, value):
        if "setpoint_timeout" in self.faults:
            await asyncio.sleep(self.faults["setpoint_timeout"].get("seconds", 8.0))
        if "setpoint_stuck" in self.faults and self.faults["setpoint_stuck"].get("kind", "L2_P") == channel.kind:
            return channel.value
        mps = self.faults.get("mps")
        if mps is not None and channel.kind.endswith("_A"):
            limit = mps.get("mev", 0.3) * (10 if channel.kind == "L2_A" else 1)
            if abs(value - channel.value) > limit:
                self._fault("beam_trip", {"seconds": mps.get("seconds", 30.0)})
        return value

    # ----- commands ---------------------------------------------------------------------------------------------
    def call(self, cmd: dict, wait: bool = True) -> dict:
        """Run `cmd` in the loop between frames (from another thread) and return its result."""
        done = threading.Event()
        box = {}
        self.commands.put((cmd, box, done))
        if wait and not done.wait(10):
            raise TimeoutError("the sim's machine loop didn't answer in 10 s")
        if "error" in box:
            raise RuntimeError(box["error"])
        return box.get("result", {})

    async def _commands(self):
        while not self.commands.empty():
            cmd, box, done = self.commands.get()
            try:
                box["result"] = self._command(cmd)
            except Exception as e:
                box["error"] = f"{type(e).__name__}: {e}"
            done.set()
        todo, self.pending = self.pending, []
        for kind, *what in todo:
            if kind == "write":
                await self._write(*what, time.time())
            elif kind == "hide":
                await self._hide(what[0])
            elif kind == "show":
                self.hidden.difference_update(what[0])

    async def _hide(self, names):
        """Stop answering for `names`: no search replies, and each client's channel to them disconnected, as when
        their IOC goes away (removing them from the database instead would break the clients' circuits)."""
        self.hidden.update(names)
        for circuit in list(self.ctx.circuits):
            for chan in list(circuit.circuit.channels.values()):
                if chan.name in names:
                    try:
                        await circuit._cull_subscriptions(self.pvdb[chan.name],
                                                          lambda sub, sid=chan.sid: sub.channel == sid)
                        await circuit.send(chan.disconnect())
                    except Exception as e:                  # the client went away meanwhile
                        print(f"hide {chan.name}: {e!r}", file=sys.stderr)

    def _command(self, cmd: dict) -> dict:
        kind = cmd.get("cmd")
        if kind == "fault":
            return self._fault(cmd["name"], cmd.get("args") or {})
        if kind == "clear":
            return self._clear(cmd.get("name"))
        if kind == "ops":
            return self._ops(cmd["what"], cmd["value"])
        if kind == "schedule":
            self.schedule.append((self.time + float(cmd["after_s"]), cmd["then"]))
            return {"at_machine_s": self.time + float(cmd["after_s"])}
        if kind == "truth":
            return self.truth()
        if kind == "status":
            return self.status()
        raise ValueError(f"unknown command {cmd}")

    async def _mps(self):
        """The MPS state follows a beam trip: faulted while "beam_trip" is on, as pvs.MPS reads otherwise."""
        tripped = "beam_trip" in self.faults
        for name, ok in pvs.MPS.items():
            label = MPS_LABELS[name][0] if tripped else ok
            if self.pvdb[name].value != label:
                await self._write(name, label, time.time())

    def _fault(self, name: str, args: dict) -> dict:
        if name not in FAULTS:
            raise ValueError(f"fault {name!r}: one of {sorted(FAULTS)}")
        self.faults[name] = dict(args)
        if name == "beam_trip":
            self.schedule.append((self.time + float(args.get("seconds", 10.0)), {"cmd": "clear", "name": name}))
        elif name == "pv_dead":
            self.pending.append(("hide", [args.get("pv", "BPMS:LI24:801:X")]))
        return self.status()

    def _clear(self, name: str | None) -> dict:
        for n in ([name] if name else list(self.faults)):
            if n not in self.faults:
                continue
            args = self.faults.pop(n)
            if n == "pv_dead":
                self.pending.append(("show", {args.get("pv", "BPMS:LI24:801:X")}))
        return self.status()

    def _ops(self, what: str, value) -> dict:
        if what not in OPS:
            raise ValueError(f"ops {what!r}: one of {sorted(OPS)}")
        if what in ("feedback", "beam", "xtcav"):
            self.ops[what] = _onoff(value)
        elif what == "move":
            kind, delta = value
            name = pvs.WRITE[kind]["pv"]
            self.pending.append(("write", name, self.pvdb[name].value + float(delta)))
        elif what == "ramp":
            kind, rate = value
            if float(rate):
                self.ops["ramps"][kind] = float(rate)
            else:
                self.ops["ramps"].pop(kind, None)
        elif what == "jump":
            kind, delta = value
            self.beam.jumps[KINDS.index(kind)] += float(delta)
        elif what == "drift":
            self.beam.set_drift(value)
        elif what == "recentre":
            for x in (self.beam.drift, self.beam.width_drift, self.beam.jumps):
                x[:] = 0.0
        return self.status()

    # ----- what the operator can't see ----------------------------------------------------------------------------
    def truth(self) -> dict:
        b = self.beam
        per_knob = {name: dict(zip(KINDS, x.round(5).tolist())) for name, x in
                    (("written", b.written), ("drift", b.drift), ("jumps", b.jumps), ("change", b.change()))}
        return {"machine_s": round(self.time, 2), "day": self.day, **per_knob,
                "widths": {k: round(v, 3) for k, v in b.reading().items()}, "beam": self.beam_on(),
                "faults": dict(self.faults), "ops": dict(self.ops)}

    def status(self) -> dict:
        return {"machine_s": round(self.time, 2), "day": self.day, "speed": self.speed,
                "drift": self.beam.drift_preset, "gain": self.beam.gain.tolist(), "faults": dict(self.faults),
                "ops": dict(self.ops), "scheduled": [{"at_machine_s": round(at, 1), **cmd} for at, cmd in self.schedule]}

    def _log(self):
        if self.log is not None:
            self.log.write(json.dumps({"time": time.time(), **self.truth()}) + "\n")
            self.log.flush()


def _onoff(value) -> str:
    v = {True: "on", False: "off"}.get(value, value)
    if v not in ("on", "off"):
        raise ValueError(f"{value!r}: on or off")
    return v


def serve_pva(machine: Machine):
    """The sim's control service, over PVAccess (p4p's threads)."""
    from p4p.nt import NTScalar
    from p4p.server import Server
    from p4p.server.thread import SharedPV

    control = SharedPV(nt=NTScalar("s"), initial="")

    @control.rpc
    def command(pv, op):
        try:
            result = machine.call(json.loads(str(op.value().query.CMD)))
            op.done(NTScalar("s").wrap(json.dumps(result, default=str)))
        except Exception as e:
            op.done(error=str(e))

    return Server(providers=[{flight.CONTROL: control}])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="2026-03-23")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--drift", default="nominal")
    ap.add_argument("--gain", default=None, help="JSON, six numbers, e.g. '[1, 1.5, 1, 1, 1, 0.7]'")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    machine = Machine(a.day, a.speed, a.drift, json.loads(a.gain) if a.gain else None, a.seed)
    camera.table()                          # its table, before the first frame
    server = serve_pva(machine)
    try:
        asyncio.run(machine.run())
    finally:
        server.stop()


if __name__ == "__main__":
    sys.exit(main())
