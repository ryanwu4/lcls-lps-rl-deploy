"""The flight sim's machine: every PV the package reads, over Channel Access (caproto), at the live machine's names,
values (sim/pv_values.json) and update rates; the two PREQs it writes; the L2 multiknob service and the sim's control
service over PVAccess (p4p). All on 127.0.0.1 at the sim's ports (flight.PORTS), so nothing reaches a real IOC.

    python -m sim.server --state E331 --speed 4 --drift nominal

Prints "ready" once it serves. Each frame (10 Hz of machine time; --speed 4 runs the machine clock 4x the wall clock):
- the beam (model.Beam) moves on: its phases from the written setpoints, the drift and the faults, its reading from the
  machine model's map;
- the XTCAV toggler (tcav.Toggler) gives the streak and the readbacks, 30 Hz with their pulse IDs;
- the beam-rate PVs (L1 readbacks, bunch length, the beam PVs) get one value with the shot's pulse ID, then the camera
  frame (camera.Camera) with the same pulse ID, as the soft IOC of the tests publishes them;
- the slower PVs update at their srv01 rates: the subbooster setpoints about every 4 s and 0.3-1.2 s after a multiknob
  turn (the gateway's posting), LI14's klystrons 4 and 5 swinging +-1 deg (the energy feedback), F2_live_model's L2
  estimates every second, the PREQs only when written (by the package, or by the PREQ feedback when ops have it on).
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

from caproto import AccessRights, ChannelDouble, ChannelEnum, ChannelInteger, ChannelShort, ChannelString  # noqa: E402
from caproto.asyncio.server import Context  # noqa: E402

from twobunch_deploy import pvs, screen  # noqa: E402

from . import camera, model, tcav  # noqa: E402

EPICS_EPOCH = 631152000         # POSIX seconds at the EPICS epoch (1990-01-01)
PULSE_ID_PERIOD = 131040
VALUES = json.loads(Path(__file__).with_name("pv_values.json").read_text())["pvs"]
CALIBRATION = 800.0             # um/deg: ops' streak calibration at TCAV_MV, at the live pixel size (31.22 um)
TCAV_MV = 20.0
SPACING_OFFSET = 3e-6           # m added to the map's spacing so the deployed analysis reads it (camera calibration)
# rendered drive sigma_z (m) for a sigma_z the deployed analysis reads (synthetic steps through screen.read_step)
SIGMA_Z_READ = np.array([0.0, 43.5, 66.3, 88.0, 115.3, 140.9, 164.4, 211.0]) * 1e-6
SIGMA_Z_RENDER = np.array([0.0, 40.0, 70.0, 100.0, 140.0, 180.0, 220.0, 300.0]) * 1e-6
WITNESS_LENGTH = 0.65           # witness sigma_z / drive sigma_z
JITTER = {"spacing": 12e-6, "sigma_z": 0.05, "fraction": 0.01, "counts": 0.03, "arrival": 20e-6, "rows": 1.5,
          "columns": 1.0}       # per shot (TEST_15668's frame-to-frame scatter)
ARRIVAL = -55e-6                # m: the beam's mean arrival against the TCAV zero crossing
SLC_HOSTS = ("LI1", "LI2")      # names served through mcc-dmz (sector first)
MOVERS_1127 = {"SIOC:SYS1:ML00:AO551": -1.5, "SIOC:SYS1:ML00:AO553": -1.48626, "SIOC:SYS1:ML00:AO516": 1.1,
               "SIOC:SYS1:ML00:AO518": 1.11743}
FAULTS = {
    # reading
    "low_charge": "beam charge times `factor` (default 0.15): the intensity check fails",
    "beam_trip": "no beam for `seconds` (default 5) of machine time",
    "tcav_phase_offset": "the TCAV phase readbacks read `deg` (default 1.5) off +-90: frames tagged neither",
    "calibration_error": "the true streak is ops' calibration times 1 + `frac` (default 0.1)",
    "tcav_sign_reversed": "the beam's streak has the opposite sign to the readbacks (E331's pairing)",
    "merged": "the drive and witness energy bands overlap: no cut, or a misread one",
    "edge": "the TCAV's phase drifts: the streaked beam moves `columns` (default 190) towards the crop's edges",
    "camera_roi": "ops changed the camera ROI so it misses the hand crop",
    "camera_stopped": "the camera stops publishing frames",
    # writes
    "preq_stuck": "PREQ puts complete but the setpoint doesn't change",
    "preq_timeout": "PREQ puts take `seconds` (default 8) to complete",
    "mkb_error": "the multiknob service refuses every turn",
    "mkb_timeout": "the multiknob service answers after `seconds` (default 15), and turns the knob then",
    "mkb_partial": "the multiknob moves LI12 and LI13 but not LI14",
    # machine
    "pv_dead": "PV `pv` (default the first sector-20 BPM x) stops answering",
    "slc_dead": "the SLC klystron PVs read before each capture stop answering",
    "gateway_down": "every SLC PV (mcc-dmz) stops answering, the subbooster setpoints among them",
    "klystron_trip": "an L2 klystron trips: L2's response drops 15 % and the beam's L2 phase moves 0.8 deg",
}
OPS = {"preq_feedback": "on/off: the BC11 bunch-length feedback writing PREQ",
       "l2_feedback": "on/off: the LI12-14 bunch-length trim moving the subbooster setpoints",
       "tcav": f"one of {tcav.MODES}: the toggler running, the TCAV off, or parked at one polarity",
       "beam": "on/off: beam on DTOTR2 (off: for a background)",
       "rate": "10 or 5 Hz",
       "camera_roi": "'live' restores the ROI",
       "move_l1": "deg: someone moves both PREQs",
       "move_l2": "deg: someone turns the L2 multiknob",
       "l1_ramp": "deg a minute (machine time): ops detune L1 slowly through both PREQs; 0 stops",
       "l2_klystron_ramp": "deg a minute of L2's phase: ops detune one L2 klystron (LI13 3) through SCP: the beam and that "
                           "klystron's phase readback move, the subbooster setpoints don't; 0 stops",
       "movers": "'2026-11-27' (two outside the trained +-0.75 mm) or 'inside'",
       "drift": f"one of {list(model.DRIFT)}",
       "l1_jump": "deg: the beam's L1 phase jumps", "l2_jump": "deg: the beam's L2 phase jumps",
       "recentre": "True: ops retune the beam back to where the sim started (drift, wander and jumps to 0)"}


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


class Setpoint(ChannelDouble):
    """A PREQ: clients may write it; the machine decides what the write does (faults)."""

    def __init__(self, machine, **kw):
        super().__init__(**kw)
        self.machine = machine

    async def verify_value(self, data):
        return await self.machine.put_preq(self, data)


class SimContext(Context):
    """caproto's server, where a hidden PV doesn't answer searches (a dead PV: hide() disconnects its channels)."""
    hidden: set = set()

    def __getitem__(self, pvname):
        if pvname.split(".")[0] in self.hidden:
            raise KeyError(pvname)
        return super().__getitem__(pvname)


class Machine:
    def __init__(self, state="E331", speed=1.0, drift="nominal", mismatch=None, seed=None):
        self.rng = np.random.default_rng(seed)
        self.beam = model.Beam(state, drift, mismatch, seed=None if seed is None else seed + 1)
        self.camera = camera.Camera(seed=None if seed is None else seed + 2)
        self.toggler = tcav.Toggler(TCAV_MV, seed=None if seed is None else seed + 3)
        self.speed, self.state = float(speed), state
        self.time = 0.0                     # machine time, s
        self.pulse_id = int(self.rng.integers(PULSE_ID_PERIOD // 36)) * 36
        self.faults: dict[str, dict] = {}
        self.ops = {"preq_feedback": "off", "l2_feedback": "off", "tcav": "toggling", "beam": "on", "rate": 10,
                    "movers": "inside", "l1_ramp": 0.0, "l2_klystron_ramp": 0.0}
        self._ramped: dict[str, float] = {}     # when each ramp last moved
        self.klystron_ramp = 0.0                # LI13 3's phase moved by the L2 klystron ramp, deg
        self.schedule: list[tuple[float, dict]] = []
        self.commands: queue.Queue = queue.Queue()
        self.pvdb = self._channels()
        self.hidden: set[str] = set()       # PVs that don't answer (faults pv_dead, slc_dead, gateway_down)
        self.preq0 = {n: VALUES[n]["value"] for n in pvs.L1_SETPOINTS}
        self.sbst = {n: VALUES[n]["value"] for n in pvs.L2 if n.endswith("PDES")}    # the setpoints, as the SLC has them
        self.sbst0 = dict(self.sbst)
        self.posted_sbst = dict(self.sbst)  # what the gateway serves
        self.post_at: dict[str, float] = {n: float(self.rng.uniform(0, 4)) for n in self.sbst}
        self.effective_l2 = 0.0             # the knob's change the beam has (posted)
        self.feedback_hold = None
        self.log = None
        self._next = {}                     # name -> machine time of its next slow update
        self.pending: list[tuple] = []      # what a command asked for, done after it: ("write", name, value),
                                            # ("hide", names), ("show", names)

    # ----- channels ---------------------------------------------------------------------------------------------
    def _channels(self) -> dict:
        db = {}
        c = self.camera.settings
        for name in pvs.CAMERA_SETTINGS:
            key = name.rsplit(":", 1)[1]
            v = c[key]
            if key.endswith("_ORIENT"):
                db[name] = type("Enum", (ReadOnly, ChannelEnum), {})(value=v, enum_strings=["Positive", "Negative"])
            elif key.startswith("Reverse"):
                db[name] = type("Enum", (ReadOnly, ChannelEnum), {})(value=v, enum_strings=["No", "Yes"])
            elif isinstance(v, str):
                db[name] = type("String", (ReadOnly, ChannelString), {})(value=v)
            elif isinstance(v, int):
                db[name] = type("Integer", (ReadOnly, ChannelInteger), {})(value=v)
            else:
                db[name] = Double(value=float(v), precision=3,
                                  units={"RESOLUTION": "um/px", "AcquireTime_RBV": "sec"}.get(key, ""))
        db[pvs.CAMERA] = type("Image", (ReadOnly, ChannelShort), {})(
            value=self.camera.frame(None), max_length=1292 * 964)
        db[pvs.TCAV_AMPLITUDE] = Double(value=TCAV_MV, precision=3, units="Megavolt")
        db[pvs.TCAV_PHASE] = Double(value=90.0, precision=3, units="deg")
        for name, d in VALUES.items():
            if name in pvs.L1_SETPOINTS:
                db[name] = Setpoint(self, value=float(d["value"]), precision=4, units=(d["units"] or "")[:8])
            else:
                db[name] = Double(value=float(d["value"]), precision=4, units=(d["units"] or "")[:8])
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
        wall = time.monotonic()
        last_log = -1.0
        while True:
            dt = 1.0 / self.ops["rate"]
            await self._commands()
            self.time += dt
            self.beam.advance(dt)
            self.pulse_id = (self.pulse_id + int(round(360 * dt))) % PULSE_ID_PERIOD
            await self._shot(time.time())
            await self._slow(time.time())
            for at, cmd in [s for s in self.schedule if s[0] <= self.time]:
                self.schedule.remove((at, cmd))
                self._command(cmd)
            if self.time - last_log >= 1.0:
                last_log = self.time
                self._log()
            wall += dt / self.speed
            await asyncio.sleep(max(0.0, wall - time.monotonic()))
            if wall < time.monotonic() - 1.0:           # fell behind by more than a second: don't race to catch up
                wall = time.monotonic()

    async def _write(self, name: str, value, t: float, pulse_id: int | None = None):
        channel = self.pvdb.get(name)
        if channel is not None and name not in self.hidden:
            await channel.write(value, timestamp=stamp(t, pulse_id), verify_value=False)

    async def _shot(self, t: float):
        """One shot: TCAV readbacks at 30 Hz, the beam-rate PVs, then the frame, all with the shot's pulse ID."""
        pid = self.pulse_id
        beam_on = self.ops["beam"] == "on" and "beam_trip" not in self.faults
        reading = self.beam.reading()
        readbacks = []                                  # 30 Hz: two pulses before the shot's, and the shot's own
        for k in (2, 1, 0):
            a, p = self.toggler.readback(self.time - k / 30)
            if "tcav_phase_offset" in self.faults and abs(abs(p) - 90) < 5:
                p += self.faults["tcav_phase_offset"].get("deg", 1.5)
            readbacks.append((t - k / 30, (pid - 12 * k) % PULSE_ID_PERIOD, a, p))
        for when, pulse, a, p in readbacks[:2]:
            await self._write(pvs.TCAV_AMPLITUDE, a, when, pulse)
            await self._write(pvs.TCAV_PHASE, p, when, pulse)
        charge = (0.0 if not beam_on else 1.0) * (self.faults["low_charge"].get("factor", 0.15)
                                                   if "low_charge" in self.faults else 1.0)
        for name, value in self._beam_rate(reading, charge).items():
            await self._write(name, value, t, pid)
        _, _, a, p = readbacks[2]
        await self._write(pvs.TCAV_AMPLITUDE, a, t, pid)
        await self._write(pvs.TCAV_PHASE, p, t, pid)
        if "camera_stopped" not in self.faults:
            look = self._look(reading, charge) if charge > 0 else None
            await self._write(pvs.CAMERA, self.camera.frame(look), t, pid)

    def _look(self, reading: dict, charge: float) -> dict:
        j, r = JITTER, self.rng
        polarity = self.toggler.polarity(self.time)
        streak = CALIBRATION / screen.UM_PER_DEG_RF * (1 + self.faults.get("calibration_error", {}).get("frac", 0.0))
        if "tcav_sign_reversed" in self.faults:
            streak = -streak
        sigma_z = float(np.interp(reading["drive_sigma_z"], SIGMA_Z_READ, SIGMA_Z_RENDER))
        spacing = reading["bunch_spacing"] + np.sign(reading["bunch_spacing"]) * SPACING_OFFSET
        valid = 0.0 if "merged" in self.faults else min(max(reading["screen_valid_deployed"], 0.0), 1.0)
        return {"polarity": polarity, "streak": streak,
                "spacing": spacing + j["spacing"] * r.standard_normal(),
                "sigma_z_drive": max(sigma_z * (1 + j["sigma_z"] * r.standard_normal()), 5e-6),
                "sigma_z_witness": max(WITNESS_LENGTH * sigma_z, 5e-6),
                "drive_fraction": float(np.clip(reading["drive_charge_fraction"] + j["fraction"] * r.standard_normal(),
                                                0.3, 0.95)),
                "counts": camera.COUNTS * charge * (1 + j["counts"] * r.standard_normal()),
                "separation": camera.SEPARATION * (0.45 + 0.55 * valid),
                "arrival": ARRIVAL + j["arrival"] * r.standard_normal() + self._arrival_offset(streak),
                "row_shift": j["rows"] * r.standard_normal(),
                "column_shift": j["columns"] * r.standard_normal()}

    def _arrival_offset(self, streak: float) -> float:
        """Fault edge: the beam's arrival moved against the TCAV's zero crossing (its phase drifted), so each polarity
        streaks it `columns` towards an edge of the crop. A shift of the whole beam wouldn't do: the row correction
        centres every row on the unstreaked frames."""
        if "edge" not in self.faults:
            return 0.0
        return self.faults["edge"].get("columns", 190.0) * self.camera.settings["RESOLUTION"] * 1e-6 / abs(streak)

    def _beam_rate(self, reading: dict, charge: float) -> dict:
        """One shot's value of each beam-rate PV (the BSA names), around its srv01 value."""
        r = self.rng
        l1, l2 = self.beam.phases() - np.array(self.beam.home)
        out = {}
        for name in pvs.L1:
            if name.endswith("PACTBR"):
                preq = self.pvdb[name.replace("FB:FAST_PACTBR", "PREQ")].value
                offset = VALUES[name]["value"] - VALUES[name.replace("FB:FAST_PACTBR", "PREQ")]["value"]
                out[name] = preq + offset + 0.2 * r.standard_normal()
            elif name.endswith("AACTBR"):
                out[name] = VALUES[name]["value"] * (1 + 0.002 * r.standard_normal())
        blen = {"BLEN:IN10:596:BRAWBR": (0.0, 0.0, 0.57), "BLEN:LI11:359:BRAWBR": (0.04, 0.0, 0.0),
                "BLEN:LI14:888:BRAWBR": (0.03, 0.03, 0.0), "BLEN:LI20:3014:BRAWBR": (0.02, 0.04, 0.3)}
        for name, (k1, k2, nan) in blen.items():
            v = VALUES[name]["value"] * (1 + k1 * l1 + k2 * l2 + 0.03 * r.standard_normal())
            out[name] = float("nan") if r.random() < nan or charge == 0 else v
        for name in pvs.BEAM:
            if not name.endswith("BR"):
                continue
            v = VALUES[name]["value"]
            if name.startswith("TORO"):
                out[name] = v * charge * (1 + 0.01 * r.standard_normal()) + 2e7 * r.standard_normal()
            elif name.startswith("BPMS"):
                out[name] = v + 0.02 * r.standard_normal() if charge > 0 else 0.0
            elif "W0C" in name and name.endswith("PACTBR"):
                out[name] = v + 0.02 * r.standard_normal()
            elif name.endswith("PACTBR"):
                out[name] = v + 0.3 * r.standard_normal()
            else:
                out[name] = v * (1 + 0.003 * r.standard_normal())
        return out

    async def _slow(self, t: float):
        """The PVs that update slower than the beam, each at its srv01 rate."""
        def due(name, every):
            if self.time >= self._next.get(name, 0.0):
                self._next[name] = self.time + every * float(self.rng.uniform(0.8, 1.2))
                return True
            return False

        r = self.rng
        for name in self.sbst:                                  # the gateway posts the setpoints
            if self.time >= self.post_at[name]:
                self.post_at[name] = self.time + float(r.uniform(3, 5))
                self.posted_sbst[name] = self.sbst[name]
                await self._write(name, self.sbst[name], t)
                phas = name.replace("PDES", "PHAS")
                ph = -10000.0 if name != "LI11:SBST:1:PDES" and r.random() < 0.15 else (
                    VALUES[phas]["value"] if name == "LI11:SBST:1:PDES" else self.sbst[name] + 0.5)
                await self._write(phas, ph + (0.05 * r.standard_normal() if ph != -10000.0 else 0.0), t)
        moves = [self.posted_sbst[n] - self.sbst0[n] for n in pvs.MULTIKNOB_MOVES]
        self.effective_l2 = float(np.mean(moves))
        preq = np.mean([self.pvdb[n].value for n in pvs.L1_SETPOINTS])
        self.beam.written = np.array([preq - np.mean(list(self.preq0.values())), self.effective_l2])
        if self.ops["preq_feedback"] == "on" and due("preq_feedback", 0.2):   # holds BC11: cancels the L1 drift
            value = self.feedback_hold - (self.beam.drift[0] + self.beam.wander[0]) + 0.02 * r.standard_normal()
            for name in pvs.L1_SETPOINTS:
                await self._write(name, value, t)
        if self.ops["l2_feedback"] == "on" and due("l2_feedback", 3.0):  # holds BC14: cancels half the L2 drift
            delta = -0.5 * (self.beam.drift[1] + self.beam.wander[1]) / 0.85 + 0.02 * r.standard_normal()
            for name in pvs.MULTIKNOB_MOVES:
                self.sbst[name] = self.l2_feedback_hold[name] + delta
                self.post_at[name] = self.time + float(r.uniform(0.3, 1.2))
        for what in ("l1_ramp", "l2_klystron_ramp"):             # ops detuning slowly
            if self.ops[what] and due(what, 2.0):
                step = self.ops[what] * (self.time - self._ramped[what]) / 60
                self._ramped[what] = self.time
                if what == "l1_ramp":
                    for name in pvs.L1_SETPOINTS:
                        await self._write(name, self.pvdb[name].value + step, t)
                else:                                           # one of ~22 klystrons: its phase moves ~22 x L2's
                    self.beam.jumps[1] += step
                    self.klystron_ramp += 22 * step
                    await self._write("LI13:KLYS:31:PHAS", VALUES["LI13:KLYS:31:PHAS"]["value"] + self.klystron_ramp, t)
        for name in ("LI14:KLYS:41:PDES", "LI14:KLYS:51:PDES"):  # the energy feedback swings them
            if due(name, 2.2):
                await self._write(name, VALUES[name]["value"] + np.sin(0.7 * self.time + hash(name) % 7), t)
        for name in ("LI14:KLYS:41:PHAS", "LI14:KLYS:51:PHAS"):
            if due(name, 4.5):
                await self._write(name, -10000.0, t)
        for name in ("LI14:KLYS:41:AMPL", "LI14:KLYS:51:AMPL"):
            if due(name, 10.0):
                await self._write(name, VALUES[name]["value"] + 0.2 * r.standard_normal(), t)
        for name in ("SIOC:SYS1:ML02:AO922", "SIOC:SYS1:ML02:AO926", "SIOC:SYS1:ML02:AO930"):
            if due(name, 1.0):
                await self._write(name, VALUES[name]["value"] * (1 + 1e-4 * r.standard_normal()), t)
        for name in ("KLYS:LI11:11:SSSB_PDES", "KLYS:LI11:21:SSSB_PDES"):
            if due(name, 10.0):
                await self._write(name, VALUES[name]["value"], t)
        for name in ("LASR:LT10:930:PWR", "PMTR:HT10:950:PWR"):
            if r.random() < 0.88:
                await self._write(name, VALUES[name]["value"] * (1 + 0.01 * r.standard_normal()), t)
        for name in ("KLYS:LI10:31:PDES", "KLYS:LI10:41:PDES"):
            if due(name, 30.0):
                await self._write(name, VALUES[name]["value"], t)

    # ----- writes from the package ------------------------------------------------------------------------------
    async def put_preq(self, channel, value):
        if "preq_timeout" in self.faults:
            await asyncio.sleep(self.faults["preq_timeout"].get("seconds", 8.0))
        if "preq_stuck" in self.faults:
            return channel.value
        return value

    def turn_knob(self, name: str, delta: float) -> float:
        """The multiknob service (called from its RPC thread): turn LI12-14's setpoints by `delta`."""
        if "mkb_timeout" in self.faults:
            time.sleep(self.faults["mkb_timeout"].get("seconds", 15.0))
        if "mkb_error" in self.faults:
            raise RuntimeError("SLC multiknob error: knob not turned (sim fault mkb_error)")
        if name != pvs.MULTIKNOB:
            raise ValueError(f"unknown multiknob {name}")
        return self.call({"cmd": "_knob", "delta": delta}, wait=True)["delta"]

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
        their IOC or gateway goes away (removing them from the database instead would break the clients' circuits)."""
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
        if kind == "_knob":
            moved = pvs.MULTIKNOB_MOVES[:2] if "mkb_partial" in self.faults else pvs.MULTIKNOB_MOVES
            for name in moved:
                self.sbst[name] += cmd["delta"]
                self.post_at[name] = self.time + float(self.rng.uniform(0.3, 1.2))
            return {"delta": cmd["delta"]}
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

    def _fault(self, name: str, args: dict) -> dict:
        if name not in FAULTS:
            raise ValueError(f"fault {name!r}: one of {sorted(FAULTS)}")
        self.faults[name] = dict(args)
        if name == "beam_trip":
            self.schedule.append((self.time + float(args.get("seconds", 5.0)), {"cmd": "clear", "name": name}))
        elif name == "camera_roi":
            self._camera_roi(dict(camera.LIVE, MinX_RBV=450, SizeX_RBV=204, ArraySizeX_RBV=204, ArraySize0_RBV=204))
        elif name in ("pv_dead", "slc_dead", "gateway_down"):
            self.pending.append(("hide", self._dead(name, args)))
        elif name == "klystron_trip":
            g = list(self.beam.mismatch["gain"])
            self.beam.set_mismatch({**self.beam.mismatch, "gain": (g[0], 0.85 * g[1])})
            self.beam.jump(l2=-0.8)
            self.pending.append(("write", "LI13:KLYS:41:AMPL", 0.0))
        return self.status()

    def _clear(self, name: str | None) -> dict:
        for n in ([name] if name else list(self.faults)):
            if n not in self.faults:
                continue
            args = self.faults.pop(n)
            if n == "camera_roi":
                self._camera_roi(dict(camera.LIVE))
            elif n in ("pv_dead", "slc_dead", "gateway_down"):
                still = set().union(*[self._dead(o, self.faults[o]) for o in ("pv_dead", "slc_dead", "gateway_down")
                                      if o in self.faults])
                self.pending.append(("show", set(self._dead(n, args)) - still))
            elif n == "klystron_trip":
                g = list(self.beam.mismatch["gain"])
                self.beam.set_mismatch({**self.beam.mismatch, "gain": (g[0], g[1] / 0.85)})
                self.pending.append(("write", "LI13:KLYS:41:AMPL", VALUES["LI13:KLYS:41:AMPL"]["value"]))
            del args
        return self.status()

    def _ops(self, what: str, value) -> dict:
        if what not in OPS:
            raise ValueError(f"ops {what!r}: one of {sorted(OPS)}")
        if what == "preq_feedback":
            self.ops[what] = _onoff(value)
            if self.ops[what] == "on":
                self.feedback_hold = float(np.mean([self.pvdb[n].value for n in pvs.L1_SETPOINTS]))
        elif what == "l2_feedback":
            self.ops[what] = _onoff(value)
            if self.ops[what] == "on":
                self.l2_feedback_hold = {n: self.sbst[n] for n in pvs.MULTIKNOB_MOVES}
        elif what == "tcav":
            self.toggler.set_mode(value)
            self.ops[what] = value
        elif what == "beam":
            self.ops[what] = _onoff(value)
        elif what == "rate":
            if int(value) not in (5, 10):
                raise ValueError("rate: 10 or 5 Hz")
            self.ops[what] = int(value)
        elif what == "camera_roi":
            self._clear("camera_roi")
        elif what == "move_l1":
            self.pending += [("write", name, self.pvdb[name].value + float(value)) for name in pvs.L1_SETPOINTS]
        elif what == "move_l2":
            for name in pvs.MULTIKNOB_MOVES:
                self.sbst[name] += float(value)
                self.post_at[name] = self.time + float(self.rng.uniform(0.3, 1.2))
        elif what == "movers":
            values = MOVERS_1127 if value == "2026-11-27" else {n: VALUES[n]["value"] for n in MOVERS_1127}
            self.pending += [("write", name, v) for name, v in values.items()]
            self.ops[what] = value
        elif what == "drift":
            self.beam.set_drift(value)
        elif what == "l1_jump":
            self.beam.jump(l1=float(value))
        elif what == "l2_jump":
            self.beam.jump(l2=float(value))
        elif what in ("l1_ramp", "l2_klystron_ramp"):
            self.ops[what] = float(value)
            self._ramped[what] = self.time
        elif what == "recentre":
            for x in (self.beam.drift, self.beam.wander, self.beam.jumps):
                x[:] = 0.0
        return self.status()

    def _camera_roi(self, settings: dict):
        self.camera = camera.Camera(settings, seed=int(self.rng.integers(1 << 30)))
        self.pending += [("write", name, settings[name.rsplit(":", 1)[1]]) for name in pvs.CAMERA_SETTINGS]

    @staticmethod
    def _dead(fault: str, args: dict) -> list[str]:
        """The PVs a dead-PV fault hides."""
        if fault == "pv_dead":
            return [args.get("pv", "BPMS:LI20:3156:XBR")]
        if fault == "slc_dead":
            return [n for n in pvs.SLOW if n.startswith(SLC_HOSTS) and ":KLYS:" in n]
        return [n for n in pvs.READ if n.startswith(SLC_HOSTS)]

    # ----- what the operator can't see ----------------------------------------------------------------------------
    def truth(self) -> dict:
        b = self.beam
        r = b.reading()
        return {"machine_s": round(self.time, 2), "state": self.state, "phases_deg": b.phases().round(4).tolist(),
                "start_deg": list(b.home), "written_deg": b.written.round(4).tolist(),
                "drift_deg": b.drift.round(4).tolist(), "wander_deg": b.wander.round(4).tolist(),
                "jumps_deg": b.jumps.round(4).tolist(),
                "reading_model": {"spacing_um": round(1e6 * r["bunch_spacing"], 2),
                                  "drive_sigma_z_um": round(1e6 * r["drive_sigma_z"], 2),
                                  "drive_charge_fraction": round(r["drive_charge_fraction"], 4),
                                  "split_valid": round(r["screen_valid_deployed"], 3)},
                "true": {"spacing_um": round(1e6 * r["bunch_spacing_cloud"], 2),
                         "drive_sigma_z_um": round(1e6 * r["drive_sigma_z_cloud"], 2)},
                "faults": dict(self.faults), "ops": dict(self.ops)}

    def status(self) -> dict:
        return {"machine_s": round(self.time, 2), "state": self.state, "speed": self.speed,
                "drift": self.beam.drift_preset, "mismatch": self.beam.mismatch, "calibration_um_per_deg": CALIBRATION,
                "tcav_MV": TCAV_MV, "faults": dict(self.faults), "ops": dict(self.ops),
                "scheduled": [{"at_machine_s": round(at, 1), **cmd} for at, cmd in self.schedule]}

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
    """The multiknob service and the sim's control service, over PVAccess (p4p's threads)."""
    from p4p.nt import NTScalar
    from p4p.server import Server
    from p4p.server.thread import SharedPV

    knob = SharedPV(nt=NTScalar("d"), initial=0.0)
    control = SharedPV(nt=NTScalar("s"), initial="")

    @knob.rpc
    def turn(pv, op):
        query = op.value().query
        try:
            delta = machine.turn_knob(str(query.MKB), float(query.VALUE))
        except Exception as e:
            op.done(error=str(e))
            return
        op.done(NTScalar("d").wrap(delta))

    @control.rpc
    def command(pv, op):
        try:
            result = machine.call(json.loads(str(op.value().query.CMD)))
            op.done(NTScalar("s").wrap(json.dumps(result, default=str)))
        except Exception as e:
            op.done(error=str(e))

    server = Server(providers=[{pvs.MULTIKNOB_SERVICE: knob, flight.CONTROL: control}])
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="E331")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--drift", default="nominal")
    ap.add_argument("--mismatch", default=None, help="JSON, e.g. '{\"gain\": [0.8, 0.7]}'")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    machine = Machine(a.state, a.speed, a.drift, json.loads(a.mismatch) if a.mismatch else None, a.seed)
    server = serve_pva(machine)
    try:
        asyncio.run(machine.run())
    finally:
        server.stop()


if __name__ == "__main__":
    sys.exit(main())
